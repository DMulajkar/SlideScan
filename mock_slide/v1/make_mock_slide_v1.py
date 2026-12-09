"""Mock slide section with protrusions, for SlideScan practice scans. Run inside Blender 5.x.

GUI:      Scripting tab > Python console:
          p=r"C:\\Users\\mmtes\\Desktop\\SlideScan\\mock_slide\\make_mock_slide.py"; exec(compile(open(p).read(),p,"exec"),{"__file__":p})
Headless: blender --background --factory-startup --python make_mock_slide.py

Builds a slide-chute section (flat bed, R45 fillets, short walls) as one solid, adds studs (1/4 in, the
bench bolt tips), a carriage-bolt dome and a hex head, engraves the height next to each bed target,
then CHECKS it (manifold, and every target height ray-cast along its surface normal) and writes:
  mock_slide.blend, mock_slide.stl (mm), mock_slide_targets.json (truth layout, SlideScan targets.json style).
Units: 1 Blender unit = 1 mm. Heights are perpendicular to the surrounding surface, as the CPSC 1/8 in test.
"""
import bpy, bmesh, json, math, os
from mathutils import Vector
from mathutils.bvhtree import BVHTree

OUT = os.path.dirname(os.path.abspath(__file__))

# ---- shape (mm). Fits a 220 x 220 bed. Change here, everything else follows.
A = 45.0          # half width of the flat bed
R = 45.0          # fillet radius (bed -> wall)
T = 4.0           # bed thickness
WALL_UP = 15.0    # straight wall above the fillet
WALL_T = 4.0      # wall thickness
L = 200.0         # length along the slide (y)
H = T + R + WALL_UP
EMBED = 2.0       # target bodies start this far inside the surface, so the union has no gap
STUD_D = 6.35     # 1/4 in bolt tip, the bench targets
LABELS = True     # engrave heights 0.4 mm deep next to the bed targets

# ---- targets: id, kind, nominal height mm, where. Bed rows x=-22/+22; y spacing 28; y<-44 left clear for marker/card.
TARGETS = [
    ("S01", "stud", 1.0, ("bed", -22, -28)), ("S02", "stud", 2.0, ("bed", -22, 0)),
    ("S03", "stud", 3.0, ("bed", -22, 28)),  ("S04", "stud", 3.2, ("bed", -22, 56)),
    ("S05", "stud", 4.0, ("bed", -22, 84)),  ("S06", "stud", 5.0, ("bed", 22, -28)),
    ("S07", "stud", 10.0, ("bed", 22, 0)),   ("S08", "dome", 4.0, ("bed", 22, 28)),
    ("S09", "hex", 4.0, ("bed", 22, 56)),    ("S10", "stud", 2.5, ("bed", 22, 84)),
    ("S11", "stud", 3.2, ("fillet", -1, 30, 0)), ("S12", "stud", 5.0, ("fillet", -1, 30, 56)),
    ("S13", "stud", 2.0, ("fillet", -1, 60, 28)), ("S14", "stud", 3.2, ("fillet", -1, 60, 84)),
    ("S15", "stud", 3.2, ("fillet", 1, 45, 0)),  ("S16", "stud", 2.0, ("fillet", 1, 45, 56)),
    ("S17", "stud", 3.2, ("wall", 1, T + R + 7.5, 28)), ("S18", "stud", 5.0, ("wall", 1, T + R + 7.5, 84)),
]
NOTES = {"S08": "carriage-bolt dome, 15.9 mm (5/8 in) wide", "S09": "hex head 7/16 in across flats",
         "S10": "about two threads of 1/4-20", "S04": "at the 1/8 in limit", "S11": "at the 1/8 in limit",
         "S14": "at the 1/8 in limit", "S15": "at the 1/8 in limit", "S17": "at the 1/8 in limit"}
# Bare-surface points that must read 0 (bed, fillet, both walls), in the clear zone and between targets.
CONTROLS = [("bed", 0, -70), ("fillet", -1, 45, -70), ("fillet", 1, 30, 28), ("wall", -1, T + R + 7.5, 0)]


def surface(where):
    """Point on the inner (sliding) surface and its unit normal into the chute."""
    kind = where[0]
    if kind == "bed":
        return Vector((where[1], where[2], T)), Vector((0, 0, 1))
    if kind == "fillet":            # side s, angle phi up the arc from the bed (0) to the wall (90)
        s, phi, y = where[1], math.radians(where[2]), where[3]
        c = Vector((s * A, y, T + R))
        p = c + R * Vector((s * math.sin(phi), 0, -math.cos(phi)))
        return p, (c - p).normalized()
    s, z, y = where[1], where[2], where[3]  # wall
    return Vector((s * (A + R), y, z)), Vector((-s, 0, 0))


def profile_xz(arc_seg=97):  # ponytail: 97 so no arc vertex sits at a target angle (30/45/60); a coincident vertex broke the union
    """Closed cross-section, solid outside the chute (prints flat with no overhang)."""
    X = A + R + WALL_T
    pts = [(-X, 0), (X, 0), (X, H), (A + R, H), (A + R, T + R)]
    for k in range(arc_seg - 1, 0, -1):   # right fillet, wall -> bed
        f = math.radians(90 * k / arc_seg)
        pts.append((A + R * math.sin(f), T + R - R * math.cos(f)))
    pts += [(A, T), (-A, T)]
    for k in range(1, arc_seg):           # left fillet, bed -> wall
        f = math.radians(90 * k / arc_seg)
        pts.append((-A - R * math.sin(f), T + R - R * math.cos(f)))
    pts += [(-(A + R), T + R), (-(A + R), H), (-X, H)]
    return pts


def chute_mesh():
    bm = bmesh.new()
    prof = profile_xz()
    a = [bm.verts.new((x, -L / 2, z)) for x, z in prof]
    b = [bm.verts.new((x, L / 2, z)) for x, z in prof]
    bm.faces.new(a)
    bm.faces.new(b[::-1])
    n = len(prof)
    for i in range(n):
        j = (i + 1) % n
        bm.faces.new((a[i], a[j], b[j], b[i]))
    return bm


def revolve(bm, prof, seg, mat):
    """Solid of revolution about local z from (r, z) points; r == 0 ends become poles. seg=6 makes a hex."""
    rings = []
    for r, z in prof:
        if r == 0:
            rings.append([bm.verts.new(mat @ Vector((0, 0, z)))])
        else:
            a = [2 * math.pi * (k + 0.5) / seg for k in range(seg)]  # half-step offset: no vertex on the profile lines
            rings.append([bm.verts.new(mat @ Vector((r * math.cos(t), r * math.sin(t), z))) for t in a])
    for r0, r1 in zip(rings, rings[1:]):
        for k in range(seg):
            q = [r0[k % len(r0)], r0[(k + 1) % len(r0)], r1[(k + 1) % len(r1)], r1[k % len(r1)]]
            q = [v for i, v in enumerate(q) if v not in q[:i]]   # pole -> triangle
            bm.faces.new(q)


def body_profile(kind, h):
    if kind == "stud":
        r = STUD_D / 2
        return [(0, -EMBED), (r, -EMBED), (r, h), (0, h)], 48
    if kind == "hex":
        r = 11.1125 / math.sqrt(3)  # circumradius of 7/16 in across flats
        return [(0, -EMBED), (r, -EMBED), (r, h), (0, h)], 6
    a = 15.875 / 2                  # dome: spherical cap, base 5/8 in, height h
    rs = (a * a + h * h) / (2 * h)
    t0 = math.asin(a / rs)
    cap = [(rs * math.sin(t0 * (1 - k / 16)), h - rs + rs * math.cos(t0 * (1 - k / 16))) for k in range(16)]
    return [(0, -EMBED), (a, -EMBED)] + cap + [(0, h)], 48


def to_object(bm, name):
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def apply_boolean(target, cutter, op):
    m = target.modifiers.new("b", "BOOLEAN")
    m.operation, m.object, m.solver = op, cutter, "EXACT"
    dg = bpy.context.evaluated_depsgraph_get()
    new = bpy.data.meshes.new_from_object(target.evaluated_get(dg))
    old = target.data
    target.modifiers.remove(m)
    target.data = new
    bpy.data.meshes.remove(old)
    bpy.data.objects.remove(cutter)


def label_object(items):
    """items: (text, x, y) on the bed. One mesh, 1 mm thick, 0.4 mm below the bed top."""
    bm = bmesh.new()
    dg = bpy.context.evaluated_depsgraph_get()
    for text, x, y in items:
        cu = bpy.data.curves.new("lbl", "FONT")
        cu.body, cu.size, cu.extrude = text, 5.0, 0.5
        cu.align_x, cu.align_y = "CENTER", "CENTER"
        ob = bpy.data.objects.new("lbl", cu)
        bpy.context.scene.collection.objects.link(ob)
        ob.location = (x, y, T + 0.1)
        dg.update()
        me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
        me.transform(ob.matrix_world)
        bm.from_mesh(me)
        bpy.data.meshes.remove(me)
        bpy.data.objects.remove(ob)
        bpy.data.curves.remove(cu)
    return to_object(bm, "MockSlide_labels")


def height_along_normal(bvh, where):
    p, n = surface(where)
    hit = bvh.ray_cast(p + 30 * n, -n, 60)
    return None if hit[0] is None else 30 - hit[3]


def build():
    for ob in [o for o in bpy.data.objects if o.name.startswith("MockSlide")]:
        bpy.data.objects.remove(ob)
    cube = bpy.data.objects.get("Cube")   # factory-startup cube only
    if cube and cube.type == "MESH" and len(cube.data.vertices) == 8 and cube.location.length < 1e-6:
        bpy.data.objects.remove(cube)
    sc = bpy.context.scene
    sc.unit_settings.system, sc.unit_settings.scale_length, sc.unit_settings.length_unit = "METRIC", 0.001, "MILLIMETERS"

    slide = to_object(chute_mesh(), "MockSlide")
    bm = bmesh.new()
    for tid, kind, h, where in TARGETS:
        p, n = surface(where)
        prof, seg = body_profile(kind, h)
        revolve(bm, prof, seg, Matrix_from(p, n))
    apply_boolean(slide, to_object(bm, "MockSlide_targets"), "UNION")
    if LABELS:
        items = [("%g" % h if kind == "stud" else {"dome": "D4", "hex": "H4"}[kind],
                  where[1] + (12 if where[1] < 0 else -12), where[2])
                 for tid, kind, h, where in TARGETS if where[0] == "bed"]
        apply_boolean(slide, label_object(items), "DIFFERENCE")
    return slide


def Matrix_from(p, n):
    m = n.to_track_quat("Z", "Y").to_matrix().to_4x4()
    m.translation = p
    return m


def check(slide):
    bm = bmesh.new()
    bm.from_mesh(slide.data)
    bad = sum(1 for e in bm.edges if not e.is_manifold)
    vol = bm.calc_volume()
    bvh = BVHTree.FromBMesh(bm)
    dims = slide.dimensions
    bm.free()
    ok = bad == 0
    print("\n== MockSlide check ==")
    print("size %.1f x %.1f x %.1f mm, volume %.1f cm3 solid, non-manifold edges %d" % (*dims, vol / 1000, bad))
    if max(dims.x, dims.y) > 220 or dims.z > 250:
        print("WARNING: larger than a 220 x 220 x 250 bed")
    print("%-4s %-5s %-24s %7s %8s" % ("id", "kind", "where", "nominal", "measured"))
    for tid, kind, h, where in TARGETS:
        m = height_along_normal(bvh, where)
        good = m is not None and abs(m - h) < 0.02
        ok &= good
        print("%-4s %-5s %-24s %7.2f %8s %s" % (tid, kind, str(where), h, "miss" if m is None else "%.3f" % m,
                                               "" if good else "<-- FAIL"))
    for where in CONTROLS:
        m = height_along_normal(bvh, where)
        good = m is not None and abs(m) < 0.02
        ok &= good
        print("ctrl %-30s %7.2f %8s %s" % (str(where), 0, "miss" if m is None else "%.3f" % m, "" if good else "<-- FAIL"))
    print("CHECK", "PASS" if ok else "FAIL")
    return ok


def write_outputs(slide):
    X = A + R + WALL_T
    out = []
    for tid, kind, h, where in TARGETS:
        p, n = surface(where)
        out.append({"id": tid, "kind": kind, "nominal_mm": h, "readings_mm": [], "measured_mm": None,
                    "region": where[0], "x_mm": round(p.x + X, 3), "y_mm": round(p.y + L / 2, 3),
                    "z_mm": round(p.z, 3), "normal": [round(c, 4) for c in n], "note": NOTES.get(tid, "")})
    doc = {"board": "mock-slide-v1",
           "units": "mm. Origin = print's bottom corner at -x, -y, on the build plate; x across the chute, y along "
                    "it, z up. Positions are where each target's axis meets the sliding surface; normal points into the chute.",
           "height": "nominal_mm is the CAD height perpendicular to the surrounding surface. Printed parts differ: "
                     "caliper each one and fill readings_mm / measured_mm before scoring.",
           "shape": {"bed_width_mm": 2 * A, "fillet_radius_mm": R, "wall_above_fillet_mm": WALL_UP,
                     "length_mm": L, "bed_top_z_mm": T, "outer_size_mm": [2 * X, L, H]},
           "clear_zone": "y_mm 0 to 56 on the flat bed is left bare for markers or the card",
           "targets": out}
    with open(os.path.join(OUT, "mock_slide_targets.json"), "w") as f:
        json.dump(doc, f, indent=1)
    for o in bpy.context.view_layer.objects:
        o.select_set(o == slide)
    bpy.context.view_layer.objects.active = slide
    bpy.ops.wm.stl_export(filepath=os.path.join(OUT, "mock_slide.stl"), export_selected_objects=True)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "mock_slide.blend"))
    print("wrote", OUT)


def frame_view():
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type == "VIEW_3D":
                area.spaces.active.clip_end = 10000
                reg = next(r for r in area.regions if r.type == "WINDOW")
                with bpy.context.temp_override(window=win, area=area, region=reg):
                    bpy.ops.view3d.view_all()


slide = build()
passed = check(slide)
write_outputs(slide)
if not bpy.app.background:
    frame_view()
if not passed:
    raise SystemExit("MockSlide check FAILED (see table above)")
