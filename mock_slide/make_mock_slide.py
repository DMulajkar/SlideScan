"""Mock slide v2: a true-scale playground-slide chute section with real-world hazards, for SlideScan practice.

GUI (Blender 5.x): Scripting tab > Python console:
    p=r"C:\\Users\\mmtes\\Desktop\\SlideScan\\mock_slide\\make_mock_slide.py"; exec(compile(open(p).read(),p,"exec"),{"__file__":p})
Headless, with renders:  blender --background --factory-startup --python make_mock_slide.py -- --render

Chute: flat bed, R45 fillets, walls drafted 6 deg like a molded chute, rolled lip, 45-degree hull underneath so it
prints on a Bambu P1S (256 mm bed) with no supports under the body. Hardware is 1/4 in, sized from catalog values
(from memory; caliper the print). Units: 1 Blender unit = 1 mm. Heights are perpendicular to the surrounding surface,
as in the CPSC slide test (fail = more than 1/8 in = 3.175 mm).

Writes: mock_slide_v2.blend, mock_slide_v2.stl (one colour), mock_slide_v2_body.stl + mock_slide_v2_hardware.stl
(two colours, load both as one object in Bambu Studio), mock_slide_v2_targets.json (truth), and with --render
three PNGs plus mock_slide_v2_map.json (pixel positions for the labelled map).
The CHECK at the end ray-casts every target height, the decoys and bare controls, checks every mesh is manifold,
measures the overhang area that would need support, and checks the print fits the bed. It exits non-zero on failure.
"""
import bpy, bmesh, json, math, os, sys
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree

OUT = os.path.dirname(os.path.abspath(__file__))
NAME = "mock_slide_v2"
RENDER = "--render" in (sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])

# ---------------------------------------------------------------- chute shape (mm)
A, R, T = 45.0, 45.0, 5.0          # half flat bed, fillet radius, bed thickness
DRAFT = math.radians(6)            # walls lean out, like a molded chute
WALL = 38.0                        # straight wall above the fillet
BEAD = 10.0                        # rolled-lip radius
BASE = 70.0                        # half width of the flat base on the plate
L = 230.0                          # length along the slide; +y is downhill
CH = 1.0                           # chamfer on the cut ends
E = 1.5                            # hardware sits this far into the surface
LIMIT = 3.175                      # CPSC 1/8 in
BED_XY, BED_Z = 256.0, 256.0       # Bambu P1S

PHI_END = 90 - math.degrees(DRAFT)
FE = Vector((A + R * math.sin(math.radians(PHI_END)), T + R - R * math.cos(math.radians(PHI_END))))  # fillet end (x, z)
WDIR = Vector((math.sin(DRAFT), math.cos(DRAFT)))           # up the right wall
WN = Vector((-math.cos(DRAFT), math.sin(DRAFT)))            # right wall, into the chute
WT = FE + WALL * WDIR                                       # wall top
BC = WT - BEAD * WN                                         # lip centre
XO = BC.x + BEAD                                            # outer half width
ZC = XO - BASE                                              # where the 45-degree hull meets the outer side


def surface(where):
    """Point on the sliding surface and its unit normal into the chute. where = (kind, side or x, ..., y)."""
    k = where[0]
    if k == "bed":
        return Vector((where[1], where[2], T)), Vector((0, 0, 1))
    if k == "fillet":
        s, f, y = where[1], math.radians(where[2]), where[3]
        c = Vector((s * A, y, T + R))
        p = c + R * Vector((s * math.sin(f), 0, -math.cos(f)))
        return p, (c - p).normalized()
    if k == "wall":
        s, d, y = where[1], where[2], where[3]
        q = FE + d * WDIR
        return Vector((s * q.x, y, q.y)), Vector((s * WN.x, 0, WN.y))
    if k == "lip":                      # angle on the bead, 90 = top
        s, th, y = where[1], math.radians(where[2]), where[3]
        q = BC + BEAD * Vector((math.cos(th), math.sin(th)))
        return Vector((s * q.x, y, q.y)), Vector((s * math.cos(th), 0, math.sin(th)))
    raise ValueError(where)


def frame(where):
    p, n = surface(where)
    m = n.to_track_quat("Z", "Y").to_matrix().to_4x4()   # local z = normal, local y as close to world up as it gets
    m.translation = p
    return m


# ---------------------------------------------------------------- profile
def arc(c, r, a0, a1, step=1.0):
    n = max(2, int(abs(a1 - a0) / step))
    return [c + r * Vector((math.cos(math.radians(a0 + (a1 - a0) * i / n)), math.sin(math.radians(a0 + (a1 - a0) * i / n))))
            for i in range(n + 1)]


def round_corner(prev, p, nxt, r, n=8):
    u1, u2 = (p - prev).normalized(), (nxt - p).normalized()
    turn = math.acos(max(-1, min(1, u1.dot(u2))))
    t = r * math.tan(turn / 2)
    left = u1.x * u2.y - u1.y * u2.x > 0
    nrm = Vector((-u1.y, u1.x)) if left else Vector((u1.y, -u1.x))
    c = p - u1 * t + nrm * r
    a0 = math.degrees(math.atan2(*(p - u1 * t - c).yx))
    a1 = math.degrees(math.atan2(*(p + u2 * t - c).yx))
    if left and a1 < a0: a1 += 360
    if not left and a1 > a0: a1 -= 360
    return [c + r * Vector((math.cos(math.radians(a0 + (a1 - a0) * i / n)), math.sin(math.radians(a0 + (a1 - a0) * i / n))))
            for i in range(n + 1)]


def profile():
    """Closed outline in (x, z), counter-clockwise, solid on the left."""
    right = round_corner(Vector((BASE, 0)), Vector((XO, ZC)), Vector((XO, BC.y)), 4)
    right += arc(BC, BEAD, 0, 180 - math.degrees(DRAFT), 3)          # lip, outside -> over the top -> wall
    right += arc(Vector((A, T + R)), R, -90 + PHI_END, -90, 1.01)  # fillet, wall -> bed; 83 steps, so no vertex at 30/40/45/60
    right.append(Vector((A, T)))
    left = [Vector((-v.x, v.y)) for v in reversed(right)]
    pts = [Vector((-BASE, 0)), Vector((BASE, 0))] + right + left
    out = []
    for v in pts:
        if not out or (v - out[-1]).length > 1e-4:
            out.append(v)
    if (out[0] - out[-1]).length < 1e-4:
        out.pop()
    return out


def inset(poly, d):
    """Move every vertex of a CCW outline d inward (mitred)."""
    out = []
    for i, p in enumerate(poly):
        a, b = poly[i - 1], poly[(i + 1) % len(poly)]
        n1 = Vector((-(p - a).y, (p - a).x)).normalized()
        n2 = Vector((-(b - p).y, (b - p).x)).normalized()
        m = (n1 + n2).normalized()
        out.append(p + m * (d / max(0.3, m.dot(n1))))
    return out


def chute_bm():
    poly = profile()
    small = inset(poly, CH)
    bm = bmesh.new()
    rings = [[bm.verts.new((v.x, y, v.y)) for v in pl] for pl, y in
             ((small, -L / 2), (poly, -L / 2 + CH), (poly, L / 2 - CH), (small, L / 2))]
    bm.faces.new(rings[0][::-1])
    bm.faces.new(rings[3])
    n = len(poly)
    for a, b in zip(rings, rings[1:]):
        for i in range(n):
            bm.faces.new((a[i], a[(i + 1) % n], b[(i + 1) % n], b[i]))
    return bm


# ---------------------------------------------------------------- solids
def revolve(bm, prof, seg, mat, offset=0.5, closed=False):
    """Solid of revolution about local z from (r, z); r == 0 points are poles. seg=6, offset=0 gives a hex, flat down."""
    rings = []
    for r, z in prof:
        if r == 0:
            rings.append([bm.verts.new(mat @ Vector((0, 0, z)))])
        else:
            rings.append([bm.verts.new(mat @ Vector((r * math.cos(2 * math.pi * (k + offset) / seg),
                                                      r * math.sin(2 * math.pi * (k + offset) / seg), z)))
                          for k in range(seg)])
    pairs = list(zip(rings, rings[1:])) + ([(rings[-1], rings[0])] if closed else [])
    for r0, r1 in pairs:
        for k in range(seg):
            q = [r0[k % len(r0)], r0[(k + 1) % len(r0)], r1[(k + 1) % len(r1)], r1[k % len(r1)]]
            q = [v for i, v in enumerate(q) if v not in q[:i]]
            bm.faces.new(q)


def prism(bm, poly, z0, z1, mat):
    """Closed prism of a 2-D polygon (local xy), from z0 to z1."""
    lo = [bm.verts.new(mat @ Vector((x, y, z0))) for x, y in poly]
    hi = [bm.verts.new(mat @ Vector((x, y, z1))) for x, y in poly]
    bm.faces.new(lo[::-1])
    bm.faces.new(hi)
    for i in range(len(poly)):
        j = (i + 1) % len(poly)
        bm.faces.new((lo[i], lo[j], hi[j], hi[i]))


def ribbon(bm, pts, w, z0, z1, mat):
    """Thin band along a polyline (a groove cutter)."""
    side = []
    for i, p in enumerate(pts):
        a, b = pts[max(0, i - 1)], pts[min(len(pts) - 1, i + 1)]
        t = (Vector(b) - Vector(a)).normalized()
        side.append(Vector((-t.y, t.x)))
    poly = [Vector(p) + s * w / 2 for p, s in zip(pts, side)] + [Vector(p) - s * w / 2 for p, s in reversed(list(zip(pts, side)))]
    if sum(a.x * b.y - a.y * b.x for a, b in zip(poly, poly[1:] + poly[:1])) < 0:
        poly.reverse()
    prism(bm, [(v.x, v.y) for v in poly], z0, z1, mat)


def thread(bm, z0, z1, mat, rmaj=3.175, pitch=1.27, depth=0.69, tip=0.8, nth=48, dz=0.08, smooth_below=False):
    """1/4-20 helical thread with a 45-degree tip chamfer, as a deformed cylinder (always manifold).
    smooth_below: for a stud lying sideways, the underside (local -y, world down) is a plain cylinder, because
    thread crests there would print as unsupported islands."""
    nz = max(2, int(math.ceil((z1 - z0) / dz)))
    rings = []
    for i in range(nz + 1):
        z = z0 + (z1 - z0) * i / nz
        ring = []
        for k in range(nth):
            th = 2 * math.pi * (k + 0.5) / nth
            u = (z / pitch - th / (2 * math.pi)) % 1.0
            r = rmaj if smooth_below and math.sin(th) < -0.35 else rmaj - depth * abs(2 * u - 1)
            r = min(r, rmaj - tip + (z1 - z))
            ring.append(bm.verts.new(mat @ Vector((r * math.cos(th), r * math.sin(th), z))))
        rings.append(ring)
    bot, top = bm.verts.new(mat @ Vector((0, 0, z0))), bm.verts.new(mat @ Vector((0, 0, z1)))
    for a, b in zip(rings, rings[1:]):
        for k in range(nth):
            bm.faces.new((a[k], a[(k + 1) % nth], b[(k + 1) % nth], b[k]))
    for k in range(nth):
        bm.faces.new((rings[0][(k + 1) % nth], rings[0][k], bot))
        bm.faces.new((rings[-1][k], rings[-1][(k + 1) % nth], top))


def cap_profile(a, h, z_edge=0.0, n=20):
    """Spherical cap from radius a at z_edge up to (0, h), as (r, z) points."""
    hh = h - z_edge
    rs = (a * a + hh * hh) / (2 * hh)
    t0 = math.asin(a / rs)
    return [(rs * math.sin(t0 * (1 - k / n)), h - rs + rs * math.cos(t0 * (1 - k / n))) for k in range(n)] + [(0, h)]


def cap_z(a, h, r, z_edge=0.0):
    hh = h - z_edge
    rs = (a * a + hh * hh) / (2 * hh)
    return h - rs + math.sqrt(rs * rs - r * r)


def text_bm(bm, text, size, z0, z1, mat, font=None):
    cu = bpy.data.curves.new("txt", "FONT")
    cu.body, cu.size, cu.extrude = text, size, (z1 - z0) / 2
    cu.align_x, cu.align_y = "CENTER", "CENTER"
    if font:
        cu.font = font
    ob = bpy.data.objects.new("txt", cu)
    bpy.context.scene.collection.objects.link(ob)
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
    me.transform(mat @ Matrix.Translation((0, 0, (z0 + z1) / 2)))
    zs = [(mat.inverted() @ v.co).z for v in me.vertices]
    bm.from_mesh(me)
    bpy.data.meshes.remove(me)
    bpy.data.objects.remove(ob)
    bpy.data.curves.remove(cu)
    return min(zs), max(zs)


def obj(bm, name, collection=None):
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    (collection or bpy.context.scene.collection).objects.link(ob)
    return ob


def boolean(target, cutter, op, keep=False):
    m = target.modifiers.new("b", "BOOLEAN")
    m.operation, m.object, m.solver, m.use_self = op, cutter, "EXACT", True
    dg = bpy.context.evaluated_depsgraph_get()
    new = bpy.data.meshes.new_from_object(target.evaluated_get(dg))
    old = target.data
    target.modifiers.remove(m)
    target.data = new
    bpy.data.meshes.remove(old)
    if not keep:
        bpy.data.objects.remove(cutter)
    return target


def copy(ob, name):
    c = bpy.data.objects.new(name, ob.data.copy())
    bpy.context.scene.collection.objects.link(c)
    return c


# ---------------------------------------------------------------- hardware (1/4 in, catalog values)
def hw_truss(m, h=2.70, d=14.5):        # low-profile truss head, Phillips
    bm = bmesh.new(); a = d / 2
    revolve(bm, [(0, -E), (a, -E)] + cap_profile(a, h, 0.15), 64, m)
    o = obj(bm, "hw")
    cut = bmesh.new()
    for poly in ([(-3.2, -0.5), (3.2, -0.5), (3.2, 0.5), (-3.2, 0.5)], [(-0.5, -3.2), (0.5, -3.2), (0.5, 3.2), (-0.5, 3.2)]):
        prism(cut, poly, h - 1.6, h + 1, m)
    return boolean(o, obj(cut, "c"), "DIFFERENCE"), [(4.5 / math.sqrt(2), 4.5 / math.sqrt(2), cap_z(a, h, 4.5, 0.15))]


def hw_button(m, h=3.35, d=11.1):       # button-head socket cap screw, 5/32 hex socket
    bm = bmesh.new(); a = d / 2
    revolve(bm, [(0, -E), (a, -E)] + cap_profile(a, h, 0.5), 64, m)
    o = obj(bm, "hw")
    cut = bmesh.new()
    revolve(cut, [(0, h - 2.0), (3.97 / math.sqrt(3), h - 2.0), (3.97 / math.sqrt(3), h + 1), (0, h + 1)], 6, m, offset=0)
    return boolean(o, obj(cut, "c"), "DIFFERENCE"), [(4.0, 0, cap_z(a, h, 4.0, 0.5))]


def hw_carriage(m, h=3.96, d=15.1):     # carriage bolt dome
    bm = bmesh.new(); a = d / 2
    revolve(bm, [(0, -E), (a, -E)] + cap_profile(a, h, 0.1), 64, m)
    return obj(bm, "hw"), [(0, 0, h)]


def washer(bm, m, t=1.65, od=18.64):
    a = od / 2
    revolve(bm, [(0, -E), (a, -E), (a, t - 0.35), (a - 0.35, t), (0, t)], 64, m)


def hex_solid(m, z0, z1, af=11.11, chamfer_top=True, chamfer_bottom=False, corner_down=False):
    rc = af / math.sqrt(3)
    bm = bmesh.new()
    revolve(bm, [(0, z0 - 0.5), (rc, z0 - 0.5), (rc, z1 + 0.5), (0, z1 + 0.5)], 6, m, offset=0.5 if corner_down else 0)  # taller; the cone sets top and bottom
    o = obj(bm, "hex")
    k = (rc + 1 - af / 2) * math.tan(math.radians(30))
    cone = bmesh.new()
    prof = [(0, z0)]
    prof += [(af / 2, z0), (rc + 1, z0 + k)] if chamfer_bottom else [(rc + 1, z0)]
    prof += [(rc + 1, z1 - k), (af / 2, z1)] if chamfer_top else [(rc + 1, z1)]
    prof += [(0, z1)]
    revolve(cone, prof, 96, m)
    return boolean(o, obj(cone, "cone"), "INTERSECT")


def hw_hexbolt(m):                      # hex bolt head 5/32 in on a USS washer
    bm = bmesh.new(); washer(bm, m)
    o = obj(bm, "hw")
    o = boolean(o, hex_solid(m, 1.45, 1.65 + 3.97), "UNION")
    return o, [(0, 0, 1.65 + 3.97)]


def hw_nut_stack(m):                    # washer + 7/32 in nut + bolt end two threads past the nut
    bm = bmesh.new(); washer(bm, m)
    o = obj(bm, "hw")
    # on a wall: corner down prints; a flat face down would be a ledge
    o = boolean(o, hex_solid(m, 1.45, 1.65 + 5.56, chamfer_bottom=True, corner_down=True), "UNION")
    st = bmesh.new(); thread(st, 4.0, 1.65 + 5.56 + 2.54, m, smooth_below=True)
    o = boolean(o, obj(st, "st"), "UNION")
    return o, [(0, 0, 1.65 + 5.56 + 2.54)]


def hw_bolt_end(m, h=6.0):              # threaded bolt end poking up through the bed
    bm = bmesh.new(); thread(bm, -E, h, m)
    return obj(bm, "hw"), [(0, 0, h)]


# ---------------------------------------------------------------- the layout (y = 0 is the section seam; +y downhill)
HARDWARE = [
    # id,  builder,      where,                         nominal, what
    ("H01", hw_truss,    ("bed", -22, -40),               2.70, "truss head, Phillips, 14.5 mm (low-profile hardware, should pass)"),
    ("H02", hw_button,   ("bed", 22, -40),                3.35, "button-head socket screw 1/4-20, 11.1 mm (just over 1/8 in)"),
    ("H03", hw_carriage, ("fillet", -1, 40, -40),         3.96, "carriage bolt dome 1/4 in, 15.1 mm, on the curve"),
    ("H04", hw_hexbolt,  ("bed", 22, 35),                 5.62, "hex bolt head 7/16 in on a USS washer"),
    ("H05", hw_nut_stack, ("wall", 1, 19, 35),            9.75, "nut + washer inside the wall, bolt end two threads past the nut"),
    ("H06", hw_bolt_end, ("bed", -20, 75),                6.00, "threaded 1/4-20 bolt end through the bed"),
    ("H07", hw_button,   ("fillet", 1, 60, 75),           3.35, "button-head socket screw on the curve"),
    ("H08", hw_truss,    ("wall", -1, 19, 40),            2.70, "truss head on the wall (should pass)"),
]
SEAM = dict(x0=-42.0, x1=8.0, run=25.0, peak=3.5, taper=10.0)     # lifted downhill section edge, faces uphill
FLAP = dict(x=18.0, y=75.0, peak=4.0)                             # cracked plastic, free edge lifted, faces uphill
SCREW = (-25.0, 35.0)                                             # flush countersunk screw (decoy)
SCRATCH = [(-35 + 65 * i / 30, 101 + 6 * math.sin(math.pi * i / 30) + 3 * i / 30) for i in range(31)]
# Raised lettering low on the right fillet: on the near-vertical wall its letter bottoms printed as floating slivers.
LOGO = dict(text="SLIDESCAN", where=("fillet", 1, 20, -70), size=9.0, raise_=0.8)


def seam_h(x, y):
    s = SEAM
    if x < s["x0"] or x > s["x1"]:
        return -0.05
    w = min(1.0, (x - s["x0"]) / s["taper"], (s["x1"] - x) / s["taper"])
    w = math.sin(w * math.pi / 2) ** 2
    return (s["peak"] + 0.05) * max(0.0, 1 - max(0.0, y - 0.5) / s["run"]) * w - 0.05


def seam_lift_bm(bm):
    s, nx, ny = SEAM, 60, 26
    xs = [s["x0"] + (s["x1"] - s["x0"]) * i / nx for i in range(nx + 1)]
    ys = [(s["run"] + 0.5) * j / ny for j in range(ny + 1)]
    top = [[bm.verts.new((x, y, T + seam_h(x, y))) for x in xs] for y in ys]
    bot = [[bm.verts.new((x, y, T - E)) for x in xs] for y in ys]
    for j in range(ny):
        for i in range(nx):
            bm.faces.new((top[j][i], top[j][i + 1], top[j + 1][i + 1], top[j + 1][i]))
            bm.faces.new((bot[j][i], bot[j + 1][i], bot[j + 1][i + 1], bot[j][i + 1]))
    edge = [(top[0][i], bot[0][i]) for i in range(nx + 1)] + [(top[j][nx], bot[j][nx]) for j in range(1, ny + 1)] + \
           [(top[ny][i], bot[ny][i]) for i in range(nx - 1, -1, -1)] + [(top[j][0], bot[j][0]) for j in range(ny - 1, 0, -1)]
    for k in range(len(edge)):
        (t0, b0), (t1, b1) = edge[k], edge[(k + 1) % len(edge)]
        bm.faces.new((t0, b0, b1, t1))


def flap_h(y):
    f = FLAP
    return (f["peak"] + 0.05) * (f["y"] + 7 - y) / 14 - 0.05


def flap_bm(bm):
    f, x, y = FLAP, FLAP["x"], FLAP["y"]
    top = [(x - 5, y - 7, T + f["peak"]), (x + 5, y - 7, T + f["peak"]), (x + 9, y + 7, T - 0.05), (x - 9, y + 7, T - 0.05)]
    t = [bm.verts.new(v) for v in top]
    b = [bm.verts.new((v[0], v[1], T - E)) for v in top]
    bm.faces.new(t)
    bm.faces.new(b[::-1])
    for i in range(4):
        j = (i + 1) % 4
        bm.faces.new((t[i], b[i], b[j], t[j]))


def seam_groove_bm(bm, depth=0.8, width=1.0, air=12.0):
    pts = []                                                     # (point, normal) along the inside, lip to lip
    for th in range(10, 174, 3):
        pts.append(surface(("lip", -1, th, 0)))
    for d in [WALL * i / 12 for i in range(12, -1, -1)]:
        pts.append(surface(("wall", -1, d, 0)))
    for f in [PHI_END * i / 40 for i in range(40, -1, -1)]:
        pts.append(surface(("fillet", -1, f, 0)))
    for f in [PHI_END * i / 40 for i in range(0, 41)]:
        pts.append(surface(("fillet", 1, f, 0)))
    for d in [WALL * i / 12 for i in range(0, 13)]:
        pts.append(surface(("wall", 1, d, 0)))
    for th in range(174, 9, -3):
        pts.append(surface(("lip", 1, th, 0)))
    pts = [q for i, q in enumerate(pts) if i == 0 or (q[0] - pts[i - 1][0]).length > 1e-4]
    outline = [p + n * air for p, n in pts] + [p - n * depth for p, n in reversed(pts)]
    poly = [Vector((v.x, v.z)) for v in outline]
    area = sum(a.x * b.y - a.y * b.x for a, b in zip(poly, poly[1:] + poly[:1]))
    if area < 0:
        poly.reverse()
    lo = [bm.verts.new((v.x, -width / 2, v.y)) for v in poly]
    hi = [bm.verts.new((v.x, width / 2, v.y)) for v in poly]
    bm.faces.new(hi)          # normals fixed by recalc
    bm.faces.new(lo[::-1])
    for i in range(len(poly)):
        j = (i + 1) % len(poly)
        bm.faces.new((lo[i], lo[j], hi[j], hi[i]))


# ---------------------------------------------------------------- build
def materials():
    def mat(name, color, metal, rough):
        m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
        if hasattr(m, "use_nodes"):
            m.use_nodes = True
        b = m.node_tree.nodes.get("Principled BSDF")
        b.inputs["Base Color"].default_value = (*color, 1)
        b.inputs["Metallic"].default_value = metal
        b.inputs["Roughness"].default_value = rough
        m.diffuse_color = (*color, 1)
        return m
    return mat("Slide plastic", (0.95, 0.42, 0.04), 0.0, 0.28), mat("Galvanized steel", (0.62, 0.64, 0.66), 1.0, 0.38)


def build():
    for ob in [o for o in bpy.data.objects if o.name.startswith(("MockSlide", "Studio"))]:
        bpy.data.objects.remove(ob)
    cube = bpy.data.objects.get("Cube")
    if cube and cube.type == "MESH" and len(cube.data.vertices) == 8 and cube.location.length < 1e-6:
        bpy.data.objects.remove(cube)
    sc = bpy.context.scene
    sc.unit_settings.system, sc.unit_settings.scale_length, sc.unit_settings.length_unit = "METRIC", 0.001, "MILLIMETERS"
    font = bpy.data.fonts.load(r"C:\Windows\Fonts\arialbd.ttf", check_existing=True) if os.path.exists(r"C:\Windows\Fonts\arialbd.ttf") else None

    body = obj(chute_bm(), "MockSlide_body")
    add = bmesh.new()
    seam_lift_bm(add)
    flap_bm(add)
    lw = LOGO["where"]
    p, n = surface(lw)
    xdir = Vector((0, -1, 0))                                    # reads left to right from across the chute
    logo_m = Matrix((xdir, n.cross(xdir), n)).transposed().to_4x4()
    logo_m.translation = p
    logo_z = text_bm(add, LOGO["text"], LOGO["size"], -1.0, LOGO["raise_"], logo_m, font)
    boolean(body, obj(add, "add"), "UNION")

    cut = bmesh.new()
    seam_groove_bm(cut)
    fx, fy = FLAP["x"], FLAP["y"]
    crack = [(fx - 12, fy + 9), (fx - 9.4, fy + 7.4), (fx - 5.4, fy - 7.4), (fx + 5.4, fy - 7.4), (fx + 9.4, fy + 7.4), (fx + 11, fy + 10.5), (fx + 13, fy + 11)]
    ribbon(cut, crack, 0.6, T - 1.0, T + 0.6, Matrix())
    ribbon(cut, SCRATCH, 0.5, T - 0.4, T + 0.6, Matrix.Translation((0, 0, 0)))
    sm = frame(("bed",) + SCREW)
    revolve(cut, [(5.3, -0.5), (5.8, -0.5), (5.8, 1.0), (5.3, 1.0)], 64, sm, closed=True)
    for poly in ([(-2.6, -0.45), (2.6, -0.45), (2.6, 0.45), (-2.6, 0.45)], [(-0.45, -2.6), (0.45, -2.6), (0.45, 2.6), (-0.45, 2.6)]):
        prism(cut, poly, -1.2, 1.0, sm)
    tm = Matrix((Vector((0, 1, 0)), Vector((0, 0, 1)), Vector((1, 0, 0)))).transposed().to_4x4()
    tm.translation = (XO, 0, (ZC + BC.y) / 2 + 5)
    text_bm(cut, "SLIDESCAN TEST SECTION V2", 7.5, -0.6, 1.0, tm, font)
    tm.translation = (XO, 0, (ZC + BC.y) / 2 - 7)
    text_bm(cut, "UPHILL  <   1/4 in HARDWARE   >  DOWNHILL", 5.0, -0.6, 1.0, tm, font)
    boolean(body, obj(cut, "cut"), "DIFFERENCE")

    parts, checks = [], {}
    for tid, fn, where, h, what in HARDWARE:
        m = frame(where)
        o, pts = fn(m)
        parts.append(o)
        checks[tid] = pts
    hbm = bmesh.new()
    for o in parts:
        hbm.from_mesh(o.data)
        bpy.data.objects.remove(o)
    hardware = obj(hbm, "MockSlide_hardware")

    combined = boolean(copy(body, "MockSlide_combined"), hardware, "UNION", keep=True)
    boolean(body, hardware, "DIFFERENCE", keep=True)
    plastic, steel = materials()
    for o, mt in ((body, plastic), (hardware, steel), (combined, plastic)):
        o.data.materials.clear()          # the boolean leaves an empty slot 0, which renders grey
        o.data.materials.append(mt)
        for poly in o.data.polygons:
            poly.material_index = 0
    return body, hardware, combined, checks, logo_z


# ---------------------------------------------------------------- check
def height(bvh, where, local=(0, 0)):
    m = frame(where)
    n = m.to_3x3() @ Vector((0, 0, 1))
    q = m @ Vector((local[0] + 0.013, local[1] + 0.007, 0))   # ponytail: off-vertex, a ray through a mesh vertex can slip between faces
    hit = bvh.ray_cast(q + 30 * n, -n, 60)
    return None if hit[0] is None else 30 - hit[3]


def manifold(ob):
    bm = bmesh.new(); bm.from_mesh(ob.data)
    bad = sum(1 for e in bm.edges if not e.is_manifold)
    vol = bm.calc_volume()
    bm.free()
    return bad, vol


def check(body, hardware, combined, checks, logo_z):
    ok = True
    rows = []
    bm = bmesh.new(); bm.from_mesh(combined.data)
    bvh = BVHTree.FromBMesh(bm)

    def row(tid, what, expect, got, tol=0.03, flag=None):
        nonlocal ok
        good = got is not None and abs(got - expect) <= tol
        ok &= good
        rows.append((tid, what, expect, got, flag, good))

    for tid, fn, where, h, what in HARDWARE:
        for lx, ly, exp in checks[tid]:
            row(tid, what, exp, height(bvh, where, (lx, ly)), flag=h > LIMIT)
    sx = (SEAM["x0"] + SEAM["x1"]) / 2
    row("S01", "lifted section seam, downhill edge faces uphill", seam_h(sx, 1.0), height(bvh, ("bed", sx, 1.0)), flag=True)
    row("C01", "cracked flap, free edge faces uphill", flap_h(FLAP["y"] - 6), height(bvh, ("bed", FLAP["x"], FLAP["y"] - 6)), flag=True)
    row("D01", "flush countersunk screw: head ring", 0.0, height(bvh, ("bed",) + SCREW, (2.6, 2.6)), flag=False)
    row("D01", "flush countersunk screw: cross recess", -1.2, height(bvh, ("bed",) + SCREW), flag=False)
    sp = SCRATCH[15]
    row("D02", "scratch", -0.4, height(bvh, ("bed", sp[0], sp[1])), flag=False)
    row("D03", "molded logo, raised (flat text; the fillet curve adds up to 0.2)", LOGO["raise_"], logo_z[1], tol=0.01, flag=False)
    row("G01", "section seam groove", -0.8, height(bvh, ("bed", 30, 0)), flag=False)
    for where in [("bed", 0, -90), ("bed", 0, 60), ("fillet", -1, 60, -85), ("fillet", 1, 30, 10),
                  ("wall", 1, 10, -60), ("wall", -1, 30, 80), ("lip", 1, 90, 0 + 50), ("lip", -1, 90, -100)]:
        row("ctrl", "bare surface " + str(where), 0.0, height(bvh, where))

    print("\n== MockSlide v2 check ==")
    print("%-4s %-62s %8s %8s %s" % ("id", "what", "expect", "got", "1/8 in"))
    for tid, what, e, g, flag, good in rows:
        print("%-4s %-62s %8.3f %8s %s %s" % (tid, what[:62], e, "miss" if g is None else "%.3f" % g,
                                             {True: "FAIL", False: "pass", None: ""}[flag], "" if good else "<-- CHECK FAILED"))
    for ob in (body, hardware, combined):
        bad, vol = manifold(ob)
        ok &= bad == 0
        print("%-20s non-manifold edges %d, volume %.1f cm3" % (ob.name, bad, vol / 1000))
    dims = combined.dimensions
    fits = max(dims.x, dims.y) <= BED_XY - 10 and dims.z <= BED_Z
    ok &= fits
    print("size %.1f x %.1f x %.1f mm, P1S bed %s" % (*dims, "OK" if fits else "TOO BIG"))
    over, spots = {}, [(frame(w).translation, tid) for tid, _, w, _, _ in HARDWARE]
    for f in bm.faces:
        if f.normal.z < -0.866 and min(v.co.z for v in f.verts) > 0.3:
            c = f.calc_center_median()
            near = min(((c - q).length, tid) for q, tid in spots)
            if near[0] < 15:
                key = near[1]
            elif (c - surface(LOGO["where"])[0]).length < 40:
                key = "D03 logo lettering (0.8 mm)"
            elif abs(c.x) > XO - 1.5:
                key = "title engraving (0.6 mm)"
            else:
                key = "other"
            over[key] = over.get(key, 0) + f.calc_area()
    print("overhang within 30 deg of flat, facing down (needs support or droops), mm2:",
          ", ".join("%s %.1f" % kv for kv in sorted(over.items())) or "none")
    ok &= over.get("other", 0) < 1.0
    bm.free()
    print("CHECK", "PASS" if ok else "FAIL")
    return ok, rows, over


# ---------------------------------------------------------------- outputs
def export_stl(ob, path):
    for o in bpy.context.view_layer.objects:
        o.select_set(o == ob)
    bpy.context.view_layer.objects.active = ob
    bpy.ops.wm.stl_export(filepath=path, export_selected_objects=True)


def write_targets(rows):
    X = XO
    def pos(where):
        p, n = surface(where)
        return {"x_mm": round(p.x + X, 2), "y_mm": round(p.y + L / 2, 2), "z_mm": round(p.z, 2), "normal": [round(c, 4) for c in n]}
    targets = []
    for tid, fn, where, h, what in HARDWARE:
        targets.append(dict(id=tid, kind=fn.__name__[3:], nominal_mm=h, expect_flag=h > LIMIT, region=where[0],
                            readings_mm=[], measured_mm=None, note=what, **pos(where)))
    sx = (SEAM["x0"] + SEAM["x1"]) / 2
    targets.append(dict(id="S01", kind="lifted_seam", nominal_mm=SEAM["peak"], expect_flag=True, region="bed", readings_mm=[],
                        measured_mm=None, note="downhill section edge lifted %.1f mm, %g mm wide, tapers to 0 over %g mm downhill"
                        % (SEAM["peak"], SEAM["x1"] - SEAM["x0"], SEAM["run"]), **pos(("bed", sx, 0.5))))
    targets.append(dict(id="C01", kind="cracked_flap", nominal_mm=FLAP["peak"], expect_flag=True, region="bed", readings_mm=[],
                        measured_mm=None, note="cracked plastic, free edge 10 mm wide lifted 4 mm, hinged 14 mm downhill",
                        **pos(("bed", FLAP["x"], FLAP["y"] - 7))))
    for tid, kind, h, where, note in [("D01", "flush_screw", 0, ("bed",) + SCREW, "flush countersunk screw, ring and cross engraved"),
                                       ("D02", "scratch", -0.4, ("bed",) + SCRATCH[15], "65 mm scratch, 0.4 mm deep"),
                                       ("D03", "molded_logo", LOGO["raise_"], LOGO["where"], "molded lettering raised 0.8 mm"),
                                       ("G01", "seam_groove", -0.8, ("bed", 0, 0), "section joint line, 1 mm wide, 0.8 deep, all the way round")]:
        targets.append(dict(id=tid, kind=kind, nominal_mm=h, expect_flag=False, decoy=True, region=where[0], readings_mm=[],
                            measured_mm=None, note=note, **pos(where)))
    doc = {"board": "mock-slide-v2",
           "units": "mm. Origin = print's bottom corner at -x, -y (uphill end) on the build plate; x across the chute, y downhill, "
                    "z up. Positions are where each target meets the sliding surface; normal points into the chute.",
           "height": "nominal_mm is the CAD height perpendicular to the surrounding surface; expect_flag = over 1/8 in (3.175 mm). "
                     "Printed parts differ: caliper each one into readings_mm / measured_mm before scoring.",
           "hardware_sizes": "1/4 in hardware from catalog values recalled, not measured: button head 0.437 x 0.132 in, carriage 0.594 x 0.156 in, "
                             "hex head 7/16 AF x 5/32 in, nut 7/16 AF x 7/32 in, USS washer 0.734 x 0.065 in, 1/4-20 thread.",
           "shape": {"bed_width_mm": 2 * A, "fillet_radius_mm": R, "wall_draft_deg": math.degrees(DRAFT), "wall_straight_mm": WALL,
                     "lip_radius_mm": BEAD, "length_mm": L, "outer_size_mm": [round(2 * XO, 2), L, round(BC.y + BEAD, 2)]},
           "clear_zone": "flat bed from y_mm 0 to 55 (uphill end) is bare, for markers or the card",
           "targets": targets}
    with open(os.path.join(OUT, NAME + "_targets.json"), "w") as f:
        json.dump(doc, f, indent=1)


def studio():
    col = bpy.data.collections.get("Studio (render only)") or bpy.data.collections.new("Studio (render only)")
    if col.name not in bpy.context.scene.collection.children:
        bpy.context.scene.collection.children.link(col)
    col.hide_viewport = True              # floor, lights and cameras are for renders; the viewport frames the slide
    for o in list(col.objects):
        bpy.data.objects.remove(o)
    for o in [o for o in bpy.data.objects if o.type in ("CAMERA", "LIGHT") and o.name in ("Camera", "Light")]:
        bpy.data.objects.remove(o)
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=1500)
    floor = obj(bm, "Studio_floor", col)
    fm = bpy.data.materials.get("Studio floor") or bpy.data.materials.new("Studio floor")
    if hasattr(fm, "use_nodes"):
        fm.use_nodes = True
    fm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.55, 0.57, 0.6, 1)
    fm.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.6
    floor.data.materials.append(fm)
    floor.location.z = -0.05
    sun = bpy.data.objects.new("Studio_key", bpy.data.lights.new("key", "SUN"))
    sun.data.energy, sun.data.angle = 2.6, math.radians(6)
    sun.rotation_euler = (math.radians(50), 0, math.radians(-35))
    area = bpy.data.objects.new("Studio_fill", bpy.data.lights.new("fill", "AREA"))
    area.data.energy, area.data.size = 1.2e6, 400
    area.location = (350, -250, 450)
    area.rotation_euler = (Vector((0, 0, 0)) - area.location).to_track_quat("-Z", "Y").to_euler()
    for o in (sun, area):
        col.objects.link(o)
    world = bpy.context.scene.world or bpy.data.worlds.new("World")
    bpy.context.scene.world = world
    if hasattr(world, "use_nodes"):
        world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs[0].default_value = (0.78, 0.80, 0.83, 1)
    bg.inputs[1].default_value = 0.3
    cams = {}
    for name, loc, aim, lens, ortho in [("hero", (-300, -360, 330), (0, 8, 20), 50, None),
                                        ("detail", (95, -110, 165), (2, 28, 8), 50, None),
                                        ("top", (0, 0, 500), None, 50, 330)]:
        cam = bpy.data.objects.new("Studio_cam_" + name, bpy.data.cameras.new(name))
        col.objects.link(cam)
        cam.location = loc
        cam.data.lens, cam.data.clip_end = lens, 10000
        if ortho:
            cam.data.type, cam.data.ortho_scale = "ORTHO", ortho
            cam.rotation_euler = (0, 0, math.radians(90))
        else:
            cam.rotation_euler = (Vector(aim) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        cams[name] = cam
    bpy.context.scene.camera = cams["hero"]
    return cams


def render(cams, hide):
    sc = bpy.context.scene
    for eng in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT", "CYCLES"):
        try:
            sc.render.engine = eng
            break
        except TypeError:
            pass
    if hasattr(sc, "eevee") and hasattr(sc.eevee, "use_raytracing"):
        sc.eevee.use_raytracing = True
    if sc.render.engine == "CYCLES":
        sc.cycles.samples = 64
    sc.render.resolution_x, sc.render.resolution_y = 1600, 1000
    for o in hide:
        o.hide_render = True
    from bpy_extras.object_utils import world_to_camera_view
    pix = {}
    for name, cam in cams.items():
        sc.camera = cam
        sc.render.resolution_y = 1200 if name == "top" else 1000
        sc.render.filepath = os.path.join(OUT, "%s_%s.png" % (NAME, name))
        bpy.ops.render.render(write_still=True)
        if name == "top":
            for tid, fn, where, h, what in HARDWARE:
                v = world_to_camera_view(sc, cam, surface(where)[0])
                pix[tid] = [v.x * 1600, (1 - v.y) * 1200, h, h > LIMIT]
            for tid, where, h, flag in [("S01", ("bed", (SEAM["x0"] + SEAM["x1"]) / 2, 1), SEAM["peak"], True),
                                        ("C01", ("bed", FLAP["x"], FLAP["y"] - 7), FLAP["peak"], True),
                                        ("D01", ("bed",) + SCREW, 0, False), ("D02", ("bed",) + SCRATCH[15], 0, False),
                                        ("D03", LOGO["where"], LOGO["raise_"], False)]:
                v = world_to_camera_view(sc, cam, surface(where)[0])
                pix[tid] = [v.x * 1600, (1 - v.y) * 1200, h, flag]
    sc.camera = cams["hero"]
    for o in hide:
        o.hide_render = False
    with open(os.path.join(OUT, NAME + "_map.json"), "w") as f:
        json.dump(pix, f, indent=1)


def show_in_viewport():
    for scr in bpy.data.screens:              # every workspace, not only the one in front
        for area in scr.areas:
            if area.type == "VIEW_3D":
                area.spaces.active.clip_end = 10000
                area.spaces.active.shading.type = "MATERIAL"
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type == "VIEW_3D":
                sp = area.spaces.active
                sp.clip_end = 10000
                sp.shading.type = "MATERIAL"
                reg = next(r for r in area.regions if r.type == "WINDOW")
                with bpy.context.temp_override(window=win, area=area, region=reg):
                    bpy.ops.view3d.view_all()


body, hardware, combined, checks, logo_z = build()
passed, rows, over = check(body, hardware, combined, checks, logo_z)
write_targets(rows)
export_stl(combined, os.path.join(OUT, NAME + ".stl"))
export_stl(body, os.path.join(OUT, NAME + "_body.stl"))
export_stl(hardware, os.path.join(OUT, NAME + "_hardware.stl"))
bpy.data.objects.remove(combined)
cams = studio()
if RENDER:
    render(cams, [])
for o in bpy.context.scene.objects:
    o.select_set(False)
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, NAME + ".blend"))
print("wrote", OUT)
if not bpy.app.background:
    show_in_viewport()
if not passed:
    raise SystemExit("MockSlide v2 check FAILED (see table above)")
