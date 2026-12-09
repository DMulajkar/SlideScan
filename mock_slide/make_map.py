"""Labelled target map: mock_slide_v2_top.png + mock_slide_v2_map.json + mock_slide_v2_targets.json -> mock_slide_v2_map.png.
Run with plain Python (needs Pillow) after: blender --background --python make_mock_slide.py -- --render"""
import json, os
from PIL import Image, ImageDraw, ImageFont

D = os.path.dirname(os.path.abspath(__file__))
img = Image.open(os.path.join(D, "mock_slide_v2_top.png")).convert("RGB")
pix = json.load(open(os.path.join(D, "mock_slide_v2_map.json")))
notes = {t["id"]: t for t in json.load(open(os.path.join(D, "mock_slide_v2_targets.json")))["targets"]}
short = {"H01": "truss head", "H02": "button head", "H03": "carriage bolt", "H04": "hex bolt + washer",
         "H05": "nut, 2 threads out", "H06": "bolt end", "H07": "button head", "H08": "truss head",
         "S01": "lifted seam edge", "C01": "cracked flap", "D01": "flush screw", "D02": "scratch", "D03": "molded logo"}
W, H = img.size
out = Image.new("RGB", (W, H + 110), (250, 250, 250))
out.paste(img, (0, 110))
d = ImageDraw.Draw(out)
f = lambda s: ImageFont.truetype("arialbd.ttf", s)
d.text((24, 18), "SlideScan mock slide v2 - target map (top view)", font=f(30), fill=(20, 20, 20))
d.text((24, 62), "Uphill on the left, downhill on the right. Red = over 1/8 in (3.175 mm), should be flagged. "
                 "Green = under the limit or a decoy, should not.", font=f(18), fill=(70, 70, 70))
for tid, (x, y, h, flag) in pix.items():
    y += 110
    col = (200, 30, 30) if flag else (20, 140, 60)
    d.ellipse((x - 7, y - 7, x + 7, y + 7), outline=col, width=3)
    lx, ly = x + 22, y - 52 if y > 200 else y + 18
    text1 = "%s  %s" % (tid, ("%.2f mm" % h) if h else "flush")
    text2 = short[tid]
    w = max(d.textlength(text1, font=f(18)), d.textlength(text2, font=f(15))) + 14
    if lx + w > W - 4 or tid in ("H04",):   # H04's label would cover C01
        lx = x - 22 - w
    if False:
        lx = x - 22 - w
    d.line((x, y, lx if lx > x else lx + w, ly + 22), fill=col, width=2)
    d.rounded_rectangle((lx, ly, lx + w, ly + 46), 6, fill=(255, 255, 255), outline=col, width=2)
    d.text((lx + 7, ly + 3), text1, font=f(18), fill=col)
    d.text((lx + 7, ly + 25), text2, font=f(15), fill=(40, 40, 40))
out.save(os.path.join(D, "mock_slide_v2_map.png"))
print("wrote mock_slide_v2_map.png", out.size, len(pix), "labels")
