"""Draw docs/assets/social-preview.png (1280x640, GitHub's recommended size). Needs Pillow:  python scripts/make_social_preview.py"""
import pathlib

from PIL import Image, ImageDraw, ImageFont

W, H = 1280, 640
OUT = pathlib.Path(__file__).resolve().parent.parent / "docs" / "assets" / "social-preview.png"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REGULAR = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def font(path, size):
    try:
        return ImageFont.truetype(path, size)
    except OSError:
        return ImageFont.load_default()


img = Image.new("RGB", (W, H), (11, 16, 38))
px = img.load()
for y in range(H):                                   # vertical gradient background
    for x in range(W):
        t = y / H
        px[x, y] = (int(11 + 14 * t), int(16 + 10 * t), int(38 + 26 * t))
d = ImageDraw.Draw(img)

# the planet: a disc with a tilted ring
cx, cy, r = 1065, 300, 125
for i in range(r, 0, -1):                            # shaded disc
    shade = 1 - (i / r) * 0.45
    d.ellipse([cx - i - (r - i) * 0.25, cy - i - (r - i) * 0.25, cx + i - (r - i) * 0.25, cy + i - (r - i) * 0.25],
              fill=(int(226 * shade), int(176 * shade), int(92 * shade)))
ring = Image.new("RGBA", (W, H), (0, 0, 0, 0))
rd = ImageDraw.Draw(ring)
for k, (rx, ry, col) in enumerate([(235, 52, (240, 214, 160, 235)), (258, 58, (200, 170, 120, 200)), (284, 66, (150, 130, 100, 150))]):
    rd.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], outline=col, width=9 - 2 * k)
ring = ring.rotate(18, center=(cx, cy), resample=Image.BICUBIC)
front = Image.new("RGBA", (W, H), (0, 0, 0, 0))
mask = Image.new("L", (W, H), 0)
ImageDraw.Draw(mask).rectangle([0, cy - 8, W, H], fill=255)                  # lower half of the ring passes in front of the planet
img = Image.alpha_composite(img.convert("RGBA"), ring)
d = ImageDraw.Draw(img)

d.text((90, 170), "SaturnCube", font=font(FONT, 112), fill=(244, 246, 255))
d.text((94, 318), "Build. Experiment. Compare.", font=font(FONT, 44), fill=(240, 196, 110))
d.text((94, 398), "PyTorch-native architecture experimentation", font=font(FONT_REGULAR, 28), fill=(178, 190, 224))
x = 94
for label in ("one interface", "fair benchmarks", "composable blocks", "verification"):
    f = font(FONT_REGULAR, 24)
    w = d.textlength(label, font=f)
    d.rounded_rectangle([x, 470, x + w + 36, 518], radius=24, outline=(120, 140, 200), width=2)
    d.text((x + 18, 480), label, font=f, fill=(200, 210, 240))
    x += w + 36 + 16
d.text((94, 560), "github.com/ChristopherDarien-3/SaturnCube  -  alpha, v0.8", font=font(FONT_REGULAR, 22), fill=(120, 134, 176))
OUT.parent.mkdir(parents=True, exist_ok=True)
img.convert("RGB").save(OUT, optimize=True)
print("wrote", OUT, img.size)
