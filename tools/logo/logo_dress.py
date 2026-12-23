"""The rendered logo as the mod's texture: a soft dark shadow and a draughtsman's lines behind it.
  python3 logo_dress.py <logo.png> <out.png>      1604 x 436, the letters where the loading screen expects them"""
import sys
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd
W, H, k, X, Y = 1604, 436, 0.571, 96, 10
g = np.asarray(Image.open(sys.argv[1]).convert('RGBA').resize((int(2575 * k), int(560 * k)), Image.LANCZOS)).astype(np.float32) / 255
top = np.zeros((H, W, 4), np.float32); top[Y:Y + g.shape[0], X:X + g.shape[1]] = g[:H - Y]
S = 3; rng = np.random.default_rng(12); ink = np.zeros((H * S, W * S), np.float32)
def stroke(points, width, dark):
    im = Image.new('L', (W * S, H * S)); ImageDraw.Draw(im).line([(float(x) * S, float(y) * S) for x, y in points], fill=255, width=max(1, int(width * S)))
    np.maximum(ink, np.asarray(im) / 255 * dark, out=ink)
def line(x0, y0, x1, y1, width, dark):     # drawn by hand: a slight lean, strong in the middle, running out at the ends
    n = 40; t = np.linspace(0, 1, n); lean = rng.normal(0, 1.2, 2)
    p = np.stack([x0 + (x1 - x0) * t + (lean[0] * t if x0 == x1 else 0), y0 + (y1 - y0) * t + (lean[1] * t if y0 == y1 else 0)], 1)
    for i in range(n - 1): stroke(p[i:i + 2], width, dark * min(1, 7 * min(t[i] + .02, 1 - t[i])) * rng.uniform(.75, 1))
u = lambda x: X + x * k
v = lambda y: Y + y * k
for x in (9, 60, 87, 137, 217, 241, 358, 427, 496, 543, 692, 751, 763, 817, 940, 1013, 1067, 1190, 1262, 1411, 1466, 1547, 1567, 1651, 1671, 1803, 1854, 1932, 1956, 2127, 2153, 2247, 2320, 2500, 2571):
    line(u(x), v(rng.uniform(95, 180)), u(x), v(rng.uniform(560, 700)), rng.choice([2.0, 2.8, 4.2]), rng.uniform(.75, 1))
for y in (192, 213, 303, 320, 416, 432, 520, 544):
    line(rng.uniform(5, 60), v(y), rng.uniform(1520, 1597), v(y), rng.choice([1.8, 2.6, 3.8]), rng.uniform(.7, 1))
for cx, r in ((618, 165), (618, 60), (1336.5, 165), (1336.5, 60)):
    a = np.linspace(0, 2 * np.pi, 160)
    for i in range(159): stroke([(u(cx) + r * k * np.cos(b), v(315) + r * k * np.sin(b)) for b in a[i:i + 2]], 3.0, .65 + .35 * np.sin(a[i] + 1))
ink = nd.zoom(nd.gaussian_filter(ink, .5 * S), 1 / S, order=1)[:H, :W]
xs, ys = np.meshgrid(np.arange(W), np.arange(H))
fade = np.clip(np.minimum(np.minimum(xs, W - 1 - xs) / 60, (H - 1 - ys) / 70), 0, 1)
grain = nd.gaussian_filter(rng.normal(size=(H, W)), 1.4); ink = ink * fade * np.clip(.85 + grain * .9, .3, 1)
a = top[..., 3]
shadow = np.clip(.95 * nd.gaussian_filter(np.roll(a, (3, 3), (0, 1)), 4.5) + .35 * nd.gaussian_filter(a, 11), 0, .85)
under = 1 - (1 - .88 * ink) * (1 - shadow)
al = a + under * (1 - a)
rgb = (top[..., :3] * a[..., None] + np.array([.055, .030, .012]) * (under * (1 - a))[..., None]) / np.maximum(al, 1e-4)[..., None]
Image.fromarray((np.clip(np.dstack([rgb, al]), 0, 1) * 255 + .5).astype(np.uint8)).save(sys.argv[2])
