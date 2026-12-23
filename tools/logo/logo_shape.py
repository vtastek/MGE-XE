"""The logo's letters as our own curves, turned into a height field for logo_render.py (Blender).
  python3 logo_shape.py <reference.png> <out.npz>      units: the reference's pixels (2575 x 550)
The big letters and the two rules are drawn here; the small line's letter shapes are measured from the reference."""
import sys
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as nd

WORN = 0.15                              # how much of the big letters' edges is nicked
W, H, G, SS = 2575, 560, 1.5, 3          # size, grid points per unit, extra samples while drawing

def path(text):
    """M/L x,y  Q cx,cy x,y  C a b x,y -> points"""
    out, t, i = [], text.split(), 0
    p = lambda s: np.array([float(v) for v in s.split(',')])
    while i < len(t):
        c = t[i]
        if c in 'ML': out.append(p(t[i + 1])); i += 2
        elif c == 'Q':
            a, b, e = out[-1], p(t[i + 1]), p(t[i + 2]); i += 3
            out += [(1 - u) ** 2 * a + 2 * u * (1 - u) * b + u * u * e for u in np.linspace(0, 1, 25)[1:]]
        elif c == 'C':
            a, b, d, e = out[-1], p(t[i + 1]), p(t[i + 2]), p(t[i + 3]); i += 4
            out += [(1 - u) ** 3 * a + 3 * u * (1 - u) ** 2 * b + 3 * u * u * (1 - u) * d + u ** 3 * e for u in np.linspace(0, 1, 60)[1:]]
        else: raise ValueError(c)
    return np.array(out)

def oval(cx, cy, rx, ry, tilt=0.0):
    a = np.linspace(0, 2 * np.pi, 200, endpoint=False); t = np.radians(tilt)
    x, y = rx * np.cos(a), ry * np.sin(a)
    return np.stack([cx + x * np.cos(t) - y * np.sin(t), cy + x * np.sin(t) + y * np.cos(t)], 1)

R = ["M 985,198 L 1100,196 C 1160,196 1190,222 1190,258 C 1190,290 1170,310 1141,318 L 1193,398 Q 1202,412 1230,418 L 1230,432 L 1152,432 "
     "L 1116,358 Q 1096,320 1080,320 Q 1067,320 1067,338 L 1067,396 Q 1068,411 1102,417 L 1102,432 L 983,432 L 983,418 Q 1011,412 1013,396 "
     "L 1013,232 Q 1012,216 985,213 L 985,198",
     "M 1067,232 Q 1067,215 1084,215 C 1118,214 1135,230 1135,258 C 1135,288 1116,303 1084,303 L 1067,303 L 1067,232"]
SHAPES = [   # (outline, holes)
    ("M 9,192 L 137,192 L 252,424 L 355,194 L 475,194 L 475,212 Q 428,224 427,256 L 437,490 Q 440,514 496,522 L 496,545 L 312,542 L 312,521 "
     "Q 361,513 363,488 L 359,246 L 354,238 L 241,545 L 217,545 L 93,262 L 87,256 L 89,490 Q 92,514 143,522 L 143,544 L 3,546 L 5,522 "
     "Q 54,513 57,488 L 62,252 Q 60,222 9,212 L 9,192", []),
    (oval(618, 315.5, 133, 121.5), [oval(618, 314.5, 74.5, 103, -5)]),
    (oval(1336.5, 315.5, 130, 120), [oval(1337, 315, 75, 102, -5)]),
    ("M 1443,196 L 1530,196 L 1530,207 Q 1507,210 1512,224 L 1577,367 L 1656,226 Q 1662,212 1640,208 L 1640,196 L 1712,196 L 1712,208 "
     "Q 1692,211 1684,224 L 1567,431 L 1547,431 L 1469,226 Q 1462,211 1443,208 L 1443,196", []),
    ("M 1533,196 L 1628,196 L 1628,207 Q 1607,210 1612,224 L 1676,358 L 1722,226 Q 1726,211 1716,208 L 1716,196 L 1769,196 L 1769,208 "
     "Q 1752,212 1746,226 L 1671,431 L 1651,431 L 1558,226 Q 1551,211 1533,208 L 1533,196", []),
    ("M 1774,197 L 1890,197 L 1890,210 Q 1856,214 1854,234 L 1854,394 Q 1857,411 1890,416 L 1890,431 L 1769,431 L 1769,416 Q 1801,411 1803,394 "
     "L 1803,234 Q 1801,214 1774,210 L 1774,197", []),
    ("M 1894,197 L 1973,197 L 2124,350 L 2127,232 Q 2125,214 2093,210 L 2093,197 L 2183,197 L 2183,210 Q 2154,214 2152,232 L 2154,432 L 2138,432 "
     "L 1968,262 L 1955,264 L 1956,394 Q 1959,411 1998,416 L 1998,431 L 1898,431 L 1898,416 Q 1930,411 1932,394 L 1932,234 Q 1930,214 1894,210 L 1894,197", []),
    ("M 2190,203 Q 2230,194 2330,194 C 2490,192 2571,268 2571,365 C 2571,470 2500,543 2392,543 L 2190,543 L 2190,521 Q 2244,513 2246,486 "
     "L 2249,256 Q 2246,226 2190,229 L 2190,203",
     ["M 2318,240 Q 2318,216 2342,216 C 2450,214 2500,290 2500,365 C 2500,450 2450,515 2372,515 C 2332,515 2320,502 2320,478 L 2318,240"]),
]
for dx in (0, -250): SHAPES.append(([path(R[0]) + [dx, 0]], [path(R[1]) + [dx, 0]]))
GROOVES = [[(113, 230), (230, 478)], [(788, 238), (789, 412)], [(1038, 238), (1039, 412)], [(1489, 230), (1562, 398)], [(1583, 226), (1656, 392)],
           [(1828, 224), (1829, 402)], [(1977, 238), (2098, 356)], [(2284, 226), (2283, 502)]]
for cx in (618, 1336.5):   # inside the thick left side of each O
    a = np.radians(np.linspace(100, 262, 60)); GROOVES.append(list(zip(cx - 2 + 109 * np.cos(a), 315 - 111 * np.sin(a) * -1)))
RULES = [(8, 146.0, 2566, 150.0, 1.7), (22, 152.5, 2552, 160.5, 1.0)]    # from, to, half its thickness in the middle

def draw(size, polys, holes, k):
    im = Image.new('L', size); d = ImageDraw.Draw(im)
    for p in polys: d.polygon([tuple(v) for v in np.asarray(p) * k], fill=255)
    for p in holes: d.polygon([tuple(v) for v in np.asarray(p) * k], fill=0)
    return np.asarray(im) > 127

def main(ref, out):
    k = G * SS; size = (int(W * k), int(H * k)); gh, gw = int(H * G), int(W * G)
    pts = lambda s: path(s) if isinstance(s, str) else (s[0] if isinstance(s, list) else s)
    big = np.zeros(size[::-1], bool)
    for o, hs in SHAPES: big |= draw(size, [pts(o)], [path(h) if isinstance(h, str) else h for h in hs], k)
    rng = np.random.default_rng(3)
    def noise(sig, seed):
        n = nd.gaussian_filter(np.random.default_rng(seed).normal(size=(gh, gw)), sig * G); return n / n.std()
    small = lambda m: m[SS // 2::SS, SS // 2::SS][:gh, :gw]
    dist = lambda m: small(nd.distance_transform_edt(m)).astype(np.float32) / k
    soft = lambda x, s: nd.gaussian_filter(x, s * G)
    ramp = lambda x, a, b: np.clip((x - a) / (b - a), 0, 1) ** 2 * (3 - 2 * np.clip((x - a) / (b - a), 0, 1))
    # Hammered by hand: the edges wander a little everywhere, and are nicked in a few places (WORN of their length).
    yy, xx = np.mgrid[0:gh, 0:gw].astype(np.float32) / G
    inside, outside = dist(big), dist(~big); sd = inside - outside
    where = noise(13, 41); top = np.quantile(where[np.abs(sd) < 3], 1 - WORN); worn = ramp(where, top - 0.25, top + 0.25)
    nick = worn * np.clip(1.5 * ramp(noise(2.6, 21), -0.2, 1.3) + 0.7 * noise(1.3, 23), 0, 2.6)        # how deep, in units of 1/2575 of the width
    sd = sd - nick + 0.45 * noise(17, 13)
    clean = np.clip(sd, 0, None); d = clean + (0.55 * noise(5, 1) + 0.3 * noise(1.6, 2)) * (sd > 0)
    # the face stands off the plate, up and to the left: a black step, wider below and to the right
    f = nd.shift(clean, (-2.2 * G, -2.2 * G), order=1) + 0.22 * noise(4, 6) - 0.7 * nick
    lip = np.exp(-((d - 2.2) / 1.5) ** 2) * (0.75 + 0.35 * np.clip(noise(14, 4), -1.5, 1)) * (1 - 0.7 * worn * ramp(noise(3, 5), -0.3, 0.8))
    face = np.clip((f - 5.6) / 4.2, 0, 1)
    h = 4.0 * lip * (d > 0) + 13.0 * face + 2.0 * ramp(f, 9, 34)
    gap = np.clip(ramp(d, 3.0, 4.2) * (1 - ramp(f, 5.0, 6.0)), 0, 1)
    rim = ramp(sd, -0.35, 0.35)
    cut = np.zeros((gh, gw), np.float32)
    for g in GROOVES:
        g = np.array(g, float); seg = np.linalg.norm(np.diff(g, axis=0), axis=1); tot = seg.sum(); s0 = 0
        x0, y0 = g.min(0) - 12; x1, y1 = g.max(0) + 12
        ys, xs = slice(max(0, int(y0 * G)), int(y1 * G)), slice(max(0, int(x0 * G)), int(x1 * G))
        X, Y = xx[ys, xs], yy[ys, xs]; best = np.full(X.shape, 1e9); at = np.zeros(X.shape)
        for a, b, l in zip(g[:-1], g[1:], seg):
            t = np.clip(((X - a[0]) * (b[0] - a[0]) + (Y - a[1]) * (b[1] - a[1])) / l ** 2, 0, 1)
            q = np.hypot(X - a[0] - t * (b[0] - a[0]), Y - a[1] - t * (b[1] - a[1])); m = q < best
            best[m] = q[m]; at[m] = (s0 + t[m] * l) / tot; s0 += l
        half = 5.2 * np.clip(np.minimum(at / 0.35, (1 - at) / 0.35), 0, 1) ** 0.7 + 0.4
        cut[ys, xs] = np.maximum(cut[ys, xs], np.clip(1 - best / half, 0, 1) * np.minimum(1, half / 3))
    cut *= face; h -= 9.0 * cut
    rules = []
    for x0, y0, x1, y1, th in RULES:
        t = np.linspace(0, 1, 160); bulge = th * (4 * t * (1 - t)) ** 0.8 + 0.35
        x, y = x0 + (x1 - x0) * t, y0 + (y1 - y0) * t
        rules.append(np.concatenate([np.stack([x, y - bulge], 1), np.stack([x, y + bulge], 1)[::-1]]))
    rule = draw(size, rules, [], k); dr = dist(rule)
    h = np.maximum(h, 5.0 * np.sqrt(np.clip(dr / 3.2, 0, 1)) * (dr > 0))
    between = draw(size, [[(12, 146), (1290, 146), (2560, 150), (2548, 160), (1290, 160), (24, 152)]], [], k)
    r = Image.open(ref).convert('RGB').crop((0, 0, W, 136)); r = r.resize((int(W * k), int(136 * k)), 3)
    a = nd.gaussian_filter(np.asarray(r).astype(np.float32).max(2), 0.9 * k)
    txt = np.zeros(size[::-1], bool); txt[:a.shape[0]] = a > 62
    dt = dist(txt); h = np.maximum(h, 7.0 * np.sqrt(1 - (1 - np.clip(dt / 5.0, 0, 1)) ** 2) * (dt > 0))
    cover = lambda m: nd.uniform_filter(m.astype(np.float32), SS)[SS // 2::SS, SS // 2::SS][:gh, :gw]
    alpha = np.maximum.reduce([rim, cover(rule), cover(txt)])
    dark = np.maximum(gap, soft(small(between).astype(np.float32), 0.6) * (dr <= 0))
    alpha = np.maximum(alpha, 0.95 * soft(small(between).astype(np.float32), 0.8))
    np.savez_compressed(out, h=soft(h, 0.4).astype(np.float32), alpha=alpha.astype(np.float32), dark=dark.astype(np.float32),
                        cut=soft(cut, 0.5).astype(np.float32), small=cover(txt).astype(np.float32), grid=G)
    Image.fromarray((np.clip(h / 18, 0, 1) * 255).astype(np.uint8)).save(out.replace('.npz', '_height.png'))

if __name__ == '__main__': main(*sys.argv[1:3])
