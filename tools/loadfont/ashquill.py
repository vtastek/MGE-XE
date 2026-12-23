#!/usr/bin/env python3
"""Ash Quill: the loading screens' handwriting. Made from Vujahday Script (SIL Open Font License 1.1, OFL.txt): taller stems,
longer tails, a thinner and rougher pen, looser spacing. usage: ashquill.py <VujahdayScript-Regular.ttf> <out.ttf> [heavy]   (needs fontTools)
"heavy" = Ash Quill Heavy, the hints: a thicker, cleaner pen and shorter stems, to be read at a glance."""
import math, sys, zlib
from fontTools import subset
from fontTools.pens.recordingPen import DecomposingRecordingPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont

SLANT, UPRIGHT = 0.36, 0.13   # sideways per unit of new height; the whole letter set up straighter by this
LOWER, CAPS, DIGITS = 3.7, 2.05, 1.5   # what stands above the small letters grows by this
TAILS, FLICK = 2.9, 60.0                 # below the line; the stems' tips swing this far right
THIN, ROUGH, WAVE = 3.5, 3.6, 52.0       # units off each side of the stroke; the ink's edge; its bumps' length
SPACING, STEP = 20, 9.0
FAMILY = 'Ash Quill'
if sys.argv[3:] == ['heavy']:
    FAMILY = 'Ash Quill Heavy'
    LOWER, CAPS, TAILS, THIN, ROUGH, SPACING, UPRIGHT = 2.2, 1.5, 1.7, -7.0, 1.6, 34, 0.17

def noise(x, seed):
    i = math.floor(x); f = x - i; f = f * f * (3 - 2 * f)
    h = lambda n: zlib.crc32(b'%d,%d' % (n, seed)) / 2**31 - 1
    return h(i) * (1 - f) + h(i + 1) * f

def flatten(ops):
    out, cur = [], []
    def curve(f, length):
        n = max(1, round(length / STEP))
        cur.extend(f(i / n) for i in range(1, n + 1))
    for op, a in ops:
        if op == 'moveTo': cur = [a[0]]
        elif op == 'lineTo':
            p, q = cur[-1], a[0]
            curve(lambda t: (p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t), math.dist(p, q))
        elif op == 'qCurveTo':
            pts = list(a)
            if pts[-1] is None:   # a contour without on-curve points
                pts = pts[:-1]; s = ((pts[-1][0] + pts[0][0]) / 2, (pts[-1][1] + pts[0][1]) / 2); cur = [s]; pts.append(s)
            for i in range(len(pts) - 1):
                c = pts[i]; e = pts[i + 1] if i == len(pts) - 2 else ((c[0] + pts[i + 1][0]) / 2, (c[1] + pts[i + 1][1]) / 2)
                p = cur[-1]
                curve(lambda t: tuple((1 - t) ** 2 * p[k] + 2 * t * (1 - t) * c[k] + t * t * e[k] for k in (0, 1)), math.dist(p, c) + math.dist(c, e))
        elif op in ('closePath', 'endPath'):
            if len(cur) > 1:
                p, q = cur[-1], cur[0]
                if math.dist(p, q) > 0.5: curve(lambda t: (p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t), math.dist(p, q))
                out.append(cur[:-1])
            cur = []
    return out

def main(src, dst):
    f = TTFont(src)
    o = subset.Options(); o.layout_features = []; o.hinting = False; o.name_IDs = ['*']; o.notdef_outline = True
    s = subset.Subsetter(o)
    s.populate(unicodes=list(range(0x20, 0x7F)) + list(range(0xA0, 0x180)) + [0x2013, 0x2014, 0x2018, 0x2019, 0x201C, 0x201D, 0x2026])
    s.subset(f)
    cmap = f.getBestCmap(); gs = f.getGlyphSet(); glyf = f['glyf']
    char = {}
    for u, n in cmap.items(): char.setdefault(n, chr(u))
    xh = max(y for op, a in _rec(gs, cmap[ord('x')]) for (_, y) in [p for p in a if p]) * 0.92
    new = {}
    for name in f.getGlyphOrder():
        ch = char.get(name, '')
        up = CAPS if ch.isupper() else LOWER if ch.isalpha() else DIGITS
        seed = zlib.crc32(name.encode()); bob = 7 * noise(0.5, seed)
        pen = TTGlyphPen(None)
        for ci, c in enumerate(flatten(_rec(gs, name))):
            w = []
            dot = min(y for _, y in c) > 1.02 * xh and ch.isalpha()   # an i's dot, an accent: moved, not stretched
            for x, y in c:
                Y = y
                if dot: Y = y + 0.22 * xh
                elif y > xh:
                    d = y - xh; Y = xh + d + (up - 1) * d * d / (d + 0.10 * xh)
                    if ch.islower(): x += FLICK * min(1.6, (d / (0.45 * xh))) ** 3 / 1.6 * (up - 1) * 0.2
                elif y < 0:
                    Y = y + (TAILS - 1) * y * y / (y - 0.10 * xh) if ch.isalpha() and ch != 'Q' else y
                w.append((x + SLANT * (Y - y) - UPRIGHT * Y, Y + bob))
            n = len(w)
            if n < 3: continue
            pts, run = [], 0.0
            area = sum(w[i][0] * w[(i + 1) % n][1] - w[(i + 1) % n][0] * w[i][1] for i in range(n)) / 2
            small = abs(area) < 2500     # dots and commas keep their size
            total = sum(math.dist(w[i], w[(i + 1) % n]) for i in range(n)); waves = max(3, round(total / WAVE))
            for i in range(n):
                (ax, ay), (bx, by) = w[i - 1], w[(i + 1) % n]
                l = math.hypot(bx - ax, by - ay) or 1
                nx, ny = (by - ay) / l, -(bx - ax) / l        # to the ink's side: outlines run clockwise
                q = run / total * waves
                e = noise(q, seed + ci) * (1 - q / waves) + noise(q - waves, seed + ci) * (q / waves)   # closes on itself
                k = (0 if small else THIN) + ROUGH * e
                pts.append((round(w[i][0] + nx * k), round(w[i][1] + ny * k)))
                run += math.dist(w[i], w[(i + 1) % n])
            pts = [p for i, p in enumerate(pts) if p != pts[i - 1]]
            if len(pts) < 3: continue
            pen.moveTo(pts[0]); [pen.lineTo(p) for p in pts[1:]]; pen.closePath()
        new[name] = pen.glyph()
    for name, g in new.items():
        glyf[name] = g
        g.recalcBounds(glyf)
        adv, _ = f['hmtx'][name]
        f['hmtx'][name] = (adv + SPACING, getattr(g, 'xMin', 0))
    top = max(getattr(g, 'yMax', 0) for g in new.values()); low = min(getattr(g, 'yMin', 0) for g in new.values())
    f['OS/2'].usWinAscent, f['OS/2'].usWinDescent = top, -low
    f['hhea'].ascent = f['OS/2'].sTypoAscender = top; f['hhea'].descent = f['OS/2'].sTypoDescender = low
    for t in ('DSIG', 'GSUB', 'GPOS', 'GDEF', 'gasp', 'meta', 'STAT'):
        if t in f: del f[t]
    for r in list(f['name'].names):
        v = {1: FAMILY, 2: 'Regular', 3: FAMILY + ' 1.0', 4: FAMILY, 5: 'Version 1.000', 6: FAMILY.replace(' ', '') + '-Regular',
             10: 'Changed version of Vujahday Script: taller stems, longer tails, another pen.'}.get(r.nameID)
        if v: r.string = v
        elif r.nameID not in (0, 9, 11, 12, 13, 14): f['name'].names.remove(r)
    f.save(dst)

def _rec(gs, name):
    p = DecomposingRecordingPen(gs); gs[name].draw(p); return p.value

main(*sys.argv[1:3])
