#!/usr/bin/env python3
"""Ash Cards: the loading screens' hints, after the Xbox help screens' lettering (Magic Cards, thin). Made from Pelagiad
(SIL Open Font License 1.1, AshCards-OFL.txt): the same letters with thinner strokes at the same height. Every point of the
outline moves inward by `thin`, but never by more than a quarter of the stroke there: the joins of an m and the loop of a g hold.
usage: ashcards.py <Pelagiad.ttf> <out.ttf> [thin, in em per side]   (needs fontTools, skia-pathops, numpy)"""
import sys
import numpy as np
import pathops
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.transformPen import TransformPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont

FAMILY = 'Ash Cards'

def outline(p, step):   # closed polylines, the curves flattened to pieces of about `step`
    loops, cur = [], []
    def curve(f, length):
        n = max(1, int(np.ceil(length / step)))
        cur.extend(f(i / n) for i in range(1, n + 1))
    for op, pts in p.segments:
        if op == 'qCurveTo' and pts[-1] is None:   # a contour of curve points only: it starts halfway between two of them
            pts = [np.array(q, float) for q in pts[:-1]]; pts.append((pts[-1] + pts[0]) / 2); cur = [pts[-1]]; loops.append(cur)
        pts = [np.array(q, float) for q in pts]
        if op == 'moveTo': cur = [pts[0]]; loops.append(cur)
        elif op == 'lineTo': a, b = cur[-1], pts[0]; curve(lambda u: a + (b - a) * u, np.hypot(*(b - a)))
        elif op == 'qCurveTo':
            ctrl = pts[:-1]
            for i, c in enumerate(ctrl):
                a = cur[-1]; b = pts[-1] if i == len(ctrl) - 1 else (c + ctrl[i + 1]) / 2
                curve(lambda u: a * (1 - u) ** 2 + 2 * c * u * (1 - u) + b * u * u, np.hypot(*(c - a)) + np.hypot(*(b - c)))
        elif op == 'curveTo':
            a, (c, d, b) = cur[-1], pts
            curve(lambda u: a * (1 - u) ** 3 + 3 * c * u * (1 - u) ** 2 + 3 * d * u * u * (1 - u) + b * u ** 3, np.hypot(*(c - a)) + np.hypot(*(d - c)) + np.hypot(*(b - d)))
        elif op == 'closePath':
            a, b = cur[-1], cur[0]
            if np.hypot(*(b - a)) > 1e-6: curve(lambda u: a + (b - a) * u, np.hypot(*(b - a)))
    out = []
    for c in loops:
        c = np.array(c); c = c[np.hypot(*(c - np.roll(c, 1, 0)).T) > 1e-6]
        if len(c) > 2: out.append(c)
    return out

def thinner(p, t):
    loops = outline(p, 0.5 * t)
    area = sum(0.5 * np.sum(c[:, 0] * np.roll(c[:, 1], -1) - np.roll(c[:, 0], -1) * c[:, 1]) for c in loops)
    side = 1.0 if area > 0 else -1.0   # which side of the outline is ink
    A = np.concatenate(loops); E = np.concatenate([np.roll(c, -1, 0) - c for c in loops])
    q = pathops.Path(); pen = q.getPen()
    for c in loops:
        e = np.roll(c, -1, 0) - c; e /= np.hypot(*e.T)[:, None]
        n = side * np.stack([-e[:, 1], e[:, 0]], 1); m = n + np.roll(n, 1, 0); l = np.hypot(*m.T)
        m = np.where(l[:, None] > 1e-3, m / np.maximum(l, 1e-3)[:, None], n)
        mitre = np.minimum(1.0 / np.maximum(np.sum(m * n, 1), 1e-3), 2.0)
        # The stroke here: from the point straight through the ink to the other side.
        D = m[:, None, :]; W = A[None] - c[:, None]
        den = D[..., 0] * E[None, :, 1] - D[..., 1] * E[None, :, 0]
        with np.errstate(divide='ignore', invalid='ignore'):
            s = (W[..., 0] * E[None, :, 1] - W[..., 1] * E[None, :, 0]) / den
            u = (W[..., 0] * D[..., 1] - W[..., 1] * D[..., 0]) / den
        s = np.where((np.abs(den) > 1e-9) & (u >= 0) & (u <= 1) & (s > 0.02 * t), s, np.inf).min(1)
        o = np.minimum(t, 0.25 * s)
        along = np.cumsum(np.hypot(*(c - np.roll(c, 1, 0)).T)); total = along[-1]
        d = np.abs(along[:, None] - along[None]); d = np.minimum(d, total - d); k = np.exp(-0.5 * (d / (1.2 * t)) ** 2)
        o = np.minimum((k * o[None]).sum(1) / k.sum(1), 0.4 * s)   # the change from thick to fine is gradual
        c = c + m * (o * mitre)[:, None]
        pen.moveTo(tuple(c[0]))
        for v in c[1:]: pen.lineTo(tuple(v))
        pen.closePath()
    q.simplify(fix_winding=True)
    return q

def main(src, dst, thin=0.017):
    f = TTFont(src); gs = f.getGlyphSet(); upm = f['head'].unitsPerEm; t = float(thin) * upm
    cmap = f.getBestCmap()
    def path(n):
        p = pathops.Path(); gs[n].draw(p.getPen(glyphSet=gs)); p.simplify(fix_winding=True); return p
    b = path(cmap[ord('x')]).bounds; k = (b[3] - b[1]) / (b[3] - b[1] - 2 * t)   # back to the old height
    new = {}
    for n in f.getGlyphOrder():
        p = path(n)
        if not list(p.segments): new[n] = TTGlyphPen(None).glyph(); continue
        q = thinner(p, t)
        x0, _, x1, _ = p.bounds; mid = (x0 + x1) / 2
        pen = TTGlyphPen(None)
        q.draw(TransformPen(Cu2QuPen(pen, upm / 1000, reverse_direction=False), (k, 0, 0, k, mid * (1 - k), -k * t)))
        new[n] = pen.glyph()
    for n, g in new.items():
        adv = f['hmtx'][n][0]; f['glyf'][n] = g; g.recalcBounds(f['glyf']); f['hmtx'][n] = (adv, getattr(g, 'xMin', 0))
    for tag in ('DSIG', 'GSUB', 'GPOS', 'GDEF', 'gasp', 'FFTM', 'fpgm', 'prep', 'cvt '):
        if tag in f: del f[tag]
    for r in list(f['name'].names):
        v = {1: FAMILY, 2: 'Regular', 3: FAMILY + ' 1.0', 4: FAMILY, 5: 'Version 1.000', 6: 'AshCards-Regular',
             10: 'Changed version of a font by Isak Larborn: thinner strokes.'}.get(r.nameID)
        if v: r.string = v
        elif r.nameID not in (0, 9, 11, 12, 13, 14): f['name'].names.remove(r)
    f.save(dst)

main(*sys.argv[1:])
