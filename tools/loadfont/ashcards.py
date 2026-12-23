#!/usr/bin/env python3
"""Ash Cards: the loading screens' hints, after the Xbox help screens' lettering (Magic Cards, thin). Made from Pelagiad
(SIL Open Font License 1.1, AshCards-OFL.txt): the same letters with thinner strokes at the same height.
usage: ashcards.py <Pelagiad.ttf> <out.ttf> [thin, in em per side]   (needs fontTools, skia-pathops)"""
import sys
import pathops
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.transformPen import TransformPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont

FAMILY = 'Ash Cards'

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
        rim = pathops.Path(p); rim.stroke(2 * t, pathops.LineCap.ROUND_CAP, pathops.LineJoin.ROUND_JOIN, 4); rim.convertConicsToQuads()
        q = pathops.op(p, rim, pathops.PathOp.DIFFERENCE, fix_winding=True)
        if abs(q.area) < 0.12 * abs(p.area):   # nothing left
            q = p
        x0, _, x1, _ = p.bounds; mid = (x0 + x1) / 2
        pen = TTGlyphPen(None)
        q.draw(TransformPen(Cu2QuPen(pen, upm / 1000, reverse_direction=False), (k, 0, 0, k, mid * (1 - k), -k * t if q is not p else 0)))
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
