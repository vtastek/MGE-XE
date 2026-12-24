#!/usr/bin/env python3
"""Does the picture ever go backwards? back.py <log>... (mgeXE.log with MGE_MOTIONLOG=1; a flight that dives, brakes and hovers)
The way is the direction of flight over the second before; a step against it is one the player sees as a jerk back."""
import re, sys, math
for f in sys.argv[1:]:
    P = []
    for l in open(f, errors='replace'):
        if '[motionlog]' in l:
            for k, *v in re.findall(r' ([KM]),([\d.]+),([\d.]+),(-?[\d.]+),(-?[\d.]+),(-?[\d.]+)', l): P.append((k, *map(float, v)))
    P.sort(key=lambda p: p[2]); way = None; back = []; jump = (0.0, 0.0, 0.0); prev = None; run = 0.0; worst = 0.0
    for a, b in zip(P, P[1:]):
        s = [b[i] - a[i] for i in (3, 4, 5)]; n = math.sqrt(sum(x * x for x in s))
        if n > 6000: way = None; run = 0.0; continue          # a load or the test's own jump
        v = n / max(b[2] - a[2], 8.0)
        if prev and prev > 5.0 and v / prev > jump[0]: jump = (v / prev, n, a[2])
        prev = v if prev is None else 0.7 * prev + 0.3 * v
        if way:
            u = math.sqrt(sum(x * x for x in way)) or 1.0; fwd = sum(x * w for x, w in zip(s, way)) / u
            if fwd < -2.0: back.append(fwd); run += fwd
            else: run = 0.0
            worst = min(worst, run)
        if n > 100 and (not way or sum(x * w for x, w in zip(s, way)) > 0): way = s if not way else [0.8 * w + 0.2 * x for w, x in zip(way, s)]
    print('%-14s %4d pictures | %3d steps back, the largest %.0f, all in a row at most %.0f units | fastest step %.1f x the pace before (%.0f units)' % (f.split('/')[-1], len(P), len(back), -min(back or [0]), -worst, jump[0], jump[1]))
