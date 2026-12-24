#!/usr/bin/env python3
"""How evenly the camera moves on the screen, from mgeXE.log with MGE_MOTIONLOG=1. lag.py <log>...
The path at a steady speed: each picture's place says which instant it shows. Shown = instant + a constant is perfect; what varies is
the error the eye sees, in ms (times the speed = units). 1-second windows, so slow drifts are not counted."""
import re, sys, math, statistics as st
for f in sys.argv[1:]:
    P = []
    for l in open(f, errors='replace'):
        if '[motionlog]' in l:
            for k, *v in re.findall(r' ([KM]),([\d.]+),([\d.]+),(-?[\d.]+),(-?[\d.]+),(-?[\d.]+)', l): P.append((k, *map(float, v)))
    d = [0.0]
    for a, b in zip(P, P[1:]):
        s = [b[i] - a[i] for i in (3, 4, 5)]; n = math.sqrt(sum(x * x for x in s))
        ahead = 1.0
        d.append(d[-1] + (n if s[1] >= 0 else -n))       # (the test flights go north)
    e, fe, back = [], [], 0
    i = 0
    while i < len(P):
        j = i
        while j < len(P) and P[j][2] - P[i][2] < 1000: j += 1
        t = [P[k][2] for k in range(i, j)]; x = d[i:j]; q = [P[k][1] for k in range(i, j)]
        if j - i > 12 and x[-1] - x[0] > 3000:
            for u, out in ((t, e), (q, fe)):
                mt, mx = st.mean(u), st.mean(x); v = sum((a - mt) * (b - mx) for a, b in zip(u, x)) / sum((a - mt) ** 2 for a in u)
                out.append([(b - mx) / v - (a - mt) for a, b in zip(u, x)])
            back += sum(b < a for a, b in zip(x, x[1:]))
        i = j
    flat = sorted(abs(z) for w in e for z in w); ff = sorted(abs(z) for w in fe for z in w)
    if not flat: print(f, 'no flight in it'); continue
    g = sorted(b[2] - a[2] for a, b in zip(P, P[1:]))
    print('%-28s %4d pictures | off by, ms: mean %.1f p95 %.1f max %.1f (by fire time: mean %.1f p95 %.1f) | steps back %d | between pictures p50 %.1f p99 %.1f max %.1f' % (
        f.split('/')[-1], len(flat), st.mean(flat), flat[int(.95 * len(flat))], flat[-1], st.mean(ff), ff[int(.95 * len(ff))], back, g[len(g) // 2], g[int(.99 * len(g))], g[-1]))
