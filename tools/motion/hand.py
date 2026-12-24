#!/usr/bin/env python3
"""How far the view is behind the hand, from mgeXE.log with MGE_MOTIONLOG=1 and MGE_MOUSE_SYN=1 (the simulated hand of mgedinput.cpp).
hand.py <log>...: for each picture the yaw it was drawn with against the hand's place `lag` ms before it was shown; the lag that fits
best, what is left over (degrees), and the same by the keep-alive pictures and the two after them alone."""
import re, sys, math, statistics as st
def S(ms):
    t = ms * .001 * 2 * math.pi
    return 400 * math.sin(.35 * t) + 120 * math.sin(.9 * t)
def fit(t, y, lag):
    x = [S(a - lag) for a in t]; mx, my = st.mean(x), st.mean(y)
    k = sum((a - mx) * (b - my) for a, b in zip(x, y)) / sum((a - mx) ** 2 for a in x)
    return k, [b - my - k * (a - mx) for a, b in zip(x, y)]
for f in sys.argv[1:]:
    P = []
    for l in open(f, errors='replace'):
        if '[motionlog]' in l: P += [(k, *map(float, v)) for k, *v in re.findall(r' ([KM]),([\d.]+),([\d.]+),(-?[\d.]+),(-?[\d.]+),(-?[\d.]+),(-?[\d.]+)', l)]
    fly = [i for i in range(1, len(P)) if P[i][5] > 9000 and 50 < math.dist(P[i][3:6], P[i-1][3:6]) < 5000]
    if len(fly) < 60: print(f, 'no flight'); continue
    P = P[fly[0] + 25:fly[-1] - 5]
    y = [P[0][6]]
    for p, q in zip(P, P[1:]): y.append(y[-1] + (q[6] - p[6] + 180) % 360 - 180)
    t = [p[2] for p in P]
    best = min((st.pstdev(fit(t, y, l)[1]), l) for l in range(-20, 161, 2))
    k, r = fit(t, y, best[1]); stop = [i for i in range(2, len(P)) if 'K' in (P[i][0], P[i-1][0], P[i-2][0])]
    print('%-22s %3d pictures (%d keep-alive), %.4f deg a count | behind the hand %3d ms | left over: %.2f deg, around stops %.2f, most %.2f | request to screen %.1f ms' % (
        f.split('/')[-1], len(P), sum(p[0] == 'K' for p in P), k, best[1], best[0], st.pstdev(r[i] for i in stop) if len(stop) > 3 else 0, max(map(abs, r)), st.median(p[2] - p[1] for p in P)))
