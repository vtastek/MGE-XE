#!/usr/bin/env python3
"""Where Morrowind's main thread is during a border crossing. mwprof.py <mwprof.txt> [MWSE source folder]
From MGE_MWPROF=1. Names: the function addresses in MWSE's sources; a stack word counts for the nearest one at or below it (within
4 KB), so a name with a + is a guess and stale stack words add noise. Shares are of the samples."""
import re, sys, bisect, subprocess, collections
src = sys.argv[2] if len(sys.argv) > 2 else '/mnt/c/projects/MWSE'
names = {}
for l in subprocess.run(['git', 'grep', '-h', '-E', r'reinterpret_cast<[^;]*>\(0x[4-7][0-9A-Fa-f]{5}\)', '--', 'MWSE/*.cpp', 'MWSE/*.h', 'SharedSE/*.cpp', 'SharedSE/*.h'],
                        cwd=src, capture_output=True, text=True).stdout.splitlines():
    m = re.search(r'(\w+)\s*=\s*reinterpret_cast<[^;]*>\((0x[0-9A-Fa-f]+)\)', l)
    if m: names[int(m[2], 16)] = m[1]
keys = sorted(names)
def name(tok):
    mod, off = tok.rsplit('+', 1)
    if mod.lower() != 'morrowind.exe': return mod
    a = 0x400000 + int(off, 16); i = bisect.bisect_right(keys, a) - 1
    if i >= 0 and a - keys[i] < 0x1000: return names[keys[i]] + ('' if a - keys[i] < 0x200 else '+')
    return 'exe %05Xxxx' % (a >> 12 << 0)
C = []
for l in open(sys.argv[1], errors='replace'):
    f = l.split()
    if f and f[0] == 'C': C.append((list(map(float, f[1:])), []))
    elif f and f[0] == 'S' and C: C[-1][1].append((float(f[1]), f[2:]))
print(len(C), 'crossings: ms / of it on the CPU / file reads / KB / other file calls / samples')
for c, s in C[:24]: print('  %6.1f %6.1f %5d %7d %5d %4d' % (c[0], c[1], c[2], c[3] / 1024, c[4], len(s)))
S = [s for _, x in C for s in x]; n = len(S)
top = collections.Counter(s[1][0].rsplit('+', 1)[0] for s in S)
print('\nwhere it is (module):', ', '.join('%s %.0f%%' % (k, 100 * v / n) for k, v in top.most_common(8)))
own = collections.Counter(name(next((t for t in s[1] if t.lower().startswith('morrowind.exe')), s[1][0])) for s in S)
print('\ninnermost Morrowind function:'); [print('  %5.1f%% %s' % (100 * v / n, k)) for k, v in own.most_common(25)]
inc = collections.Counter(k for s in S for k in {name(t) for t in s[1]})
print('\nanywhere on the stack:'); [print('  %5.1f%% %s' % (100 * v / n, k)) for k, v in inc.most_common(45)]
