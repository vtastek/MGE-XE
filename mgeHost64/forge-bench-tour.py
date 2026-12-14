#!/usr/bin/env python3
# Table for forge-bench-tour.sh. Per scene, over the measured window (heartbeats after the first 3 = load/settle):
# GPU frame median (client "host recv: gpuFrame"), MW frame dt median, SM clock / temp / power means over the
# samples where the GPU was busy (clock above idle), Mcyc/frame, and the host's pass split medians.
import re, sys, os, glob

out = sys.argv[1]
PASSES = ['cull', 'hiz', 'prepass', 'shadow', 'postdepth', 'reflect', 'color', 'water', 'caustic', 'ripple', 'atmos', 'mv', 'mb', 'dof', 'bloom', 'rfilter', 'resolve']
md = lambda v: sorted(v)[len(v) // 2] if v else float('nan')
mean = lambda v: sum(v) / len(v) if v else float('nan')

rows = []
for cli in sorted(glob.glob(os.path.join(out, '*.cli.log')), key=os.path.getmtime):
    name = os.path.basename(cli)[:-len('.cli.log')]
    c = open(cli, encoding='utf-8', errors='replace').read()
    h = open(os.path.join(out, name + '.host.log'), encoding='utf-8', errors='replace').read()
    gf = [float(x) for x in re.findall(r'host recv: gpuFrame=([0-9.]+)', c)][3:]
    dt = [float(x) for x in re.findall(r'\[hb\] 300 frames avg:.*? dt=([0-9.]+) mwstart', c)][1:]
    splits = re.findall(r'gpu split: (.*)', h)[3:]
    pm = {}
    for p in PASSES:
        v = []
        for s in splits:
            m = re.search(r'(?:^| )' + p + r'=([0-9.]+)', s)
            if m: v.append(float(m.group(1)))
        pm[p] = md(v)
    clk = []
    try:
        for l in open(os.path.join(out, name + '.clk.csv')):
            f = [x.strip() for x in l.split(',')]
            try: clk.append((float(f[1].split()[0]), float(f[2]), float(f[3].split()[0])))
            except (ValueError, IndexError): pass
    except FileNotFoundError: pass
    busy = [x for x in clk if x[0] > 900]
    mhz = mean([x[0] for x in busy]); temp = mean([x[1] for x in busy]); w = mean([x[2] for x in busy])
    rows.append((name, len(gf), md(gf), md(dt), mhz, temp, w, md(gf) * mhz / 1000.0, pm))

print('%-34s %4s %7s %7s %6s %5s %5s %8s | %s' % ('scene', 'hb', 'gpu ms', 'MW ms', 'MHz', 'C', 'W', 'Mcyc/fr',
                                                ' '.join('%9s' % p for p in PASSES)))
for n, k, g, d, mhz, t, w, cyc, pm in rows:
    print('%-34s %4d %7.2f %7.2f %6.0f %5.1f %5.0f %8.1f | %s' % (n[:34], k, g, d, mhz, t, w, cyc,
          ' '.join('%9.2f' % pm[p] for p in PASSES)))
ok = [r for r in rows if r[1] > 0]
if ok:
    print('mean over %d scenes: gpu %.2f ms, MW %.2f ms, %.1f Mcyc/frame' % (len(ok), mean([r[2] for r in ok]),
          mean([r[3] for r in ok]), mean([r[7] for r in ok])))
for n, k, *_ in rows:
    if k == 0: print('!! %s: no samples (save did not load? see %s.run.txt)' % (n, n))

# "Exteriors pay for pixels" Phase A: the `dl split:` heartbeat, per span: ms / shades per screen pixel (ps) /
# pixels per triangle (pxt) / VS invocations (M). Mirror ps is in MAIN-screen units (see the host's comment).
SPANS = [('terr', 'terr'), ('stdep', 'stdep'), ('stcol', 'stcol'), ('grass', 'grass'),
         ('r.terr', 'refl terr'), ('r.stdep', 'refl stdep'), ('r.stcol', 'refl stcol')]
def span(line, key):
    # main spans precede ' | refl', mirror spans follow it
    main, _, refl = line.partition(' | refl ')
    src, k = (refl, key[len('refl '):]) if key.startswith('refl ') else (main, key)
    m = re.search(r'(?:^| )' + k + r'=([0-9.-]+)\((?:ps=([0-9.]+))?(?: pxt=([0-9.]+))?(?: vs=([0-9.]+)M)?', src)
    return tuple(float(x) if x else float('nan') for x in m.groups()) if m else None
print()
print('%-34s | %s' % ('dl split (median ms / ps / pxt / vsM)', '  '.join('%-24s' % s for s, _ in SPANS)))
for cli in sorted(glob.glob(os.path.join(out, '*.cli.log')), key=os.path.getmtime):
    name = os.path.basename(cli)[:-len('.cli.log')]
    h = open(os.path.join(out, name + '.host.log'), encoding='utf-8', errors='replace').read()
    lines = re.findall(r'dl split: (.*)', h)[3:]
    if not lines: continue
    cols = []
    for _, key in SPANS:
        v = [span(l, key) for l in lines]
        v = [x for x in v if x]
        cols.append('%5.2f %4.2f %5.1f %5.2f' % tuple(md([x[i] for x in v if x[i] == x[i]]) for i in range(4)) if v else '-')
    miss = re.findall(r'atmos miss: (.*)', h)[3:]
    print('%-34s | %s%s' % (name[:34], '  '.join('%-24s' % c for c in cols),
                            ('   atmos miss: ' + miss[-1]) if miss else ''))
