#!/usr/bin/env python3
"""Per-pass table from an ngfx GPU Trace export dir (BASE/D3DPERF_EVENTS.xls + BASE/GPUTRACE_REGIMES.xls).
usage: regimes.py <export_dir> [min_ms=0.1]"""
import sys, statistics as st
from collections import defaultdict

d = sys.argv[1]
minms = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1

def rows(path):
    with open(path, encoding='utf-8', errors='replace') as f:
        lines = [l.rstrip('\r\n') for l in f]
    hdr = lines[0].split('\t')
    return hdr, [l.split('\t') for l in lines[1:] if l]

# times: indented tree -> path
times = defaultdict(list)
_, ev = rows(d + '/BASE/D3DPERF_EVENTS.xls')
stack = []
for r in ev:
    name = r[0]
    depth = (len(name) - len(name.lstrip(' '))) // 8
    name = name.strip()
    stack = stack[:depth] + [name]
    times['/'.join(stack)].append(float(r[1]))

hdr, rg = rows(d + '/BASE/GPUTRACE_REGIMES.xls')
col = {h: i for i, h in enumerate(hdr)}
def c(sub):
    hits = [h for h in hdr if sub in h]
    return hits[0] if hits else None

COLS = [
    ('SM', 'GPUTrace.sm__throughput.avg.pct'),
    ('iss', 'smsp__inst_executed.avg.pct'),
    ('L2', 'LTS.TriageSCG.lts__throughput.avg.pct'),
    ('DRAM', 'dramc__throughput.avg.pct'),
    ('L1hit', 'l1tex__t_sector_hit_rate.pct'),
    ('CSw', 'tpc__warps_active_shader_cs_realtime.avg.pct'),
    ('PSw', 'tpc__warps_active_shader_ps_realtime.avg.pct'),
    ('idleW', 'tpc__warps_inactive_sm_active.avg.pct'),
    ('WFI', 'fe__cycles_stalled_cmd_wfi_queue_sync.avg.pct'),
    ('regCS', 'warp_launch_cycles_stalled_shader_cs_reason_register_allocation.avg.pct'),
    ('regPS', 'warp_launch_cycles_stalled_shader_ps_reason_register_allocation.avg.pct'),
    ('disp', 'gr__dispatch_count.sum'),
]
COLS = [(a, c(b)) for a, b in COLS]
STALLS = [h for h in hdr if 'warps_issue_stalled_' in h and h.endswith('per_cycle_elapsed')]

acc = defaultdict(lambda: defaultdict(list))
for r in rg:
    name = r[0]
    for h in [b for _, b in COLS if b] + STALLS:
        try:
            acc[name][h].append(float(r[col[h]]))
        except (ValueError, IndexError):
            pass

order = []
for k in times:
    if k not in order:
        order.append(k)
print(f'{"pass":<34}{"ms":>6}' + ''.join(f'{a:>7}' for a, _ in COLS) + '   top warp stalls (warps/cycle share)')
for k in order:
    ms = st.mean(times[k])
    if ms < minms:
        continue
    a = acc.get(k, {})
    line = f'{"  " * k.count("/") + k.split("/")[-1]:<34}{ms:6.2f}'
    for _, h in COLS:
        v = a.get(h)
        line += f'{st.mean(v):7.1f}' if v else f'{"-":>7}'
    sv = {h.split('warps_issue_stalled_')[1].split('.avg')[0]: st.mean(a[h]) for h in STALLS if a.get(h)}
    tot = sum(sv.values()) or 1
    top = sorted(sv.items(), key=lambda x: -x[1])[:4]
    line += '   ' + ' '.join(f'{n}:{100 * v / tot:.0f}%' for n, v in top)
    print(line)
