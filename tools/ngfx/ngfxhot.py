#!/usr/bin/env python3
"""Shader-profiler report from an .ngfx-gputrace via ngfx-mcp (no UI, no screenshots).
usage: ngfxhot.py <trace.ngfx-gputrace (Windows path)> [n_hot=40] [marker_substring]
Prints: per-shader sample share + top stalls, then the top-N source lines (file:line, %, stalls, text).
With a marker substring, the profiler range is that marker's time range (first match)."""
import json, subprocess, sys, os
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
trace = sys.argv[1]
nhot = int(sys.argv[2]) if len(sys.argv) > 2 else 40
mark = sys.argv[3] if len(sys.argv) > 3 else None

def run(calls):
    cf = os.path.join(HERE, '_calls.json'); of = os.path.join(HERE, '_out.json')
    json.dump(calls, open(cf, 'w'))
    subprocess.run([sys.executable, os.path.join(HERE, 'ngfxq.py'), cf, of], check=True, stdout=subprocess.DEVNULL)
    return [r['result'] for r in json.load(open(of))]

base = [{"name": "gpu_trace.open_trace", "arguments": {"path": trace}}]
T = {"trace_id": "$trace", "device_index": 0}
rs = None
if mark and mark.startswith('t:'):   # t:<start_ns>-<end_ns> selects a raw trace-time range (e.g. one draw)
    a, b = mark[2:].split('-')
    rs = {"type": "time_range", "start_ns": int(a), "end_ns": int(b)}
    mark = None
if mark:
    ev = run(base + [{"name": "gpu_trace.get_timeline_events",
                      "arguments": dict(T, query="markers", queue_index=0, limit=10000)}])[1]
    recs = ev.get('records', [])
    hit = [m for m in recs if mark.lower() in json.dumps(m).lower()]
    if not hit:
        sys.exit(f'no marker matching {mark}; first: {json.dumps(recs[:3])[:800]}')
    m = hit[0]
    print('range marker:', json.dumps({k: m[k] for k in m if k in ('marker_index', 'name', 'path', 'time_range', 'duration_ns')})[:400])
    tr = m['time_range']   # 4.1: a marker selector yields 0 samples; select its time range instead
    rs = {"type": "time_range", "start_ns": tr['start_ns'], "end_ns": tr['end_ns']}

def R(a):
    if rs:
        a = dict(a, range_selector=rs)
    return a

out = run(base + [
    {"name": "gpu_trace.get_shader_catalog", "arguments": dict(T, query="stall_reason_types")},
    {"name": "gpu_trace.get_shader_catalog", "arguments": dict(T, query="shaders", limit=1000)},
    {"name": "gpu_trace.get_shader_catalog", "arguments": R(dict(T, query="summary"))},
    {"name": "gpu_trace.get_shader_profile", "arguments": R(dict(T, query="hotspots_global", limit=max(nhot, 400), include_source_line_text=True))},
] + [{"name": "gpu_trace.get_shader_profile", "arguments": R(dict(T, query="performance", kind="shader", shader_index=i))} for i in range(200)])
st = {s.get('type_index', i): s.get('name', '?') for i, s in enumerate(out[1].get('records', []))}
sh = {s['shader_index']: os.path.basename(s.get('main_filename', '?')).replace('.fsl', '') for s in out[2].get('records', [])}
tot = out[3].get('sample_summary', {}).get('total_sample_count', 0)
hs = out[4].get('records', [])
print(f'total samples {tot}  range {json.dumps(out[3].get("range", {}).get("time_range"))}')

def stalls(sr, n=3):
    return ' '.join(f'{st.get(s["type_index"], s["type_index"])}:{s["percent_of_scope"]:.0f}%' for s in sr[:n])

per = {}
for i, pr in enumerate(out[5:]):
    p = pr.get('performance') if isinstance(pr, dict) else None
    if not p or not p.get('sample_count'):
        continue
    per[i] = [p.get('percent_of_total', 0.0), {s['type_index']: s['sample_count'] for s in p.get('stall_reasons', [])}]
print(f'\n== by shader (all shaders, share of all samples)')
for si, (pct, sc) in sorted(per.items(), key=lambda x: -x[1][0])[:25]:
    t = sum(sc.values()) or 1
    top = sorted(sc.items(), key=lambda x: -x[1])[:3]
    print(f'{pct:6.2f}%  {sh.get(si, si):<34} ' + ' '.join(f'{st.get(k, k)}:{100 * v / t:.0f}%' for k, v in top))
print(f'\n== top {nhot} lines')
for h in hs[:nhot]:
    p = h['performance']; loc = h.get('source_location', {})
    fn = os.path.basename(loc.get('file_name', '?')).replace('.fsl', '')
    fs = h.get('function_scopes') or []
    func = fs[0]['name'].split('(')[0] if fs else ''
    txt = (loc.get('source_line') or {}).get('text', '').strip()[:90]
    print(f'{p["percent_of_total"]:5.2f}% {sh.get(h["shader_index"], "?")[:18]:<18} {fn}:{loc.get("line_number")} [{func}] {stalls(p["stall_reasons"])}\n        {txt}')
