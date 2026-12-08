#!/usr/bin/env python3
"""Minimal stdio client for Nsight Graphics ngfx-mcp (--profile native, MCP 2026-07-28).
usage: ngfxq.py <calls.json> [out.json]
calls.json: list of {"name": tool, "arguments": {...}} or {"method": m, "params": {...}}.
String "$trace" in arguments is replaced by the trace_id of the last gpu_trace.open_trace.
Unregistered family tools are invoked through ngfx_mcp.call_tool automatically."""
import json, subprocess, sys

EXE = '/mnt/c/Program Files/NVIDIA Corporation/Nsight Graphics 2026.4.1/host/windows-desktop-nomad-x64/ngfx-mcp.exe'
META = {"io.modelcontextprotocol/protocolVersion": "2026-07-28",
        "io.modelcontextprotocol/clientInfo": {"name": "mge-ngfxq", "version": "1.0"},
        "io.modelcontextprotocol/clientCapabilities": {}}

p = subprocess.Popen([EXE, '--profile', 'native', '--transport', 'stdio', '--log-level', 'error'],
                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                     text=True, encoding='utf-8', bufsize=1)
nid = 0
def rpc(method, params):
    global nid
    nid += 1
    params = dict(params or {}); params['_meta'] = META
    p.stdin.write(json.dumps({"jsonrpc": "2.0", "id": nid, "method": method, "params": params}) + '\n')
    p.stdin.flush()
    while True:
        line = p.stdout.readline()
        if not line:
            raise SystemExit('server closed')
        try:
            m = json.loads(line)
        except ValueError:
            continue
        if m.get('id') == nid:
            return m

def subst(o, tid):
    if isinstance(o, str):
        return tid if o == '$trace' else o
    if isinstance(o, list):
        return [subst(x, tid) for x in o]
    if isinstance(o, dict):
        return {k: subst(v, tid) for k, v in o.items()}
    return o

def text_of(r):
    res = r.get('result', {})
    out = []
    for c in res.get('content', []) or []:
        if c.get('type') == 'text':
            try:
                out.append(json.loads(c['text']))
            except ValueError:
                out.append(c['text'])
        else:
            out.append(c)
    if res.get('structuredContent') is not None:
        return res['structuredContent']
    return out if out else (r.get('error') or res)

calls = json.load(open(sys.argv[1]))
rpc('server/discover', {})
visible = {t['name'] for t in rpc('tools/list', {}).get('result', {}).get('tools', [])}
tid = None
results = []
for c in calls:
    if 'method' in c:
        r = rpc(c['method'], c.get('params', {}))
        val = r.get('result', r.get('error'))
    else:
        args = subst(c.get('arguments', {}), tid)
        if c['name'] in visible:
            r = rpc('tools/call', {"name": c['name'], "arguments": args})
        else:
            r = rpc('tools/call', {"name": "ngfx_mcp.call_tool",
                                   "arguments": {"tool_name": c['name'], "arguments": args}})
        val = text_of(r)
        if c['name'] == 'gpu_trace.open_trace':
            s = json.dumps(val)
            import re
            mm = re.search(r'"trace_id"\s*:\s*"?([^",}]+)', s)
            if mm:
                tid = mm.group(1)
    results.append({"call": c, "result": val})
p.stdin.close()
try:
    p.wait(timeout=30)
except subprocess.TimeoutExpired:
    p.kill()
out = json.dumps(results, indent=1)
if len(sys.argv) > 2:
    open(sys.argv[2], 'w').write(out)
    print(f'wrote {sys.argv[2]} ({len(out)} bytes)')
else:
    print(out[:20000])
