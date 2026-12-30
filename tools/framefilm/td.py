import renderdoc as rd,traceback,os,collections
D='E:/claude-scratch/frameanim/'; log=open(D+'td.log','w')
def P(*a): log.write(' '.join(map(str,a))+'\n'); log.flush()
try:
    cap=rd.OpenCaptureFile(); cap.OpenFile('C:/mgem/morrowind64/forge_frame_capture.rdc','',None); r,c=cap.OpenCapture(rd.ReplayOptions(),None); P(r)
    sf=c.GetStructuredFile(); ev=[]
    def walk(a,p):
        n=a.GetName(sf)
        if int(a.flags)&(2|4|0x20|0x40|0x80|0x100|0x200|0x400|0x800): ev.append((a.eventId,p,n))
        for x in a.children: walk(x,p+[n])
    for a in c.GetRootActions(): walk(a,[])
    G={}
    for r in c.FetchCounters([rd.GPUCounter.EventGPUDuration]): G[r.eventId]=r.value.d*1000
    import json
    json.dump([(e,n,G.get(e,0)) for e,p,n in ev],open(D+'td.json','w'))
except Exception: P(traceback.format_exc())
P('FIN'); log.close(); os._exit(0)
