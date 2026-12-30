import sys; sys.path.insert(0,'E:/claude-scratch/frameanim'); import renderdoc as rd,traceback,os,collections
D='E:/claude-scratch/frameanim/'; log=open(D+'tl.log','w')
def P(*a): log.write(' '.join(map(str,a))+'\n'); log.flush()
try:
    cap=rd.OpenCaptureFile(); cap.OpenFile('C:/mgem/morrowind64/forge_frame_capture.rdc','',None); r,c=cap.OpenCapture(rd.ReplayOptions(),None); P(r)
    sf=c.GetStructuredFile(); T={int(t.resourceId):t for t in c.GetTextures()}; ev=[]
    def walk(a):
        if int(a.flags)&2: ev.append((a.eventId,int(a.outputs[0]) if a.outputs[0]!=rd.ResourceId.Null() else 0,int(a.depthOut) if a.depthOut!=rd.ResourceId.Null() else 0,a.GetName(sf)))
        for x in a.children: walk(x)
    for a in c.GetRootActions(): walk(a)
    G=collections.defaultdict(dict)
    for r in c.FetchCounters([rd.GPUCounter(7),rd.GPUCounter(8),rd.GPUCounter(12)]): G[r.eventId][int(r.counter)]=r.value.u64
    prev=None; rows=[]
    for e,o,d,n in ev:
        t=T.get(d) or T.get(o); k=(o,d,'arg' in n)
        if k!=prev: rows.append([e,e,t.width if t else 0,t.height if t else 0,o,d,0,0,0,0,0]); prev=k
        q=rows[-1]; g=G[e]; q[1]=e; q[6]+=1; v=g.get(8,0); q[7]+=v; q[10]+=g.get(12,0)
        if g.get(7,0)==0: q[8]+=1; q[9]+=v
    for q in rows:
        if q[7]>20000: P('%d-%d %dx%d o%d d%d draws %d VS %.2fM | no samples: %d draws %.2fM | PS %.2fM'%(q[0],q[1],q[2],q[3],q[4],q[5],q[6],q[7]/1e6,q[8],q[9]/1e6,q[10]/1e6))
except Exception: P(traceback.format_exc())
P('FIN'); log.close(); os._exit(0)
