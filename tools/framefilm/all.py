import sys; sys.path.insert(0,'E:/claude-scratch/frameanim4'); from com import *
# every action with its marker path, targets, counters, GPU ms, compute outputs -> list.json, cnt.json
def f(c,P):
    t0=time.time(); sf=c.GetStructuredFile(); names={int(x.resourceId):x.name for x in c.GetResources()}; out=[]
    def walk(a,path):
        n=a.GetName(sf); o=[int(x) for x in a.outputs if x!=rd.ResourceId.Null()]
        out.append(dict(e=a.eventId,n=n,p=path,f=int(a.flags),o=o,d=int(a.depthOut) if a.depthOut!=rd.ResourceId.Null() else 0,i=a.numIndices,k=a.numInstances,g=list(a.dispatchDimension)))
        for x in a.children: walk(x,path+[n])
    for a in c.GetRootActions(): walk(a,[])
    T={int(t.resourceId):dict(n=names.get(int(t.resourceId),''),w=t.width,h=t.height,m=t.mips,s=t.msSamp,a=t.arraysize,z=t.depth,f=t.format.Name()) for t in c.GetTextures()}
    json.dump(dict(ev=out,tex=T),open(D+'list.json','w')); P('events',len(out),'%.0f'%(time.time()-t0))
    G=rd.GPUCounter; C={}
    for k in (G.EventGPUDuration,G.PSInvocations,G.VSInvocations,G.SamplesPassed,G.RasterizedPrimitives):
        ds=c.DescribeCounter(k); fl=ds.resultType==rd.CompType.Float
        for r in c.FetchCounters([k]): C.setdefault(r.eventId,{})['t' if k==G.EventGPUDuration else str(int(k))]=r.value.d*1000 if fl else r.value.u64
        P(k,'%.0f'%(time.time()-t0))
    json.dump(C,open(D+'cnt.json','w'))
run('all',f)
