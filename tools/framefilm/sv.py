import sys; sys.path.insert(0,'E:/claude-scratch/frameanim2'); from com import *
def f(c,P):
    J=json.load(open(D+'list.json'))
    av=set(c.EnumerateCounters()); G=rd.GPUCounter
    want=[x for x in (G.PSInvocations,G.VSInvocations,G.SamplesPassed,G.RasterizedPrimitives,G.CSInvocations) if x in av]
    t=time.time(); res=c.FetchCounters(want); P('counters',len(res),time.time()-t)
    desc={int(x):c.DescribeCounter(x) for x in want}; out={}
    for r in res:
        q=desc[int(r.counter)]; v=r.value.u64 if q.resultByteWidth==8 and q.resultType!=rd.CompType.Float else r.value.d
        out.setdefault(r.eventId,{})[str(r.counter).split('.')[-1]]=v
    json.dump(out,open(D+'cnt.json','w')); P('wrote')
    tx={int(t.resourceId):t for t in c.GetTextures()}; rows=[]
    o=c.CreateOutput(rd.CreateHeadlessWindowingData(480,300),rd.ReplayOutputType.Texture)
    for e in J['ev']:
        if not(e['f']&4) : continue
        c.SetFrameEvent(e['e'],False); s=c.GetPipelineState(); got=[]
        for x in s.GetReadWriteResources(rd.ShaderStage.Compute):
            r=int(x.descriptor.resource)
            if r in tx and tx[r].width>=64 and tx[r].height>=64: got.append((r,x.descriptor.firstMip))
        rows.append(dict(e=e['e'],g=e['g'],u=got))
    json.dump(rows,open(D+'cs.json','w')); P('cs',len(rows))
run('sv',f)
