import sys; sys.path.insert(0,'E:/claude-scratch/frameanim2'); from com import *
# mesh + instance words of every draw in the listed stages; one stop per indirect group
R=[(642,5132,'pre'),(18809,24038,'md'),(24051,29997,'mc'),(31265,35797,'near'),(35820,37747,'land')]
def f(c,P):
    T0=time.time(); sf=c.GetStructuredFile(); ev=[]
    def walk(a,par):
        if int(a.flags)&2:
            for lo,hi,n in R:
                if lo<=a.eventId<=hi: ev.append((n,par,a))
        p=a.eventId if 'ExecuteIndirect' in a.GetName(sf) else par
        for x in a.children: walk(x,p)
    for a in c.GetRootActions(): walk(a,0)
    out=[]; bufs={}; B={int(x.resourceId):x.resourceId for x in c.GetBuffers()}; seen={}
    P('draws',len(ev),'groups',len({(n,p) for n,p,a in ev}))
    for n,par,a in ev:
        if par and par not in seen and time.time()-T0<75:
            c.SetFrameEvent(a.eventId,False); s=c.GetPipelineState()
            seen[par]=(int(s.GetGraphicsPipelineObject()),[(int(v.resourceId),v.byteOffset,v.byteStride) for v in s.GetVBuffers()[:3]])
            for r,o,sd in seen[par][1][1:2]:
                if r in B and r not in bufs: bufs[r]=c.GetBufferData(B[r],0,0)
        st=seen.get(par,(0,[])); rec=dict(s=n,g=par,e=a.eventId,i=a.numIndices,k=a.numInstances,fi=a.indexOffset,bv=a.baseVertex,ii=a.instanceOffset,pso=st[0],vb=st[1])
        if len(st[1])>1 and st[1][1][2]==64:
            r,o,sd=st[1][1]; b=bufs.get(r,b''); q=o+a.instanceOffset*sd
            if q+sd<=len(b): rec['in']=list(struct.unpack_from('<16I',b,q))
        out.append(rec)
    json.dump(out,open(D+'nb.json','w')); P('n',len(out),'%.0fs'%(time.time()-T0))
run('nc',f)
