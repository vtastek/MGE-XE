import renderdoc as rd, json, os, traceback
D='E:/claude-scratch/frameanim2/'
log=open(D+'list.log','w')
try:
    rd.InitialiseReplay(rd.GlobalEnvironment(),[]) if False else None
    cap=rd.OpenCaptureFile(); r=cap.OpenFile(D+'docks.rdc','',None); log.write('open %s\n'%r); log.flush()
    r,c=cap.OpenCapture(rd.ReplayOptions(),None); log.write('replay %s\n'%r); log.flush()
    sf=c.GetStructuredFile()
    tex={int(t.resourceId):t for t in c.GetTextures()}
    names={int(x.resourceId):x.name for x in c.GetResources()}
    out=[]
    def walk(a,path):
        n=a.GetName(sf)
        o=[int(x) for x in a.outputs if x!=rd.ResourceId.Null()]
        out.append(dict(e=a.eventId,n=n,p=path,f=int(a.flags),o=o,d=int(a.depthOut) if a.depthOut!=rd.ResourceId.Null() else 0,i=a.numIndices,k=a.numInstances,g=list(a.dispatchDimension)))
        for ch in a.children: walk(ch,path+[n])
    for a in c.GetRootActions(): walk(a,[])
    T={k:dict(n=names.get(k,''),w=t.width,h=t.height,m=t.mips,s=t.msSamp,a=t.arraysize,z=t.depth,f=t.format.Name()) for k,t in tex.items()}
    json.dump(dict(ev=out,tex=T),open(D+'list.json','w')); log.write('events %d tex %d\n'%(len(out),len(T)))
    c.Shutdown(); cap.Shutdown()
except Exception: log.write(traceback.format_exc())
log.write('FIN\n'); log.close(); os._exit(0)
