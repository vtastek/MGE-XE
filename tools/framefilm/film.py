import sys,os; sys.path.insert(0,'E:/claude-scratch/frameanim4'); from com import *
try: import stages
except Exception:
    open(D+'film.log','w').write(traceback.format_exc()+'FIN'); os._exit(0)
def f(c,P):
    Q,W,ms,C=stages.weigh(D); ids={int(t.resourceId):t for t in c.GetTextures()}; out=c.CreateOutput(rd.CreateHeadlessWindowingData(1280,800),rd.ReplayOutputType.Texture)
    man=[]; k=0
    os.makedirs(D+'film',exist_ok=True)
    def show(r,rng,how,ov,fn):
        d=rd.TextureDisplay(); d.resourceId=ids[r].resourceId; d.overlay=ov; d.scale=-1.0; d.rangeMin,d.rangeMax=rng; d.linearDisplayAsGamma=how in 'cd'
        if how=='d': d.red=True; d.green=d.blue=d.alpha=False
        if how=='q': d.alpha=True; d.red=d.green=d.blue=False
        if how=='u': d.typeCast=rd.CompType.UInt
        out.SetTextureDisplay(d); out.Display(); open(D+'film/'+fn,'wb').write(bytes(out.ReadbackOutputTexture()))
    only=set(os.environ.get('FILM_ONLY','').split(',')) if os.environ.get('FILM_ONLY') else None
    for name,a,b,n,mode,rng,heat in stages.S:
        q=Q[name]; w=W[name]
        if n>=len(q): pick=list(range(len(q)))
        elif n>1:
            z=[C.get(e['e'],{}).get('7',0) for e in q]; tz=sum(z) or 1; cum=0; pr=[]
            for i,x in enumerate(z): cum+=x; pr.append(.5*(i+1)/len(q)+.5*cum/tz)
            pick=[]
            for j in range(1,n+1):
                i=min(range(len(q)),key=lambda i:abs(pr[i]-j/n))
                if not pick or i>pick[-1]: pick.append(i)
            pick[-1]=len(q)-1
        else: pick=[len(q)-1]
        prev=-1
        for i in pick:
            e=q[i]; t0=time.time(); c.SetFrameEvent(e['e'],False)
            how=mode if isinstance(mode,str) else mode[2]; r=mode[1] if not isinstance(mode,str) else e['d'] if mode=='d' else e['o'][0]; g=rng
            if g is None:
                x,y=c.GetMinMax(ids[r].resourceId,rd.Subresource(0,0,0),rd.CompType.Typeless)
                g=(0,max(list(y.floatValue)[:3])*.5 or 1)
            fn='%03d.raw'%k; show(r,g,how,rd.DebugOverlay.NoOverlay,fn); h=''
            if heat: h='h'+fn; show(r,(1e8,2e8),how,rd.DebugOverlay.QuadOverdrawPass,h)
            def tot(l):
                y=[0,0,0]
                for x in l:
                    z=C.get(x['e'],{}); y=[y[0]+z.get('12',0),y[1]+z.get('8',0),y[2]+z.get('6',0)]
                return y
            A=tot(q[:i+1]); B=tot(q[prev+1:i+1])
            man.append(dict(s=name,e=e['e'],f=fn,h=h,w=ids[r].width,H=ids[r].height,how=how,ps=A[0],vs=A[1],tri=A[2],dr=i+1,n=len(q),bd=i-prev,bp=B[0],bv=B[1],bt=B[2],bm=sum(w[prev+1:i+1])))
            prev=i; json.dump(man,open(D+'film.json','w')); k+=1; P(name,e['e'],'%.1f'%(time.time()-t0))
run('film',f)
