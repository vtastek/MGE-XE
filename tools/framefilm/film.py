import sys; sys.path.insert(0,'E:/claude-scratch/frameanim'); from com import *
# id, first, last, frames, mode (c colour, n normals, d depth), range, heat
S=[('prepass',610,5100,22,'n',(0,1),1),('lamps',5114,10630,6,'d',(0,1),0),('sun',10646,15810,14,'d',(0,1),1),('psun',15864,16112,3,'d',(0,1),0),
('normals',16128,16128,1,('t',451),(0,1),0),('ao',16161,16161,1,('t',459),(-.5,.5),0),
('msky',16307,16312,2,'c',(0,6),0),('mdepth',16333,20168,14,'d',(0,.0006),1),('mcolour',20249,27587,24,'c',(0,2.5),1),('mmips',27615,27615,1,('t',3297),(0,2.5),0),
('probe',27632,27736,3,'c',(0,2.5),0),('sky',27855,27861,2,'c',(0,6),0),('near',27876,32408,24,'c',(0,2.5),0),('land',32431,34358,14,'c',(0,2.5),0),
('water',35579,35601,8,'c',(0,2.5),1),('blend',36328,37133,4,'c',(0,2.5),1),('hands',37171,37207,2,'c',(0,2.5),0),('resolve',37264,37264,1,('t',2758),(0,2.5),0),
('dof',37301,37301,1,('t',3596),(0,.03),0),('blur',37313,37313,1,('t',3577),(0,2.5),0),('bloom',37361,37361,1,('t',2765),(0,1.5),0),('final',37372,37372,1,'c',(0,1),0),('ui',37395,37395,1,'c',(0,1),0)]
def f(c,P):
    J=json.load(open(D+'list.json')); C={int(k):v for k,v in json.load(open(D+'cnt.json')).items()}; ev=J['ev']
    ids={int(t.resourceId):t for t in c.GetTextures()}; out=c.CreateOutput(rd.CreateHeadlessWindowingData(1280,800),rd.ReplayOutputType.Texture)
    man=[]; k=0
    def show(r,rng,mode,ov,fn):
        d=rd.TextureDisplay(); d.resourceId=ids[r].resourceId; d.overlay=ov; d.scale=-1.0; d.rangeMin,d.rangeMax=rng; d.linearDisplayAsGamma=mode!='n'
        if mode in('d','n1'): d.red=True; d.green=d.blue=d.alpha=False
        out.SetTextureDisplay(d); out.Display(); open(D+'film/'+fn,'wb').write(bytes(out.ReadbackOutputTexture()))
    os.makedirs(D+'film',exist_ok=True)
    for name,a,b,n,mode,rng,heat in S:
        q=[e for e in ev if a<=e['e']<=b and (e['f']&2 or e['f']&4)]
        if n>1:
            w=[C.get(e['e'],{}).get('7',0) for e in q]; tw=sum(w) or 1; cum=0; pr=[]
            for i,x in enumerate(w): cum+=x; pr.append(.5*(i+1)/len(q)+.5*cum/tw)
            pick=[]
            for j in range(1,n+1):
                i=min(range(len(q)),key=lambda i:abs(pr[i]-j/n)); 
                if not pick or i>pick[-1]: pick.append(i)
            pick[-1]=len(q)-1
        else: pick=[len(q)-1]
        for i in pick:
            e=q[i]; t0=time.time(); c.SetFrameEvent(e['e'],False)
            m=mode; r=(e['o'][0] if e['o'] else e['d']) if isinstance(mode,str) else mode[1]
            if mode=='d': r=e['d']
            if not isinstance(mode,str): m='n' if name in('normals','ao') else 'n1' if name=='dof' else 'c'
            fn='%03d.raw'%k; show(r,rng,m,rd.DebugOverlay.NoOverlay,fn); h=''
            if heat: h='h'+fn; show(r,(1e8,2e8),m,rd.DebugOverlay.QuadOverdrawPass,h)
            z=[0]*4
            for x in q[:i+1]:
                y=C.get(x['e'],{}); z=[z[0]+y.get('12',0),z[1]+y.get('8',0),z[2]+y.get('6',0),z[3]+1]
            man.append(dict(s=name,e=e['e'],f=fn,h=h,w=ids[r].width,H=ids[r].height,ps=z[0],vs=z[1],tri=z[2],dr=z[3],n=len(q))); json.dump(man,open(D+'film.json','w')); k+=1; P(name,e['e'],'%.1f'%(time.time()-t0))
run('film',f)
