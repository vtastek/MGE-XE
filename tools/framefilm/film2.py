import sys; sys.path.insert(0,'E:/claude-scratch/frameanim2'); from com import *
R={'mdepth':((0,.004),'d'),'mcolour':((0,6),'c'),'mmips':((0,6),'c'),'near':((0,1.6),'c'),'land':((0,1.6),'c'),'water':((0,1.6),'c'),'blend':((0,1.6),'c'),'hands':((0,1.6),'c'),'resolve':((0,1.6),'c'),'blur':((0,1.6),'c'),'bloom':((0,1.0),'c'),'probe':((0,0),'c'),'psun':((0,0),'d'),'sky':((0,0),'c')}
def f(c,P):
    M=json.load(open(D+'film.json')); J={e['e']:e for e in json.load(open(D+'list.json'))['ev']}
    ids={int(t.resourceId):t.resourceId for t in c.GetTextures()}; out=c.CreateOutput(rd.CreateHeadlessWindowingData(1280,800),rd.ReplayOutputType.Texture)
    X={'mmips':3223,'resolve':2682,'blur':3526,'bloom':2691}
    for m in M:
        if m['s'] not in R: continue
        rng,mode=R[m['s']]; e=J[m['e']]; r=X.get(m['s']) or (e['d'] if mode=='d' else e['o'][0]); c.SetFrameEvent(m['e'],False)
        if rng==(0,0):
            a,b=c.GetMinMax(ids[r],rd.Subresource(0,0,0),rd.CompType.Typeless); lo=a.floatValue[0] if mode=='d' else 0; hi=b.floatValue[0] if mode=='d' else max(list(b.floatValue)[:3])*.5; P(m['s'],lo,hi); rng=(lo,max(hi,lo+1e-6))
        d=rd.TextureDisplay(); d.resourceId=ids[r]; d.scale=-1.0; d.rangeMin,d.rangeMax=rng; d.linearDisplayAsGamma=True
        if mode=='d': d.green=d.blue=d.alpha=False
        out.SetTextureDisplay(d); out.Display(); open(D+'film/'+m['f'],'wb').write(bytes(out.ReadbackOutputTexture()))
run('film2',f)
