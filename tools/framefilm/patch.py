import sys,os; sys.path.insert(0,'E:/claude-scratch/frameanim4'); from com import *; import stages
# patch.py: redraw the pictures of the stages in ONLY with stages.py's settings, in place
ONLY=open(D+'only.txt').read().split()
def f(c,P):
    ids={int(t.resourceId):t for t in c.GetTextures()}; S={s[0]:s for s in stages.S}; J={e['e']:e for e in json.load(open(D+'list.json'))['ev']}; M=json.load(open(D+'film.json')); out=c.CreateOutput(rd.CreateHeadlessWindowingData(1280,800),rd.ReplayOutputType.Texture)
    for m in M:
        if m['s'] in ONLY: P(m['s'],m['e'])
        if m['s'] not in ONLY: continue
        mode,g=S[m['s']][4:6]; e=J[m['e']]; how=mode if isinstance(mode,str) else mode[2]; r=mode[1] if not isinstance(mode,str) else e['d'] if mode=='d' else e['o'][0]; c.SetFrameEvent(m['e'],False)
        d=rd.TextureDisplay(); d.resourceId=ids[r].resourceId; d.scale=5.0 if m['s']=='probe' else -1.0; d.rangeMin,d.rangeMax=g; d.linearDisplayAsGamma=how in 'cd'
        if how=='d': d.red=True; d.green=d.blue=d.alpha=False
        if how=='q': d.alpha=True; d.red=d.green=d.blue=False
        if how=='u': d.typeCast=rd.CompType.UInt
        out.SetTextureDisplay(d); out.Display(); open(D+'film/'+m['f'],'wb').write(bytes(out.ReadbackOutputTexture())); 
        if S[m['s']][6] and not m['h']:
            d.rangeMin,d.rangeMax=1e8,2e8; d.overlay=rd.DebugOverlay.QuadOverdrawPass; out.SetTextureDisplay(d); out.Display(); m['h']='h'+m['f']; open(D+'film/'+m['h'],'wb').write(bytes(out.ReadbackOutputTexture()))
        m['w']=ids[r].width; m['H']=ids[r].height; m['how']=how
        if m['s']=='probe': m['w'],m['H']=256,160
    json.dump(M,open(D+'film.json','w'))
run('patch',f)
