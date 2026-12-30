import json,numpy as np,os,hashlib,glob
from PIL import Image
for p in glob.glob('page/f/*'): os.remove(p)
M=json.load(open('film.json')); L='000000 890089 8900e1 0089ff 00bcff 00d0ff 89e1ff 89f1ff 89ffff 89ffe1 89ff89 bcff89 e1ff89 ffff89 fff189 ffd089 ffa589 ff6389 ffa5e1 ffd0ff fff1ff ffffff'.split()
V={int(h,16):i for i,h in enumerate(L)}
stops=[(0,(10,12,16)),(1,(38,52,92)),(2,(48,98,150)),(3,(52,146,160)),(4,(96,184,130)),(6,(214,204,86)),(9,(238,140,50)),(13,(214,52,44)),(21,(255,235,235))]
pal=np.array([[np.interp(i,[s[0] for s in stops],[s[1][c] for s in stops]) for c in range(3)] for i in range(22)],np.uint8)
T=['#%02x%02x%02x'%tuple(x) for x in pal]; out=[]; last={}
def crop(a,w,h):
    s=min(1280/w,800/h); W=int(round(w*s)); H=int(round(h*s)); x=(1280-W)//2; y=(800-H)//2; return a[y:y+H,x:x+W]
for m in M:
    a=np.fromfile('film/'+m['f'],np.uint8).reshape(800,1280,3); a=crop(a,m['w'],m['H'])
    if m['how']=='c' and m['s'] not in('final','ui'):
        f=a/255.; a=((1-(1-f)**1.7)*255).astype(np.uint8)
    k=hashlib.md5(a.tobytes()).hexdigest()
    if last.get(m['s'])==k and not m['h']: out[-1].update(dr=m['dr'],ps=m['ps'],vs=m['vs'],tri=m['tri'],**{x:out[-1][x]+m[x] for x in('bd','bp','bv','bt','bm')}); continue
    last[m['s']]=k; n=len(out); Image.fromarray(a).save('page/f/%d.webp'%n,quality=74,method=4); h=None;mx=0
    if m['h']:
        b=np.fromfile('film/'+m['h'],np.uint8).reshape(800,1280,3); b=crop(b,m['w'],m['H']).astype(np.uint32)@np.array([65536,256,1],np.uint32)
        i=np.zeros(b.shape,np.uint8)
        for v,x in V.items(): i[b==v]=x
        Image.fromarray(pal[i]).save('page/f/%dh.webp'%n,quality=80,method=4); h=round(float(i.mean()),2)
    out.append(dict(s=m['s'],h=h,w=m['w'],H=m['H'],a=[a.shape[1],a.shape[0]],ps=m['ps'],vs=m['vs'],tri=m['tri'],dr=m['dr'],n=m['n'],bd=m['bd'],bp=m['bp'],bv=m['bv'],bt=m['bt'],bm=round(m['bm'],5))) 
json.dump(out,open('page/steps.json','w'),separators=(',',':')); print(len(out),T,sum(os.path.getsize(p) for p in glob.glob('page/f/*'))/1e6)
import collections; print(collections.Counter(x['s'] for x in out))
