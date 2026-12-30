# pack.py <work dir> <out.html>: page.html + steps.json + pictures -> one file that opens from disk
import base64,glob,json,os,re,sys
d,out=sys.argv[1:3]; h=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'page.html'),encoding='utf-8').read()
pics=[[os.path.basename(p)[:-5],base64.b64encode(open(p,'rb').read()).decode()] for p in sorted(glob.glob(d+'/page/f/*.webp'))]
sys.path.insert(0,d); import stages
Q,W,ms,C=stages.weigh(d+'/'); f=lambda a,b:sum(C.get(e['e'],{}).get('8',0) for e in EV if a<=e['e']<=b and e['f']&2)/1e6
EV=json.load(open(d+'/list.json'))['ev']; NM={k:v for k,v in re.findall(r'^(?:const I=\{)?(\w+):\["([^"]+)"',h,re.M)}
V=[(n,sum(f(*x) for x in r)) for n,r in stages.VERTS]; V.append(('Everything else',f(0,10**9)-sum(v for _,v in V))); V.sort(key=lambda v:-v[1])
h=h.replace('/*G*/[]',json.dumps([[n,round(sum(ms[k] for k in l),2),l] for n,l in stages.BAR],ensure_ascii=False)).replace('/*V*/[]',json.dumps(V)).replace('/*T*/[]',json.dumps([(NM[k],ms[k]) for k in ms],ensure_ascii=False))
h=h.replace('PREP of work','about %.1f ms of work'%(stages.FRAME-sum(ms.values())))
data=json.dumps(dict(steps=json.load(open(d+'/page/steps.json')),pics=pics),separators=(',',':'))
open(out,'w',encoding='utf-8').write(h.replace('/*DATA*/','const DATA='+data)); print(len(pics),'pictures',os.path.getsize(out)//1000000,'MB')
