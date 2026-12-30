# pack.py <work dir> <out.html>: page.html + steps.json + pictures -> one file that opens from disk
import base64,glob,json,os,sys
d,out=sys.argv[1:3]; h=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'page.html'),encoding='utf-8').read()
pics=[[os.path.basename(p)[:-5],base64.b64encode(open(p,'rb').read()).decode()] for p in sorted(glob.glob(d+'/page/f/*.webp'))]
data=json.dumps(dict(steps=json.load(open(d+'/page/steps.json')),pics=pics),separators=(',',':'))
open(out,'w',encoding='utf-8').write(h.replace('/*DATA*/','const DATA='+data)); print(len(pics),'pictures',os.path.getsize(out)//1000000,'MB')
