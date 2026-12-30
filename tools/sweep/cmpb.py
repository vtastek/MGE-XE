import re,sys,numpy as np
from PIL import Image
D='/mnt/c/mgem/morrowind64/hdrdump/'
for s in sys.argv[1:]:
    n=list(dict.fromkeys(re.findall(r'hdrdump.mge_(\d+)\.exr',open(f'rr_{s}_host.log',errors='replace').read())))
    X=[np.asarray(Image.open(D+f'mge_{k}.tga').convert('RGB')).astype(int) for k in n]; print('==',s,n)
    lab=[l.strip().split('Tiles=')[-1] for l in open("rr.arms")][1:]
    for i in range(1,len(X)):
        d=np.abs(X[0]-X[i]).max(2)[60:1480]; g=(d>4)[:1400].reshape(14,100,16,160).sum((1,3)); q=np.argsort(-g.ravel())[:3]
        print(lab[i][:40],[round(float((d>t).mean()),5) for t in(2,4,8,16)],[(int(j%16)*160,int(j//16)*100+60,int(g.ravel()[j])) for j in q])
