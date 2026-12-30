import re,sys,numpy as np
from PIL import Image
D='/mnt/c/mgem/morrowind64/hdrdump/'
n=list(dict.fromkeys(re.findall(r'hdrdump.mge_(\d+)\.exr',open(sys.argv[1],errors='replace').read())))
lab=[l.strip().split('Tiles=')[-1] for l in open("rr.arms")][1:]
X=[np.asarray(Image.open(D+f'mge_{k}.tga').convert('RGB')).astype(int) for k in n]
y0,y1,x0,x1=[int(v) for v in sys.argv[2].split(',')]
W=[x[y0:y1,x0:x1] for x in X]
def blk(a): h=a.shape[0]//20*20; w=a.shape[1]//20*20; return a[:h,:w].reshape(h//20,20,w//20,20,3).mean((1,3))
for i in range(1,len(X)):
    d=np.abs(W[0]-W[i]).max(2); b=blk(W[i])-blk(W[0]); a=np.abs(b).max(2)
    print(n[i],lab[i][:44],[round(float((d>t).mean()),4) for t in(2,4,8,16)],'blocks mean %.2f max %.1f signed %s'%(a.mean(),a.max(),b.mean((0,1)).round(2)))
