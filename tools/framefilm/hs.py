import glob,struct,json,os,collections,re
B='/mnt/c/projects/mgexe/MGE-XE/mgeHost64/shaders/bin/DIRECT3D12/'; H={}
for p in glob.glob(B+'*'):
    b=open(p,'rb').read(); i=b.find(b'HASH')
    while i>=0:
        if i>32 and i+28<=len(b):
            d=b[i+12:i+28]; 
            for k in(d[:4].hex(),d[:4][::-1].hex()): H.setdefault(k,os.path.basename(p))
        i=b.find(b'HASH',i+4)
json.dump(H,open('hs.json','w'))
g=lambda s:H.get(re.sub(r'.*\{|\}.*','',s),s)
for x in json.load(open('csn.json')): print(x[0],'%.3f'%x[1],g(x[3]),end=' | ')
print()
C={int(k):v for k,v in json.load(open('cnt.json')).items()}; prev=None; r=[]
for e,p,pso,v,f in json.load(open('psn.json')):
    k=(g(v),g(f)); c=C.get(e,{})
    if k!=prev: r.append([e,e,0,0,0,0,k]); prev=k
    q=r[-1]; q[1]=e; q[2]+=1; q[3]+=c.get('t',0); q[4]+=c.get('8',0)/1e3; q[5]+=c.get('12',0)/1e3
for q in r: print('%d-%d n%d %.2fms v%.0fk p%.0fk %s'%(*q[:6],q[6]))
