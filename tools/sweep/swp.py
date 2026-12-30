import re,sys
A=[];D=[]
for l in open(sys.argv[1],errors='replace'):
    m=re.search(r'\[sweep\] arm (\d+)/\d+ \{(.*)\}',l)
    if m: A.append(m.group(2)); continue
    if '[sweep-ms]' in l: D.append({k:float(v) for k,v in re.findall(r'(\w+)=([\d.]+)',l)})
ks=sys.argv[2].split(',') if len(sys.argv)>2 else 'Wall Frame Reflect ReflGeo ReflTerrain ReflStatDepth ReflStatics ColorNear Color'.split()
print('%-46s'%'',' '.join('%9s'%k[-9:] for k in ks))
for a,d in zip(A,D): print('%-46s'%a[:46],' '.join('%9.2f'%d.get(k,0) for k in ks))
