import json,collections as C
N=json.load(open('nb.json')); cnt={int(k):v for k,v in json.load(open('cnt.json')).items()}
for s in('pre','md','mc','near','land','sun'):
    L=[r for r in N if r['s']==s]
    for r in L: c=cnt.get(r['e'],{}); r['v']=c.get('8',0); r['px']=c.get('7',0)
    M=C.Counter((r['vb'][0][0] if r['vb'] else 0,r['fi'],r['bv'],r['i']) for r in L)
    print('\n==',s,'draws',len(L),'verts %.2fM'%(sum(r['v'] for r in L)/1e6),'unique meshes',len(M),'groups',len({r['g'] for r in L}))
    print('  no samples: draws',sum(r['px']==0 for r in L),'verts %.2fM'%(sum(r['v'] for r in L if r['px']==0)/1e6),'| <128 tri',sum(r['i']<384 for r in L))
    k=C.defaultdict(lambda:[0,0,0,0,0])
    for r in L:
        q=k[(r['pso'],tuple(v[2] for v in r['vb']))]; q[0]+=1;q[1]+=r['v'];q[2]+=r['px'];q[3]+=r['k'];q[4]+=r['v']*(r['px']==0)
    for a,q in sorted(k.items(),key=lambda x:-x[1][1])[:9]: print('  pso',a,'draws %d verts %.2fM px %.2fM inst %d hidden-verts %.2fM'%(q[0],q[1]/1e6,q[2]/1e6,q[3],q[4]/1e6))
L=[r for r in N if r['s']=='near' and r.get('in') and len(r['in'])==16]
print('\nnear with inst',len(L)); print([hex(x) for x in L[5]['in']])
tx=C.Counter(r['in'][1]&0xfff for r in L); print('unique tex word',len({r['in'][1] for r in L}),'tex',len(tx),'param',len({r['in'][15] for r in L}))
mat=lambda r:(r['pso'],r['in'][1],tuple(r['in'][2:16])); print('unique full state',len({mat(r) for r in L}),'pso+tex',len({(r['pso'],r['in'][1]) for r in L}),'mesh+state',len({(r['fi'],r['bv'],mat(r)) for r in L}))
for j in range(2,16): print(j,len({r['in'][j] for r in L}),end=' | ')
