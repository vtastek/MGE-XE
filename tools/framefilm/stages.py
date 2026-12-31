# The film's stages: name, first, last event, frames, picture (c colour target, n normals, d depth, ('t',tex,how) a texture), range (None = from the data), overdraw view, ms.
# ms: real timers of a normal run (rr.sh, mean of 3 arms). A list of names shares one timer by the capture's own per-draw times.
import json
C16=(0,1.6)
S=[('dnear',611,4445,22,'n',(0,1),1),('dppl',4446,5065,3,'n',(0,1),1),('dland',5066,5072,7,'n',(0,1),1),('dgrass',5081,5101,3,'n',(0,1),1),
('lamps',5115,10895,6,'d',(0,1),0),('sunobj',10911,11724,8,'d',(0,1),1),('sunland',11730,13488,3,'d',(0,1),1),('sunfobj',13498,14311,8,'d',(0,1),1),('sunfland',14317,16075,3,'d',(0,1),1),
('sunblur',16083,16085,1,('t',489,'q'),(0,1.2),0),('normals',16178,16178,1,('t',454,'n'),(0,1),0),
('ao1',16191,16191,1,('t',465,'q'),(0,1),0),('ao2',16197,16197,1,('t',466,'q'),(0,1),0),('ao3',16203,16203,1,('t',462,'q'),(0,1),0),('ao4',16211,16211,1,('t',462,'q'),(0,1),0),
('smask',16218,16218,1,('t',660,'u'),(3.6e9,4294967295),0),('skyvis',16237,16237,1,('t',507,'d'),(0,1),0),
('msky',16401,16406,2,'c',(0,6),0),('mmask',16427,16427,1,'c',(0,6),0),('mdnear',16436,17710,5,'d',(0,.004),1),('mdfar',17721,18179,8,'d',(0,.004),1),
('mland',18192,18195,4,'c',(0,6),1),('mfar',18208,18666,10,'c',(0,6),1),('mnear',18679,20647,6,'c',(0,6),1),('mmips',20660,20660,1,('t',3226,'c'),(0,6),0),
('probe',20689,21248,3,'c',(0,.4),0),('sky',21369,21375,1,'c',None,0),
('nfull',21390,21922,12,'c',C16,0),('nair',21930,22499,10,'c',C16,0),('nfar',22507,25288,14,'c',C16,0),('nppl',25295,25922,3,'c',C16,0),
('fdep',25945,26541,6,'d',(0,.004),0),('land',26553,26567,9,'c',C16,0),('far',26579,27828,8,'c',C16,0),('grass',27841,27861,6,'c',C16,0),
('water',29650,29658,9,'c',C16,1),('blend',29668,31213,7,'c',C16,1),('hands',31238,31274,2,'c',C16,0),
('resolve',31331,31331,1,('t',2685,'c'),C16,0),('mblur',31353,31353,1,('t',3517,'c'),C16,0),('dof',31368,31368,1,('t',3536,'d'),(0,.03),0),('blur',31380,31380,1,('t',3534,'c'),C16,0),
('bloom',31428,31428,1,('t',2694,'c'),(0,1),0),('final',31439,31439,1,'c',(0,1),0),('ui',31467,31467,1,'c',(0,1),0)]
MS=[(.76,['dnear','dppl','dland']),(.06,['dgrass']),(.26,['lamps']),(.15,['sunobj','sunland']),(.42,['sunfobj','sunfland'])  # near / far: measured by leaving casters out of each map (12-31)
,(.51,['sunblur']),(.38,['normals']),
(.29,['ao1']),(.27,['ao2']),(.45,['ao3']),(.20,['ao4']),(.87,['smask']),(.47,['skyvis']),(.31,['msky']),(.31,['mmask']),(.11,['mdnear','mnear']),(.09,['mdfar']),(.10,['mland']),(.33,['mfar']),(.18,['mmips']),
(.63,['probe']),(.13,['sky']),(3.92,['nfull','nair','nfar']),(.12,['nppl']),(.08,['fdep']),(2.09,['land']),(.17,['far']),(.33,['grass']),(1.08,['water']),(.43,['blend']),(.02,['hands']),
(.69,['resolve']),(.28,['mblur']),(.30,['dof']),(.26,['blur']),(.31,['bloom']),(.34,['final']),(.02,['ui'])]
FRAME=21.04
# the time bar's segments, and the vertex chart's event ranges
BAR=[('Depth',['dnear','dppl','dland','dgrass']),('Lamp maps',['lamps']),('Sun map near',['sunobj','sunland']),('Sun map far',['sunfobj','sunfland']),('Sun blur',['sunblur']),('Directions',['normals']),('Corner shade',['ao1','ao2','ao3','ao4']),('Lamps',['smask']),('Sky light',['skyvis']),
('Mirror',['msky','mmask','mdnear','mdfar','mland','mfar','mnear','mmips']),('Probes',['probe']),('Sky',['sky']),('Near: full',['nfull']),('Near: air',['nair']),('Near: beyond',['nfar']),('People',['nppl']),('Land',['land']),('Distant',['fdep','far']),('Grass',['grass']),
('Water',['water']),("Glass, hands",['blend','hands']),('Edges',['resolve']),('Motion',['mblur']),('Focus',['dof','blur']),('Bloom',['bloom']),('Final',['final','ui'])]
VERTS=[('Sun map near',[(10911,13488)]),('Sun map far',[(13498,16075)]),('Depth',[(611,5101)]),('Near objects, people',[(21390,25922)]),('Light probes',[(16129,16162),(20689,21248)]),('Water mirror',[(16401,20647)]),('Land, distant, grass',[(25945,27872)]),('Lamp shadows',[(5115,10895)])]
def weigh(D):
    J=json.load(open(D+'list.json'))['ev']; C={int(k):v for k,v in json.load(open(D+'cnt.json')).items()}; W={}; Q={}
    for n,a,b,k,m,r,h in S:
        q=[e for e in J if a<=e['e']<=b and (e['f']&2 or (k==1 and e['f']&4))]
        if m=='c': q=[e for e in q if e['o']]
        z=sorted(C.get(e['e'],{}).get('t',0) for e in q if C.get(e['e'],{}).get('8',0)<100 and C.get(e['e'],{}).get('7',0)==0)
        fl=z[len(z)//4] if len(z)>=20 else .004 if len(q)>1 else 0    # what timing one draw alone costs when it draws nothing
        Q[n]=q; W[n]=[max(C.get(e['e'],{}).get('t',0)-fl,0)+.00015 for e in q]
    ms={}
    for t,l in MS:
        s=sum(sum(W[n]) for n in l)
        for n in l:
            ms[n]=t*sum(W[n])/s; W[n]=[w*t/s for w in W[n]]
    return Q,W,ms,C
if __name__=='__main__':
    import os; Q,W,ms,C=weigh(os.path.dirname(os.path.abspath(__file__))+'/')
    for n in Q: print(n,len(Q[n]),'%.3f'%ms[n],end=' | ')
    print('\nsum %.2f prep %.2f'%(sum(ms.values()),FRAME-sum(ms.values())))
