import numpy as np, sys
from PIL import Image, ImageDraw
f=np.float32
def H(n): x=np.sin(n*12.9898)*43758.5453; return x-np.floor(x)
lerp=lambda a,b,t:a+(b-a)*t
sat=lambda x:min(max(x,0),1)
class B:
    def __init__(b,top,foot,seed): b.T=np.array(top,float);b.F=np.array(foot,float);b.s=seed;d=b.F-b.T;b.L=np.linalg.norm(d);b.on=d/b.L
    def D(b,k): return H(b.s*7.13+k*3.77)
    def jag(b,t,sd):
        fin=lerp(.38,.56,b.D(1));o=np.zeros(3);a=1.;fr=lerp(2.2,6,b.D(2))
        for k in range(5):
            x=t*fr;i=np.floor(x);u=x-i;s=sd+17*k
            A=np.array([H(s+i),H(s+i+3.7),H(s+i+9.1)])-.5;C=np.array([H(s+i+1),H(s+i+4.7),H(s+i+10.1)])-.5
            o+=lerp(A,C,u)*a;a*=fin;fr*=2
        return o-b.on*(o@b.on*.65)
    def main(b,t): return lerp(b.T,b.F,t)+b.jag(t,b.s)*(lerp(.06,.17,b.D(3))*b.L*sat(t*6))
    def side(b,fr,s,l,t):
        on=b.on;u=np.cross(on,[0,0,1.] if abs(on[2])<.8 else [1.,0,0]);u/=np.linalg.norm(u);v=np.cross(on,u)
        az=6.2831853*H(s+2);op=lerp(.4,.95,b.D(4))*(.7+.6*H(s+3));w=on*np.cos(op)+(u*np.cos(az)+v*np.sin(az))*np.sin(op);bk=lerp(-.1,.8,b.D(5))
        return fr+(w*t+(on-w)*(.5*bk*t*t))*l+b.jag(t,s)*(.17*l*sat(t*4))
    def arm(b,a,t):
        s=b.s+31.*(a+1);fr=lerp(lerp(.03,.35,b.D(6)),.88,H(s));l=b.L*lerp(.12,.55,b.D(7))*(.35+H(s+5))*(1-.5*fr);return b.side(b.main(fr),s,l,t)
    def counts(b): d=b.D(8),b.D(9),b.D(10);return int(2.99*d[0]**2),1+int(11.99*d[1]**1.5),int(28.99*d[2]**1.5)
    def lines(b):
        n=b.counts();yield 0,b.main
        for l in range(1,1+n[0]):
            s=b.s+31.*l+5.3;h=b.L;y=6.2831853*H(s+2);a=b.main(.05+.55*H(s+1));e=b.F+np.array([np.cos(y),np.sin(y),0])*(h*(.15+.45*H(s+5)))
            yield l,(lambda t,a=a,e=e,s=s:lerp(a,e,t)+b.jag(t,s)*(.16*np.linalg.norm(e-a)*sat(t*6)))
        for a in range(n[1]): yield 3+a,(lambda t,a=a:b.arm(a,t))
        for k in range(n[2]):
            s=b.s+31.*(15+k)+5.3;arm=min(int(H(s+13)*n[1]),n[1]-1);l=b.L*lerp(.03,.16,b.D(11))*(.3+1.1*H(s+5));fr=b.arm(arm,.15+.75*H(s+11))
            yield 15+k,(lambda t,fr=fr,s=s,l=l:b.side(fr,s,l,t))
rng=np.random.default_rng(3);W=300;HH=230;im=Image.new('RGB',(W*6,HH*5),(40,70,130));d=ImageDraw.Draw(im)
for q in range(30):
    r=rng.random(12);ox=(q%6)*W;oy=(q//6)*HH;far=4000+13000*r[0]
    if r[1]<.62: F=[0,far,-1500];ln=9000*r[2]**2;T=[(r[3]-.5)*ln,far+(r[4]-.5)*ln,5500+3500*r[5]]
    else:
        L=5000+8000*r[2];to=(1.57 if r[7]<.5 else -1.57)+(r[3]-.5)*1.7;dn=.65*r[4]**2;m=np.array([0,far,(.24+.24*r[5])*far]);w=np.array([np.sin(to)*np.cos(dn),np.cos(to)*np.cos(dn),-np.sin(dn)]);T=m-.5*L*w;F=m+.5*L*w
    b=B(T,F,100*r[6])
    for l,fn in b.lines():
        th=(1 if l==0 else .8)*1 if l<3 else (.32 if l>=15 else lerp(.35,.65,b.D(13)))
        P=[fn(t) for t in np.linspace(0,1,65)]
        # camera at 0 looking +y, pitched up 15 deg, 75 deg wide
        Q=[]
        for p in P:
            c,s=np.cos(.26),np.sin(.26);y=p[1]*c+p[2]*s;z=-p[1]*s+p[2]*c
            Q.append(None if y<50 else (ox+W/2+p[0]/y*W/1.53,oy+HH*.62-z/y*W/1.53))
        for i in range(64):
            if Q[i] and Q[i+1] and all(ox<=e[0]<ox+W and oy<=e[1]<oy+HH for e in Q[i:i+2]):
                g=int(255*min(1,.45+th*(1-.8*i/64 if l>=3 else 1)));d.line(Q[i]+Q[i+1],fill=(g,g,255),width=2 if l<3 else 1)
    d.rectangle([ox,oy,ox+W-1,oy+HH-1],outline=(20,30,60))
im.save(sys.argv[1])
