"""Independent plain-Python version of every controller in trust.py; counts choices that differ. Also checks the worlds."""
import json,sys
import numpy as np,torch
from taipumus import K,WORLDS,stack
from trust import ARMS,FRESH,life,mk,rollout
mu=np.array(json.load(open(sys.argv[1]+"/report.json"))["theta"]);g=np.random.default_rng(77);n,T=6,300
z,W=life(2000,g);sw=(z[:,1:]!=z[:,:-1]);mv=W[:,1:]!=W[:,:-1]
print("switch rate %.4f, visible world changes per trial %.5f (expected %.5f), share of time"%(sw.mean(),mv.mean(),2/3/250),np.round([(W==i).mean() for i in range(3)],3))
tp=mk(life(n,g,T),g);X,_,_=rollout(torch.as_tensor(mu[:1]),np.arange(len(ARMS)),stack([tp]),keep=True)
clip=lambda x,a,b:min(max(x,a),b)
for j,m in enumerate(ARMS):
    c=mu[0,j];ret=1/(1+np.exp(-c[0]));gp,gm,tm=np.exp(c[1:4]);hl=np.exp(clip(c[4],0,7));bad=0
    for l in range(n):
        s=np.zeros(K);F=np.zeros(K);w=0. if m=="latch" else c[5];fail=.3;prev=-1;age=99;h=0.
        for t in range(T):
            use=c[6+tp["W"][l,t]] if m=="told" else w
            a=int(np.argmax(s+use*F+tm*tp["gum"][l,t]));r=float((a==tp["z"][l,t])!=tp["flip"][l,t]);bad+=a!=X[0,j,l,t]
            if prev<0:age=99
            elif a!=prev:
                k=(a+1)%K if m=="scrambled" else a;h=F[k]-(F.sum()-F[k]-F[prev])/(K-2);age=0
            else:age+=1
            if m in("adaptive","scrambled"):
                old=w;w=c[5]+(w-c[5])*.5**(1/np.exp(clip(c[7],0,8)))
                if age<FRESH:w+=np.exp(c[6])*(r-1/(1+np.exp(-(c[8]+old*h))))*h
                w=clip(w,-10,10)
            prev=a;s*=ret;s[a]+=gp*r-gm*(1-r);speed=1.
            if m=="loosen":d=.5**(1/np.exp(clip(c[7],0,6)));fail=fail*d+(1-d)*(1-r);speed=np.exp(clip(c[6]*(fail-c[8]),-4,4))
            rho=.5**(speed/hl);F*=rho;F[a]+=1-rho
    print(f"{m:10} differing choices {bad} of {n*T}")
