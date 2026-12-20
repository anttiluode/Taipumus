"""Taipumus 2: a controller that learns, while living, how far to trust its own habits. See PREDICTIONS_2.md."""
import argparse,json,time
from pathlib import Path
import numpy as np,torch
from taipumus import K,HAZ,NOISE,HOME,DEV,WORLDS,stack,tape,ci
T=800;MOVE=1/250;FRESH=3
ARMS=("latch","fixed","adaptive","scrambled","loosen","told");N=9
#            ret  g+  g-  temp  half-life w0 | adaptive: log rate, log trust half-life, b | loosen: strength, log window, threshold | told: w per world
BASE=[1.6,-.2,-.2,-2.5,4.2];BSD=[.6,.4,.4,.7,.8]
MU0=np.array([BASE+x for x in ([0.,0,0,0],[1.,0,0,0],[1.,0.,5.,-.5],[1.,0.,5.,-.5],[1.,0.,2.5,.5],[0.,2.,0.,-1.])])
SD0=np.array([BSD+x for x in ([0,0,0,0],[1.5,0,0,0],[1.5,1.2,1.2,.8],[1.5,1.2,1.2,.8],[1.5,2.,.8,.3],[0.,1.5,1.5,1.5])])

def life(n,g,t=T,plan=None):
    """plan: [(world, trials)...] for scripted lives; otherwise the world is redrawn at hidden times. Returns operations and world index."""
    z=np.empty((n,t),np.int64);W=np.empty((n,t),np.int64);I=np.arange(n);last=-g.random((n,K));z[:,0]=g.integers(K,size=n);last[I,z[:,0]]=0
    pair=lambda:g.random((n,K)).argsort(1)[:,:2]
    at={};c=0
    for nm,l in plan or []:at[c]=WORLDS.index(nm);c+=l
    reg=g.integers(3,size=n) if plan is None else np.full(n,at[0]);home=pair();W[:,0]=reg
    for i in range(1,t):
        if plan is None:mv=g.random(n)<MOVE;new=g.integers(3,size=n)
        else:mv=np.full(n,i in at);new=np.full(n,at.get(i,0))
        reg=np.where(mv,new,reg);home=np.where(mv[:,None],pair(),home)
        c=z[:,i-1];u=(c+g.integers(1,K,size=n))%K
        h=home[I,g.integers(2,size=n)];h=np.where(h==c,np.where(home[:,0]==c,home[:,1],home[:,0]),h);uh=np.where(g.random(n)<HOME,h,u)
        q=last.copy();q[I,c]=1e9;ur=q.argsort(1)[I,g.integers(3,size=n)]
        u=np.choose(reg,[uh,u,ur]);z[:,i]=np.where(g.random(n)<HAZ,u,c);last[I,z[:,i]]=i;W[:,i]=reg
    return z,W

def mk(zW,g):t=tape(zW[0],g);t["W"]=zW[1];return t

@torch.no_grad()
def rollout(th,arm,tp,keep=False,force=None,state=None,imposed=None):
    f=lambda x:torch.as_tensor(x,device=DEV)
    z,flip,gum,W=f(tp["z"]),f(tp["flip"]),f(tp["gum"]),f(tp["W"]);G,P=th.shape[:2];n,t=z.shape[1:];th=th.to(DEV).float()[:,:,None,:,None];c=lambda i:th[:,:,:,i]
    arm=f(np.asarray(arm)).view(1,P,1,1);is_=lambda nm:arm==ARMS.index(nm);ad=is_("adaptive")|is_("scrambled");lo=is_("loosen");to=is_("told");la=is_("latch")
    ret=torch.sigmoid(c(0));gp,gm,temp=c(1).exp(),c(2).exp(),c(3).exp();hl=c(4).clamp(0,7).exp();w0=torch.where(la,0.,c(5));rate=torch.where(ad,c(6).exp(),0.);tr=.5**(1/c(7).clamp(0,8).exp());b=c(8)
    kap=torch.where(lo,c(6),0.);wr=.5**(1/c(7).clamp(0,6).exp());tw=torch.stack([c(6),c(7),c(8)],-1)[...,0,:] if True else None
    if state:s,F,w,m,prev,age,h=[x.clone() for x in state]
    else:
        s=torch.zeros(G,P,n,K,device=DEV);F=s.clone();w=w0.expand(G,P,n,1).clone();m=torch.full((G,P,n,1),.3,device=DEV);prev=torch.full((G,P,n,1),-1,device=DEV,dtype=torch.long);age=torch.full((G,P,n,1),99,device=DEV);h=torch.zeros(G,P,n,1,device=DEV)
    R=torch.zeros(G,P,device=DEV);A=[];Q=[]
    for i in range(t):
        wt=torch.where(to,tw.expand(G,P,n,3).gather(-1,W[:,None,:,i,None].expand(G,P,n,1)),w)
        a=(s+wt*F+temp*gum[:,None,:,i]).argmax(-1,keepdim=True)
        if imposed is not None and imposed[i]>=0:a=torch.full_like(a,int(imposed[i]))
        ok=a==z[:,None,:,i,None];r=((ok^flip[:,None,:,i,None]) if force is None else torch.full_like(ok,bool(force))).float();R+=r.mean((-1,-2))
        # how habitual was this fresh choice, compared with the other candidates (not the one just left)?
        new=(a!=prev);q=torch.where(is_("scrambled"),(a+1)%K,a);S=F.sum(-1,keepdim=True);left=torch.where(prev>=0,F.gather(-1,prev.clamp(min=0)),0.);own=F.gather(-1,q)
        h=torch.where(new,own-(S-own-left)/(K-2),h);age=torch.where(new,0,age+1);first=prev<0
        e=r-torch.sigmoid(b+w*h);w=torch.where(ad,(w0+(w-w0)*tr+rate*e*h*((age<FRESH)&~first)).clamp(-10,10),w);age=torch.where(first,99,age);prev=a
        s=(s*ret).scatter_add(-1,a,r*gp-(1-r)*gm)
        m=m*wr+(1-wr)*(1-r);rho=.5**((1/hl)*torch.where(lo,(kap*(m-c(8))).clamp(-4,4).exp(),1.))
        F=(F*rho).scatter_add(-1,a,(1-rho).expand_as(a) if rho.shape[2]==1 else 1-rho)
        if keep:A.append(a[...,0].to(torch.int8));Q.append(wt.expand(G,P,n,1)[...,0].half())
    return (torch.stack(A,-1).cpu().numpy().astype(int),torch.stack(Q,-1).float().cpu().numpy(),(s,F,w,m,prev,age,h)) if keep else (R/t).cpu().numpy()

def train(S,gens,pop,lives,elite=8):
    A=len(ARMS);mu=np.tile(MU0,(S,1,1));sd=np.tile(SD0,(S,1,1));gs=[np.random.default_rng([21,s]) for s in range(S)];arm=np.repeat(np.arange(A),pop)
    for _ in range(gens):
        th=mu[:,:,None]+sd[:,:,None]*np.stack([q.normal(size=(1,pop,N)) for q in gs])
        R=rollout(torch.as_tensor(th.reshape(S,A*pop,N)),arm,stack([mk(life(lives,q),q) for q in gs])).reshape(S,A,pop)
        E=np.take_along_axis(th,(-R).argsort(-1)[...,:elite,None],2);mu=.4*mu+.6*E.mean(2);sd=np.where(SD0>0,np.maximum(.4*sd+.6*E.std(2),.04),0)
    return mu

def main(a):
    t0=time.time();mu=train(a.seeds,a.gens,a.pop,a.lives);S=a.seeds;M=torch.as_tensor(mu);ar=np.arange(len(ARMS));g=np.random.default_rng(1);print(f"trained {time.time()-t0:.0f}s",flush=True)
    for j,m in enumerate(ARMS):print(f"{m:10}",np.round(mu[:,j].mean(0),2).tolist())
    rep={"settings":vars(a),"theta":mu.tolist(),"scores":{},"trust":{}}
    def go(nm,tp,windows):
        A,Q,_=rollout(M,ar,tp,keep=True);ok=A==tp["z"][:,None];rep["scores"][nm]={}
        for w,(x,y) in windows.items():
            v=ok[...,x:y].mean(-1);rep["scores"][nm][w]=r={"accuracy":{m:float(v[:,j].mean()) for j,m in enumerate(ARMS)},"minus_fixed":{m:ci(v[:,j]-v[:,1],g) for j,m in enumerate(ARMS) if j!=1}}
            print(f"{nm} [{w}]",{k:round(100*q,1) for k,q in r["accuracy"].items()},"| minus fixed",{k:np.round(100*np.array(q),2).tolist() for k,q in r["minus_fixed"].items()},flush=True)
        return ok,Q
    q=np.random.default_rng(31);tp=stack([mk(life(a.eval,q),q) for _ in range(S)]);ok,_=go("changing",tp,{"all":(100,T)})
    for i,w in enumerate(WORLDS):
        c=tp["W"][:,None]==i;rep["scores"]["changing"]["while_"+w]={m:float(ok[:,j][c[:,0]].mean()) for j,m in enumerate(ARMS)};print("   while",w,{k:round(100*v,1) for k,v in rep["scores"]["changing"]["while_"+w].items()})
    import glob
    old=json.load(open(a.first+"/report.json"))["theta"][0]
    for w in WORLDS:
        q=np.random.default_rng([32,WORLDS.index(w)]);tp=stack([mk(life(a.eval,q,400,[(w,400)]),q) for _ in range(S)]);ok,Q=go("pure_"+w,tp,{"100-400":(100,400)})
        x=Q[:,2,:,300:].mean(-1);rep["trust"][w]={"mean":float(x.mean()),"per_seed":x.mean(1).tolist(),"share_positive":float((x>0).mean())};print("   adaptive trust, last 100:",{k:np.round(v,2).tolist() for k,v in rep["trust"][w].items()},flush=True)
        if w=="home":
            from taipumus import rollout as ro1
            X,_=ro1(torch.as_tensor(np.array(old)[:S,[1]]),np.array([1]),tp,keep=True);sp=(X[:,0]==tp["z"])[...,100:].mean(-1);v=ok[:,2,:,100:].mean(-1);rep["specialist_home"]={"accuracy":float(sp.mean()),"adaptive_minus_specialist":ci(v-sp,g)};print("   home specialist",rep["specialist_home"])
    for w in WORLDS:
        q=np.random.default_rng([33,WORLDS.index(w)]);tp=stack([mk(life(a.eval,q,800,[("home",400),(w,400)]),q) for _ in range(S)]);_,Q=go("move_home_to_"+w,tp,{"0-100 after":(400,500),"100-400 after":(500,800)})
        rep["trust"]["move_"+w]=[float(Q[:,2,:,k:k+50].mean()) for k in range(0,800,50)];print("   trust every 50:",np.round(rep["trust"]["move_"+w],2).tolist(),flush=True)
    q=np.random.default_rng(34);z=np.r_[np.full(50,5),np.full(20,1),np.full(20,2)];n=a.eval;f=lambda z:{**tape(np.tile(z,(n,1)),q),"W":np.ones((n,len(z)),int)}
    _,_,st=rollout(M,ar,stack([f(z) for _ in range(S)]),keep=True,imposed=np.r_[np.full(50,3),np.full(40,-1)]);X,_,_=rollout(M,ar,stack([f(np.full(12,2)) for _ in range(S)]),keep=True,force=False,state=st)
    v=X!=2;fi=np.where(v.any(-1),np.take_along_axis(X,v.argmax(-1)[...,None],-1)[...,0],-1)==3;rep["failed_practice"]={m:float(fi[:,j].mean()) for j,m in enumerate(ARMS)};rep["failed_practice_minus"]={"fixed-latch":ci(fi[:,1]*1.-fi[:,0],g),"adaptive-fixed":ci(fi[:,2]*1.-fi[:,1],g)};print("failed habit tried first",rep["failed_practice"],rep["failed_practice_minus"])
    o=Path("runs")/(time.strftime("%Y%m%d-%H%M%S")+"_trust");o.mkdir(parents=True);(o/"report.json").write_text(json.dumps(rep,indent=1));print("Saved",o,f"{time.time()-t0:.0f}s")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--first",default="runs/20261220-163147")
    for k,v in (("seeds",5),("gens",45),("pop",48),("lives",128),("eval",1000)):p.add_argument("--"+k,type=int,default=v)
    main(p.parse_args())
