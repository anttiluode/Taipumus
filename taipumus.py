"""Taipumus: can a controller learn how readily to return to an operation it has used before?

 active state  s_k : what am I doing now        s <- ret*s ; chosen op += g_plus on success, -= g_minus on failure
 trace         f_k : how practised is it         f <- rho*f + (1-rho)*use   (silent: it only biases the next competition)
 choice            : argmax( s + w*f + temp*gumbel )
Six numbers per controller, tuned by the cross-entropy method on OBSERVED noisy success only.
The 'body' is abstract: the right operation always succeeds before the noise. No language model is involved here."""
import argparse,itertools,json,time
from pathlib import Path
import numpy as np,torch
K=6;HAZ=.04;NOISE=.18;T=400;HOME=.85
WORLDS=("home","uniform","rotate");ARMS=("latch","use","success","scrambled")
DEV="cuda" if torch.cuda.is_available() else "cpu"
MU0=np.array([2.4,-.7,-.7,-1.2,3.9,0.]);SD0=np.array([1.,.7,.7,1.,1.,3.])   # ret, g+, g-, temp, half-life, w

def world(kind,n,g,t=T):
    z=np.empty((n,t),np.int64);I=np.arange(n);perm=g.random((n,K)).argsort(1);home=perm[:,:2]
    z[:,0]=g.integers(K,size=n);last=-g.random((n,K));last[I,z[:,0]]=0
    for i in range(1,t):
        c=z[:,i-1];u=(c+g.integers(1,K,size=n))%K
        if kind=="home":
            h=home[I,g.integers(2,size=n)];h=np.where(h==c,np.where(home[:,0]==c,home[:,1],home[:,0]),h);u=np.where(g.random(n)<HOME,h,u)
        elif kind=="rotate":
            q=last.copy();q[I,c]=1e9;u=q.argsort(1)[I,g.integers(3,size=n)]
        z[:,i]=np.where(g.random(n)<HAZ,u,c);last[I,z[:,i]]=i
    return z,home

def tape(z,g):
    n,t=z.shape;return dict(z=z,flip=g.random((n,t))<NOISE,gum=g.gumbel(size=(n,t,K)).astype(np.float32))

def decode(th):
    return dict(ret=torch.sigmoid(th[...,0]),gp=th[...,1].exp(),gm=th[...,2].exp(),temp=th[...,3].exp(),rho=.5**(1/th[...,4].clamp(0,7).exp()),w=th[...,5])

@torch.no_grad()
def rollout(th,arm,tp,force=None,state=None,keep=False,imposed=None):
    """th [G,P,6]; arm [P] index; tp arrays [G,N,T..]. Returns right-choice [G,P,N,T] (bool) or means."""
    f32=lambda x:torch.as_tensor(x,device=DEV)
    z,flip,gum=f32(tp["z"]),f32(tp["flip"]),f32(tp["gum"]);G,P=th.shape[:2];N,t=z.shape[1:]
    p={k:v[...,None,None].float() for k,v in decode(th.to(DEV)).items()};arm=f32(np.asarray(arm)).view(1,P,1,1)
    s,f=state if state else (torch.zeros(G,P,N,K,device=DEV),torch.zeros(G,P,N,K,device=DEV));w=p["w"]*(arm!=0)
    R=torch.zeros(G,P,device=DEV);acts=[]
    for i in range(t):
        a=(s+w*f+p["temp"]*gum[:,None,:,i]).argmax(-1,keepdim=True)
        if imposed is not None and imposed[i]>=0:a=torch.full_like(a,int(imposed[i]))   # practice chosen by someone else
        ok=a[...,0]==z[:,None,:,i]
        r=(ok^flip[:,None,:,i]) if force is None else torch.full_like(ok,bool(force))
        R+=r.float().mean(-1);r=r[...,None].float()
        s=(s*p["ret"]).scatter_add(-1,a,(r*p["gp"]-(1-r)*p["gm"]).expand_as(a))
        b=torch.where(arm==3,(a+1)%K,a);inc=torch.where(arm==2,r,torch.ones_like(r))
        f=(f*p["rho"]).scatter_add(-1,b,((1-p["rho"])*inc).expand_as(b))
        if keep:acts.append(a[...,0].to(torch.int8))
    return (torch.stack(acts,-1).cpu().numpy().astype(int),(s,f)) if keep else (R/t).cpu().numpy()

def stack(L):return {k:np.stack([x[k] for x in L]) for k in L[0]}

def train(seeds,gens,pop,lives,elite=8):
    grp=list(itertools.product(WORLDS,range(seeds)));A=len(ARMS);mu=np.tile(MU0,(len(grp),A,1));sd=np.tile(SD0,(len(grp),A,1))
    gs=[np.random.default_rng([7,WORLDS.index(w),s]) for w,s in grp];arm=np.repeat(np.arange(A),pop)
    for g in range(gens):
        th=mu[:,:,None]+sd[:,:,None]*np.stack([q.normal(size=(1,pop,6)) for q in gs])   # common random numbers across arms
        R=rollout(torch.as_tensor(th.reshape(len(grp),A*pop,6)),arm,stack([tape(world(w,lives,q)[0],q) for (w,_),q in zip(grp,gs)])).reshape(len(grp),A,pop)
        E=np.take_along_axis(th,(-R).argsort(-1)[...,:elite,None],2);mu=.3*mu+.7*E.mean(2);sd=np.maximum(.3*sd+.7*E.std(2),.04)
    return mu.reshape(len(WORLDS),seeds,A,6)

def bayes(tp,home_known_structure):
    """Greedy filter that KNOWS hazard and noise. Structured version also infers the two favourites of this life."""
    z,flip,gum=tp["z"],tp["flip"],tp["gum"];n,t=z.shape;pairs=list(itertools.combinations(range(K),2)) if home_known_structure else [None];M=[]
    for h in pairs:
        U=(1-np.eye(K))/(K-1);Q=U
        if h:
            H=np.zeros((K,K))
            for c in range(K):
                o=[x for x in h if x!=c];H[c,o]=1/len(o)
            Q=HOME*H+(1-HOME)*U
        M.append((1-HAZ)*np.eye(K)+HAZ*Q)
    M=np.stack(M);b=np.full((n,len(pairs),K),1/(len(pairs)*K));out=np.empty((n,t),int);I=np.arange(n)
    for i in range(t):
        a=(b.sum(1)+1e-9*gum[:,i]).argmax(1);out[:,i]=a;r=(a==z[:,i])^flip[:,i]
        l=np.where(r[:,None],NOISE,1-NOISE)*np.ones((1,K));l[I,a]=np.where(r,1-NOISE,NOISE)
        b=b*l[:,None];b=np.einsum("nhk,hkj->nhj",b,M);b/=b.sum((1,2),keepdims=True)
    return out

def ci(d,g,B=2000):
    """d [seeds, lives] paired differences: resample training seeds, then lives."""
    S,n=d.shape;m=[d[s][g.integers(n,size=n)].mean() for s in g.integers(S,size=(B,S)).ravel()];m=np.array(m).reshape(B,S).mean(1)
    return [float(d.mean()),*map(float,np.quantile(m,[.025,.975]))]

def main(a):
    t0=time.time();out=Path("runs")/time.strftime("%Y%m%d-%H%M%S");mu=train(a.seeds,a.gens,a.pop,a.lives);print(f"trained {time.time()-t0:.0f}s on {DEV}",flush=True)
    S=a.seeds;rep={"settings":vars(a),"K":K,"hazard":HAZ,"noise":NOISE,"T":T,"home":HOME,"params":{},"matched":{},"cross":{}}
    for i,w in enumerate(WORLDS):
        rep["params"][w]={}
        for j,m in enumerate(ARMS):
            d=decode(torch.as_tensor(mu[i,:,j]));e={k:v.tolist() for k,v in d.items()};e["half_life"]=np.exp(np.clip(mu[i,:,j,4],0,7)).tolist();rep["params"][w][m]=e
            if m!="latch":print(f"{w:8}{m:10} trace weight {np.round(e['w'],2)} half-life {np.round(e['half_life'],0)}")
    ev=100;g=np.random.default_rng(1)
    for i,w in enumerate(WORLDS):   # tested world
        q=np.random.default_rng([99,i]);L=[];H=[]
        for _ in range(S):zz,h=world(w,a.eval,q);L.append(tape(zz,q));H.append(h)
        tp=stack(L);z=tp["z"][:,None];A,_=rollout(torch.as_tensor(mu[i]),np.arange(4),tp,keep=True);ok=A==z
        B={"bayes":np.stack([bayes(x,False) for x in L])}
        if w=="home":B["bayes_structured"]=np.stack([bayes(x,True) for x in L])
        acc={m:ok[:,j,:,ev:].mean(-1) for j,m in enumerate(ARMS)};acc.update({k:(v==tp["z"])[:,:,ev:].mean(-1) for k,v in B.items()})
        sw=np.zeros(tp["z"].shape,bool);sw[:,:,1:]=tp["z"][:,:,1:]!=tp["z"][:,:,:-1];prev=np.zeros_like(ok);prev[...,1:]=ok[...,:-1]
        r=rep["matched"][w]={"accuracy":{k:float(v.mean()) for k,v in acc.items()},"minus_latch":{k:ci(v-acc["latch"],g) for k,v in acc.items() if k!="latch"},"success_minus_use":ci(acc["success"]-acc["use"],g)}
        stay=(~sw[:,None])&prev;stay[...,:ev]=False;r["drops_right_op"]={m:float((~ok[:,j])[stay[:,j]].mean()) for j,m in enumerate(ARMS)}
        if w=="home":
            hm=np.stack(H);isH=(tp["z"][...,None]==hm[:,:,None]).any(-1)
            win=np.lib.stride_tricks.sliding_window_view(ok,15,axis=-1);e=sw[:,:,ev:T-14]
            r["wrong_in_15_after_switch"]={k:{m:float((15-win[:,j][:,:,ev:][e&c[:,:,ev:T-14]].sum(-1)).mean()) for j,m in enumerate(ARMS)} for k,c in (("to_favourite",isH),("to_other",~isH))}
        print(w,{k:round(v,3) for k,v in r["accuracy"].items()});print("   minus latch, points",{k:np.round(100*np.array(v),2).tolist() for k,v in r["minus_latch"].items()},flush=True)
        print("   ",{k:v for k,v in r.items() if k in("drops_right_op","wrong_in_15_after_switch")})
        for k,src in enumerate(WORLDS):
            if src!=w:
                X,_=rollout(torch.as_tensor(mu[k][:,[1]]),np.array([1]),tp,keep=True);y=(X[:,0]==tp["z"])[:,:,ev:].mean(-1);rep["cross"][f"use trained in {src}, tested in {w}"]=c=ci(y-acc["latch"],g);print("    use trained in",src,"minus native latch",np.round(100*np.array(c),2).tolist())
    # ---- savings: practise op 0, then 1 and 2, then either op 0 returns or never-used op 4 appears
    def script(blocks,n,q):return tape(np.tile(np.concatenate([np.full(l,k) for k,l in blocks if l]),(n,1)),q)
    def returns(blocks,target,salt):
        q=np.random.default_rng([5,salt]);tp=stack([script(blocks+[(target,30)],a.eval,q) for _ in range(S)]);X,_=rollout(torch.as_tensor(mu[0]),np.arange(4),tp,keep=True)
        return (X[...,-30:]!=target).sum(-1)       # wrong trials out of 30 [S,arm,lives]
    rep["savings_practice"]={};rep["savings_gap"]={}
    for nm,key,vals,mk in (("practice","savings_practice",(5,10,25,50,100,200),lambda v:[(0,v),(1,25),(2,25)]),("gap","savings_gap",(25,50,100,200,400),lambda v:[(0,100),(1,v//2),(2,v-v//2)])):
        for v in vals:
            o,n_=returns(mk(v),0,v),returns(mk(v),4,v);rep[key][v]={m:{"old":float(o[:,j].mean()),"new":float(n_[:,j].mean()),"saved":ci((n_-o)[:,j].astype(float),g)} for j,m in enumerate(ARMS)}
            print("saved wrong trials",nm,v,{m:np.round(rep[key][v][m]["saved"],2).tolist() for m in ARMS},flush=True)
    # ---- individuality: same weights, two lives, then identical evidence (everything fails); swap traces or active state
    q=np.random.default_rng(8);one=stack([tape(np.tile(np.r_[np.tile(np.repeat([0,1],25),4),np.full(25,4)],(a.eval,1)),q) for _ in range(S)]);two={**one,"z":np.where(one["z"]<2,one["z"]+2,4)}
    st=[rollout(torch.as_tensor(mu[0]),np.arange(4),x,keep=True) for x in (one,two)];same=stack([tape(np.full((a.eval,12),4),q) for _ in range(S)]);rep["individuality"]={}
    for nm,(s0,f0) in {"own":(0,0),"trace_swapped":(0,1),"active_swapped":(1,0)}.items():
        X,_=rollout(torch.as_tensor(mu[0]),np.arange(4),same,force=False,state=(st[s0][1][0],st[f0][1][1]),keep=True);v=X!=4;first=np.where(v.any(-1),np.take_along_axis(X,v.argmax(-1)[...,None],-1)[...,0],-1)
        rep["individuality"][nm]={m:{"life1_ops":float(np.isin(first[:,j],(0,1)).mean()),"life2_ops":float(np.isin(first[:,j],(2,3)).mean()),"never_left":float((first[:,j]<0).mean())} for j,m in enumerate(ARMS)}
        print("individual 1,",nm,{m:{k:round(x,3) for k,x in rep["individuality"][nm][m].items()} for m in ("latch","use","success")},flush=True)
    rep["theta"]=mu.tolist();out.mkdir(parents=True);(out/"report.json").write_text(json.dumps(rep,indent=1));print("Saved",out,f"{time.time()-t0:.0f}s")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    for k,v in (("seeds",5),("gens",40),("pop",48),("lives",128),("eval",1000)):p.add_argument("--"+k,type=int,default=v)
    main(p.parse_args())
