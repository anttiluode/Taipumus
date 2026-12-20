"""Exploratory, added after the main result. No retuning. Is trust learning wrong, or only slow? And how much is the starting value?
'frozen' is the adaptive controller with learning switched off, so its trust stays at the starting value."""
import json,sys
import numpy as np,torch
from taipumus import WORLDS,ci,stack,tape
from trust import ARMS,life,mk,rollout
mu=np.array(json.load(open(sys.argv[1]+"/report.json"))["theta"]);S,n=len(mu),600;g=np.random.default_rng(2);out={}
fr=mu[:,[2]].copy();fr[...,6]=-30;M=torch.as_tensor(np.concatenate([mu[:,[0,1,2,5]],fr],1));ar=np.array([0,1,2,5,2]);nm=["latch","fixed","adaptive","told","frozen"]
def score(key,tp,a,b):
    A,Q,_=rollout(M,ar,tp,keep=True);v=(A==tp["z"][:,None])[...,a:b].mean(-1);out[key]=r={"accuracy":{m:float(v[:,j].mean()) for j,m in enumerate(nm)},"adaptive-fixed":ci(v[:,2]-v[:,1],g),"adaptive-frozen":ci(v[:,2]-v[:,4],g),"told-fixed":ci(v[:,3]-v[:,1],g),"trust":float(Q[:,2,:,a:b].mean())}
    print(key,{m:round(100*x,1) for m,x in r["accuracy"].items()},{k:np.round(100*np.array(r[k]),2).tolist() for k in("adaptive-fixed","adaptive-frozen","told-fixed")},"trust",round(r["trust"],2),flush=True)
q=np.random.default_rng(50);score("changing lives",stack([mk(life(n,q),q) for _ in range(S)]),100,800)
for w in WORLDS:
    q=np.random.default_rng([51,WORLDS.index(w)]);score(f"unchanged {w}, trials 1200-1600",stack([mk(life(n,q,1600,[(w,1600)]),q) for _ in range(S)]),1200,1600)
q=np.random.default_rng(52);f=lambda z:{**tape(np.tile(z,(1000,1)),q),"W":np.ones((1000,len(z)),int)}
_,_,st=rollout(M,ar,stack([f(np.r_[np.full(50,5),np.full(20,1),np.full(20,2)]) for _ in range(S)]),keep=True,imposed=np.r_[np.full(50,3),np.full(40,-1)])
X,_,_=rollout(M,ar,stack([f(np.full(12,2)) for _ in range(S)]),keep=True,force=False,state=st);v=X!=2
fi=1.*(np.where(v.any(-1),np.take_along_axis(X,v.argmax(-1)[...,None],-1)[...,0],-1)==3);out["failed_practice"]=r={"tried_first":{m:float(fi[:,j].mean()) for j,m in enumerate(nm)},"adaptive-frozen":ci(fi[:,2]-fi[:,4],g),"frozen-fixed":ci(fi[:,4]-fi[:,1],g),"trust_at_probe":float(st[2][:,2].mean()),"trust_start":float(mu[:,2,5].mean())};print("failed practice",r)
json.dump(out,open(sys.argv[1]+"/why_small.json","w"),indent=1)
