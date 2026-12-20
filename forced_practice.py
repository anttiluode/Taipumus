"""Exploratory, added after the main result. Frozen 'home' controllers.
Someone else makes the system use operation 0 for N trials. It either works (world = 0) or fails (world = 5).
Then 25 trials of operation 1 under its own control, then everything fails for 12 trials: how often is 0 the first alternative?"""
import json,sys
import numpy as np,torch
from taipumus import ARMS,rollout,stack,tape,ci,K
r=json.load(open(sys.argv[1]+"/report.json"));mu=torch.as_tensor(np.array(r["theta"])[0]);S,n=mu.shape[0],1000;g=np.random.default_rng(3);out={}
for works in (True,False):
    for N in (0,25,100):
        q=np.random.default_rng([4,N,works]);z=np.r_[np.full(N,0 if works else 5),np.full(25,1)].astype(int)
        tp=stack([tape(np.tile(z,(n,1)),q) for _ in range(S)]);_,st=rollout(mu,np.arange(4),tp,keep=True,imposed=np.r_[np.zeros(N,int),np.full(25,-1)])
        same=stack([tape(np.full((n,12),1),q) for _ in range(S)]);X,_=rollout(mu,np.arange(4),same,force=False,state=st,keep=True);v=X!=1
        first=np.where(v.any(-1),np.take_along_axis(X,v.argmax(-1)[...,None],-1)[...,0],-1)
        out[f"{'works' if works else 'fails'}_{N}"]=c={m:ci((first[:,j]==0).astype(float),g) for j,m in enumerate(ARMS)}
        print("imposed practice",N,"works" if works else "fails",{m:np.round(x,3).tolist() for m,x in c.items()})
json.dump(out,open(sys.argv[1]+"/forced.json","w"),indent=1)
