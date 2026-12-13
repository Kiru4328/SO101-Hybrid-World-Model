"""Train an action-conditioned non-contact arm dynamics specialist (CPU).
V2 is preserved. This is not a full-state/contact model. Run beside V2 trainer.
"""
import argparse, json, csv
from pathlib import Path
import numpy as np
import torch
from torch import nn
from train_manipulation_world_model_v2 import Rollout
ROOT=Path(__file__).resolve().parent
NAMES=['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll']
DEG=180/np.pi

class ArmDynamics(nn.Module):
    """Predict next 5 joint positions and velocities from current q,v and absolute targets.
    The actuator target is a skip connection, not a ground-truth next position.
    """
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer('mean',torch.as_tensor(mean,dtype=torch.float32))
        self.register_buffer('std',torch.as_tensor(std,dtype=torch.float32))
        self.net=nn.Sequential(nn.Linear(15,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,10))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)
    def forward(self,qv,a):
        q,v=qv[...,:5],qv[...,5:]
        inp=torch.cat((q,v,a-q),dim=-1)
        r=self.net((inp-self.mean)/self.std)
        return torch.cat((a+0.005*r[...,:5],0.2*r[...,5:]),dim=-1)

    def rollout(self,s,a):
        out=[]
        for k in range(a.shape[1]):
            s=self(s,a[:,k]); out.append(s)
        return torch.stack(out,dim=1)


def run(args):
    torch.set_num_threads(args.threads); torch.manual_seed(args.seed)
    rng=np.random.default_rng(args.seed)
    src=Path(args.dataset); out=Path(args.output)
    if out.exists(): raise SystemExit(f'Output exists: {out}; choose another --output.')
    meta=json.loads((src/'metadata.json').read_text(encoding='utf-8'))
    spec=meta['interface']; ck=torch.load(args.v2,map_location='cpu',weights_only=True)
    if spec!=ck['interface'] or meta['horizon']!=5 or not np.isclose(spec['dt_seconds'],1/30): raise ValueError('Interface or horizon mismatch')
    if list(spec['action_names'][:5])!=NAMES: raise ValueError('Action order differs')
    joints={j['name']:j for j in spec['joint_order']}
    qi=[int(joints[n]['qpos_address']) for n in NAMES]
    vi=[int(spec['nq']+joints[n]['qvel_address']) for n in NAMES]
    if qi!=list(ck['robot_qpos_addresses'][:5]): raise ValueError('Position addresses differ')
    with np.load(src/'branches.npz',allow_pickle=False) as f:
        x,a,y,groups,labels=[f[k] for k in ('states','actions','next_states','group_id','candidate')]
    if x.shape!=y.shape or x.ndim!=3 or x.shape[1:]!=(5,spec['nq']+spec['nv']) or a.shape!=(len(x),5,6) or groups.shape!=(len(x),) or labels.shape!=(len(x),): raise ValueError('Unexpected dataset shapes')
    if not all(np.isfinite(z).all() for z in (x,y,a)) or not np.array_equal(x[:,1:],y[:,:-1]): raise ValueError('Invalid transitions')
    split=meta['split']; sets=[set(split[k]) for k in ('train','validation','test')]
    if any(not s for s in sets) or any(sets[i]&sets[j] for i in range(3) for j in range(i)) or set.union(*sets)!=set(groups.tolist()): raise ValueError('Invalid group split')
    bygroup={int(g):np.flatnonzero(groups==g) for g in np.unique(groups)}
    holds={}
    for g,ix in bygroup.items():
        h=ix[labels[ix]=='hold']
        if len(h)!=1 or not np.all(x[ix,0]==x[h[0],0]): raise ValueError(f'Group {g}: hold or initial state mismatch')
        holds[g]=int(h[0])
    tr=np.flatnonzero(np.isin(groups,split['train']))
    val=np.flatnonzero(np.isin(groups,split['validation']))
    test=np.flatnonzero(np.isin(groups,split['test']))
    X=torch.from_numpy(x[...,qi+vi].astype(np.float32)); A=torch.from_numpy(a[...,:5].astype(np.float32)); Y=torch.from_numpy(y[...,qi+vi].astype(np.float32))
    norm=torch.cat((X[tr,:,:5],X[tr,:,5:],A[tr]-X[tr,:,:5]),-1).reshape(-1,15)
    mean=norm.mean(0); std=torch.maximum(norm.std(0,unbiased=False),torch.tensor([.01]*5+[.05]*5+[.005]*5))
    model=ArmDynamics(mean,std)
    opt=torch.optim.AdamW(model.parameters(),lr=0.001,weight_decay=1e-5)
    def loss(ix):
        pred=model.rollout(X[ix,0],A[ix]); truth=Y[ix]
        # train at each horizon and explicitly penalize paired terminal action effects
        p=(pred[...,:5]-truth[...,:5])/0.005
        v=(pred[...,5:]-truth[...,5:])/0.2
        loc={int(j):i for i,j in enumerate(ix)}
        href=np.array([loc[holds[int(groups[j])]] for j in ix])
        pair=(p[:,-1]-p[href,-1])
        return p.square().mean()+0.2*v.square().mean()+pair.square().mean()
    def snapshot(): return {k:v.detach().clone() for k,v in model.state_dict().items()}
    def score():
        model.eval()
        with torch.no_grad(): return float(loss(val))
    best=score(); best_epoch=0; weights=snapshot(); hist=[]
    for ep in range(1,args.epochs+1):
        model.train(); gl=rng.permutation(split['train']); total=0.; count=0
        for start in range(0,len(gl),4):
            ix=np.concatenate([bygroup[int(g)] for g in gl[start:start+4]])
            opt.zero_grad(set_to_none=True); err=loss(ix)
            if not torch.isfinite(err): raise RuntimeError('Nonfinite loss')
            err.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); total+=float(err.detach())*len(ix); count+=len(ix)
        v=score(); hist.append((ep,total/count,v))
        if np.isfinite(v) and v<best-1e-8: best=v; best_epoch=ep; weights=snapshot()
        if ep==1 or ep%5==0: print(f'Epoch {ep:03d} | train={total/count:.6f} | validation={v:.6f}',flush=True)
        if ep-best_epoch>=20: break
    model.load_state_dict(weights); model.eval(); old=Rollout(ck).eval()
    def rmse(d): return float(np.sqrt(np.mean(d*d))*DEG)
    lines=['SO-101 V3 NON-CONTACT ARM DYNAMICS - BRANCH DEVELOPMENT',f'Groups: { {k:len(v) for k,v in split.items()} }',f'Branches train/validation/test: {len(tr)}/{len(val)}/{len(test)}',f'Parameters: {sum(p.numel() for p in model.parameters())}',f'Best epoch: {best_epoch}; validation loss: {best:.8f}', 'V3 predicts only five arm positions and velocities; V2 remains the separate full-state pilot.', 'Absolute command target is a position skip connection. Target-copy is a separate baseline.', 'Previously audited test groups are a held-out development comparison, not an untouched final benchmark.','']
    for name,ix in [('validation',val),('held-out development',test)]:
        with torch.inference_mode():
            pr=model.rollout(X[ix,0],A[ix]).numpy()[...,:5]
            state=torch.from_numpy(x[ix,0].astype(np.float32)); pp=[]
            for k in range(5):
                state=old(state,torch.from_numpy(a[ix,k].astype(np.float32))); pp.append(state[:,qi].numpy())
            p2=np.stack(pp,1)
        target=y[ix][...,qi]; direct=a[ix,:,:5]; hold=np.repeat(x[ix,0][:,None,qi],5,axis=1)
        if not all(np.isfinite(z).all() for z in (pr,p2,target,direct,hold)): raise ValueError('Nonfinite evaluation')
        loc={int(j):i for i,j in enumerate(ix)}
        ref=np.array([loc[holds[int(groups[j])]] for j in ix]); mask=np.arange(len(ix))!=ref
        truth=target[:,-1]; effect=(truth-truth[ref])[mask]
        pe={n:(z[:,-1]-z[ref,-1])[mask] for n,z in [('V2',p2),('V3',pr),('target-copy',direct)]}
        lines += [name.upper()]
        for k in (0,4):
            lines.append(f'{k+1}-step absolute joint RMSE (deg): V2={rmse(p2[:,k]-target[:,k]):.5f} | V3={rmse(pr[:,k]-target[:,k]):.5f} | target-copy={rmse(direct[:,k]-target[:,k]):.5f} | persistence={rmse(hold[:,k]-target[:,k]):.5f}')
        lines.append(f'Paired terminal effect RMSE (deg), pairs={len(effect)}: '+ ' | '.join(f'{n}={rmse(z-effect):.5f}' for n,z in pe.items())+f' | zero-effect={rmse(effect):.5f}')
        for j,n in enumerate(NAMES):
            sig=np.abs(effect[:,j])*DEG>0.05
            def sign(z): return f'{np.mean(np.sign(z[sig,j])==np.sign(effect[sig,j])):.3f}' if sig.any() else 'n/a'
            lines.append(f'{n}: meaningful pairs={sig.sum()} | sign agreement V2={sign(pe["V2"])} V3={sign(pe["V3"])} target-copy={sign(pe["target-copy"])}')
        lines.append('')
    lines+=['No contact, gripper, cube dynamics or MPC performance established.','Fresh candidate-ranking physics test required before MPC. If target-copy wins, report that and retain it as a strong conventional comparator.']
    out.mkdir(parents=True)
    torch.save(dict(version='v3_arm_specialist',model_state=weights,input_mean=mean,input_std=std,interface=spec,joint_names=NAMES,qpos_indices=qi,qvel_indices=vi,best_epoch=best_epoch,group_split=split),out/'arm_world_model.pt')
    with (out/'loss_history.csv').open('w',newline='') as f:
        wr=csv.writer(f); wr.writerow(['epoch','train_loss','validation_loss']); wr.writerows(hist)
    report='\n'.join(lines)+'\n'; (out/'training_report_v3.txt').write_text(report,encoding='utf-8'); print(report,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',default=str(ROOT/'data/action_branches_2029')); p.add_argument('--v2',default=str(ROOT/'checkpoints/manipulation_pilot_v2/world_model.pt'))
    p.add_argument('--output',default=str(ROOT/'checkpoints/action_world_model_v3')); p.add_argument('--epochs',type=int,default=100); p.add_argument('--threads',type=int,default=4); p.add_argument('--seed',type=int,default=2030)
    args=p.parse_args()
    if args.epochs<1 or args.threads<1: p.error('positive epochs and threads required')
    run(args)
