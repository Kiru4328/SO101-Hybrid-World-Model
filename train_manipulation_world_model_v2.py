"""Multi-step fine-tuning of the SO-101 pilot dynamics model (CPU only).
Run in the starter directory. Preserves the v1 checkpoint and dataset.
The already-viewed v1 test episodes are now a development comparison, not an independent test.
"""
import argparse
from pathlib import Path
import json
import numpy as np
import torch
from torch import nn
from train_manipulation_world_model import Dynamics

ROOT = Path(__file__).resolve().parent


def windows(ids, steps, episodes, horizon, stride):
    out = []
    for eid in episodes:
        ix = np.flatnonzero(ids == eid)
        ix = ix[np.argsort(steps[ix])]
        for j in range(0, len(ix)-horizon+1, stride):
            w = ix[j:j+horizon]
            if np.all(np.diff(steps[w]) == 1):
                out.append(w)
    if not out:
        raise ValueError(f'No complete windows for episodes {episodes}, horizon {horizon}')
    return np.stack(out)


class Rollout(nn.Module):
    def __init__(self, ck):
        super().__init__()
        self.net = Dynamics(ck['input_dim'], ck['state_dim'], ck['width'])
        self.net.load_state_dict(ck['model_state'])
        for key in ('input_mean','input_std','delta_mean','delta_std','active'):
            self.register_buffer(key, ck[key].detach().cpu())
        self.quat = list(map(int, ck['quaternion_starts']))

    def forward(self, s, a):
        x = (torch.cat((s,a),dim=-1)-self.input_mean)/self.input_std
        delta = (self.net(x)*self.delta_std+self.delta_mean)*self.active
        p = s+delta
        # Normalize free-joint quaternions without modifying tensors in-place.
        pieces=[]; start=0
        for q in sorted(self.quat):
            pieces.append(p[...,start:q])
            z=p[...,q:q+4]; norm=z.norm(dim=-1,keepdim=True)
            z=torch.where(norm>1e-7,z/norm.clamp_min(1e-7),s[...,q:q+4])
            pieces.append(z); start=q+4
        pieces.append(p[...,start:])
        return torch.cat(pieces,dim=-1)


def align(pred, truth, quat):
    pieces=[]; start=0
    for q in sorted(quat):
        pieces.append(truth[...,start:q])
        z=truth[...,q:q+4]
        pieces.append(torch.where((z*pred[...,q:q+4]).sum(-1,keepdim=True)<0,-z,z))
        start=q+4
    pieces.append(truth[...,start:])
    return torch.cat(pieces,dim=-1)


def run(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng=np.random.default_rng(args.seed)
    src=ROOT/args.dataset; out=ROOT/args.output
    if out.exists(): raise SystemExit(f'Output exists: {out}; specify a new --output directory.')
    ck=torch.load(ROOT/args.checkpoint,map_location='cpu',weights_only=True)
    meta=json.loads((src/'metadata.json').read_text(encoding='utf-8'))['interface']
    if meta != ck['interface']: raise ValueError('Dataset interface differs from checkpoint.')
    with np.load(src/'transitions.npz',allow_pickle=False) as f:
        s,a,y=[np.asarray(f[k],dtype=np.float32) for k in ('states','actions','next_states')]
        ids=f['episode_id']; steps=f['step_id']; phase=f['phase']
    if s.shape!=y.shape or s.shape[1]!=ck['state_dim'] or a.shape!=(len(s),6): raise ValueError('Unexpected shapes')
    if not all(np.isfinite(x).all() for x in (s,a,y)): raise ValueError('Nonfinite inputs')
    train,val,dev=ck['episode_split']
    if set(train)&set(val) or set(train)&set(dev) or set(val)&set(dev) or set(train+val+dev)!=set(np.unique(ids)):
        raise ValueError('Episode split mismatch')
    S,A,Y=map(torch.from_numpy,(s,a,y))
    red=int(ck['red_qpos_address']); joints=list(map(int,ck['robot_qpos_addresses']))
    base=Rollout(ck).eval(); model=Rollout(ck)
    opt=torch.optim.AdamW(model.parameters(),lr=0.0003,weight_decay=1e-5)
    # Physical-unit scales for trajectory losses. Velocity and quaternion terms also matter.
    scale=torch.maximum(ck['delta_std'].float()*3,torch.full((s.shape[1],),0.005))
    scale[red:red+3]=0.001  # 1 mm
    scale[joints]=0.01     # 0.57 degrees
    scale[meta['nq']:]=torch.maximum(scale[meta['nq']:],torch.full((meta['nv'],),0.03))
    active=ck['active'].float()
    def step_loss(p,t):
        t=align(p,t,model.quat)
        z=(p-t)/scale
        # Smooth L1 is less sensitive to rare large rollout errors than squared loss.
        e=torch.nn.functional.smooth_l1_loss(z,torch.zeros_like(z),reduction='none')
        return ((e*active).sum(-1)/active.sum().clamp_min(1)+e[:,red:red+3].mean(-1)+e[:,joints].mean(-1)).mean()
    def objective(net,w):
        p=S[w[:,0]]; terms=[]
        for k in range(w.shape[1]):
            p=net(p,A[w[:,k]])
            terms.append(step_loss(p,Y[w[:,k]]))
        return torch.stack(terms).mean()
    valwin=windows(ids,steps,val,15,5)
    def score(net):
        net.eval(); total=0.
        with torch.no_grad():
            for w in np.array_split(valwin,max(1,int(np.ceil(len(valwin)/128)))):
                total+=float(objective(net,w))*len(w)
        return total/len(valwin)
    def predict_windows(net,w):
        net.eval(); out=[]
        with torch.no_grad():
            for chunk in np.array_split(w,max(1,int(np.ceil(len(w)/256)))):
                p=S[chunk[:,0]]
                for k in range(chunk.shape[1]): p=net(p,A[chunk[:,k]])
                out.append(p.numpy())
        return np.concatenate(out)
    def metrics(p,t):
        return np.linalg.norm(p[:,red:red+3]-t[:,red:red+3],axis=1).mean()*1000, np.sqrt(np.mean((p[:,joints]-t[:,joints])**2))*180/np.pi
    def snapshot(): return {k:v.detach().clone() for k,v in model.net.state_dict().items()}
    initial=score(base)
    if not np.isfinite(initial): raise ValueError('Nonfinite initial validation score')
    best=initial; best_epoch=0; best_weights=snapshot(); history=[]
    print(f'Initial V1 validation rollout loss: {initial:.6f}',flush=True)
    for epoch in range(1,args.epochs+1):
        h=5 if epoch<=5 else 10 if epoch<=10 else 15
        w=windows(ids,steps,train,h,3)
        model.train(); total=0.
        for ix in np.array_split(rng.permutation(len(w)),max(1,int(np.ceil(len(w)/128)))):
            opt.zero_grad(set_to_none=True); loss=objective(model,w[ix])
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite training loss; original checkpoint preserved.')
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); total+=float(loss.detach())*len(ix)
        v=score(model); history.append([epoch,h,total/len(w),v])
        if np.isfinite(v) and v<best-1e-7: best=v; best_epoch=epoch; best_weights=snapshot()
        print(f'Epoch {epoch:02d}/{args.epochs} horizon={h:2d} train={total/len(w):.6f} val15={v:.6f}',flush=True)
        if epoch>=15 and epoch-best_epoch>=12: break
    model.net.load_state_dict(best_weights)
    lines=['SO-101 MULTI-STEP DYNAMICS V2 - DEVELOPMENT COMPARISON',
           f'Episode split (unchanged): {ck["episode_split"]}',f'V1 validation rollout loss: {initial:.6f}',
           f'Best validation rollout loss: {best:.6f}',f'Best epoch: {best_epoch} (0 means V1 retained)',
           'The previous test episodes have been viewed; they are a development comparison, NOT a fresh independent test.',
           'Metrics: red cube mean Euclidean position error (mm); robot joint angle RMSE (deg).',
           'Identical windows, recorded actions and initial states used for V1, V2 and persistence.']
    for label,episodes in [('validation',val),('development',dev)]:
        for h in (1,5,15,30):
            w=windows(ids,steps,episodes,h,1 if h==1 else 5)
            t=y[w[:,-1]]; b=s[w[:,0]]; p1=predict_windows(base,w); p2=predict_windows(model,w)
            moving=np.linalg.norm(t[:,red:red+3]-b[:,red:red+3],axis=1)>0.002
            stationary=np.linalg.norm(t[:,red:red+3]-b[:,red:red+3],axis=1)<0.0001
            for name,mask in [('all',np.ones(len(w),bool)),('red moved >2 mm',moving),('red moved <0.1 mm',stationary)]:
                if not mask.any(): continue
                m1,m2,mb=[metrics(p[mask],t[mask]) for p in (p1,p2,b)]
                lines.append(f'{label} | {h:2d} steps | {name} | n={mask.sum()} | V1 red={m1[0]:.4f} mm joint={m1[1]:.4f} deg | V2 red={m2[0]:.4f} mm joint={m2[1]:.4f} deg | persistence red={mb[0]:.4f} mm joint={mb[1]:.4f} deg')
    lines += ['No force or contact prediction. No action optimization tested.', 'Collect a fresh set of episodes before claiming generalization or integrating long-horizon MPC.']
    out.mkdir(parents=True)
    new=dict(ck); new.update(model_state=best_weights,best_epoch=best_epoch,training_version='v2_multistep',validation_rollout_loss=float(best))
    torch.save(new,out/'world_model.pt')
    np.savetxt(out/'loss_history.csv',np.asarray(history),delimiter=',',header='epoch,train_horizon,train_loss,validation_h15_loss',comments='')
    (out/'training_report_v2.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines),flush=True)
    print(f'Output: {out}',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',default='data/manipulation_pilot')
    p.add_argument('--checkpoint',default='checkpoints/manipulation_pilot_v1/world_model.pt')
    p.add_argument('--output',default='checkpoints/manipulation_pilot_v2')
    p.add_argument('--epochs',type=int,default=35)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--seed',type=int,default=42)
    args=p.parse_args()
    if args.epochs<1 or args.threads<1: p.error('epochs and threads must be positive')
    run(args)
