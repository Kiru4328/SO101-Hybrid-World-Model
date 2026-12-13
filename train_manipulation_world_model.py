"""CPU-only SO-101 numerical dynamics pilot. Run beside collect_manipulation_data.py.
No changes to the simulation or source dataset. Outputs a new checkpoint and report.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
JOINTS = ['shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper']

class Dynamics(nn.Module):
    def __init__(self, input_dim, state_dim, width=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, state_dim))
    def forward(self, x):
        return self.net(x)

def run(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    src = ROOT / args.dataset
    out = ROOT / args.output
    if out.exists():
        raise SystemExit(f'Output already exists: {out}. Use --output with a new directory.')
    meta = json.loads((src / 'metadata.json').read_text(encoding='utf-8'))['interface']
    with np.load(src / 'transitions.npz', allow_pickle=False) as f:
        data = {k:f[k] for k in ('states','actions','next_states','red_xyz','next_red_xyz','phase','episode_id','step_id','episode_success')}
    s, a, y = (data[k].astype(np.float32) for k in ('states','actions','next_states'))
    ids, steps = data['episode_id'], data['step_id']
    if s.ndim != 2 or s.shape != y.shape or s.shape[1] != meta['state_dim'] or a.shape != (len(s),6):
        raise ValueError('Unexpected dataset dimensions')
    if not all(np.isfinite(v).all() for v in (s,a,y)):
        raise ValueError('Non-finite data')
    nq, nv = meta['nq'], meta['nv']
    if nq + nv != s.shape[1] or not np.isclose(meta['dt_seconds'],1/30):
        raise ValueError('Unexpected state layout or control period')
    joints = {j['name']:j for j in meta['joint_order']}
    # Identify red free joint by matching stored world positions, not a guessed name.
    free = [j for j in meta['joint_order'] if j['type']==0]
    matching = [j for j in free if np.allclose(s[:,j['qpos_address']:j['qpos_address']+3],data['red_xyz'],atol=1e-6) and np.allclose(y[:,j['qpos_address']:j['qpos_address']+3],data['next_red_xyz'],atol=1e-6)]
    if len(matching)!=1:
        raise ValueError('Could not uniquely identify red cube coordinates in raw state')
    red = matching[0]['qpos_address']
    robot_q = [joints[n]['qpos_address'] for n in JOINTS]
    quat = [j['qpos_address']+3 for j in free]
    # Align quaternion signs between each input and target for residual training.
    for q in quat:
        flip = (s[:,q:q+4]*y[:,q:q+4]).sum(1)<0
        y[flip,q:q+4] *= -1
    success = data['episode_success'].astype(bool)
    unique = np.unique(ids)
    splits = [[],[],[]]
    for label in (True,False):
        ep = np.array([i for i in unique if np.all(success[ids==i]==label)])
        if len(ep)<3:
            raise ValueError('Need at least three episodes of each outcome for stratified split')
        rng.shuffle(ep)
        n_hold = max(1,int(len(ep)*0.2))
        splits[0].extend(ep[2*n_hold:].tolist()); splits[1].extend(ep[:n_hold].tolist()); splits[2].extend(ep[n_hold:2*n_hold].tolist())
    if sum(map(len,splits)) != len(unique):
        raise ValueError('Episode success labels are inconsistent')
    splits = [sorted(map(int,x)) for x in splits]
    tr,va,te = [np.flatnonzero(np.isin(ids,x)) for x in splits]
    # Standardize inputs and state changes using only training episodes.
    x = np.concatenate((s,a),axis=1)
    delta = y-s
    xm = x[tr].mean(0); xs = np.maximum(x[tr].std(0),1e-4)
    dm = delta[tr].mean(0); ds = np.maximum(delta[tr].std(0),1e-4)
    # Freeze unobserved state changes rather than invent motion for stationary objects.
    active = np.max(np.abs(delta[tr]),axis=0)>1e-7
    model = Dynamics(x.shape[1],s.shape[1])
    opt = torch.optim.AdamW(model.parameters(),lr=0.001,weight_decay=1e-5)
    xx = torch.from_numpy((x-xm)/xs)
    dd = torch.from_numpy((delta-dm)/ds)
    mask = torch.from_numpy(active.astype(np.float32))
    def loss(pred,target):
        return (((pred-target)**2)*mask).sum(-1).mean()/mask.sum().clamp_min(1)
    def evaluate(ind):
        model.eval()
        with torch.no_grad(): return float(loss(model(xx[ind]),dd[ind]))
    out.mkdir(parents=True)
    best = float('inf'); best_epoch = 0; best_weights = None; history=[]
    print(f'Train/validation/test episodes: {splits}; transitions: {len(tr)}/{len(va)}/{len(te)}',flush=True)
    for epoch in range(1,args.epochs+1):
        model.train(); total=0.
        for batch in np.array_split(rng.permutation(tr),max(1,int(np.ceil(len(tr)/256)))):
            opt.zero_grad(set_to_none=True)
            err = loss(model(xx[batch]),dd[batch]); err.backward()
            nn.utils.clip_grad_norm_(model.parameters(),5.)
            opt.step(); total+=float(err.detach())*len(batch)
        v = evaluate(va); history.append([epoch,total/len(tr),v])
        if v<best-1e-7:
            best=v; best_epoch=epoch; best_weights={k:t.detach().clone() for k,t in model.state_dict().items()}
        if epoch==1 or epoch%10==0 or epoch==args.epochs:
            print(f'Epoch {epoch:03d}/{args.epochs} train={total/len(tr):.6f} validation={v:.6f}',flush=True)
        if epoch-best_epoch>=20: break
    if best_weights is None: raise RuntimeError('Training failed to produce finite validation loss')
    model.load_state_dict(best_weights); model.eval()
    def predict(state,action):
        z=np.concatenate((state,action),axis=1)
        with torch.no_grad(): change=model(torch.from_numpy(((z-xm)/xs).astype(np.float32))).numpy()*ds+dm
        change[:,~active]=0
        pred=state+change
        for q in quat:
            v=pred[:,q:q+4]; norm=np.linalg.norm(v,axis=1,keepdims=True)
            pred[:,q:q+4]=np.where(norm>1e-8,v/np.maximum(norm,1e-8),state[:,q:q+4])
        return pred
    def metrics(pred,truth):
        return (float(np.linalg.norm(pred[:,red:red+3]-truth[:,red:red+3],axis=1).mean()*1000),
                float(np.sqrt(np.mean((pred[:,robot_q]-truth[:,robot_q])**2))*180/np.pi))
    lines=['SO-101 LEARNED DYNAMICS MODEL - PILOT',f'Transitions: {len(s)}',f'Input/output dimensions: {x.shape[1]} -> {s.shape[1]}',
           f'Train/validation/test episode IDs: {splits}',f'Train/validation/test transitions: {len(tr)}/{len(va)}/{len(te)}',
           f'Train/validation/test successful episodes: {[sum(bool(success[np.flatnonzero(ids==i)[0]]) for i in sp) for sp in splits]}',
           f'Parameters: {sum(p.numel() for p in model.parameters())}',f'Best epoch: {best_epoch}',f'Best normalized validation delta MSE: {best:.6f}',f'Test normalized delta MSE: {evaluate(te):.6f}',
           'Metrics: red cube position mean Euclidean error (mm); robot joint RMSE (deg).',
           'Persistence baseline holds the initial state unchanged. Recorded actions supplied to model, not selected by it.']
    def report(name,pred,truth,base):
        m=metrics(pred,truth); b=metrics(base,truth)
        lines.append(f'{name} | n={len(truth)} | model red={m[0]:.4f} mm, joint={m[1]:.4f} deg | persistence red={b[0]:.4f} mm, joint={b[1]:.4f} deg')
    pred=predict(s[te],a[te]); report('Held-out one-step',pred,y[te],s[te])
    for phase in sorted(np.unique(data['phase'][te])):
        k=data['phase'][te]==phase
        report(f'One-step phase {phase}',pred[k],y[te][k],s[te][k])
    # Roll out using logged controls only; never cross episode boundaries or missing steps.
    for h in (5,15,30):
        starts=[]
        for eid in splits[2]:
            idx=np.flatnonzero(ids==eid); idx=idx[np.argsort(steps[idx])]
            for j in range(0,len(idx)-h+1,5):
                window=idx[j:j+h]
                if np.all(np.diff(steps[window])==1) and np.all(np.diff(window)==1): starts.append(window[0])
        st=np.asarray(starts,dtype=int)
        if not len(st): continue
        p=s[st].copy()
        for k in range(h): p=predict(p,a[st+k])
        if not np.isfinite(p).all():
            lines.append(f'Rollout {h}: NONFINITE prediction, model not validated for planning'); continue
        report(f'Open-loop {h} steps ({h/30:.3f} s)',p,y[st+h-1],s[st])
        moving=np.linalg.norm(y[st+h-1,red:red+3]-s[st,red:red+3],axis=1)>0.002
        if moving.any(): report(f'Open-loop {h} steps, red moved >2 mm',p[moving],y[st[moving]+h-1],s[st[moving]])
    lines += ['No task success or MPC performance is established by this evaluation.',
              'Small pilot, limited perturbations and only two held-out test episodes for the original dataset.',
              'Force/contact outcomes are not predicted by this first model; no camera or video input.']
    # Use tensors and built-in containers for portable checkpoint loading.
    torch.save(dict(model_state=model.state_dict(),input_dim=x.shape[1],state_dim=s.shape[1],width=128,
                    input_mean=torch.tensor(xm),input_std=torch.tensor(xs),delta_mean=torch.tensor(dm),delta_std=torch.tensor(ds),
                    active=torch.tensor(active),quaternion_starts=quat,red_qpos_address=red,robot_qpos_addresses=robot_q,
                    interface=meta,episode_split=splits,best_epoch=best_epoch),out/'world_model.pt')
    np.savetxt(out/'loss_history.csv',np.asarray(history),delimiter=',',header='epoch,train_normalized_delta_mse,validation_normalized_delta_mse',comments='')
    (out/'training_report.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'+'\n'.join(lines),flush=True)
    print(f'Output: {out}',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',default='data/manipulation_pilot')
    p.add_argument('--output',default='checkpoints/manipulation_pilot_v1')
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--threads',type=int,default=4)
    p.add_argument('--seed',type=int,default=42)
    args=p.parse_args()
    if args.epochs<1 or args.threads<1: p.error('epochs and threads must be positive')
    run(args)
