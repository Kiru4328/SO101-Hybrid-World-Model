"""CPU five-step contact outcome model, trained from contact_branches.npz.
No MuJoCo required for training. Keeps all existing models/data unchanged.
"""
import argparse, csv, json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parent
H=5
THRESH=.05
LOCAL_SCALE=.005

class ContactModel(nn.Module):
    """Causal prefix model: initial observation + candidate command sequence.
    Outputs log1p(force/.05), bilateral logit, local centre delta / .005,
    cumulative loss logit (valid for initially bilateral branches only).
    """
    def __init__(self, initial_mean, initial_std, action_mean, action_std):
        super().__init__()
        for n,v in [('initial_mean',initial_mean),('initial_std',initial_std),('action_mean',action_mean),('action_std',action_std)]:
            self.register_buffer(n,torch.as_tensor(v,dtype=torch.float32))
        self.encoder=nn.Sequential(nn.Linear(75,96),nn.SiLU(),nn.Linear(96,64),nn.Tanh())
        self.recurrent=nn.GRU(12,64,batch_first=True)
        self.head=nn.Sequential(nn.Linear(64,64),nn.SiLU(),nn.Linear(64,7))
    def forward(self,s,f,l,prev,a):
        initial=torch.cat((s,torch.log1p(f.clamp_min(0)/THRESH),l,prev),-1)
        last=torch.cat((prev[:,None],a[:,:-1]),1)
        cmd=torch.cat((a-prev[:,None],a-last),-1)
        h=self.encoder((initial-self.initial_mean)/self.initial_std)[None]
        z,_=self.recurrent((cmd-self.action_mean)/self.action_std,h)
        return self.head(z)
    def predict(self,s,f,l,prev,a):
        r=self(s,f,l,prev,a)
        return dict(forces=THRESH*torch.expm1(r[...,:2].clamp(0,8)),bilateral=torch.sigmoid(r[...,2]),
                    local=l[:,None]+LOCAL_SCALE*r[...,3:6],loss=torch.sigmoid(r[...,6]))

def run(args):
    torch.set_num_threads(args.threads); torch.manual_seed(args.seed); rng=np.random.default_rng(args.seed)
    src=Path(args.dataset); out=Path(args.output)
    if out.exists(): raise SystemExit(f'Output exists: {out}; choose another --output.')
    meta=json.loads((src/'metadata.json').read_text(encoding='utf-8'))
    spec=meta['interface']
    if meta['horizon']!=H or spec['state_dim']!=64 or not np.isclose(spec['dt_seconds'],1/30) or not np.isclose(meta['force_threshold_N'],THRESH): raise ValueError('Incompatible metadata')
    with np.load(src/'contact_branches.npz',allow_pickle=False) as f:
        d={k:f[k] for k in ('states','actions','previous_actions','next_states','jaw_forces','next_jaw_forces','cube_local','next_cube_local','group_id','episode_id','phase','label')}
    n=len(d['states'])
    for k,dim in [('states',64),('next_states',64),('actions',6),('previous_actions',6),('jaw_forces',2),('next_jaw_forces',2),('cube_local',3),('next_cube_local',3)]:
        if d[k].shape!=(n,H,dim) or not np.isfinite(d[k]).all(): raise ValueError(f'Invalid array {k}')
    for k in ('group_id','episode_id','phase','label'):
        if d[k].shape!=(n,): raise ValueError(f'Invalid {k}')
    if min(d['jaw_forces'].min(),d['next_jaw_forces'].min())<0: raise ValueError('Negative force')
    for a,b in [('states','next_states'),('jaw_forces','next_jaw_forces'),('cube_local','next_cube_local'),('previous_actions','actions')]:
        if not np.array_equal(d[a][:,1:],d[b][:,:-1]): raise ValueError(f'Nonconsecutive {a}')
    split=meta['split']; sets=[set(split[k]) for k in ('train','validation','test')]
    if any(not s for s in sets) or any(sets[i]&sets[j] for i in range(3) for j in range(i)) or set.union(*sets)!=set(d['episode_id'].tolist()): raise ValueError('Invalid episode split')
    groups=d['group_id']; bygroup={int(g):np.flatnonzero(groups==g) for g in np.unique(groups)}; holds={}
    for g,ix in bygroup.items():
        h=ix[d['label'][ix]=='hold']
        if len(h)!=1 or len(np.unique(d['episode_id'][ix]))!=1: raise ValueError(f'Invalid group {g}')
        for k in ('states','jaw_forces','cube_local','previous_actions'):
            if not np.all(d[k][ix,0]==d[k][h[0],0]): raise ValueError(f'Group {g} initial mismatch: {k}')
        holds[g]=int(h[0])
    ixsplit={k:np.flatnonzero(np.isin(d['episode_id'],v)) for k,v in split.items()}
    tr=ixsplit['train']; va=ixsplit['validation']
    def t(k): return torch.from_numpy(d[k].astype(np.float32))
    S=t('states')[:,0]; C=t('actions'); P=t('previous_actions')[:,0]; J=t('jaw_forces')[:,0]; L=t('cube_local')[:,0]
    force=t('next_jaw_forces'); local=t('next_cube_local'); B=(force.min(-1).values>THRESH).float(); start=J.min(-1).values>THRESH
    loss_cum=(1-B).cummax(1).values
    logf=torch.log1p(force/THRESH); dl=(local-L[:,None])/LOCAL_SCALE
    initial=torch.cat((S,torch.log1p(J/THRESH),L,P),-1)
    cmd=torch.cat((C-P[:,None],C-torch.cat((P[:,None],C[:,:-1]),1)),-1)
    im=initial[tr].mean(0); ist=initial[tr].std(0,unbiased=False).clamp_min(.001)
    am=cmd[tr].reshape(-1,12).mean(0); ast=cmd[tr].reshape(-1,12).std(0,unbiased=False).clamp_min(.0005)
    model=ContactModel(im,ist,am,ast); opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=1e-4)
    def objective(ix):
        r=model(S[ix],J[ix],L[ix],P[ix],C[ix]); e=r[...,3:6]-dl[ix]; ferr=r[...,:2]-logf[ix]
        # Entire groups are batched, allowing supervised paired action effects relative to hold.
        pos={int(j):i for i,j in enumerate(ix)}; ref=np.array([pos[holds[int(groups[j])]] for j in ix]); mask=np.arange(len(ix))!=ref
        pair=F.smooth_l1_loss((e-e[ref])[mask],torch.zeros_like(e[mask]))+F.smooth_l1_loss((ferr-ferr[ref])[mask],torch.zeros_like(ferr[mask])) if mask.any() else r.sum()*0
        b=F.binary_cross_entropy_with_logits(r[...,2],B[ix]); valid=start[ix]
        risk=F.binary_cross_entropy_with_logits(r[valid,:,6],loss_cum[ix][valid]) if valid.any() else r.sum()*0
        return F.smooth_l1_loss(r[...,:2],logf[ix])+F.smooth_l1_loss(r[...,3:6],dl[ix])+b+risk+.5*pair
    def snap(): return {k:v.detach().clone() for k,v in model.state_dict().items()}
    def val():
        model.eval()
        with torch.no_grad(): return float(objective(va))
    best=float('inf'); best_ep=0; weights=None; hist=[]; tg=np.unique(groups[tr])
    for ep in range(1,args.epochs+1):
        model.train(); order=rng.permutation(tg); total=0.; count=0
        for j in range(0,len(order),8):
            ix=np.concatenate([bygroup[int(g)] for g in order[j:j+8]])
            opt.zero_grad(set_to_none=True); err=objective(ix)
            if not torch.isfinite(err): raise RuntimeError('Nonfinite training loss')
            err.backward(); nn.utils.clip_grad_norm_(model.parameters(),2.); opt.step(); total+=float(err.detach())*len(ix); count+=len(ix)
        v=val(); hist.append((ep,total/count,v))
        if np.isfinite(v) and v<best-1e-6: best=v; best_ep=ep; weights=snap()
        if ep==1 or ep%5==0: print(f'Epoch {ep:03d} | train={total/count:.6f} | validation={v:.6f}',flush=True)
        if ep-best_ep>=20: break
    if weights is None: raise RuntimeError('No finite validation checkpoint')
    model.load_state_dict(weights); model.eval()
    lines=['SO-101 V4 CONTACT OUTCOME MODEL - DEVELOPMENT',f'Branches train/validation/test: {len(tr)}/{len(va)}/{len(ixsplit["test"])}',f'Episode split: {split}',f'Parameters: {sum(p.numel() for p in model.parameters())}',f'Best epoch: {best_ep}; validation objective: {best:.8f}', 'Direct five-step causal sequence model; not a recursive full-state simulator.', 'Force and bilateral probabilities are separate heads; risk is cumulative contact loss for initially bilateral branches.', 'Thresholds: measured bilateral >0.05 N each; classifier probability >=0.5. No threshold tuning on test.', 'Rejected branches are excluded. No arbitrary action or safety guarantee.','']
    def classification(name,truth,pred):
        truth=np.asarray(truth,dtype=bool); pred=np.asarray(pred,dtype=bool)
        tp=int((truth&pred).sum()); tn=int((~truth&~pred).sum()); fp=int((~truth&pred).sum()); fn=int((truth&~pred).sum())
        def ratio(a,b): return a/b if b else float('nan')
        rec=ratio(tp,tp+fn); spec=ratio(tn,tn+fp); prec=ratio(tp,tp+fp)
        lines.append(f'{name}: n={truth.size} TP/TN/FP/FN={tp}/{tn}/{fp}/{fn}; recall={rec:.4f}; specificity={spec:.4f}; precision={prec:.4f}; balanced_accuracy={(rec+spec)/2:.4f}; accuracy={ratio(tp+tn,truth.size):.4f}')
    for name,ix in [('validation',va),('held-out episode development',ixsplit['test'])]:
        with torch.inference_mode(): pred={k:v.numpy() for k,v in model.predict(S[ix],J[ix],L[ix],P[ix],C[ix]).items()}
        if not all(np.isfinite(v).all() for v in pred.values()): raise RuntimeError('Nonfinite prediction')
        f=force[ix].numpy(); l=local[ix].numpy(); f0=J[ix].numpy(); l0=L[ix].numpy(); b=B[ix].numpy().astype(bool); sb=start[ix].numpy(); loss=~b.all(1); bp=pred['bilateral']>=.5; risk=pred['loss'][:,-1]>=.5
        lines += ['',name.upper(),f'Branches: {len(ix)}; initially bilateral: {sb.sum()}; true loss: {(sb&loss).sum()}']
        for k in (0,4):
            mae=np.abs(pred['forces'][:,k]-f[:,k]).mean(0); base=np.abs(f0-f[:,k]).mean(0)
            le=np.linalg.norm(pred['local'][:,k]-l[:,k],axis=-1).mean()*1000; lb=np.linalg.norm(l0-l[:,k],axis=-1).mean()*1000
            lines.append(f'{k+1}-step force MAE fixed/moving N: V4={mae[0]:.4f}/{mae[1]:.4f}; persistence={base[0]:.4f}/{base[1]:.4f}')
            lines.append(f'{k+1}-step relative centre mean Euclidean error mm: V4={le:.4f}; persistence={lb:.4f}')
        classification('All-step bilateral V4',b,bp); classification('All-step bilateral persistence',b,np.broadcast_to(sb[:,None],b.shape))
        classification('Any loss within 5 steps V4 risk head',loss[sb],risk[sb]); classification('Any loss persistence',loss[sb],np.zeros(sb.sum(),bool))
        classification('Any acquisition (diagnostic only)',b[~sb].any(1),bp[~sb].any(1))
        true_drift=np.linalg.norm(l-l0[:,None],axis=-1).max(1)>LOCAL_SCALE; pred_drift=np.linalg.norm(pred['local']-l0[:,None],axis=-1).max(1)>LOCAL_SCALE
        classification('Relative centre change >5 mm, initially bilateral (not necessarily slip)',true_drift[sb],pred_drift[sb])
        loc={int(j):i for i,j in enumerate(ix)}; ref=np.array([loc[holds[int(groups[j])]] for j in ix]); m=np.arange(len(ix))!=ref
        for k,y,p,scale in [('force N',f,pred['forces'],1),('relative centre mm',l,pred['local'],1000)]:
            truth=(y[:,-1]-y[ref,-1])[m]; effect=(p[:,-1]-p[ref,-1])[m]; err=np.sqrt(np.mean((truth-effect)**2))*scale; zero=np.sqrt(np.mean(truth**2))*scale
            lines.append(f'Paired terminal {k} effect component RMSE: V4={err:.4f}; zero-effect={zero:.4f}; pairs={m.sum()}')
        for phase in sorted(set(d['phase'][ix])):
            mask=(d['phase'][ix]==phase)&sb
            if mask.any(): classification(f'Any loss phase {phase}',loss[mask],risk[mask])
    lines += ['', 'Acquisition coverage is sparse and not representative of first grasp. Relative centre movement includes intended release.', 'No closed-loop contact control, fresh physics action ranking or hardware performance established.']
    out.mkdir(parents=True,exist_ok=False)
    torch.save(dict(model_state=weights,interface=spec,horizon=H,force_threshold_N=THRESH,local_scale_m=LOCAL_SCALE,split=split,model_type='contact_prefix_gru_v4',best_epoch=best_ep),out/'contact_world_model.pt')
    with (out/'loss_history.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['epoch','training_loss','validation_loss']); w.writerows(hist)
    report='\n'.join(lines)+'\n'; (out/'training_report_v4.txt').write_text(report,encoding='utf-8'); print(report)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',default=str(ROOT/'data/contact_branches_2034')); p.add_argument('--output',default=str(ROOT/'checkpoints/contact_world_model_v4'))
    p.add_argument('--epochs',type=int,default=100); p.add_argument('--threads',type=int,default=4); p.add_argument('--seed',type=int,default=2035)
    args=p.parse_args()
    if args.epochs<1 or args.threads<1: p.error('epochs and threads must be positive')
    run(args)
