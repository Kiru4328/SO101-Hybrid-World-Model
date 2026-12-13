"""Frozen V1/V2 evaluation on a newly collected SO-101 dataset. No training."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from train_manipulation_world_model_v2 import Rollout, windows

ROOT = Path(__file__).resolve().parent

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', default='data/manipulation_fresh_2027')
    p.add_argument('--threads', type=int, default=4)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    src = ROOT / args.dataset
    old = json.loads((ROOT/'data/manipulation_pilot/metadata.json').read_text(encoding='utf-8'))
    fresh = json.loads((src/'metadata.json').read_text(encoding='utf-8'))
    if fresh['seed'] == old['seed']:
        raise ValueError('Use a different collection seed.')
    old_xyz = np.array([e['red_initial_xyz_m'] for e in old['episodes']])
    # The collector repeats the nominal episode first. Exclude all exact old layouts.
    included = [e for e in fresh['episodes'] if not np.any(np.linalg.norm(old_xyz-np.array(e['red_initial_xyz_m']),axis=1)<1e-7)]
    ck = [torch.load(ROOT/f'checkpoints/manipulation_pilot_v{i}/world_model.pt',map_location='cpu',weights_only=True) for i in (1,2)]
    if any(c['interface'] != fresh['interface'] for c in ck):
        raise ValueError('Dataset/checkpoint interface mismatch.')
    if fresh['interface'] != old['interface']:
        raise ValueError('Fresh and pilot interfaces differ.')
    if any(c['red_qpos_address']!=ck[0]['red_qpos_address'] or list(c['robot_qpos_addresses'])!=list(ck[0]['robot_qpos_addresses']) for c in ck):
        raise ValueError('Checkpoint state layout mismatch.')
    with np.load(src/'transitions.npz',allow_pickle=False) as f:
        s,a,y = [np.asarray(f[k],dtype=np.float32) for k in ('states','actions','next_states')]
        ids,steps,phase = [f[k] for k in ('episode_id','step_id','phase')]
    if s.shape!=y.shape or s.ndim!=2 or s.shape[1]!=ck[0]['state_dim'] or a.shape!=(len(s),6) or not all(np.isfinite(v).all() for v in (s,a,y)):
        raise ValueError('Invalid dataset arrays.')
    ep = [e['episode_id'] for e in included if e['episode_id'] in ids]
    if not ep: raise ValueError('No fresh episodes with recorded transitions.')
    models = [Rollout(c).eval() for c in ck]
    S,A = map(torch.from_numpy,(s,a))
    red = int(ck[0]['red_qpos_address']); joints = list(map(int,ck[0]['robot_qpos_addresses']))
    lines = ['SO-101 FROZEN MODEL - FRESH EPISODE EVALUATION', f'Collection seed: {fresh["seed"]}', f'New layout episodes attempted: {len(included)}; successful controller episodes: {sum(e["success"] for e in included)}', f'Episodes with transitions: {ep}', f'Excluded repeated layouts: {[e["episode_id"] for e in fresh["episodes"] if e not in included]}', f'Fresh complete transitions: {np.isin(ids,ep).sum()}', 'No weights updated. Recorded actions only; no MPC or contact prediction.', 'Same windows for all methods; cube mean Euclidean error (mm), joint RMSE (deg).']
    def metrics(p,t):
        return np.linalg.norm(p[:,red:red+3]-t[:,red:red+3],axis=1).mean()*1000, np.sqrt(np.mean((p[:,joints]-t[:,joints])**2))*180/np.pi
    def predict(model,w):
        out=[]
        with torch.inference_mode():
            for i in range(0,len(w),256):
                z=w[i:i+256]; pred=S[z[:,0]]
                for j in range(z.shape[1]): pred=model(pred,A[z[:,j]])
                out.append(pred.numpy())
        return np.concatenate(out)
    for h in (1,5,15,30):
        try: w=windows(ids,steps,ep,h,1 if h==1 else 5)
        except ValueError:
            lines.append(f'{h} steps: no complete windows'); continue
        b=s[w[:,0]]; t=y[w[:,-1]]
        predictions=[predict(m,w) for m in models]+[b]
        finite=np.logical_and.reduce([np.isfinite(z).all(axis=1) for z in predictions])
        lines.append(f'\n{h} steps ({h/30:.3f} s): {len(w)} windows; nonfinite predictions: {int((~finite).sum())}')
        shift=np.linalg.norm(t[:,red:red+3]-b[:,red:red+3],axis=1)
        def add(name, mask):
            if not mask.any(): return
            if not finite[mask].all():
                lines.append(f'{name} | n={mask.sum()} | INVALID (nonfinite predictions)'); return
            vals=[metrics(z[mask],t[mask]) for z in predictions]
            lines.append(f'{name} | n={mask.sum()} | '+' | '.join(f'{name} red={v[0]:.4f} mm joint={v[1]:.4f} deg' for name,v in zip(('V1','V2','persistence'),vals)))
        add('all',np.ones(len(w),bool)); add('red moved >2 mm',shift>0.002); add('red moved <0.1 mm',shift<0.0001)
        if h in (5,15):
            for name in ('close','lift','transfer','release_retreat'):
                add('start phase '+name,phase[w[:,0]]==name)
            for eid in ep: add(f'episode {eid:03d}',ids[w[:,0]]==eid)
    lines += ['\nEvaluation is limited to the original workspace and controller action distribution; not proof of arbitrary action generalization.', 'The repeated nominal baseline is excluded. Reported controller successes are not model-controlled successes.']
    report='\n'.join(lines)+'\n'
    path=src/'fresh_evaluation_report.txt'
    path.write_text(report,encoding='utf-8'); print(report); print('Saved:',path)

if __name__=='__main__': main()
