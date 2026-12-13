"""Read-only SO-101 scene inspection for planning a simulated pick-and-place."""
from pathlib import Path
import numpy as np
import mujoco
from common import build_world


def vec(x):
    return np.array2string(np.asarray(x), precision=5, suppress_small=True, separator=', ')


def name(model, obj, idx):
    return mujoco.mj_id2name(model, obj, idx) or f'<unnamed:{idx}>'


def main():
    w = build_world()
    w['reset']()
    m, d = w['model'], w['data']
    mujoco.mj_forward(m, d)
    out = []
    def emit(s=''):
        out.append(str(s))
        print(s)
    emit('SO-101 PICK-AND-PLACE SCENE REPORT')
    emit(f'Physics timestep: {m.opt.timestep:.8f} s; control substeps: {w["substeps"]}')
    emit(f'Bodies: {m.nbody}, joints: {m.njnt}, actuators: {m.nu}, sites: {m.nsite}, geoms: {m.ngeom}')
    emit('\nROBOT JOINTS (angles in degrees)')
    for i, nm in enumerate(w['joint_names']):
        j = int(w['joint_ids'][i]); a = int(w['actuator_ids'][i])
        emit(f'{nm}: q={np.rad2deg(d.qpos[w["qpos_adr"][i]]):.3f}, ctrl={np.rad2deg(d.ctrl[a]):.3f}, ctrl_range={vec(np.rad2deg(m.actuator_ctrlrange[a]))}, joint_range={vec(np.rad2deg(m.jnt_range[j]))}')
    emit('\nOBJECT POSES (world coordinates in metres; quaternion w,x,y,z)')
    for nm, b in zip(w['body_names'], w['body_ids']):
        emit(f'{nm}: position={vec(d.xpos[b])}, quaternion={vec(d.xquat[b])}')
    emit('\nALL BODY FRAMES (world coordinates in metres)')
    for b in range(m.nbody):
        emit(f'{b}: {name(m, mujoco.mjtObj.mjOBJ_BODY, b)} | parent={int(m.body_parentid[b])} | position={vec(d.xpos[b])} | quaternion={vec(d.xquat[b])}')
    emit('\nSITES (potential tool-centre / reference points)')
    for s in range(m.nsite):
        b = int(m.site_bodyid[s])
        emit(f'{s}: {name(m, mujoco.mjtObj.mjOBJ_SITE, s)} | body={name(m, mujoco.mjtObj.mjOBJ_BODY, b)} | local={vec(m.site_pos[s])} | world={vec(d.site_xpos[s])}')
    if not m.nsite:
        emit('No sites defined; a tool-centre frame must be derived or added.')
    emit('\nGEOMETRY FRAMES (for identifying finger/contact and object geometry)')
    for g in range(m.ngeom):
        b = int(m.geom_bodyid[g])
        emit(f'{g}: {name(m, mujoco.mjtObj.mjOBJ_GEOM, g)} | body={name(m, mujoco.mjtObj.mjOBJ_BODY, b)} | type={int(m.geom_type[g])} | size={vec(m.geom_size[g])} | local={vec(m.geom_pos[g])} | world={vec(d.geom_xpos[g])} | contype={m.geom_contype[g]} | conaffinity={m.geom_conaffinity[g]}')
    dest = Path(__file__).resolve().parent / 'pick_place_scene_report.txt'
    dest.write_text('\n'.join(out) + '\n', encoding='utf-8')
    print(f'\nReport saved to: {dest}')


if __name__ == '__main__':
    main()
