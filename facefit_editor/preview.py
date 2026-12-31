"""Cache exact fixed-joint response to a neutral vertex offset and project it to every source image."""
from __future__ import annotations
import json,hashlib,argparse
from pathlib import Path
import numpy as np
from gnm.shape import gnm_numpy
from gnm.prediction import gnm_loader

def build(candidate,models):
    q=np.load(candidate/'candidate.npz',allow_pickle=False)
    p=np.load(candidate/'fit/optimized.npz',allow_pickle=False)
    f=np.load(candidate/'fit/projected.npz',allow_pickle=False)
    scene=np.load(candidate/'posed.npz',allow_pickle=False)
    path=candidate/'review-data.json';data=json.loads(path.read_text('utf8'))
    idx=np.array([r['vertex'] for r in data['images'][0]['points']])
    m=gnm_numpy.GNM.from_custom_file(models/'gnm_head.npz');gnm_loader.register_fitter_vertex_groups(m)
    beta=q['identity'];joints=m.joint_positions_bind_pose(beta);scale=.001
    preview_frames={}
    for k,im in enumerate(data['images']):
        ex=p['expression'][0,k,0];rot=p['rotations'][0,k,0];tr=p['translation'][0,k,0]
        bind=m.vertex_positions_bind_pose(beta,ex)+m.compute_pose_correctives(rot)
        base=m.vertex_positions_world(bind,joints,rot,tr)
        assert np.max(abs(base-scene['vertices'][0,k,0]))<1e-5
        # At fixed identity/pose/joints the skinning map is affine per vertex. Compute and cache 3 columns.
        jac=[]
        for axis in range(3):
            delta=np.zeros((3,),dtype=bind.dtype);delta[axis]=scale
            v=m.vertex_positions_world(bind+delta,joints,rot,tr)
            jac.append((v[idx]-base[idx])/scale)
        A=np.stack(jac,axis=-1)
        # Independently test individual vertex offset with the native forward map.
        delta=np.array([.0007,-.0013,.0009],dtype=bind.dtype);probe=int(idx[1]);changed=bind.copy();changed[probe]+=delta
        actual=m.vertex_positions_world(changed,joints,rot,tr)[probe]
        predicted=base[probe]+A[1]@delta
        assert np.max(abs(actual-predicted))<1e-6
        W=f['w2c'][0,k,0];K=f['K'][0,k,0]
        xyz_cam=base[idx]@W[:3,:3].T+W[:3,3]
        derivative=np.einsum('ab,kbc->kac',W[:3,:3],A)
        uv=xyz_cam@K.T;uv=uv[:,:2]/uv[:,2:]
        assert np.max(abs(uv-f['xy'][0,k,0]))<.01
        row=json.loads((candidate/'inputs.json').read_text('utf8'))['fit'][k]
        preview_frames[im['id']]=dict(camera_xyz=xyz_cam.tolist(),camera_delta=derivative.tolist(),K=K.tolist(),scale=row['scale'],pad=row['pad_left_top'])
    data['preview3d']={'units':'mm','max_delta_mm':20,'vertex_indices':idx.tolist(),'frames':preview_frames,'kind':'fixed GNM skinning and camera; vertex offset is preview only, never changes fitted identity or observations','display_scale_per_m':float(1.65/np.ptp(q['xyz'],axis=0).max())}
    with (candidate/'review-3d-preview-data.json').open('x',encoding='utf8') as stream:json.dump(data,stream,separators=(',',':'),ensure_ascii=False)
    print('NATIVE_3D_PREVIEW_OK',len(preview_frames),len(idx))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--models',type=Path,required=True);args=p.parse_args();build(args.candidate,args.models)
