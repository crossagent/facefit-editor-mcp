"""Derive 2D target observations from a user's 3D preview goals using cached native skinning.
Original observations and fitted identity are immutable; no direct image-plane editing.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
def derive_observations(previous:Path,target_file:Path):
    data=json.loads((previous/'review-3d-preview-data.json').read_text('utf8'))
    target=json.loads(target_file.read_text('utf8'))
    if target.get('schema')!='FaceFit-3d-targets-v1' or target.get('candidate_fingerprint')!=data['projection_fingerprint']:raise ValueError('stale 3D target version')
    rows=target.get('targets',[])
    if not 1<=len(rows)<=729:raise ValueError('1..729 distinct target points required')
    ids={}
    idx=data['preview3d']['vertex_indices'];limit=data['preview3d']['max_delta_mm']
    for r in rows:
        i=r['point_id'];d=np.asarray(r['delta_mm'],float)
        if isinstance(i,bool) or not isinstance(i,int) or not 0<=i<729 or i in ids or r['vertex']!=idx[i] or d.shape!=(3,) or not np.isfinite(d).all() or np.linalg.norm(d)>limit+.001:raise ValueError('invalid 3D displacement')
        ids[i]=d
    with np.load(previous/'fit/landmarks.npz',allow_pickle=False) as z:q={k:z[k].copy() for k in z.files}
    manifest=json.loads((previous/'inputs.json').read_text('utf8'));wh=manifest['size_wh'];log=[]
    for k,im in enumerate(data['images']):
        f=data['preview3d']['frames'][im['id']];xyz=np.array(f['camera_xyz']);J=np.array(f['camera_delta']);K=np.array(f['K'])
        for i,d in ids.items():
            row=im['points'][i]
            # Do not invent a target for an occluded or low-confidence observation.
            if row['state']!='candidate' or not q['mask'][0,k,0,i] or q['weights'][0,k,0,i]<=0:continue
            v=xyz[i]+J[i]@(d*.001)
            if v[2]<=0:raise ValueError('target behind camera')
            u=K@v;xy=u[:2]/u[2]
            if not np.isfinite(xy).all() or np.any(xy<0) or np.any(xy>=wh):continue
            old=q['points'][0,k,0,i].copy()
            q['points'][0,k,0,i]=xy
            log.append(dict(image_id=im['id'],point_id=i,vertex=idx[i],delta_mm=d.tolist(),original_effective_xy=old.tolist(),derived_xy=xy.tolist(),source='3D target projected by saved native skinning and camera'))
    if not log:raise ValueError('no visible valid 2D constraints produced')
    return q,log
