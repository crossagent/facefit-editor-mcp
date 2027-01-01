"""Generic actual re-projection of an immutable draft from explicitly hashed source frames.
No editing images, no rendering, no inferred pose or external visibility.
"""
import hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import cv2
from .checkzones import canonical,filehash,read_geometry,verify_pose,raster_triangle_ids,masks_from_ids
from .edge_curve import extract,aggregate_auxiliary

def source_ref(root,ref):
 p=(root/ref['path']).resolve(strict=True)
 if not p.is_relative_to(root) or filehash(p)!=ref['sha256']:raise ValueError('source reference failed integrity')
 return p

DEFAULT_LAB_DIZENZO_POLICY={'mode':'lab_dizenzo_bilateral','bilateral':[7,28.0,28.0],'gaussian':[5,5,1.2],'lab_weights':[1.0,2.0,0.7],'thresholds':[30,78],'l2_gradient':True,'radius_px':3}

def validate_canny_policy(policy):
 mode=policy.get('mode','gray_gaussian')
 if mode not in ('gray_gaussian','lab_dizenzo_bilateral'):raise ValueError('invalid Canny mode')
 lo,hi=policy['thresholds'];kernel=tuple(policy['gaussian'][:2]);sigma=float(policy['gaussian'][2]);radius=float(policy['radius_px'])
 if not (0<=lo<hi<=255 and all(k>0 and k%2==1 for k in kernel) and sigma>=0 and 0<radius<=10):raise ValueError('invalid fixed Canny policy')
 if mode=='lab_dizenzo_bilateral':
  d,sc,ss=policy.get('bilateral',[7,28.0,28.0])
  wL,wa,wb=policy.get('lab_weights',[1.0,2.0,0.7])
  if not (int(d)>0 and float(sc)>0 and float(ss)>0 and all(float(w)>=0 for w in (wL,wa,wb)) and (wL+wa+wb)>0):raise ValueError('invalid lab_dizenzo_bilateral Canny policy')
 return mode,lo,hi,kernel,sigma,radius

def extract_edges(rgb,policy):
 mode,lo,hi,kernel,sigma,_=validate_canny_policy(policy)
 if mode=='gray_gaussian':
  gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY) if rgb.ndim==3 else rgb
  return cv2.Canny(cv2.GaussianBlur(gray,kernel,sigma),lo,hi)>0
 src=rgb if rgb.ndim==3 else cv2.cvtColor(rgb,cv2.COLOR_GRAY2RGB)
 d,sc,ss=policy.get('bilateral',[7,28.0,28.0])
 wL,wa,wb=map(float,policy.get('lab_weights',[1.0,2.0,0.7]))
 l2=bool(policy.get('l2_gradient',True))
 sm=cv2.GaussianBlur(cv2.bilateralFilter(src,int(d),float(sc),float(ss)),kernel,sigma)
 lab=cv2.cvtColor(sm,cv2.COLOR_RGB2LAB).astype(np.float32)
 L,a,b=lab[:,:,0],lab[:,:,1],lab[:,:,2]
 gxL,gyL=cv2.Sobel(L,cv2.CV_32F,1,0,ksize=3)*wL,cv2.Sobel(L,cv2.CV_32F,0,1,ksize=3)*wL
 gxa,gya=cv2.Sobel(a,cv2.CV_32F,1,0,ksize=3)*wa,cv2.Sobel(a,cv2.CV_32F,0,1,ksize=3)*wa
 gxb,gyb=cv2.Sobel(b,cv2.CV_32F,1,0,ksize=3)*wb,cv2.Sobel(b,cv2.CV_32F,0,1,ksize=3)*wb
 gxx=gxL*gxL+gxa*gxa+gxb*gxb;gyy=gyL*gyL+gya*gya+gyb*gyb;gxy=gxL*gyL+gxa*gya+gxb*gyb
 diff=gxx-gyy;lam=0.5*(gxx+gyy+np.sqrt(diff*diff+4.0*gxy*gxy))
 mag=np.sqrt(np.maximum(lam,0.0));theta=0.5*np.arctan2(2.0*gxy,diff)
 dx=np.clip(np.round(mag*np.cos(theta)),-32767,32767).astype(np.int16)
 dy=np.clip(np.round(mag*np.sin(theta)),-32767,32767).astype(np.int16)
 return cv2.Canny(dx,dy,lo,hi,L2gradient=l2)>0

def project_draft(root,geometry,definition,source_manifest,out,curve_out):
 root=Path(root).resolve(strict=True);geometry=Path(geometry);definition=Path(definition);out=Path(out);curve_out=Path(curve_out)
 g,v,tri,topo=read_geometry(geometry);zones=json.loads(definition.read_bytes());m=json.loads(Path(source_manifest).read_bytes())
 if m['schema']!='FaceFit-checkzone-source-v1' or m['geometry_sha256']!=filehash(geometry) or zones['geometry_sha256']!=filehash(geometry) or zones['topology_sha256']!=topo:raise ValueError('source/draft geometry mismatch')
 if zones['metadata']['status']!='DRAFT_REPROJECT_REVIEW_REQUIRED':raise ValueError('only explicit unapproved draft')
 if (out/'projection-evidence.json').exists() or curve_out.exists():raise ValueError('immutable output already exists')
 curve_out.mkdir(exist_ok=False);cv2.setNumThreads(1)
 policy=m['canny_policy'];_,_,_,_,_,radius=validate_canny_policy(policy)
 def edge(a):return extract_edges(a,policy)
 def raw_score(a,b):
  na=int(a.sum());nb=int(b.sum())
  if not na:return {'target_edges':na,'model_edges':nb,'target_recall':None,'reverse_precision':None,'f1':None}
  if not nb:return {'target_edges':na,'model_edges':nb,'target_recall':0.,'reverse_precision':None,'f1':0.}
  da=cv2.distanceTransform((~a).astype('uint8'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE);db=cv2.distanceTransform((~b).astype('uint8'),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
  x=float((db[a]<=radius).mean());y=float((da[b]<=radius).mean());return {'target_edges':na,'model_edges':nb,'target_recall':x,'reverse_precision':y,'f1':2*x*y/(x+y) if x+y else 0.}
 rows=[];currows=[];seen=set()
 for item in m['frames']:
  stage=int(item['stage']);fid=int(item['frame']);key=(stage,fid)
  if stage not in (2,3) or key in seen:raise ValueError('invalid/repeated frame')
  seen.add(key);src=source_ref(root,item['original']);pose=source_ref(root,item['pose']);orig=np.array(Image.open(src).convert('RGB'));H,W=orig.shape[:2]
  xy,depth,proof=verify_pose(pose,fid,g['images'][0]['points'])
  a=np.maximum(np.floor(xy.min(0)).astype(int)-3,0);b=np.minimum(np.ceil(xy.max(0)).astype(int)+4,[W,H]);box=tuple(map(int,[*a,*b]));x0,y0,x1,y1=box
  ids,_=raster_triangle_ids(xy,depth,tri,W,H,box);safe=cv2.erode((ids>=0).astype('uint8'),np.ones((5,5),np.uint8))>0
  A=edge(orig)[y0:y1,x0:x1];B=None;M=None;coverage=np.ones(A.shape,bool);render_sha=None
  if item.get('model'):
   mp=source_ref(root,item['model']);render_sha=filehash(mp);im=np.array(Image.open(mp).convert('RGB'))
   crop=item['model'].get('crop_xyxy',[0,0,W,H]);l,u,r,b=map(int,crop)
   if im.shape[:2]!=(b-u,r-l) or not (0<=l<r<=W and 0<=u<b<=H):raise ValueError('model crop mismatch')
   lx,ly,rx,ry=max(x0,l),max(y0,u),min(x1,r),min(y1,b)
   if lx>=rx or ly>=ry:raise ValueError('no common model viewport')
   X=slice(lx-x0,rx-x0);Y=slice(ly-y0,ry-y0);GX=slice(lx-l,rx-l);GY=slice(ly-u,ry-u)
   coverage[:]=False;coverage[Y,X]=True;coverage=cv2.erode(coverage.astype('uint8'),np.ones((5,5),np.uint8))>0
   B=np.zeros(A.shape,bool);B[Y,X]=edge(im)[GY,GX];M=np.zeros((*A.shape,3),np.uint8);M[Y,X]=im[GY,GX]
  sub=f's{stage}-{fid:06}';dest=out/sub;cdest=curve_out/sub;dest.mkdir();cdest.mkdir();Image.fromarray(orig[y0:y1,x0:x1]).save(dest/'original.png')
  if M is not None:Image.fromarray(M).save(dest/'model.png')
  maskunion=np.zeros(A.shape,bool);row={'stage':stage,'frame':fid,'dir':sub,'source_crop_xyxy':box,'source_sha256':filehash(src),'pose':proof,'render_sha256':render_sha,'external_visibility':'pending_human','regions':[]};crow={'stage':stage,'frame':fid,'zones':[],'gray_render_provenance':None}
  if stage==3 and M is not None:crow['gray_render_provenance']={'render_sha256':render_sha,'crop_xyxy':crop}
  for name,mask in masks_from_ids(ids,zones,stage):
   mask &= safe;mask=cv2.erode(mask.astype('uint8'),np.ones((3,3),np.uint8))>0;maskunion|=mask;pixels=int(mask.sum());source=A&mask
   mref=(dest/(name+'-mask.png')).relative_to(out).as_posix();Image.fromarray(mask.astype('uint8')*255).save(out/mref)
   a=source&coverage;b=B&mask&coverage if B is not None else None;is_ear=name.startswith('ear')
   score=raw_score(a,b) if b is not None and pixels>=40 and not is_ear else None
   row['regions'].append({'zone':name,'pixels':pixels,'target_edges':int(source.sum()),'source_frame_eligible':pixels>=40 and int(source.sum())>=8,'mask_path':mref,'external_visibility':'pending_human','score':score,'score_status':'pending_ear_hair_occlusion' if is_ear else 'diagnostic_unconfirmed' if score else 'pending_exact_render'})
   aa=extract(a.astype('uint8'),diagonal_policy='orthogonal_bridge');bb=extract(b.astype('uint8'),diagonal_policy='orthogonal_bridge') if b is not None else None
   # independent auxiliary image only; original binary masks remain authoritative.
   cimg=Image.new('RGB',(A.shape[1]*2,A.shape[0]*2));draw=ImageDraw.Draw(cimg)
   for obj,color in ((aa,(65,190,255)),(bb,(255,90,80))):
    if obj is None:continue
    for chain in obj['chains']:
     pts=[(round(x*2),round(y*2)) for x,y in chain['curve_xy']]
     if len(pts)>1:draw.line(pts,fill=color,width=1)
     elif pts:draw.point(pts[0],fill=color)
   cp=cdest/(name+'-curve.png');cimg.resize((A.shape[1],A.shape[0]),Image.Resampling.LANCZOS).save(cp)
   aux=aggregate_auxiliary(aa,bb,radius=radius,cap=8) if bb is not None and not is_ear else None
   crow['zones'].append({'zone':name,'curve_path':cp.relative_to(curve_out).as_posix(),'raw_source_sha256':aa['raw_mask_sha256'],'raw_model_sha256':bb['raw_mask_sha256'] if bb else None,'score':aux,'score_status':'auxiliary_pending_visibility' if aux else 'not_scored'})
  comp=np.zeros((*A.shape,3),np.uint8);comp[A&maskunion]=[65,190,255]
  if B is not None:comp[B&maskunion&coverage]=np.maximum(comp[B&maskunion&coverage],[255,90,80])
  Image.fromarray(comp).save(dest/'canny-zones.png')
  if crow['gray_render_provenance']:
   Image.fromarray(M).save(cdest/'model-gray-exact.png');Image.fromarray(comp).save(cdest/'raw-gray-comparison.png')
  rows.append(row);currows.append(crow)
 evidence={'schema':'FaceFit-3d-check-zone-evidence-v1','zone_sha256':filehash(definition),'benchmark':zones['version'],'canny':policy,'frames':rows,'status':'REPROJECTED_PENDING_HUMAN'}
 (out/'projection-evidence.json').write_bytes(canonical(evidence));(curve_out/'curve-evidence.json').write_bytes(canonical({'schema':'FaceFit-checkzone-curves-v1','zone_sha256':evidence['zone_sha256'],'core_evidence_sha256':filehash(out/'projection-evidence.json'),'frames':currows,'status':'auxiliary_pending_human'}))
 return evidence
