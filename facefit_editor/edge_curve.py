"""Deterministic auxiliary edge curves; original Canny mask is immutable evidence.

Coordinates are (x,y) in pixel centres. Strict 8-neighbour graph; no closing,
dilation, bridging, junction pairing, inferred continuation or threshold changes.
All original vertices and adjacency edges are explicitly accounted for.
"""
from __future__ import annotations
import hashlib
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d

OFF=tuple((dy,dx) for dy in (-1,0,1) for dx in (-1,0,1) if dy or dx)
def edge(a,b):return (a,b) if a<b else (b,a)
def decompose(mask, diagonal_policy="strict"):
    m=np.asarray(mask)
    if m.ndim!=2: raise ValueError("expected a 2D mask")
    # Accept only binary input, never implicitly threshold probabilities.
    if not np.all(np.isin(m,[0,1,255])):raise ValueError("expected binary Canny")
    E=m.astype(bool); nodes=set(map(tuple,np.argwhere(E).tolist()))
    adj={v:tuple(sorted((v[0]+dy,v[1]+dx) for dy,dx in OFF if (v[0]+dy,v[1]+dx) in nodes)) for v in nodes}
    raw_edges={edge(v,w) for v,ns in adj.items() for w in ns}
    if diagonal_policy not in ('strict','orthogonal_bridge'):raise ValueError('unknown diagonal policy')
    if diagonal_policy=='orthogonal_bridge':
        def keep(v,w):return not (v[0]!=w[0] and v[1]!=w[1] and ((v[0],w[1]) in nodes or (w[0],v[1]) in nodes))
        adj={v:tuple(w for w in ns if keep(v,w)) for v,ns in adj.items()}
    all_edges={edge(v,w) for v,ns in adj.items() for w in ns}
    used=set(); chains=[]
    def walk(v,w):
        route=[v,w]; used.add(edge(v,w));prev,cur=v,w
        while len(adj[cur])==2 and cur!=route[0]:
            nxt=next(x for x in adj[cur] if x!=prev)
            ed=edge(cur,nxt)
            if ed in used:break
            used.add(ed);route.append(nxt);prev,cur=cur,nxt
        return route
    # Stop at EVERY junction. No arbitrary outgoing-branch matching.
    for v in sorted(nodes):
        if not adj[v]:chains.append([v]);continue
        if len(adj[v])!=2:
            for w in adj[v]:
                if edge(v,w) not in used:chains.append(walk(v,w))
    # Remaining connected degree-two components are closed cycles.
    for a,b in sorted(all_edges-used):
        if edge(a,b) not in used:chains.append(walk(a,b))
    assert used==all_edges
    assert set(v for c in chains for v in c)==nodes
    return E,adj,chains,all_edges

def curve(route,step=0.5,sigma=0.75,max_displacement=0.25):
    """Arc-length sampled bounded smoothing; coordinates in original pixel units.

    Keep exact original vertices in the sampling grid (not just fixed stations).
    Endpoints, singleton/junction neighbours and loop seam remain exact. The
    independent raw graph is the authoritative topology. Smoothed curves are
    display/measurement aids, not a new binary edge image.
    """
    if step<=0 or sigma<0 or max_displacement<0:raise ValueError("invalid scale")
    pts=np.asarray(route,dtype=float)[:,::-1]; closed=len(pts)>2 and np.array_equal(pts[0],pts[-1])
    if len(pts)==1:return pts.copy(),pts.copy(),0.,closed
    station=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))]
    L=station[-1]
    n=max(1,int(np.ceil(L/step)))
    regular=np.linspace(0,L,n+1)
    raw_regular=np.stack([np.interp(regular,station,pts[:,j]) for j in (0,1)],axis=1)
    fitted=gaussian_filter1d(raw_regular,sigma/max(L/n,1e-9),axis=0,mode='nearest') if sigma and L>=4 else raw_regular
    q=np.unique(np.r_[regular,station]); raw=np.stack([np.interp(q,station,pts[:,j]) for j in (0,1)],axis=1)
    fit=np.stack([np.interp(q,regular,fitted[:,j]) for j in (0,1)],axis=1)
    d=fit-raw; norm=np.linalg.norm(d,axis=1)
    # Pin 1px around both endpoints, including graph junctions/closed seam.
    d*=np.minimum(1,max_displacement/np.maximum(norm,1e-12))[:,None]
    d[(q<=1)|(L-q<=1)]=0
    fit=raw+d
    return raw,fit,float(L),closed

def extract(mask,step=0.5,sigma=0.75,max_displacement=0.25,diagonal_policy="strict"):
    E,adj,chains,edges=decompose(mask,diagonal_policy); result=[]
    _,_,_,raw_edges=decompose(mask)
    removed=sorted(raw_edges-edges)
    for idx,r in enumerate(chains):
        raw,fit,L,closed=curve(r,step,sigma,max_displacement)
        result.append(dict(id=idx,raw_vertices_xy=np.asarray(r,dtype=np.int32)[:,::-1].tolist(),raw_curve_xy=raw.tolist(),curve_xy=fit.tolist(),raw_length_px=L,closed=closed,start_degree=len(adj[r[0]]),end_degree=len(adj[r[-1]])))
    return dict(version='1.0-draft',shape=list(E.shape),raw_mask_sha256=hashlib.sha256(E.astype(np.uint8).tobytes()).hexdigest(),raw_pixel_count=int(E.sum()),graph_edge_count=len(edges),original_8graph_edge_count=len(raw_edges),removed_redundant_diagonal_edges_xy=[[[a[1],a[0]],[b[1],b[0]]] for a,b in removed],chains=result,parameters=dict(diagonal_policy=diagonal_policy,step_px=step,sigma_px=sigma,max_displacement_px=max_displacement,connectivity=8,junction_policy='stop',edge_input='immutable-binary-canny'))

def aggregate_auxiliary(a,b,radius=2.,cap=8.):
    """Nearest-sampled curve distance (unsigned), not semantic pairing.
    Every extracted chain contributes; no cherry-picking. Empty is abstention.
    Distance samples are arc-length weighted approximately by regular stations.
    """
    A=np.asarray([p for c in a['chains'] for p in c['curve_xy']],float).reshape(-1,2)
    B=np.asarray([p for c in b['chains'] for p in c['curve_xy']],float).reshape(-1,2)
    if not len(A) or not len(B):return dict(status='abstain_empty',reference_points=len(A),candidate_points=len(B))
    da=cKDTree(B).query(A)[0];db=cKDTree(A).query(B)[0];r=float(np.mean(da<=radius));p=float(np.mean(db<=radius))
    return dict(status='auxiliary_only',reference_points=len(A),candidate_points=len(B),reference_chains=len(a['chains']),candidate_chains=len(b['chains']),symmetric_capped_distance_px=float((np.minimum(da,cap).mean()+np.minimum(db,cap).mean())/2),reference_coverage=float(r),candidate_precision=float(p),f1=float(2*p*r/(p+r)) if p+r else 0.,radius_px=radius,cap_px=cap)
