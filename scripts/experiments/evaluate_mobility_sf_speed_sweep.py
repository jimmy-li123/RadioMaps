"""SF ideal-navigation speed stress test, fixed original noisy-trained RM.

Reuse the 200 previous start positions; travel at constant 5/15/30 m/s along
exact route segments. Ages .5/1 s. No CSI interpolation or model training.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.experiments import evaluate_mobility_sf_ideal as ideal
STATIC=ideal.STATIC
OLD=ROOT/'outputs/mobility/sf_ideal_r200_seed1'
OUT=ROOT/'outputs/mobility/sf_speed_sweep_seed1'
CASES=[(v,t) for v in [5.,15.,30.] for t in [.5,1.]]
DISTANCES=np.array(sorted({v*t for v,t in CASES}))


def save_json(name,d): (OUT/name).write_text(json.dumps(d,indent=2)+'\n')


def geometry(segments):
    start=np.array([s[2] for s in segments]); end=np.array([s[3] for s in segments])
    lengths=np.linalg.norm(end-start,axis=1); cumulative=np.r_[0,np.cumsum(lengths)]
    return start,end,lengths,cumulative


def along(g,arcs):
    start,end,lengths,cumulative=g
    ids=np.searchsorted(cumulative[1:],arcs,side='right').clip(max=len(lengths)-1)
    return start[ids]+((arcs-cumulative[ids])/lengths[ids])[:,None]*(end[ids]-start[ids]),ids


def prepare():
    from scripts.checks.compare_sionna_scenes import rasterise_by_mesh,scene_xml,BUILDING_MIN_M
    from scripts.checks.munich_overlay import to_index
    from scripts.checks.select_sf_probe_positions import terrain_mask
    routes,_=ideal.replay()
    with np.load(OLD/'positions.npz') as d: old={k:d[k] for k in d.files}
    with np.load(STATIC/'positions.npz') as d: train=d['xyz'][d['split']=='train',:2]
    heights,origin,ground=rasterise_by_mesh(scene_xml('san_francisco'),return_ground=True)
    tree=cKDTree(train)
    xyz=np.zeros((200,6,3)); xyz[:,0]=old['xyz'][old['mapping'][:,0]]
    valid=np.zeros((200,5),bool); turn=np.zeros((200,5),bool); predicted=np.zeros((200,5,2))
    reason=np.full((200,5),'route_end',dtype='<U32')
    for i,(route,t0) in enumerate(zip(old['route'],old['start_t'])):
        segments,last_time=routes[int(route)]; g=geometry(segments); starts,ends,lengths,cumulative=g
        k=int(np.searchsorted([s[1] for s in segments],t0,side='right'))
        s0=cumulative[k]+(t0-segments[k][0])/(segments[k][1]-segments[k][0])*lengths[k]
        last=int(np.searchsorted([s[1] for s in segments],last_time,side='right'))
        max_arc=cumulative[last]+(last_time-segments[last][0])/(segments[last][1]-segments[last][0])*lengths[last]
        for j,dist in enumerate(DISTANCES):
            if s0+dist>max_arc+1e-8:continue
            xy,ids=along(g,np.array([s0+dist])); end_k=int(ids[0])
            ix,iy=to_index(xy,origin)[0]
            if ix<0 or iy<0 or ix>=heights.shape[1] or iy>=heights.shape[0]:reason[i,j]='raster_bounds';continue
            xyz[i,j+1]=np.r_[xy[0],ground[iy,ix]+1.5]
            # Independent predictor walks the supplied distance through the route.
            remaining=float(dist); part=starts[k]+(s0-cumulative[k])/lengths[k]*(ends[k]-starts[k]); q=k
            while remaining>np.linalg.norm(ends[q]-part)+1e-10:
                remaining-=np.linalg.norm(ends[q]-part); q+=1; part=starts[q].copy()
            predicted[i,j]=part+remaining*(ends[q]-starts[q])/lengths[q]
            assert np.linalg.norm(predicted[i,j]-xy[0])<1e-6
            path,_=along(g,np.linspace(s0,s0+dist,max(2,int(np.ceil(dist/.25))+1)))
            px,py=to_index(path,origin).T
            if (heights[py,px]>BUILDING_MIN_M).any():reason[i,j]='building_on_path';continue
            if (np.linalg.norm(path-[322,-257],axis=1)>200+1e-8).any():reason[i,j]='outside_ring';continue
            if tree.query(xy)[0][0]<1.:reason[i,j]='within_1m_of_training';continue
            headings=np.arctan2((ends-starts)[k:end_k+1,1],(ends-starts)[k:end_k+1,0])
            turn[i,j]=bool(np.any(np.abs((np.diff(headings)+np.pi)%(2*np.pi)-np.pi)>np.deg2rad(30)))
            valid[i,j]=True; reason[i,j]='valid'
    indices=np.argwhere(valid)
    mask=terrain_mask(xyz[indices[:,0],indices[:,1]+1,:2])
    for (i,j),okay in zip(indices,mask):
        if not okay:valid[i,j]=False;reason[i,j]='outside_terrain'
    retained=np.c_[np.ones(200,bool),valid]
    unique,inverse=np.unique(xyz[retained],axis=0,return_inverse=True)
    mapping=np.full((200,6),-1,int);mapping[retained]=inverse
    np.savez_compressed(OUT/'positions.npz',xyz=unique,mapping=mapping,valid=valid,reason=reason,turn=turn,
                        predicted_xy=predicted,route=old['route'],start_original_t=old['start_t'],distances_m=DISTANCES)
    report=dict(n_original_starts=200,n_routes=20,seed=1,cases=[dict(speed_m_s=v,age_ms=t*1000,distance_m=v*t) for v,t in CASES],
                n_unique_positions=len(unique),n_common_starts=int(valid.all(1).sum()),training_time_s=0,
                trace_estimate_minutes=len(unique)*.43/60,
                source_ideal_manifest_sha256=hashlib.sha256((OLD/'manifest.json').read_bytes()).hexdigest(),
                checkpoint_sha256=hashlib.sha256((STATIC/'RM_best.pth').read_bytes()).hexdigest(),
                conditions='Same 200 starts and original observation-noise-trained RM; constant speed along route arc length, exact future route/speed, zero GPS error; receiver noise/scale/bounds/fading 0.1 unchanged. 15 and 30 m/s exceed local speed limits.',
                caveat='Per-distance valid subsets differ. Report common-subset results too. Synthetic fading has no physical temporal correlation; no Doppler/ICI/dynamic blockers. Sydney remains a different scene and snapped-channel experiment.',
                validity=[dict(distance_m=float(d),n=int(valid[:,j].sum()),reasons={str(k):int(n) for k,n in zip(*np.unique(reason[:,j],return_counts=True))}) for j,d in enumerate(DISTANCES)])
    save_json('manifest.json',report);print(json.dumps(report,indent=2),flush=True)


def trace():
    ideal.OUT=OUT
    ideal.trace()


def evaluate():
    import torch
    from models.radio_map import RadioMapNet
    from utils.metrics import add_fading,normalise_V,cal_SE,cal_opt_SE
    torch.set_num_threads(4)
    with np.load(OUT/'positions.npz') as d:p={k:d[k] for k in d.files}
    with np.load(OUT/'channels.npz') as d:raw=d['csi'];los=d['los']
    calibration=json.loads((STATIC/'calibration.json').read_text());noise=calibration['noise_power']
    h=add_fading((raw/calibration['channel_scale_train_max_abs']).astype(np.complex64),.1,seed=1)
    bounds=np.array(calibration['location_bounds_train']);x=((p['xyz'][:,:2]-bounds[0])/(bounds[1]-bounds[0])).astype(np.float32)
    model=RadioMapNet(12,32);model.load_state_dict(torch.load(STATIC/'RM_best.pth',map_location='cpu',weights_only=True));model.eval()
    with torch.no_grad():beams=normalise_V(model(torch.from_numpy(x)).numpy())
    valid=p['valid']; m=p['mapping']; stale=np.full((200,5),np.nan);pred=stale.copy();static_rate=stale.copy();opt=stale.copy();overlap=stale.copy();later=np.zeros((200,5),bool)
    for j,distance in enumerate(DISTANCES):
        keep=valid[:,j]; idx=m[keep,j+1]; target=h[idx]; v0=beams[m[keep,0]];v1=beams[idx]
        px=((p['predicted_xy'][keep,j]-bounds[0])/(bounds[1]-bounds[0])).astype(np.float32)
        with torch.no_grad(): vp=normalise_V(model(torch.from_numpy(px)).numpy())
        assert np.allclose(v1,vp,atol=1e-5,rtol=1e-5)
        stale[keep,j]=cal_SE(target,v0,noise);pred[keep,j]=cal_SE(target,vp,noise);static_rate[keep,j]=cal_SE(target,v1,noise);opt[keep,j]=cal_opt_SE(target,noise)
        assert np.allclose(pred[keep,j],static_rate[keep,j],rtol=1e-5,atol=1e-5)
        overlap[keep,j]=np.mean(np.abs(np.sum(v0[:,:,:,0].conj()*v1[:,:,:,0],axis=-1))**2,axis=-1)
        later[keep,j]=los[idx]
        assert np.all(stale[keep,j]<=opt[keep,j]+1e-4) and np.all(pred[keep,j]<=opt[keep,j]+1e-4)
    common=valid.all(1)
    syd=json.loads((ROOT/'outputs/mobility/naive_prediction/sydney_naive_prediction_n1024_loc0m.json').read_text())
    rows=[]
    for v,t in CASES:
        j=int(np.flatnonzero(DISTANCES==v*t)[0]);keep=valid[:,j]
        row=dict(speed_m_s=v,age_ms=t*1000,distance_m=v*t,n=int(keep.sum()),valid_fraction=float(keep.mean()))
        for name,mask in [('all',keep),('LoS',keep&later[:,j]),('NLoS',keep&~later[:,j]),('turn',keep&p['turn'][:,j]),('common',common)]:
            row[name]=dict(n=int(mask.sum()))
            if mask.any():
                a=float(100*stale[mask,j].mean()/opt[mask,j].mean());b=float(100*pred[mask,j].mean()/opt[mask,j].mean())
                row[name].update(stale_percent=a,predicted_percent=b,gain_pp=b-a,median_rm_beam_overlap=float(np.median(overlap[mask,j])))
        match=next(r for r in syd['rows'] if r['speed_m_s']==v and r['data_time_ms']==t*1000)
        row['Sydney']=dict(n=match['n_valid'],stale_percent=match['RM_stale_percent_optimal'],predicted_percent=match['RM_pred_percent_optimal'],gain_pp=match['RM_pred_percent_optimal']-match['RM_stale_percent_optimal'])
        rows.append(row)
    paired=[]
    for da,db in [(5.,15.),(5.,30.),(15.,30.)]:
        a=int(np.flatnonzero(DISTANCES==da)[0]);b=int(np.flatnonzero(DISTANCES==db)[0]);mask=valid[:,a]&valid[:,b]
        paired.append(dict(distances_m=[da,db],n=int(mask.sum()),results=[dict(distance_m=float(DISTANCES[j]),
                      stale_percent=float(100*stale[mask,j].mean()/opt[mask,j].mean()),
                      predicted_percent=float(100*pred[mask,j].mean()/opt[mask,j].mean())) for j in [a,b]]))
    save_json('results.json',dict(rows=rows,pairwise_common_starts=paired,n_common_all_distances=int(common.sum()),training_time_s=0,noise_power=noise,predicted_matches_true=True,
              caveat='Same SF model/calibration, changed speeds; primary valid cohorts vary by distance; common cohort fixed. Sydney populations and channel settings remain different.'))
    np.savez_compressed(OUT/'evaluation.npz',stale_se=stale,predicted_se=pred,true_se=static_rate,optimal_se=opt,valid=valid,common=common,overlap=overlap,later_los=later,turn=p['turn'],distances_m=DISTANCES,route=p['route'])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    for label in ['all','LoS','NLoS','common']:
        unique_rows={r['distance_m']:r for r in rows}
        order=sorted(unique_rows)
        axes[0].plot(order,[unique_rows[d][label].get('gain_pp',np.nan) for d in order],marker='o',label=label if label!='common' else f'common all distances (n={common.sum()})')
    axes[0].set(xlabel='Route distance moved (m)',ylabel='Predicted minus stale (percentage points)');axes[0].legend(fontsize=8)
    axes[1].plot(DISTANCES,[np.median(overlap[valid[:,j],j]) for j in range(5)],marker='o')
    axes[1].set(xlabel='Route distance moved (m)',ylabel='Median old/new RM beam overlap',ylim=(0,1))
    for ax in axes:ax.grid(alpha=.2)
    fig.suptitle('SF speed stress test: original RM and fixed noise, ideal navigation')
    fig.savefig(OUT/'comparison.png',dpi=160);plt.close(fig)
    from utils.sf_explorer_data import export_comparison
    export_comparison("speed", OUT)
    print(json.dumps(rows,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=['prepare','trace','evaluate']);args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True);{'prepare':prepare,'trace':trace,'evaluate':evaluate}[args.stage]()
