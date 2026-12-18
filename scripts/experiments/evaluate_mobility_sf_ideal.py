"""Ideal-navigation route check with frozen noisy-observation-trained SF RM."""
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
OUT=ROOT/'outputs/mobility/sf_ideal_r200_seed1'
STATIC=ROOT/'outputs/static/sf_r200_seed1_n1000'
ROUTES=ROOT/'outputs/sionna/routes/sf_road_trajectories_r200_n300_seed0.npz'
AGES=np.array([.01,.05,.1,.2,.5])


def save_json(name,d): (OUT/name).write_text(json.dumps(d,indent=2)+'\n')


def replay():
    from scripts.checks.sf_road_trajectories import build_graph,drive,SCENE_DIR
    nodes,edges,ways=build_graph(SCENE_DIR/'sf_osm_roads.geojson',SCENE_DIR/'sf_osm_roads_overlay.json')
    starts=[(a,b,w) for a,links in edges.items() for b,w in links if np.linalg.norm((nodes[a]+nodes[b])/2-[322,-257])<=200]
    length=np.array([np.linalg.norm(nodes[b]-nodes[a]) for a,b,w in starts]); rng=np.random.default_rng(0)
    with np.load(ROUTES) as d: stored={k:d[k] for k in ['traj','t','xy']}
    kept=[]
    for attempt in range(6000):
        start=starts[rng.choice(len(starts),p=length/length.sum())]
        xy,t,s,v,h,w,segments=drive(rng,start,nodes,edges,ways,np.array([322,-257]),200,60,.1,return_segments=True)
        if len(s)<2 or s[-1]-s[0]<50: continue
        idx=stored['traj']==len(kept)
        assert np.allclose(xy,stored['xy'][idx],atol=1e-8)
        assert np.allclose(t,stored['t'][idx],atol=1e-8)
        kept.append((segments,t[-1]))
        if len(kept)==300: break
    assert len(kept)==300
    return kept,ways


def positions_at(segments,times):
    ends=np.array([s[1] for s in segments]); ids=np.searchsorted(ends,times,side='right').clip(max=len(segments)-1)
    xy=np.array([segments[i][2]+(t-segments[i][0])/(segments[i][1]-segments[i][0])*(segments[i][3]-segments[i][2]) for i,t in zip(ids,times)])
    return xy,ids


def prepare():
    from scripts.checks.compare_sionna_scenes import rasterise_by_mesh,scene_xml,BUILDING_MIN_M
    from scripts.checks.munich_overlay import to_index
    from scripts.checks.select_sf_probe_positions import terrain_mask
    routes,ways=replay()
    height,origin,ground=rasterise_by_mesh(scene_xml('san_francisco'),return_ground=True)
    with np.load(STATIC/'positions.npz') as d: training=d['xyz'][d['split']=='train',:2]
    tree=cKDTree(training); rng=np.random.default_rng(1); records=[]
    for route in rng.permutation(300):
        segments,duration=routes[route]
        times=np.arange(.5,duration-.5,.02)
        if len(times)<10: continue
        all_times=times[:,None]+np.r_[0,AGES][None,:]
        xy,segment_ids=positions_at(segments,all_times.ravel())
        ix,iy=to_index(xy,origin).T
        valid=(np.linalg.norm(xy-[322,-257],axis=1)<=200)&(height[iy,ix]<=BUILDING_MIN_M)&terrain_mask(xy)&(tree.query(xy)[0]>=1.)
        candidates=np.flatnonzero(valid.reshape(-1,6).all(axis=1))
        if len(candidates)<10: continue
        # Spread choices along the drive; require distinct starting times at least 0.5s apart.
        chosen=[]
        for target in np.linspace(times[candidates[0]],times[candidates[-1]],10):
            order=candidates[np.argsort(np.abs(times[candidates]-target))]
            for c in order:
                if all(abs(times[c]-times[j])>=.5 for j in chosen): chosen.append(int(c)); break
        if len(chosen)<10: continue
        for c in chosen:
            pos=xy.reshape(-1,6,2)[c]; ids=segment_ids.reshape(-1,6)[c]
            idx=to_index(pos,origin); xyz=np.c_[pos,ground[idx[:,1],idx[:,0]]+1.5]
            turn=[]
            for end in ids[1:]:
                headings=[np.arctan2(*(segments[k][3]-segments[k][2])[::-1]) for k in range(ids[0],end+1)]
                dh=np.diff(headings); turn.append(bool(np.any(np.abs((dh+np.pi)%(2*np.pi)-np.pi)>np.deg2rad(30))))
            records.append(dict(route=int(route),t=float(times[c]),xyz=xyz,segment=ids,
                                speed=float(ways[segments[ids[0]][4]]['speed_ms']),turn=turn))
        if len(records)==200: break
    if len(records)!=200: raise ValueError(f'Only {len(records)} valid starts; minimum separation/routing criteria not met')
    for r in records:
        path,_=positions_at(routes[r['route']][0],np.linspace(r['t'],r['t']+.5,101))
        ix,iy=to_index(path,origin).T
        assert (height[iy,ix]<=BUILDING_MIN_M).all(), 'Road path crosses building raster cell'
        assert (np.linalg.norm(path-[322,-257],axis=1)<=200).all()
    xyz=np.stack([r['xyz'] for r in records]); flat=xyz.reshape(-1,3)
    unique,inverse=np.unique(flat,axis=0,return_inverse=True)
    np.savez_compressed(OUT/'positions.npz',xyz=unique,mapping=inverse.reshape(200,6),route=np.array([r['route'] for r in records]),
                        start_t=np.array([r['t'] for r in records]),speed=np.array([r['speed'] for r in records]),
                        turn=np.array([r['turn'] for r in records]),ages_s=AGES)
    manifest=dict(seed=1,n_routes=20,n_starts=200,ages_s=AGES.tolist(),n_unique_positions=len(unique),
                  training_time_s=0,estimated_trace_minutes=len(unique)*.44/60,
                  min_train_separation_m=float(tree.query(unique[:,:2])[0].min()),
                  route_source=str(ROUTES.relative_to(ROOT)),route_sha256=hashlib.sha256(ROUTES.read_bytes()).hexdigest(),
                  checkpoint_sha256=hashlib.sha256((STATIC/'RM_best.pth').read_bytes()).hexdigest(),
                  conditions='Exact position and route/speed schedule; road limits; no GPS error. All 300 original drives replayed and checked before selection; exact road-segment interpolation, no CSI interpolation.',
                  caveat='Diagnostic route subset filtered to valid endpoints >=1m from training points, not unbiased traffic sampling. Moving users in static geometry; no Doppler/ICI or traffic. Predicted RM must equal true-location RM under ideal inputs.',
                  source_static_manifest_sha256=hashlib.sha256((STATIC/'manifest.json').read_bytes()).hexdigest())
    save_json('manifest.json',manifest); print(json.dumps(manifest,indent=2),flush=True)


def trace():
    import sionna.rt as srt
    from sionna.rt import load_scene,PlanarArray,Transmitter,Receiver,PathSolver
    from scripts.checks.sf_route_csi_probe import peak_rss_mb
    with np.load(OUT/'positions.npz') as d: xyz=d['xyz']
    with np.load(STATIC/'positions.npz') as d: bs=d['bs_xyz']
    frequencies=np.array(json.loads((STATIC/'manifest.json').read_text())['sydney_grid']['subcarrier_offsets_hz'])
    scene=load_scene(srt.scene.san_francisco); scene.frequency=3.5e9
    scene.tx_array=PlanarArray(num_rows=1,num_cols=32,horizontal_spacing=.5,vertical_spacing=.5,pattern='iso',polarization='V')
    scene.rx_array=PlanarArray(num_rows=1,num_cols=1,pattern='iso',polarization='V')
    scene.add(Transmitter(name='bs',position=bs.tolist(),orientation=[0.,0.,0.]))
    rx=Receiver(name='ue',position=xyz[0].tolist(),orientation=[0.,0.,0.]); scene.add(rx)
    for m in scene.radio_materials.values(): m.scattering_coefficient=.2
    solver=PathSolver(deterministic=True); channels=[]; labels=[]; started=perf_counter(); repeat={}
    for i,pos in enumerate(xyz):
        rx.position=pos.tolist()
        def solve():
            paths=solver(scene,max_depth=5,samples_per_src=10000000,max_num_paths_per_src=10000000,synthetic_array=True,los=True,
                         specular_reflection=True,diffuse_reflection=True,refraction=False,diffraction=True,edge_diffraction=True,seed=1)
            cfr=np.asarray(paths.cfr(frequencies=frequencies,normalize=False,normalize_delays=False,out_type='numpy'))
            assert cfr.shape==(1,1,1,32,1,12)
            h=cfr[0,0,0,:,0,:].T[:,None,:].copy()
            n=np.asarray(paths.valid).shape[-1]
            valid=np.asarray(paths.valid).reshape(-1,n)[0]
            interactions=np.asarray(paths.interactions).reshape(5,-1,n)[:,0]
            los=bool(np.any(valid&(interactions==0).all(0)))
            return h,los
        h,los=solve(); assert np.isfinite(h).all() and np.mean(np.abs(h)**2)>0
        if i==0:
            h2,l2=solve(); repeat=dict(relative_l2_error=float(np.linalg.norm(h2-h)/np.linalg.norm(h)),same_los=los==l2)
        channels.append(h); labels.append(los)
        if i%100==0: np.savez_compressed(OUT/'trace_progress.npz',csi=np.array(channels),los=np.array(labels))
        if i%100==0 or i==len(xyz)-1: print(f'Traced {i+1}/{len(xyz)} in {perf_counter()-started:.1f}s',flush=True)
    np.savez_compressed(OUT/'channels.npz',csi=np.array(channels),los=np.array(labels))
    save_json('trace.json',dict(elapsed_s=perf_counter()-started,repeat=repeat,peak_process_rss_mib=peak_rss_mb(),all_finite_nonzero=True))


def evaluate():
    import torch
    from models.radio_map import RadioMapNet
    from utils.metrics import add_fading,normalise_V,cal_SE,cal_opt_SE
    torch.set_num_threads(4)
    with np.load(OUT/'positions.npz') as d: pos={k:d[k] for k in d.files}
    with np.load(OUT/'channels.npz') as d: raw=d['csi']; los=d['los']
    calibration=json.loads((STATIC/'calibration.json').read_text()); noise=calibration['noise_power']
    h=add_fading((raw/calibration['channel_scale_train_max_abs']).astype(np.complex64),.1,seed=1)
    bounds=np.array(calibration['location_bounds_train']); x=((pos['xyz'][:,:2]-bounds[0])/(bounds[1]-bounds[0])).astype(np.float32)
    model=RadioMapNet(12,32); model.load_state_dict(torch.load(STATIC/'RM_best.pth',map_location='cpu',weights_only=True)); model.eval()
    with torch.no_grad(): beams=normalise_V(model(torch.from_numpy(x)).numpy())
    m=pos['mapping']; target=h[m[:,1:].ravel()]; stale=np.repeat(beams[m[:,0]],5,axis=0)
    # Independently advance through the known road segments and their speed schedule.
    routes,ways=replay(); predicted_xy=[]
    for route,t0 in zip(pos['route'],pos['start_t']):
        segments,_=routes[int(route)]
        for age in AGES:
            k=int(np.searchsorted([seg[1] for seg in segments],t0,side='right'))
            t=float(t0); remaining=float(age)
            while remaining>segments[k][1]-t+1e-12:
                remaining-=segments[k][1]-t; k+=1; t=segments[k][0]
            seg=segments[k]
            predicted_xy.append(seg[2]+((t-seg[0])+remaining)*ways[seg[4]]['speed_ms']*(seg[3]-seg[2])/np.linalg.norm(seg[3]-seg[2]))
    predicted_xy=np.array(predicted_xy)
    true_xy=pos['xyz'][m[:,1:].ravel(),:2]
    max_position_error=float(np.max(np.linalg.norm(predicted_xy-true_xy,axis=1)))
    assert max_position_error<1e-6,max_position_error
    predicted_x=((predicted_xy-bounds[0])/(bounds[1]-bounds[0])).astype(np.float32)
    with torch.no_grad(): predicted=normalise_V(model(torch.from_numpy(predicted_x)).numpy())
    true=beams[m[:,1:].ravel()]
    assert np.allclose(predicted,true,atol=1e-5,rtol=1e-5)
    stale_rate=cal_SE(target,stale,noise).reshape(200,5); current_rate=cal_SE(target,true,noise).reshape(200,5)
    predicted_rate=cal_SE(target,predicted,noise).reshape(200,5)
    assert np.allclose(predicted_rate,current_rate,atol=1e-5,rtol=1e-5)
    optimum=cal_opt_SE(target,noise).reshape(200,5)
    assert (stale_rate<=optimum+1e-4).all() and (current_rate<=optimum+1e-4).all()
    later_los=los[m[:,1:]]; change=los[m[:,0],None]!=later_los
    records=[]
    for j,age in enumerate(AGES):
        row=dict(age_ms=float(age*1000),n=200)
        for label,mask in [('all',np.ones(200,bool)),('LoS',later_los[:,j]),('NLoS',~later_los[:,j]),('turn',pos['turn'][:,j]),('los_change',change[:,j])]:
            row[label]=dict(n=int(mask.sum()))
            if mask.any(): row[label].update(stale_percent=float(100*stale_rate[mask,j].mean()/optimum[mask,j].mean()),
                                            predicted_and_true_percent=float(100*current_rate[mask,j].mean()/optimum[mask,j].mean()),
                                            stale_bps_hz=float(stale_rate[mask,j].mean()),predicted_bps_hz=float(current_rate[mask,j].mean()))
        records.append(row)
    result=dict(rows=records,predicted_equals_true=True,max_prediction_position_error_m=max_position_error,noise_power=noise,training_time_s=0,
                timing='t_position=start_t; t_beam=t_data=start_t+report_age; no radio pilot in these RM comparisons',
                speed_ms_values=np.unique(pos['speed']).tolist(),caveat='Known route and exact speed; prediction is oracle geometry, not a learned tracking result. Fixed noisy-observation-trained RM; CSI from data positions only.')
    save_json('results.json',result)
    np.savez_compressed(OUT/'evaluation.npz',stale_se=stale_rate,predicted_se=predicted_rate,true_se=current_rate,optimal_se=optimum,
                        later_los=later_los,los_change=change,turn=pos['turn'],route=pos['route'],ages_s=AGES,
                        t_position=pos['start_t'],t_beam=pos['start_t'][:,None]+AGES,t_data=pos['start_t'][:,None]+AGES)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4),constrained_layout=True)
    for label,style in [('all','-'),('LoS','--'),('NLoS',':')]:
        ax.plot(AGES*1000,[r[label]['stale_percent'] for r in records],style,marker='o',label=label+' stale')
        ax.plot(AGES*1000,[r[label]['predicted_and_true_percent'] for r in records],style,marker='x',label=label+' predicted/true')
    ax.set(xlabel='Location report age (ms)',ylabel='Mean rate / perfect CSI (%)',title='SF ideal navigation: fixed RM, road speed limits'); ax.legend(fontsize=8); ax.grid(alpha=.2)
    fig.savefig(OUT/'comparison.png',dpi=160); plt.close(fig)
    from utils.sf_explorer_data import export_comparison
    export_comparison("ideal", OUT)
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('stage',choices=['prepare','trace','evaluate']); args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True); {'prepare':prepare,'trace':trace,'evaluate':evaluate}[args.stage]()
