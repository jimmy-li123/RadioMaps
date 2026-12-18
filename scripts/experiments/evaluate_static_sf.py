"""Stationary SF sanity test. Stages: prepare, trace, train; fixed splits, no GPS error."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / 'outputs/static/sf_r200_seed1_n1000'


def write_json(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2) + '\n')


def prepare():
    from scripts.checks.sf_road_trajectories import build_graph, SCENE_DIR
    from scripts.checks.compare_sionna_scenes import rasterise_by_mesh, scene_xml, BUILDING_MIN_M
    from scripts.checks.munich_overlay import to_index
    from scripts.checks.select_sf_probe_positions import terrain_mask
    nodes, edges, _ = build_graph(SCENE_DIR/'sf_osm_roads.geojson', SCENE_DIR/'sf_osm_roads_overlay.json')
    segments = sorted({tuple(sorted((a,b))) for a, links in edges.items() for b,_ in links})
    points = []
    for a,b in segments:
        length = np.linalg.norm(nodes[b]-nodes[a])
        n = max(1,int(np.ceil(length/.5)))
        points.append(nodes[a]+np.arange(n)[:,None]/n*(nodes[b]-nodes[a]))
    xy = np.unique(np.round(np.concatenate(points),6),axis=0)
    xy = xy[np.linalg.norm(xy-[322,-257],axis=1)<=200]
    heights, origin, ground = rasterise_by_mesh(scene_xml('san_francisco'),return_ground=True)
    ix,iy = to_index(xy,origin).T
    inside=(ix>=0)&(iy>=0)&(ix<heights.shape[1])&(iy<heights.shape[0])
    xy=xy[inside]; ix,iy=to_index(xy,origin).T
    xy=xy[heights[iy,ix]<=BUILDING_MIN_M]
    xy=xy[terrain_mask(xy)]
    rng=np.random.default_rng(1)
    tree=cKDTree(xy); blocked=np.zeros(len(xy),bool); picked=[]
    for i in rng.permutation(len(xy)):
        if blocked[i]: continue
        picked.append(i)
        blocked[tree.query_ball_point(xy[i],1.)]=True
        if len(picked)==1500: break
    if len(picked)!=1500: raise ValueError(f'Only {len(picked)} separated candidates')
    xy=xy[picked]; xy=xy[rng.permutation(1500)]
    ix,iy=to_index(xy,origin).T
    xyz=np.c_[xy,ground[iy,ix]+1.5]
    split=np.array(['train']*1000+['validation']*200+['test']*300)
    nearest=cKDTree(xy).query(xy,k=2)[0][:,1]
    assert nearest.min()>1.-1e-6
    bs=np.array([322.,-257.,52.])
    np.savez_compressed(OUT/'positions.npz',xyz=xyz,split=split,bs_xyz=bs)
    grid=json.loads((ROOT/'data/sydney/grid.json').read_text())
    scene=scene_xml('san_francisco')
    mesh_hashes={str(scene.relative_to(scene.parent)):hashlib.sha256(scene.read_bytes()).hexdigest()}
    import xml.etree.ElementTree as ET
    for item in ET.parse(scene).findall(".//shape/string[@name='filename']"):
        path=scene.parent/item.attrib['value']
        mesh_hashes[item.attrib['value']]=hashlib.sha256(path.read_bytes()).hexdigest()
    manifest=dict(scene='san_francisco',radius_m=200,seed=1,n_train=1000,n_validation=200,n_test=300,
                  min_position_separation_m=float(nearest.min()),sampling='Random sequential inhibition on 0.5m drivable-road samples, all splits together; no route weighting',
                  exact_locations=True,stationary=True,ue_height_agl_m=1.5,bs_xyz_m=bs.tolist(),
                  sydney_grid=grid,scene_and_mesh_sha256=mesh_hashes,
                  max_depth=5,samples_per_src=10000000,scattering_coefficient=.2,refraction=False,
                  array='Fixed orientation [0,0,0], 1x32 horizontal half-wavelength isotropic V-pol BS; single V-pol UE',
                  caveat='Static spatial interpolation sanity test, not held-out roads or moving-user evaluation. Sionna 3D array differs from Sydney azimuth-only model.')
    write_json('manifest.json',manifest)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,8),constrained_layout=True)
    for label,color in [('train','tab:blue'),('validation','tab:green'),('test','tab:orange')]:
        ax.scatter(*xy[split==label].T,s=7,c=color,label=f'{label} ({(split==label).sum()})')
    ax.scatter(*bs[:2],marker='*',s=140,c='red',label='BS')
    ax.add_patch(plt.Circle(bs[:2],200,fill=False,ls='--'))
    ax.set(xlabel='Scene x (m)',ylabel='Scene y (m)',aspect='equal',title='Stationary SF positions, ≥1 m separation')
    ax.legend(); fig.savefig(OUT/'positions.png',dpi=140); plt.close(fig)
    print(f'Prepared 1500 positions; nearest separation {nearest.min():.3f}m',flush=True)


def trace():
    import sionna.rt as srt
    import mitsuba as mi
    from sionna.rt import load_scene,PlanarArray,Transmitter,Receiver,PathSolver
    from scripts.checks.sf_route_csi_probe import peak_rss_mb
    with np.load(OUT/'positions.npz') as d: xyz=d['xyz']; bs=d['bs_xyz']
    manifest=json.loads((OUT/'manifest.json').read_text())
    freq=np.array(manifest['sydney_grid']['subcarrier_offsets_hz'])
    scene=load_scene(srt.scene.san_francisco); scene.frequency=3.5e9
    scene.tx_array=PlanarArray(num_rows=1,num_cols=32,horizontal_spacing=.5,vertical_spacing=.5,pattern='iso',polarization='V')
    scene.rx_array=PlanarArray(num_rows=1,num_cols=1,pattern='iso',polarization='V')
    scene.add(Transmitter(name='bs',position=bs.tolist(),orientation=[0.,0.,0.]))
    for material in scene.radio_materials.values(): material.scattering_coefficient=.2
    solver=PathSolver(deterministic=True); csi=[]; labels=[]; times=[]; repeat={}; start_all=perf_counter()
    rx=Receiver(name='ue0',position=xyz[0].tolist(),orientation=[0.,0.,0.]); scene.add(rx)
    for a in range(0,len(xyz),1):
        chunk=xyz[a:a+1]
        rx.position=chunk[0].tolist()
        start=perf_counter()
        def solve():
            paths=solver(scene,max_depth=5,samples_per_src=10000000,max_num_paths_per_src=10000000,synthetic_array=True,
                         los=True,specular_reflection=True,diffuse_reflection=True,refraction=False,diffraction=True,edge_diffraction=True,seed=1)
            h=np.asarray(paths.cfr(frequencies=freq,normalize=False,normalize_delays=False,out_type='numpy'))
            assert h.shape==(len(chunk),1,1,32,1,12),h.shape
            h=h[:,0,0,:,0,:].transpose(0,2,1)[:,:,None,:].copy()
            n=np.asarray(paths.valid).shape[-1]
            valid=np.asarray(paths.valid).reshape(len(chunk),-1,n)[:,0,:]
            interactions=np.asarray(paths.interactions).reshape(5,len(chunk),n)
            los=(valid & (interactions==0).all(axis=0)).any(axis=-1)
            return h,los
        h,los=solve(); elapsed=perf_counter()-start
        assert np.isfinite(h).all()
        assert (np.mean(np.abs(h)**2,axis=(1,2,3))>0).all(),f'Zero channels in batch {a}'
        if a==0:
            repeated,repeated_los=solve()
            repeat=dict(relative_l2_error=float(np.linalg.norm(repeated-h)/np.linalg.norm(h)),same_los=bool(np.array_equal(los,repeated_los)))
        csi.append(h); labels.append(los); times.append(elapsed)
        if a%80==0 or a+len(chunk)==len(xyz):
            np.savez_compressed(OUT/'trace_progress.npz',csi=np.concatenate(csi),los=np.concatenate(labels))
        if a%80==0 or a+len(chunk)==len(xyz):
            print(f'Traced {a+len(chunk)}/{len(xyz)}; elapsed {perf_counter()-start_all:.1f}s; RSS {peak_rss_mb():.0f}MiB',flush=True)
    csi=np.concatenate(csi); labels=np.concatenate(labels)
    np.save(OUT/'CSI_raw.npy',csi); np.save(OUT/'LoS.npy',labels)
    write_json('trace.json',dict(total_s=perf_counter()-start_all,batch_size=1,batch_times_s=times,peak_process_rss_mib=peak_rss_mb(),
                               repeat_first_batch=repeat,sionna_version=srt.__version__,mitsuba_variant=mi.variant(),
                               n_los=int(labels.sum()),n_nlos=int((~labels).sum()),all_finite=True,all_nonzero=True))
    print('Channel generation complete',flush=True)


def train():
    import torch
    import config
    from models.radio_map import RadioMapNet
    from utils.metrics import add_fading,train_model,cal_SE,cal_opt_SE
    torch.manual_seed(1); np.random.seed(1); torch.set_num_threads(4)
    with np.load(OUT/'positions.npz') as d: xy=d['xyz'][:,:2]; split=d['split']
    raw=np.load(OUT/'CSI_raw.npy'); los=np.load(OUT/'LoS.npy')
    tr=split=='train'; va=split=='validation'; te=split=='test'
    scale=float(np.abs(raw[tr]).max()); channels=add_fading((raw/scale).astype(np.complex64),.1,seed=1)
    noise=float(np.mean(np.abs(channels[tr].astype(np.complex128))**2)/10**(15/10))
    bounds=np.stack([xy[tr].min(0),xy[tr].max(0)]); x=((xy-bounds[0])/(bounds[1]-bounds[0])).astype(np.float32)
    rng=np.random.default_rng(2)
    noisy=(channels+np.sqrt(noise/2)*(rng.standard_normal(channels.shape)+1j*rng.standard_normal(channels.shape))).astype(np.complex64)
    # CPU handles complex tensors consistently; the small model does not require GPU training.
    device='cpu'; model=RadioMapNet(12,32)
    snr=10*np.log10(np.mean(np.abs(channels)**2,axis=(1,2,3))/noise)
    calibration=dict(channel_scale_train_max_abs=scale,location_bounds_train=bounds.tolist(),noise_power=noise,
                     reference_snr_db=15,fading_ratio=.1,loc_std_m=0,seed=1,
                     training_observation_noise='Fixed complex AWGN, variance fitted on training channels only; Sydney legacy add_noise used all-user power instead.',
                     snr_percentiles_db={label:np.percentile(snr[mask],[0,10,50,90,100]).tolist() for label,mask in [('train',tr),('validation',va),('test',te),('test_los',te&los),('test_nlos',te&~los)]})
    write_json('calibration.json',calibration)
    start=perf_counter()
    model,history=train_model(model,x[tr],noisy[tr],x[va],noisy[va],noise=noise,
                              epochs=config.EPOCHS_RM,batch_size=config.BATCH_SIZE,lr=config.LEARNING_RATE,
                              save_path=OUT/'RM_best.pth',device=device)
    train_s=perf_counter()-start
    write_json('history.json',history)
    assert len(history['val_loss'])==config.EPOCHS_RM,'Training interrupted before completion'
    model.eval()
    with torch.no_grad(): beams=model(torch.from_numpy(x[te])).numpy()
    assert np.allclose(np.sum(np.abs(beams/np.maximum(np.linalg.norm(beams,axis=2,keepdims=True),1e-30))**2,axis=2),1,atol=1e-5)
    from utils.metrics import normalise_V
    rates=cal_SE(channels[te],normalise_V(beams),noise); optimum=cal_opt_SE(channels[te],noise)
    assert np.isfinite(rates).all() and (rates<=optimum+1e-4).all()
    results=dict(scene='SF 200m',n_train=1000,n_validation=200,n_test=300,seed=1,stationary=True,loc_std_m=0,
                 epochs=len(history['val_loss']),best_epoch=int(np.argmin(history['val_loss'])+1),train_s=train_s,device=device,
                 model_parameters=sum(p.numel() for p in model.parameters()),batch_size=config.BATCH_SIZE,learning_rate=config.LEARNING_RATE,
                 caveat='One split/seed, exact locations; static interpolation sanity test. No direct absolute-rate comparison to Sydney.')
    for name,mask in [('overall',np.ones(te.sum(),bool)),('LoS',los[te]),('NLoS',~los[te])]:
        results[name]=dict(n=int(mask.sum()),rm_mean_bps_hz=float(rates[mask].mean()),perfect_csi_mean_bps_hz=float(optimum[mask].mean()),
                           percent_of_optimum=float(100*rates[mask].mean()/optimum[mask].mean()))
    write_json('results.json',results)
    np.savez_compressed(OUT/'evaluation.npz',source_index=np.flatnonzero(te),rm_se=rates,optimal_se=optimum,los=los[te],snr_db=snr[te])
    plot_results()
    from utils.sf_explorer_data import export_comparison
    export_comparison("static", OUT)
    print(json.dumps(results,indent=2),flush=True)


def plot_results():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    history=json.loads((OUT/'history.json').read_text())
    results=json.loads((OUT/'results.json').read_text())
    fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True)
    for key,label in [('train_loss','Training (noisy CSI)'),('val_loss','Validation (noisy CSI)')]:
        axes[0].plot(np.arange(1,len(history[key])+1),-np.array(history[key]),label=label)
    axes[0].axvline(results['best_epoch'],color='0.5',ls='--',label='Selected epoch')
    axes[0].set(xlabel='Epoch',ylabel='Mean training-objective rate (bps/Hz)'); axes[0].legend(fontsize=8)
    groups=['overall','LoS','NLoS']; x=np.arange(3)
    axes[1].bar(x-.18,[results[k]['rm_mean_bps_hz'] for k in groups],width=.36,label='Radio map')
    axes[1].bar(x+.18,[results[k]['perfect_csi_mean_bps_hz'] for k in groups],width=.36,label='Perfect CSI')
    axes[1].set(xticks=x,xticklabels=['All test users','LoS','NLoS'],ylabel='Held-out mean rate (bps/Hz)')
    axes[1].legend(fontsize=8)
    fig.suptitle('Stationary SF: 1,000 training / 200 validation / 300 test, exact locations, seed 1')
    fig.savefig(OUT/'results.png',dpi=160); plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('stage',choices=['prepare','trace','train']); args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    {'prepare':prepare,'trace':trace,'train':train}[args.stage]()
