"""Versioned saved-trial contract for the SF explorer.

New comparisons should call write_bundle(...), with arbitrary method names,
positions and a clearly named reference; the UI discovers explorer.json files.
Known evaluators use export_comparison() as a convenience adapter.
"""
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUTPUTS=ROOT/'outputs'
IDEAL=OUTPUTS/'mobility/sf_ideal_r200_seed1'
STATIC=OUTPUTS/'static/sf_r200_seed1_n1000'


def read_npz(path):
    with np.load(path,allow_pickle=False) as data:return {k:data[k] for k in data.files}


def write_bundle(directory,label,frames,reference_label,notes,bundle_id=None):
    directory=Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    for frame in frames:
        assert np.isfinite(frame['reference_rate']) and frame['reference_rate']>=0
        assert frame['rates'] and all(np.isfinite(v) and v>=0 for v in frame['rates'].values())
        assert np.isfinite(frame['start_xy']).all() and np.isfinite(frame['target_xy']).all()
    payload=dict(version=1,id=bundle_id or directory.resolve().relative_to(OUTPUTS).as_posix(),label=label,reference_label=reference_label,notes=notes,frames=frames)
    path=directory/'explorer.json'
    temporary=directory/'explorer.json.tmp'
    temporary.write_text(json.dumps(payload,indent=2,allow_nan=False)+'\n');temporary.replace(path)
    return path


def frame(anchor,route,speed,age,start,target,rates,reference,los,**extra):
    return dict(anchor=int(anchor),route=None if route is None else int(route),speed_m_s=float(speed),age_ms=float(age),
                start_xy=np.asarray(start,dtype=float).tolist(),target_xy=np.asarray(target,dtype=float).tolist(),
                positions={'Stale report':np.asarray(start,dtype=float).tolist(),'Predicted':np.asarray(target,dtype=float).tolist()},
                rates={k:float(v) for k,v in rates.items()},reference_rate=float(reference),los_end=bool(los),**extra)


def export_comparison(kind,directory):
    directory=Path(directory);frames=[]
    if kind=='static':
        p=read_npz(directory/'positions.npz');e=read_npz(directory/'evaluation.npz')
        for j,index in enumerate(e['source_index']):
            xy=p['xyz'][index,:2]
            frames.append(frame(index,None,0,0,xy,xy,{'Static RM (true location)':e['rm_se'][j]},e['optimal_se'][j],e['los'][j]))
        for item in frames:item['positions']={}
        return write_bundle(directory,'Static SF',frames,'Oracle (perfect current CSI)','Exact locations; original noisy-observation-trained RM; fading ratio 0.1. No movement.')
    if kind in ('ideal','speed'):
        p=read_npz(directory/'positions.npz');e=read_npz(directory/'evaluation.npz')
        if kind=='ideal':
            for i in range(len(p['route'])):
                for j,age in enumerate(p['ages_s']):
                    frames.append(frame(i,p['route'][i],p['speed'][i],age*1000,p['xyz'][p['mapping'][i,0],:2],p['xyz'][p['mapping'][i,j+1],:2],
                         {'Stale RM':e['stale_se'][i,j],'Predicted RM':e['predicted_se'][i,j],'Static RM (true location)':e['true_se'][i,j]},e['optimal_se'][i,j],e['later_los'][i,j],turn=bool(p['turn'][i,j])))
            return write_bundle(directory,'Road-speed mobility',frames,'Oracle (perfect current CSI)','Known route and exact speed; zero GPS error; fading 0.1; no within-symbol Doppler/ICI. Road speed shown at the report. Static RM means true-current-location RM; it equals predicted RM with ideal navigation.')
        static_rates=e.get('true_se')
        if static_rates is None:
            # Legacy ideal-navigation output proved predicted and true positions equal.
            report=json.loads((directory/'results.json').read_text())
            if not report.get('predicted_matches_true'):
                raise ValueError('Static RM rates must be exported explicitly when prediction is imperfect')
            static_rates=e['predicted_se']
        for speed in [5.,15.,30.]:
            for age in [.5,1.]:
                j=int(np.flatnonzero(p['distances_m']==speed*age)[0])
                for i in np.flatnonzero(p['valid'][:,j]):
                    frames.append(frame(i,p['route'][i],speed,age*1000,p['xyz'][p['mapping'][i,0],:2],p['xyz'][p['mapping'][i,j+1],:2],
                         {'Stale RM':e['stale_se'][i,j],'Predicted RM':e['predicted_se'][i,j],'Static RM (true location)':static_rates[i,j]},e['optimal_se'][i,j],e['later_los'][i,j],turn=bool(p['turn'][i,j])))
        return write_bundle(directory,'Speed stress test',frames,'Oracle (perfect current CSI)','5/15/30 m/s stress speeds; exact route; original RM and fading 0.1. No within-symbol Doppler/ICI. Invalid endpoints excluded; route distance differs from straight-line displacement. Static RM uses the true current location; ideal prediction gives the same beam.')
    if kind=='noise_control':
        p=read_npz(STATIC/'positions.npz');e=read_npz(directory/'evaluation.npz')
        for j,index in enumerate(e['source_index']):
            xy=p['xyz'][index,:2]
            frames.append(frame(index,None,0,0,xy,xy,{'Observation-noise-trained RM':e['baseline_replay_rm_se'][j],'No-observation-noise control':e['no_observation_noise_rm_se'][j]},e['optimal_se'][j],e['los'][j]))
        for item in frames:item['positions']={}
        return write_bundle(directory,'Training-noise control',frames,'Oracle (perfect current CSI)','Static diagnostic only. Both models have the same receiver noise and fading 0.1; no-observation-noise model is not the main baseline.')
    if kind=='doppler':
        report=json.loads((directory/'results.json').read_text());old=read_npz(IDEAL/'positions.npz')
        for row in report['rows']:
            i=row['anchor']
            for mode,name in enumerate(['Physical snapshot','Finite CP, no Doppler','Doppler uncorrected','Doppler compensated']):
                values=row['rate_bps_hz'][mode]
                frames.append(frame(i,row['route'],row['speed_m_s'],row['age_s']*1000,old['xyz'][old['mapping'][i,0],:2],row['xyz_m'][:2],
                    {'Stale RM':values[0],'Predicted RM':values[1],'Static RM (true location)':values[1]},values[2],row['los'],variant=name,
                    detail=f"Strongest-path Doppler {row['strongest_path_doppler_hz']:.1f} Hz; max excess delay {row['excess_delay_max_us']:.2f} us"))
        return write_bundle(directory,'Doppler / ISI diagnostic',frames,'Oracle snapshot-MRT reference (not interference-aware optimum)',
                            '22 matched starts. Physical ray paths only, no extra synthetic fading. Isolated 12-tone OFDM with 4.6875 us CP; compensated mode uses ideal strongest-path frequency correction. Static/current-location RM equals ideal predicted RM; the 100% oracle here is a snapshot-MRT reference, not an interference-aware optimum.')
    raise ValueError(f'Unknown comparison kind: {kind}')


def refresh_known(force=False):
    known=[('static',STATIC,'evaluation.npz'),('ideal',IDEAL,'evaluation.npz'),
           ('speed',OUTPUTS/'mobility/sf_speed_sweep_seed1','evaluation.npz'),
           ('noise_control',OUTPUTS/'static/sf_training_noise_control_seed1','evaluation.npz'),
           ('doppler',OUTPUTS/'mobility/sf_doppler_isi_seed1','results.json')]
    paths=[]
    for kind,directory,required in known:
        if (directory/required).exists() and (force or not (directory/'explorer.json').exists()):paths.append(export_comparison(kind,directory))
    return paths


def discover(root=OUTPUTS):
    """Any new version-1 bundle is usable without adding an adapter to the UI."""
    datasets=[]
    for path in sorted(Path(root).rglob('explorer.json')):
        data=json.loads(path.read_text())
        if data.get('version')!=1:continue
        variants=list(dict.fromkeys(f.get('variant','') for f in data['frames']))
        for variant in variants:
            item={k:v for k,v in data.items() if k!='frames'}
            item.update(key=data['id']+(':'+variant if variant else ''),label=variant or data['label'],
                        frames=[f for f in data['frames'] if f.get('variant','')==variant],source=str(path))
            if item['frames']:datasets.append(item)
    labels=[d['label'] for d in datasets]
    for dataset in datasets:
        if labels.count(dataset['label'])>1:dataset['label'] += ' ['+dataset['id']+']'
    return datasets
