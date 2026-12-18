"""Post-hoc beam capture/SNR diagnostic; frozen models, exact-location evaluation."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from models.radio_map import RadioMapNet
from utils.metrics import load_dataset,add_fading,normalise_loc,normalise_V
from utils.data_helpers import split_indices,load_loc_bounds

OUT=ROOT/'outputs/static/sf_sydney_beam_diagnostic'
SF=ROOT/'outputs/static/sf_r200_seed1_n1000'


def predict(path,x):
    model=RadioMapNet(12,32)
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)); model.eval()
    with torch.no_grad():
        return normalise_V(np.concatenate([model(torch.from_numpy(x[a:a+256].astype(np.float32))).numpy() for a in range(0,len(x),256)]))


def data(scene):
    if scene=='Sydney':
        xy,h,los=load_dataset('sydney')
        tr,_,te=split_indices(len(xy),n_train=1000)
        h=add_fading(h,.1,seed=1)
        noise=float(np.mean(np.abs(h[tr].astype(np.complex128))**2)/10**1.5)
        beam=predict(ROOT/'saved_models/RM_sydney_n1000.pth',normalise_loc(xy[te],load_loc_bounds('sydney')))
        h=h[te]; labels=los[te]==1
    else:
        with np.load(SF/'positions.npz') as d: xy=d['xyz'][:,:2]; split=d['split']
        tr=np.flatnonzero(split=='train'); te=np.flatnonzero(split=='test')
        calibration=json.loads((SF/'calibration.json').read_text())
        h=add_fading((np.load(SF/'CSI_raw.npy')/calibration['channel_scale_train_max_abs']).astype(np.complex64),.1,seed=1)[te]
        noise=calibration['noise_power']; labels=np.load(SF/'LoS.npy')[te]
        beam=predict(SF/'RM_best.pth',normalise_loc(xy[te],np.array(calibration['location_bounds_train'])))
    optimal=np.sum(np.abs(h[:,:,0,:].astype(np.complex128))**2,axis=-1)
    actual=np.abs(np.matmul(h,beam)[:,:,0,0].astype(np.complex128))**2
    capture=actual/np.maximum(optimal,1e-30)
    assert np.isfinite(capture).all() and capture.min()>=0 and capture.max()<=1+1e-5
    return dict(capture=capture,optimal_snr=optimal/noise,rm_snr=actual/noise,los=labels,
                nearest_train_m=cKDTree(xy[tr]).query(xy[te])[0])


def summarize(d,mask):
    capture=d['capture'][mask]; optimum=d['optimal_snr'][mask]; actual=d['rm_snr'][mask]
    opt_rate=np.log2(1+optimum).mean(axis=1); rm_rate=np.log2(1+actual).mean(axis=1)
    p=lambda a:np.percentile(a,[10,50,90]).tolist()
    result=dict(n=int(mask.sum()),rm_rate=float(rm_rate.mean()),optimal_rate=float(opt_rate.mean()),
                rate_percent=float(100*rm_rate.mean()/opt_rate.mean()),
                capture_mean_percent=float(100*capture.mean()),capture_p10_median_p90_percent=p(100*capture.mean(axis=1)),
                per_element_snr_p10_median_p90_db=p(10*np.log10(optimum.mean(axis=1)/32)),
                optimal_beam_snr_p10_median_p90_db=p(10*np.log10(optimum.mean(axis=1))),
                nearest_train_p10_median_p90_m=p(d['nearest_train_m'][mask]))
    # Fix each tone's perfect-beam SNR, preserving its measured capture ratio.
    # This changes evaluation noise hypothetically; no retraining or physical power claim.
    result['fixed_optimal_snr_rate_percent']={str(db):float(100*np.log2(1+capture*10**(db/10)).mean()/np.log2(1+10**(db/10))) for db in [0,10,20]}
    return result


def main():
    torch.set_num_threads(4); OUT.mkdir(parents=True,exist_ok=True)
    report=dict(conditions='Frozen Sydney and SF RM checkpoints; exact evaluation locations; fading ratio .1 seed 1; 1000 training positions each; no retraining.',
                caveats=['Sydney checkpoint trained with 1m location error; SF trained with exact locations. Different splits/scenes/array models remain confounded.',
                         'Fixed-optimal-SNR results are hypothetical post-hoc normalization of each tone, not a new calibrated experiment or causal attribution.'],scenes={})
    saved={}
    for scene in ['Sydney','SF']:
        d=data(scene); saved[scene]=d
        report['scenes'][scene]={name:summarize(d,mask) for name,mask in [('overall',np.ones(len(d['los']),bool)),('LoS',d['los']),('NLoS',~d['los'])]}
        for k,v in d.items(): saved[f'{scene}_{k}']=v
    # Keep only arrays in NPZ.
    np.savez_compressed(OUT/'per_user.npz',**{k:v for k,v in saved.items() if isinstance(v,np.ndarray)})
    (OUT/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
    for scene,color in [('Sydney','tab:blue'),('SF','tab:orange')]:
        d=saved[scene]; mask=~d['los']; cap=100*d['capture'][mask].mean(axis=1); snr=10*np.log10(d['optimal_snr'][mask].mean(axis=1)/32)
        for ax,x in [(axes[0],cap),(axes[1],snr)]:
            x=np.sort(x); ax.plot(x,np.arange(1,len(x)+1)/len(x),label=scene,color=color)
        s=report['scenes'][scene]['NLoS']; axes[2].plot([0,10,20],[s['fixed_optimal_snr_rate_percent'][str(db)] for db in [0,10,20]],marker='o',label=scene,color=color)
    axes[0].set(xlabel='NLoS beam power captured (%)',ylabel='Fraction of test users',xlim=(0,100))
    axes[1].set(xlabel='NLoS per-element SNR (dB)',ylabel='Fraction of test users')
    axes[2].set(xlabel='Hypothetical optimal-beam SNR (dB)',ylabel='RM / optimal mean rate (%)')
    for ax in axes: ax.legend(); ax.grid(alpha=.2)
    fig.suptitle('Frozen-model diagnostic: NLoS beam capture versus SNR (one split/seed)')
    fig.savefig(OUT/'comparison.png',dpi=160); plt.close(fig)
    print(json.dumps(report,indent=2))


if __name__=='__main__': main()
