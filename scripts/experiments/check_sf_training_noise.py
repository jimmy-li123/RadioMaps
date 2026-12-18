"""Paired static SF control: remove observation AWGN from train/validation only."""
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from scipy.spatial import cKDTree

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import config
from models.radio_map import RadioMapNet
from utils.metrics import add_fading,train_model,normalise_V
from scripts.checks.compare_sf_sydney_beam_capture import summarize

SOURCE=ROOT/'outputs/static/sf_r200_seed1_n1000'
OUT=ROOT/'outputs/static/sf_training_noise_control_seed1'


def main():
    OUT.mkdir(parents=True,exist_ok=True); torch.set_num_threads(4)
    calibration=json.loads((SOURCE/'calibration.json').read_text())
    with np.load(SOURCE/'positions.npz') as d: xy=d['xyz'][:,:2]; split=d['split']
    tr=split=='train'; va=split=='validation'; te=split=='test'
    raw=np.load(SOURCE/'CSI_raw.npy'); labels=np.load(SOURCE/'LoS.npy')[te]
    channels=add_fading((raw/calibration['channel_scale_train_max_abs']).astype(np.complex64),.1,seed=1)
    bounds=np.array(calibration['location_bounds_train'])
    x=((xy-bounds[0])/(bounds[1]-bounds[0])).astype(np.float32)
    noise=calibration['noise_power']; rng=np.random.default_rng(2)
    noisy=(channels+np.sqrt(noise/2)*(rng.standard_normal(channels.shape)+1j*rng.standard_normal(channels.shape))).astype(np.complex64)
    assert np.isclose(noise,np.mean(np.abs(channels[tr].astype(np.complex128))**2)/10**1.5)
    test=channels[te]; optimal=np.sum(np.abs(test[:,:,0,:].astype(np.complex128))**2,axis=-1)
    nearest=cKDTree(xy[tr]).query(xy[te])[0]
    results={}; arrays={}; histories={}
    for name,observations in [('baseline_replay',noisy),('no_observation_noise',channels)]:
        torch.manual_seed(1); np.random.seed(1)
        model=RadioMapNet(12,32)
        path=OUT/f'{name}.pth'; start=perf_counter()
        model,history=train_model(model,x[tr],observations[tr],x[va],observations[va],noise=noise,
                                  epochs=1000,batch_size=128,lr=.001,save_path=path,device='cpu')
        elapsed=perf_counter()-start; assert len(history['val_loss'])==1000
        model.eval()
        with torch.no_grad(): beams=normalise_V(model(torch.from_numpy(x[te])).numpy())
        actual=np.abs(np.matmul(test,beams)[:,:,0,0].astype(np.complex128))**2
        capture=actual/optimal
        assert np.isfinite(capture).all() and capture.min()>=0 and capture.max()<1+1e-5
        d=dict(capture=capture,optimal_snr=optimal/noise,rm_snr=actual/noise,los=labels,nearest_train_m=nearest)
        results[name]=dict(train_s=elapsed,best_epoch=int(np.argmin(history['val_loss'])+1),
                          groups={group:summarize(d,mask) for group,mask in [('overall',np.ones(len(labels),bool)),('LoS',labels),('NLoS',~labels)]})
        histories[name]=history
        arrays[name+'_capture']=capture; arrays[name+'_rm_se']=np.log2(1+actual/noise).mean(axis=1)
        if name=='baseline_replay':
            saved=torch.load(SOURCE/'RM_best.pth',map_location='cpu',weights_only=True)
            maxdiff=max(float((v-saved[k]).abs().max()) for k,v in model.state_dict().items())
            reference=json.loads((SOURCE/'results.json').read_text())
            assert np.isclose(results[name]['groups']['overall']['rate_percent'],reference['overall']['percent_of_optimum'],atol=1e-4)
            assert maxdiff<1e-6, maxdiff
            results[name]['max_checkpoint_absolute_difference']=maxdiff
            path.unlink()  # Scratch replay checkpoint; preserve the original baseline.
    summary=dict(purpose='Paired control: observation AWGN removed from train and validation, receiver noise retained in loss/evaluation',
                 fixed=dict(source=str(SOURCE.relative_to(ROOT)),seed=1,epochs=1000,n_train=1000,n_validation=200,n_test=300,
                            noise_power=noise,fading_ratio=.1,location_error_m=0,device='cpu',batch_size=128,learning_rate=.001),
                 source_sha256={name:hashlib.sha256((SOURCE/name).read_bytes()).hexdigest() for name in ['positions.npz','CSI_raw.npy','LoS.npy','RM_best.pth','calibration.json']},
                 caveat='One seed and fixed split; both training observations and validation checkpoint criterion change. This does not isolate Sionna versus scene/array/optimizer effects.',
                 runs=results)
    for group in ['overall','LoS','NLoS']:
        a=results['baseline_replay']['groups'][group]; b=results['no_observation_noise']['groups'][group]
        summary.setdefault('change_percentage_points',{})[group]={key: b[key]-a[key] for key in ['rate_percent','capture_mean_percent']}
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (OUT/'history.json').write_text(json.dumps(histories,indent=2)+'\n')
    np.savez_compressed(OUT/'evaluation.npz',los=labels,source_index=np.flatnonzero(te),optimal_se=np.log2(1+optimal/noise).mean(axis=1),**arrays)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    groups=['overall','LoS','NLoS']; ticks=np.arange(3)
    for shift,name,label in [(-.18,'baseline_replay','Observation noise'),(.18,'no_observation_noise','No observation noise')]:
        for ax,key,title in [(axes[0],'rate_percent','RM / optimal mean rate (%)'),(axes[1],'capture_mean_percent','Mean optimal beam power captured (%)')]:
            ax.bar(ticks+shift,[results[name]['groups'][g][key] for g in groups],width=.36,label=label)
            ax.set(xticks=ticks,xticklabels=groups,ylabel=title); ax.legend(fontsize=8)
    fig.suptitle('Stationary SF: train/validation observation-noise control, same evaluation noise')
    fig.savefig(OUT/'comparison.png',dpi=160); plt.close(fig)
    from utils.sf_explorer_data import export_comparison
    export_comparison("noise_control", OUT)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__': main()
