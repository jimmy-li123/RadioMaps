"""Explain stale/current RM differences using saved channels; no retraining/tracing."""
import json
import sys
from pathlib import Path
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from models.radio_map import RadioMapNet
from utils.metrics import normalise_V,add_fading

OUT=ROOT/'outputs/mobility/sf_ideal_r200_seed1'
STATIC=ROOT/'outputs/static/sf_r200_seed1_n1000'


def main():
    torch.set_num_threads(4)
    with np.load(OUT/'positions.npz') as d: p={k:d[k] for k in d.files}
    with np.load(OUT/'evaluation.npz') as d: e={k:d[k] for k in d.files}
    with np.load(OUT/'channels.npz') as d: raw=d['csi']
    calibration=json.loads((STATIC/'calibration.json').read_text())
    model=RadioMapNet(12,32); model.load_state_dict(torch.load(STATIC/'RM_best.pth',map_location='cpu',weights_only=True)); model.eval()
    bounds=np.array(calibration['location_bounds_train']); x=((p['xyz'][:,:2]-bounds[0])/(bounds[1]-bounds[0])).astype(np.float32)
    with torch.no_grad(): v=normalise_V(model(torch.from_numpy(x)).numpy())[:,:,:,0]
    m=p['mapping']; old=v[m[:,0]][:,None,:,:]; new=v[m[:,1:]]
    overlap=np.mean(np.abs(np.sum(old.conj()*new,axis=-1))**2,axis=-1)
    assert (overlap>=0).all() and (overlap<=1+1e-5).all()
    delta=e['predicted_se']-e['stale_se']
    xy=p['xyz'][:,:2]; old_xy=xy[m[:,0]]; new_xy=xy[m[:,1:]]
    displacement=np.linalg.norm(new_xy-old_xy[:,None,:],axis=-1)
    bearing=np.arctan2(xy[:,1]+257,xy[:,0]-322)
    angle=np.abs((bearing[m[:,1:]]-bearing[m[:,0],None]+np.pi)%(2*np.pi)-np.pi)*180/np.pi
    # Descriptive raw-channel-only comparator: old perfect-CSI MRT on later raw CSI.
    # Excludes the independent synthetic 0.1 fading used in main evaluation.
    h=raw[:,:,0,:].astype(np.complex128)
    old_h=h[m[:,0]][:,None,:,:]; later_h=h[m[:,1:]]
    old_mrt=old_h.conj()/np.maximum(np.linalg.norm(old_h,axis=-1,keepdims=True),1e-30)
    raw_held_capture=np.mean(np.abs(np.sum(later_h*old_mrt,axis=-1))**2/np.maximum(np.sum(np.abs(later_h)**2,axis=-1),1e-30),axis=-1)
    report=dict(purpose='Frozen-model beam overlap and per-trial rate changes, same saved ideal-navigation trials',
                note='Beam overlap is squared normalized complex inner product averaged over tones; 1 means equivalent beams up to phase. Bearing change is geometric BS-to-UE azimuth, not inferred NLoS beam direction.',
                raw_csi_note='Raw held-MRT comparator omits synthetic fading and measures power capture, not rate; a small RM update does not imply a stable physical channel.',rows=[])
    pct=lambda a:np.percentile(a,[10,50,90]).tolist()
    for j,age in enumerate(p['ages_s']):
        row=dict(age_ms=float(age*1000))
        for label,mask in [('all',np.ones(200,bool)),('LoS',e['later_los'][:,j]),('NLoS',~e['later_los'][:,j]),('turn',e['turn'][:,j])]:
            if not mask.any():continue
            row[label]=dict(n=int(mask.sum()),beam_overlap_p10_median_p90=pct(overlap[mask,j]),
                            displacement_p10_median_p90_m=pct(displacement[mask,j]),
                            bearing_change_p10_median_p90_deg=pct(angle[mask,j]),
                            delta_rate_p10_median_p90_bps_hz=pct(delta[mask,j]),mean_delta_rate_bps_hz=float(delta[mask,j].mean()),
                            fraction_improved_over_0p1_bps_hz=float(np.mean(delta[mask,j]>.1)),
                            fraction_worsened_over_0p1_bps_hz=float(np.mean(delta[mask,j]<-.1)),
                            raw_held_mrt_capture_p10_median_p90=pct(raw_held_capture[mask,j]),
                            stale_percent=float(100*e['stale_se'][mask,j].mean()/e['optimal_se'][mask,j].mean()),
                            predicted_percent=float(100*e['predicted_se'][mask,j].mean()/e['optimal_se'][mask,j].mean()))
        report['rows'].append(row)
    (OUT/'beam_diagnostic.json').write_text(json.dumps(report,indent=2)+'\n')
    np.savez_compressed(OUT/'beam_diagnostic.npz',overlap=overlap,delta_rate=delta,displacement_m=displacement,
                        bearing_change_deg=angle,raw_held_mrt_capture=raw_held_capture,ages_s=p['ages_s'],later_los=e['later_los'])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(12,4),constrained_layout=True)
    for label,mask,color in [('LoS',e['later_los'][:,-1],'tab:blue'),('NLoS',~e['later_los'][:,-1],'tab:orange')]:
        for ax,values in [(axes[0],overlap[mask,-1]),(axes[1],delta[mask,-1]),(axes[2],raw_held_capture[mask,-1])]:
            values=np.sort(values); ax.plot(values,np.arange(1,len(values)+1)/len(values),label=label,c=color)
    axes[0].set(xlabel='Old/new RM beam overlap',ylabel='Fraction of trials',xlim=(0,1))
    axes[1].set(xlabel='Predicted minus stale rate (bps/Hz)'); axes[1].axvline(0,c='0.6',ls='--')
    axes[2].set(xlabel='Old raw-CSI MRT: later power captured',xlim=(0,1))
    for ax in axes:ax.legend();ax.grid(alpha=.2)
    fig.suptitle('SF road-limit speeds, 500 ms report age: frozen RM diagnostic')
    fig.savefig(OUT/'beam_diagnostic.png',dpi=160);plt.close(fig)
    print(json.dumps(report['rows'][-1],indent=2))


if __name__=='__main__':main()
