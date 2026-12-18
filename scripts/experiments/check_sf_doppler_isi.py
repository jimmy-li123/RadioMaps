"""Physical-path OFDM Doppler/ICI/ISI check on matched SF speed-sweep trials.

Integrates rectangular CP-OFDM waveforms analytically over the receiver FFT
window. Includes current-symbol intercarrier terms and preceding-symbol
terms, coherently summed over Sionna paths. No synthetic fading is assigned
arbitrary delay/Doppler. Original noisy-trained RM and receiver noise stay fixed.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
SOURCE=ROOT/'outputs/mobility/sf_speed_sweep_seed1'
STATIC=ROOT/'outputs/static/sf_r200_seed1_n1000'
OUT=ROOT/'outputs/mobility/sf_doppler_isi_seed1'
F=np.arange(12)*15000.
TU=1/15000.
CP=144/(2048*15000.)
METHODS=['stale_RM','updated_RM','snapshot_MRT_reference']
MODES=['snapshot_diagonal','finite_CP_no_Doppler','Doppler_uncorrected','Doppler_strongest_path_corrected']


def ofdm_matrices(a,tau,nu,beams,cp=CP):
    """Return H_q[k,j,method] from input symbol q<=0 to current FFT output.

    a: [ant,path]; tau: excess delays; nu: residual path Doppler.
    beams: [ant,input_tone,method]. Exact rectangular-symbol integral.
    """
    effective=np.einsum('ap,ajm->pjm',a,beams,optimize=True)
    period=TU+cp
    matrices=[]
    for q in range(0,-int(np.ceil(tau.max()/period))-2,-1):
        lo=np.maximum(0.,tau+q*period-cp);hi=np.minimum(TU,tau+q*period+TU)
        usable=np.flatnonzero(hi>lo)
        if not len(usable):
            if q==0:matrices.append(np.zeros((12,12,beams.shape[-1]),complex))
            continue
        total=np.zeros((12,12,beams.shape[-1]),complex)
        for first in range(0,len(usable),512):
            ids=usable[first:first+512]
            length=hi[ids]-lo[ids];mid=(hi[ids]+lo[ids])/2
            delta=nu[ids,None,None]+F[None,None,:]-F[None,:,None]
            integral=(length[:,None,None]/TU)*np.sinc(delta*length[:,None,None])*np.exp(2j*np.pi*delta*mid[:,None,None])
            phase=np.exp(-2j*np.pi*(tau[ids,None]+q*period)*F[None,:])
            total+=np.einsum('pkj,pjm->kjm',integral,effective[ids]*phase[:,:,None],optimize=True)
        matrices.append(total)
    return matrices


def energies(matrices):
    current=matrices[0]
    signal=np.abs(np.diagonal(current,axis1=0,axis2=1).T)**2
    ici=np.maximum(0.,np.sum(np.abs(current)**2,axis=1)-signal)
    isi=sum((np.sum(np.abs(h)**2,axis=1) for h in matrices[1:]),start=np.zeros_like(signal))
    return signal,ici,isi


def selftest():
    beams=np.ones((1,12,1),complex);a=np.ones((1,1),complex)
    zero=ofdm_matrices(a,np.array([0.]),np.array([0.]),beams)
    assert np.allclose(zero[0][:,:,0],np.eye(12),atol=1e-12)
    signal,ici,isi=energies(ofdm_matrices(a,np.array([CP/2]),np.array([0.]),beams))
    assert np.allclose(signal,1,atol=1e-12) and ici.max()<1e-12 and isi.max()==0
    delay=2*CP;doppler=350.
    channel=ofdm_matrices(a,np.array([delay]),np.array([doppler]),beams)
    assert energies(channel)[2].sum()>0
    single=ofdm_matrices(a,np.array([0.]),np.array([doppler]),beams)
    assert energies(single)[1].sum()>0
    assert np.allclose(np.diag(single[0][:,:,0]),np.sinc(doppler*TU)*np.exp(1j*np.pi*doppler*TU))
    # Independent numerical waveform integration, with different previous/current symbols.
    n=262144;t=(np.arange(n)+.5)*TU/n;j=2
    q=np.where(t-delay < -CP,-1,0)
    symbols=np.where(q==-1,.7+.2j,1-.3j)
    rx=symbols*np.exp(2j*np.pi*F[j]*(t-delay-q*(TU+CP)))*np.exp(2j*np.pi*doppler*t)
    numeric=np.mean(rx[:,None]*np.exp(-2j*np.pi*t[:,None]*F[None,:]),axis=0)
    analytic=channel[0][:,j,0]*(1-.3j)+channel[1][:,j,0]*(.7+.2j)
    error=float(np.max(np.abs(numeric-analytic)))
    assert error<3e-5,error
    # A timing-corrected pure common shift is exactly removable.
    assert np.allclose(ofdm_matrices(a,np.array([0.]),np.array([doppler-doppler]),beams)[0][:,:,0],np.eye(12),atol=1e-12)
    return dict(identity_passed=True,delay_within_cp_no_isi=True,long_delay_positive_isi=True,
                nonzero_doppler_positive_ici=True,common_shift_correction_passed=True,
                independent_waveform_max_complex_error=error)


def run():
    import torch
    from models.radio_map import RadioMapNet
    from utils.metrics import normalise_V
    from scripts.experiments.evaluate_mobility_sf_speed_sweep import geometry,along
    from scripts.experiments.evaluate_mobility_sf_ideal import replay
    torch.set_num_threads(4)
    OUT.mkdir(parents=True,exist_ok=True)
    checks=selftest()
    with np.load(SOURCE/'positions.npz') as d:p={k:d[k] for k in d.files}
    anchors=np.flatnonzero(p['valid'][:,[1,3,4]].all(1))
    assert len(anchors)==22
    calibration=json.loads((STATIC/'calibration.json').read_text());noise=calibration['noise_power'];scale=calibration['channel_scale_train_max_abs']
    bounds=np.array(calibration['location_bounds_train'])
    model=RadioMapNet(12,32);model.load_state_dict(torch.load(STATIC/'RM_best.pth',map_location='cpu',weights_only=True));model.eval()
    x=((p['xyz'][:,:2]-bounds[0])/(bounds[1]-bounds[0])).astype(np.float32)
    with torch.no_grad(): learned=normalise_V(model(torch.from_numpy(x)).numpy())[:,:,:,0]
    routes,_=replay()
    import sionna.rt as srt
    from sionna.rt import load_scene,PlanarArray,Transmitter,Receiver,PathSolver
    scene=load_scene(srt.scene.san_francisco);scene.frequency=3.5e9
    scene.tx_array=PlanarArray(num_rows=1,num_cols=32,horizontal_spacing=.5,vertical_spacing=.5,pattern='iso',polarization='V')
    scene.rx_array=PlanarArray(num_rows=1,num_cols=1,pattern='iso',polarization='V')
    scene.add(Transmitter(name='bs',position=[322.,-257.,52.],orientation=[0.,0.,0.]))
    rx=Receiver(name='ue',position=[322.,-257.,1.5],orientation=[0.,0.,0.]);scene.add(rx)
    for material in scene.radio_materials.values():material.scattering_coefficient=.2
    solver=PathSolver(deterministic=True)
    rows=[];stored=[];started=perf_counter()
    for speed,col in [(5.,1),(15.,3),(30.,4)]:
        for anchor in anchors:
            index=int(p['mapping'][anchor,col+1]);xyz=p['xyz'][index]
            segments,_=routes[int(p['route'][anchor])];g=geometry(segments)
            t0=p['start_original_t'][anchor];k=int(np.searchsorted([s[1] for s in segments],t0,side='right'))
            s0=g[3][k]+(t0-segments[k][0])/(segments[k][1]-segments[k][0])*g[2][k]
            end_xy,ids=along(g,np.array([s0+speed]));end=int(ids[0])
            assert np.allclose(end_xy[0],xyz[:2],atol=1e-7)
            velocity=np.r_[speed*(g[1][end]-g[0][end])/g[2][end],0.]
            rx.position=xyz.tolist();rx.velocity=velocity.tolist()
            paths=solver(scene,max_depth=5,samples_per_src=10000000,max_num_paths_per_src=10000000,synthetic_array=True,
                         los=True,specular_reflection=True,diffuse_reflection=True,refraction=False,diffraction=True,edge_diffraction=True,seed=1)
            # cir() includes the carrier-delay phase, which raw paths.a does not.
            cir,delays=paths.cir(normalize_delays=False,num_time_steps=1,out_type='numpy')
            all_a=np.asarray(cir).reshape(32,-1).astype(np.complex128)/scale
            tau=np.asarray(delays).reshape(-1).astype(float);nu=np.asarray(paths.doppler).reshape(-1).astype(float)
            valid=np.asarray(paths.valid).reshape(-1,len(tau))[0]&np.isfinite(tau)&(tau>=0)
            a=all_a[:,valid];tau=tau[valid];nu=nu[valid]
            assert np.isfinite(a).all() and np.isfinite(nu).all() and len(tau)>0
            assert np.max(np.abs(nu))<=speed*3.5e9/299792458.*(1+1e-5)
            h=(a@np.exp(-2j*np.pi*tau[:,None]*F[None,:])).T
            cfr=np.asarray(paths.cfr(frequencies=F,normalize=False,normalize_delays=False,out_type='numpy'))[0,0,0,:,0,:].T/scale
            err=float(np.linalg.norm(h-cfr)/np.linalg.norm(cfr));assert err<1e-4,err
            mrt=h.conj()/np.linalg.norm(h,axis=1,keepdims=True)
            beams=np.stack([learned[p['mapping'][anchor,0]].T,learned[index].T,mrt.T],axis=-1)
            weight=np.sum(np.abs(a)**2,axis=0);fcorr=float(nu[np.argmax(weight)])
            excess=tau-tau.min();mean=np.average(excess,weights=weight)
            rms=float(np.sqrt(np.average((excess-mean)**2,weights=weight)))
            n_paths=np.asarray(paths.valid).shape[-1]
            inter=np.asarray(paths.interactions).reshape(5,-1,n_paths)[:,0,:][:,valid]
            los=bool(np.any((inter==0).all(0)))
            matrices0=np.einsum('ap,pk,akm->km',a,np.exp(-2j*np.pi*excess[:,None]*F[None,:]),beams,optimize=True)
            diagonal=np.abs(matrices0)**2
            mode_energy=[(diagonal,np.zeros_like(diagonal),np.zeros_like(diagonal))]
            for residual in [np.zeros_like(nu),nu,nu-fcorr]:
                mode_energy.append(energies(ofdm_matrices(a,excess,residual,beams)))
            # Record full per-tone interference budgets for independent verification.
            budgets=np.array(mode_energy) # mode, component(signal/ICI/ISI), tone, method
            sinr=budgets[:,0]/(noise+budgets[:,1]+budgets[:,2])
            rate=np.log2(1+sinr).mean(axis=1) # mode,method
            row=dict(speed_m_s=speed,age_s=1.,distance_m=speed,anchor=int(anchor),route=int(p['route'][anchor]),
                     xyz_m=xyz.tolist(),velocity_m_s=velocity.tolist(),los=los,n_paths=int(len(tau)),
                     doppler_abs_max_hz=float(np.abs(nu).max()),strongest_path_doppler_hz=fcorr,
                     excess_delay_max_us=float(excess.max()*1e6),rms_delay_spread_us=rms*1e6,
                     path_power_beyond_cp_fraction=float(weight[excess>CP].sum()/weight.sum()),
                     cfr_reconstruction_relative_error=err,rate_bps_hz=rate.tolist())
            rows.append(row);stored.append(budgets)
            if len(rows)%5==0:print(f'Analysed {len(rows)}/66 endpoint channels in {perf_counter()-started:.1f}s',flush=True)
    budgets=np.stack(stored);rates=np.array([r['rate_bps_hz'] for r in rows]);labels=np.array([r['los'] for r in rows]);speeds=np.array([r['speed_m_s'] for r in rows])
    summary=[]
    for speed in [5.,15.,30.]:
        for group,mask in [('all',speeds==speed),('LoS',(speeds==speed)&labels),('NLoS',(speeds==speed)&~labels)]:
            if not mask.any():continue
            mean=rates[mask].mean(0)
            summary.append(dict(speed_m_s=speed,group=group,n=int(mask.sum()),mean_rate_bps_hz=mean.tolist(),
                                normal_cp_static_loss_percent=(100*(1-mean[1]/mean[0])).tolist(),
                                uncorrected_total_loss_percent=(100*(1-mean[2]/mean[0])).tolist(),
                                corrected_total_loss_percent=(100*(1-mean[3]/mean[0])).tolist(),
                                max_excess_delay_us=max(r['excess_delay_max_us'] for r in rows if r['speed_m_s']==speed and (group=='all' or r['los']==(group=='LoS'))),
                                max_path_power_beyond_cp_fraction=max(r['path_power_beyond_cp_fraction'] for r in rows if r['speed_m_s']==speed and (group=='all' or r['los']==(group=='LoS')))))
    no_interference=np.log2(1+budgets[:,:,0]/noise).mean(axis=2)
    for item in summary:
        mask=speeds==item['speed_m_s']
        if item['group']=='LoS':mask&=labels
        if item['group']=='NLoS':mask&=~labels
        reference=no_interference[mask].mean(axis=0)
        measured=rates[mask].mean(axis=0)
        item['interference_only_penalty_percent_by_mode_method']=(100*(reference-measured)/reference).tolist()
    report=dict(purpose='Local physical-path finite-CP OFDM check at retraced later positions; no additional phase evolution over report age',
                interference_penalty_note='Interference-only penalty uses the same desired-signal power within each mode; snapshot rate differences also include coherent within-symbol evolution and can be negative.',
                n_matched_starts=22,n_endpoint_channels=66,speeds_m_s=[5,15,30],age_s=1.,methods=METHODS,modes=MODES,
                subcarrier_offsets_hz=F.tolist(),useful_symbol_us=TU*1e6,cyclic_prefix_us=CP*1e6,cp_efficiency=TU/(TU+CP),
                receiver_noise=noise,training_time_s=0,run_s=perf_counter()-started,self_checks=checks,
                checkpoint_sha256=hashlib.sha256((STATIC/'RM_best.pth').read_bytes()).hexdigest(),
                assumptions=['Physical ray paths only: extra synthetic fading .1 omitted here because it has no delay/Doppler model; matched snapshot control also omits it.',
                             'Exact continuous-time rectangular CP-OFDM overlap integrals, all preceding symbols needed by traced delay support, coherent path sums; receiver treats ICI/ISI as noise.',
                             'Isolated 12 active tones, no adjacent resource blocks. Same candidate frequency-selective beam across current/preceding symbols. Rates per useful symbol; multiply by cp_efficiency for CP-adjusted values.',
                             'Ideal earliest-path timing. Corrected case removes the known strongest-path Doppler (ideal common frequency tracking); uncorrected case removes none.',
                             'Horizontal instantaneous velocity tangent to route; vertical velocity zero. Geometry retraced at data position, Doppler applied only within symbol to avoid double-counting report-age motion.',
                             'Snapshot MRT reference maximizes instantaneous diagonal gain; it is not an interference-aware optimum. One split/seed and 22 matched starts, not the full mobility dataset.'],
                sources=['https://www.etsi.org/deliver/etsi_ts/138200_138299/138211/17.06.00_60/ts_138211v170600p.pdf',
                         'https://nvlabs.github.io/sionna/v2.1.0/phy/tutorials/notebooks/MIMO_OFDM_Transmissions_over_CDL.html'],
                summary=summary,rows=rows)
    (OUT/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    np.savez_compressed(OUT/'interference_budgets.npz',budgets=budgets,rates=rates,los=labels,speed_m_s=speeds,noise=noise,methods=np.array(METHODS),modes=np.array(MODES))
    plot_report(report)
    from utils.sf_explorer_data import export_comparison
    export_comparison("doppler", OUT)
    print(json.dumps(summary,indent=2),flush=True)


def plot_report(report):
    summary=report['summary'];rows=report['rows']
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
    all_rows=[s for s in summary if s['group']=='all']
    for method,name in enumerate(METHODS[:2]):
        axes[0].plot([5,15,30],[s['interference_only_penalty_percent_by_mode_method'][2][method] for s in all_rows],marker='o',label=name+' no correction')
        axes[0].plot([5,15,30],[s['interference_only_penalty_percent_by_mode_method'][3][method] for s in all_rows],marker='x',ls='--',label=name+' common correction')
    axes[0].set(xlabel='Speed (m/s)',ylabel='ICI + ISI rate penalty (%)');axes[0].legend(fontsize=7)
    axes[1].hist([r['excess_delay_max_us'] for r in rows],bins=15);axes[1].axvline(CP*1e6,c='red',ls='--',label='Normal CP')
    axes[1].set(xlabel='Maximum excess path delay (μs)',ylabel='Endpoint channels');axes[1].legend(fontsize=8)
    for ax in axes:ax.grid(alpha=.2)
    fig.suptitle('SF Doppler / ICI / ISI physical-path diagnostic (22 matched starts)')
    fig.savefig(OUT/'comparison.png',dpi=160);plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--self-test',action='store_true');args=parser.parse_args()
    if args.self_test:print(json.dumps(selftest(),indent=2))
    else:run()
