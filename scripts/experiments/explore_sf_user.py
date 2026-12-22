"""Interactive saved-trial SF explorer; no CSI snapping or live ray tracing.

Run normally for the window; --save PATH exports a headless preview.
New comparisons publish outputs/**/explorer.json through utils.sf_explorer_data.
Only saved speed/age scenarios are selectable. No untested GPS/Kalman results.
"""
import argparse
import json
import os
import sys
import tempfile
import textwrap
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'tor-mpl-cache'))
import matplotlib
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from utils.sf_explorer_data import discover,refresh_known,read_npz


class Explorer:
    def __init__(self,seed=1):
        self.rng=np.random.default_rng(seed);self.datasets=[];self.reload()
        from scripts.checks.compare_sionna_scenes import rasterise_by_mesh,scene_xml,BUILDING_MIN_M
        self.heights,self.origin,self.ground_z=rasterise_by_mesh(scene_xml('san_francisco'),return_ground=True)
        self.building=self.heights>BUILDING_MIN_M
        self.extent=(self.origin[0],self.origin[0]+self.heights.shape[1],self.origin[1],self.origin[1]+self.heights.shape[0])
        route_data=read_npz(ROOT/'outputs/sionna/routes/sf_road_trajectories_r200_n300_seed0.npz')
        self.routes={int(k):route_data['xy'][route_data['traj']==k] for k in np.unique(route_data['traj'])}
        self.bs=route_data['bs_xyz'][:2]
        self.bs_z=float(route_data['bs_xyz'][2])
        static=read_npz(ROOT/'outputs/static/sf_r200_seed1_n1000/positions.npz')
        self.training_xy=static['xyz'][static['split']=='train',:2]
        self.training_los=np.load(ROOT/'outputs/static/sf_r200_seed1_n1000/LoS.npy')[static['split']=='train']

    def reload(self):
        self.datasets=discover()
        if not self.datasets:raise RuntimeError('No explorer bundles: run with --refresh-data after generating comparisons')
        self.signature=self.file_signature()

    @staticmethod
    def file_signature():
        return tuple((str(p),p.stat().st_mtime_ns) for p in sorted((ROOT/'outputs').rglob('explorer.json')))

    def choose_dataset(self,text):
        exact=[d for d in self.datasets if d['key']==text or d['label']==text]
        key_matches=[d for d in self.datasets if text.lower() in d['key'].lower()]
        matches=exact or key_matches or [d for d in self.datasets if text.lower() in d['label'].lower()]
        if len(matches)!=1:raise ValueError('Comparison must match one of: '+', '.join(d['label'] for d in self.datasets))
        return matches[0]

    @staticmethod
    def frames(dataset,speed,age,route=None,los='All'):
        return [f for f in dataset['frames'] if np.isclose(f['speed_m_s'],speed) and np.isclose(f['age_ms'],age)
                and (route is None or f['route']==route) and (los=='All' or f['los_end']==(los=='LoS'))]


def _method_color(active_method,pilot_triggered=False):
    if pilot_triggered or (active_method and 'TRIGGERED' in active_method.upper()):return '#9467bd'
    if active_method and 'GBM' in active_method.upper():return '#2ca02c'
    return '#1f77b4'


def _cast_2d_rays(origins,dirs,max_dists,building,heights,ground_z,origin_xy,z_start,z_end,step_m=1.0,min_hit_m=0.0):
    """Vectorised 3D-elevation-aware ray march against building footprints; returns (hit_dists, hit_mask, hit_normals)."""
    n_rays=len(dirs)
    max_steps=max(1,int(np.ceil(float(np.max(max_dists))/step_m)))
    t=np.arange(1,max_steps+1,dtype=float)*step_m  # (S,)
    pts=origins[None,:,:]+t[:,None,None]*dirs[None,:,:]
    ix=np.floor(pts[:,:,0]-origin_xy[0]).astype(int)
    iy=np.floor(pts[:,:,1]-origin_xy[1]).astype(int)
    h,w=building.shape
    in_b=(ix>=0)&(ix<w)&(iy>=0)&(iy<h)
    # Linearly interpolate ray elevation from BS rooftop down toward UE height
    frac=np.clip(t[:,None]/np.maximum(max_dists[None,:],1.0),0.0,1.0)
    z_ray=z_start+(z_end-z_start)*frac
    occ=np.zeros((max_steps,n_rays),dtype=bool)
    b_top=np.zeros((max_steps,n_rays),dtype=float)
    b_top[in_b]=ground_z[iy[in_b],ix[in_b]]+heights[iy[in_b],ix[in_b]]
    occ[in_b]=building[iy[in_b],ix[in_b]]&(b_top[in_b]>z_ray[in_b])
    # Skip the BS's own rooftop footprint (wait until ray has cleared min_hit_m)
    occ &= (t[:,None]>=min_hit_m)&(t[:,None]<=max_dists[None,:])
    hit_mask=occ.any(axis=0)
    first_idx=np.argmax(occ,axis=0)
    hit_dists=np.where(hit_mask,t[first_idx],max_dists)
    normals=np.zeros((n_rays,2),dtype=float)
    if hit_mask.any():
        hi=np.flatnonzero(hit_mask)
        hx=np.clip(ix[first_idx[hi],hi],1,w-2)
        hy=np.clip(iy[first_idx[hi],hi],1,h-2)
        gx=(building[hy,hx+1].astype(float)-building[hy,hx-1].astype(float))
        gy=(building[hy+1,hx].astype(float)-building[hy-1,hx].astype(float))
        nvec=np.column_stack([-gx,-gy])
        nrm=np.linalg.norm(nvec,axis=1,keepdims=True)
        bad=(nrm[:,0]<1e-6)
        nvec[bad]=-dirs[hi[bad]]
        nrm[bad]=1.0
        nvec=nvec/nrm
        flip=(np.sum(nvec*dirs[hi],axis=1)>0)
        nvec[flip]*=-1.0
        normals[hi]=nvec
    return hit_dists,hit_mask,normals


def _draw_beam_fan(ax_map,viewer,target_xy,ang_deg,gain_norm,color):
    from matplotlib.patches import Polygon
    bs_xy=viewer.bs
    ang_rad=np.deg2rad(np.asarray(ang_deg,dtype=float))
    gain=np.clip(np.asarray(gain_norm,dtype=float),0.0,1.0)
    x_sign=-1.0 if (target_xy[0]-bs_xy[0])<0 else 1.0
    keep=(np.cos(ang_rad)*x_sign)>=-0.05
    ang_k=ang_rad[keep];gain_k=gain[keep]
    if len(ang_k)<2:return
    order=np.argsort(ang_k);ang_k=ang_k[order];gain_k=gain_k[order]
    r_max=max(55.0,float(np.linalg.norm(target_xy-bs_xy))*1.20)
    dirs=np.column_stack([np.cos(ang_k),np.sin(ang_k)])
    origins=np.repeat(bs_xy[None,:],len(ang_k),axis=0)
    # Estimate UE ground z + 1.5 m
    tx=int(np.clip(np.floor(target_xy[0]-viewer.origin[0]),0,viewer.ground_z.shape[1]-1))
    ty=int(np.clip(np.floor(target_xy[1]-viewer.origin[1]),0,viewer.ground_z.shape[0]-1))
    ue_z=float(viewer.ground_z[ty,tx])+1.5
    ray_reach=r_max*(0.06+0.94*gain_k)
    wall_d,hit_mask,normals=_cast_2d_rays(origins,dirs,ray_reach,viewer.building,viewer.heights,viewer.ground_z,
                                          viewer.origin,viewer.bs_z,ue_z,step_m=1.0,min_hit_m=6.0)
    # Layered translucent polygons clipped at building walls -> smooth radial strength fade
    for idx,(scale,alpha) in enumerate([(1.0,0.16),(0.74,0.20),(0.48,0.24),(0.24,0.28)]):
        r=np.minimum(wall_d,ray_reach*scale)
        pts=np.vstack([bs_xy,bs_xy+dirs*r[:,None],bs_xy])
        ax_map.add_patch(Polygon(pts,closed=True,facecolor=color,edgecolor='none',alpha=alpha,zorder=3,
                                 label='Active 32-ant beam' if idx==0 else None))
    # Highlight the 3 dB main-lobe margin of error with crisp edge lines
    main=gain_k>=0.5
    if np.any(main):
        mi=np.flatnonzero(main)
        for edge_i in (mi[0],mi[-1]):
            ep=bs_xy+dirs[edge_i]*wall_d[edge_i]
            ax_map.plot([bs_xy[0],ep[0]],[bs_xy[1],ep[1]],color=color,lw=1.1,ls='--',alpha=0.75,zorder=4)
    # First-bounce specular reflections off building walls for strong beam rays (gain >= 0.30)
    refl_idx=np.flatnonzero(hit_mask&(gain_k>=0.30)&(wall_d<ray_reach-2.0))
    if len(refl_idx)>0:
        hit_pts=bs_xy+dirs[refl_idx]*wall_d[refl_idx,None]
        d_in=dirs[refl_idx];n_hat=normals[refl_idx]
        d_ref=d_in-2.0*np.sum(d_in*n_hat,axis=1,keepdims=True)*n_hat
        d_ref=d_ref/np.maximum(np.linalg.norm(d_ref,axis=1,keepdims=True),1e-9)
        rem_d=np.maximum(0.0,(ray_reach[refl_idx]-wall_d[refl_idx])*0.90)
        z_hit=viewer.bs_z+(ue_z-viewer.bs_z)*np.clip(wall_d[refl_idx]/np.maximum(ray_reach[refl_idx],1.0),0.0,1.0)
        ref_orig=hit_pts+n_hat*1.5
        ref_d,_,_=_cast_2d_rays(ref_orig,d_ref,rem_d,viewer.building,viewer.heights,viewer.ground_z,
                                viewer.origin,float(np.mean(z_hit)),ue_z,step_m=1.0,min_hit_m=2.0)
        ref_end=ref_orig+d_ref*ref_d[:,None]
        for j in range(len(refl_idx)):
            a_val=float(0.22+0.48*gain_k[refl_idx[j]])
            ax_map.plot([hit_pts[j,0],ref_end[j,0]],[hit_pts[j,1],ref_end[j,1]],
                        color=color,lw=2.0,alpha=a_val,zorder=3.5,
                        label='Wall-reflected beam' if j==0 else None)


def draw(fig,ax_map,ax_bar,viewer,dataset,frame,percent=True,training=True,keep_view=False,whole=False,show_beam=True):
    view=(ax_map.get_xlim(),ax_map.get_ylim()) if keep_view else None
    ax_map.clear();ax_bar.clear()
    ax_map.imshow(np.where(viewer.building,1.,np.nan),extent=viewer.extent,origin='lower',cmap='Greys',vmin=0,vmax=3,interpolation='nearest')
    ax_map.set_facecolor('#faf9f6')
    if training:
        for state,color,name in [(True,'#b5d6ef','Training LoS'),(False,'#f1c29e','Training NLoS')]:
            points=viewer.training_xy[viewer.training_los==state]
            ax_map.scatter(*points.T,s=5,c=color,label=name,zorder=1)
    route=frame['route']
    if route in viewer.routes:ax_map.plot(*viewer.routes[route].T,c='#59616d',lw=1.5,label=f'Route {route}',zorder=2)
    ax_map.add_patch(__import__('matplotlib').patches.Circle(viewer.bs,200,fill=False,ls='--',color='.45',lw=.8))
    start=np.array(frame['start_xy']);target=np.array(frame['target_xy'])
    active_method=frame.get('active_method')
    pilot_triggered=bool(frame.get('pilot_triggered',False))
    m_col=_method_color(active_method,pilot_triggered)
    if show_beam and frame.get('beam_pattern_deg') and frame.get('beam_pattern_gain'):
        _draw_beam_fan(ax_map,viewer,target,frame['beam_pattern_deg'],frame['beam_pattern_gain'],m_col)
    ax_map.scatter(*viewer.bs,marker='^',s=100,c='black',label='BS',zorder=5)
    ax_map.plot(*np.array([target,viewer.bs]).T,c='#2ca02c' if frame.get('los_end') else '#d62728',alpha=.35,lw=1.0,ls=':')
    ax_map.scatter(*start,marker='s',s=65,facecolors='none',edgecolors='#d62728',lw=2,label='Report / stale position',zorder=7)
    if frame.get('branch_candidates'):
        bc=np.asarray(frame['branch_candidates'],dtype=float)
        if bc.ndim==2 and len(bc)>0:
            ax_map.scatter(bc[:,0],bc[:,1],marker='D',s=42,c='#ff7f0e',edgecolors='black',lw=.6,label='MGAP OSM branches',zorder=7)
    if frame.get('bus_xy'):
        bxy=np.asarray(frame['bus_xy'],dtype=float)
        ax_map.scatter(bxy[0],bxy[1],marker='s',s=135,c='#ff7f0e',edgecolors='black',lw=1.2,label='3D Metal Bus',zorder=8)
    for i,(name,xy) in enumerate(frame.get('positions',{}).items()):
        if name in ('Stale report','3D Metal Bus'):continue
        ax_map.scatter(*xy,marker='o',s=130,facecolors='none',edgecolors=['#2ca02c','#9467bd','#17becf'][i%3],lw=1.6,label=name,zorder=8)
    ax_map.scatter(*target,marker='*',s=140,c='gold',edgecolors='black',lw=.7,label='True data-time position',zorder=9)
    if active_method:
        badge_lines=[f"MGAP: {active_method}"]
        if frame.get('min_beam_overlap') is not None:
            badge_lines.append(f"Branch beam overlap: {float(frame['min_beam_overlap']):.2f}")
        ax_map.text(0.98,0.98,'\n'.join(badge_lines),transform=ax_map.transAxes,va='top',ha='right',fontsize=8.2,fontweight='bold',
                    color=m_col,bbox=dict(boxstyle='round,pad=0.35',facecolor='white',edgecolor=m_col,lw=1.4,alpha=0.92),zorder=10)
    if view is None:
        if whole:view=((viewer.bs[0]-215,viewer.bs[0]+215),(viewer.bs[1]-215,viewer.bs[1]+215))
        else:
            centre=(start+target)/2;span=max(18.,np.linalg.norm(target-start)*1.1)
            view=((centre[0]-span,centre[0]+span),(centre[1]-span,centre[1]+span))
    ax_map.set(xlim=view[0],ylim=view[1],aspect='equal',xlabel='Scene x (m)',ylabel='Scene y (m)')
    def _fmt_coord(x,y):
        ix=int(np.floor(x-viewer.origin[0]));iy=int(np.floor(y-viewer.origin[1]))
        if 0<=iy<viewer.building.shape[0] and 0<=ix<viewer.building.shape[1]:
            kind=f"Building ({viewer.heights[iy,ix]:.0f} m)" if viewer.building[iy,ix] else "Open road/ground"
        else:
            kind="Outside map"
        return f"x={x:.1f} m, y={y:.1f} m  ({kind})"
    ax_map.format_coord=_fmt_coord
    ax_map.legend(loc='upper left',fontsize=7,framealpha=.85)
    ax_map.set_title(f"{'Static user' if route is None else 'Route '+str(route)} · sample {frame['anchor']} · {'LoS' if frame['los_end'] else 'NLoS'}\n"
                     f"{frame['speed_m_s']:.3g} m/s · report age {frame['age_ms']:g} ms · endpoint displacement {np.linalg.norm(target-start):.2f} m",fontsize=10)
    reference=frame['reference_rate']
    methods=list(frame['rates'])
    rate=np.array(list(frame['rates'].values()),dtype=float)
    use_percent=percent and reference>0
    values=100*rate/reference if use_percent else rate
    colors=['#d62728' if 'Stale' in name else '#1f77b4' if 'Predicted' in name else '#9467bd' for name in methods]
    bars=ax_bar.bar(np.arange(len(methods)),values,color=colors)
    ax_bar.bar_label(bars,fmt='%.2f',fontsize=8.5,padding=3)
    ref=100. if use_percent else reference
    ax_bar.axhline(ref,c='#2ca02c',ls='--',lw=1.4,label=f"{dataset['reference_label']} ({ref:.2f}{'%' if use_percent else ' bps/Hz'})")
    wrap_w=12 if len(methods)>=5 else 15
    tick_labels=[textwrap.fill(name,wrap_w) for name in methods]
    rot=18 if len(methods)>=5 else 0
    ax_bar.set_xticks(np.arange(len(methods)),tick_labels,fontsize=8.0 if len(methods)>=5 else 8.5,
                      rotation=rot,ha='right' if rot else 'center')
    ax_bar.set_ylabel(('% of oracle reference rate' if dataset['reference_label'].startswith('Oracle') else '% of stated reference rate') if use_percent else 'Rate (bps/Hz)')
    ax_bar.set_ylim(0,max(ref,float(values.max()) if len(values) else 1.,1)*1.18)
    ax_bar.legend(loc='upper right',fontsize=7.5)
    ax_bar.set_title(f"{dataset['label']}\nOracle reference: {reference:.3f} bps/Hz"+('\nWeak channel: percentages can be unstable' if reference<.5 else ''),fontsize=10)
    fig.suptitle('SF user explorer — saved comparisons',fontsize=14,y=.99)
    first_sentence=dataset['notes'].split('. ')[0].rstrip('.')+'.'
    if len(first_sentence)>125:first_sentence=first_sentence[:122].rstrip()+'...'
    footer=first_sentence+(f"  [{frame['detail']}]" if frame.get('detail') else '')
    if hasattr(fig,'_sf_notes'):fig._sf_notes.remove()
    fig._sf_notes=fig.text(.025,.315,textwrap.fill(footer,145),fontsize=8.2,va='top')
    fig.canvas.draw_idle()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--save',type=Path);parser.add_argument('--refresh-data',action='store_true')
    parser.add_argument('--test-controls',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--comparison',default='sf_speed_sweep_seed1',help='Comparison label or unique substring, e.g. speed, Static SF, Doppler compensated')
    parser.add_argument('--speed',type=float,default=30.);parser.add_argument('--age-ms',type=float,default=1000.)
    parser.add_argument('--route',type=int);parser.add_argument('--anchor',type=int);parser.add_argument('--seed',type=int,default=1)
    args=parser.parse_args()
    refresh_known(force=args.refresh_data)
    if args.save:matplotlib.use('Agg')
    viewer=Explorer(args.seed)
    # Shared geometry helpers select Agg; restore a GUI backend only for a window.
    matplotlib.use('Agg' if args.save else ('MacOSX' if sys.platform=='darwin' else 'TkAgg'))
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Button,Slider,RadioButtons,TextBox,CheckButtons
    dataset=viewer.choose_dataset(args.comparison)
    speeds=sorted({f['speed_m_s'] for f in dataset['frames']});ages=sorted({f['age_ms'] for f in dataset['frames']})
    speed=min(speeds,key=lambda x:abs(x-args.speed));age=min(ages,key=lambda x:abs(x-args.age_ms))
    matches=viewer.frames(dataset,speed,age,args.route)
    if args.anchor is not None:matches=[f for f in matches if f['anchor']==args.anchor]
    if not matches:raise ValueError('No saved trial matches the selected route/anchor/speed/age')
    fig=plt.figure(figsize=(16,10));ax_map=fig.add_axes([.04,.38,.48,.55]);ax_bar=fig.add_axes([.62,.43,.35,.46])
    if args.save and not args.test_controls:
        draw(fig,ax_map,ax_bar,viewer,dataset,matches[0]);args.save.parent.mkdir(parents=True,exist_ok=True)
        fig.savefig(args.save,dpi=140);plt.close(fig);print(f'Saved {args.save}');return
    state=dict(dataset=dataset,route=args.route,los='All',keep=False,whole=False,percent=True,training=True,show_beam=True,
               playing=False,play_speed_idx=1,busy=False,matches=matches,index=0)
    play_speeds=[(0.5,400),(1.0,200),(2.0,100)]
    axes={name:fig.add_axes(rect) for name,rect in {'datasets':[.025,.025,.285,.26],'speed':[.39,.23,.23,.025],'age':[.39,.17,.23,.025],
          'trial':[.39,.11,.25,.025],'route':[.39,.04,.12,.04],'play':[.52,.04,.085,.04],'play_speed':[.615,.04,.065,.04],
          'los':[.665,.145,.09,.13],'options':[.775,.205,.20,.085],
          'random':[.775,.135,.095,.045],'reload':[.88,.135,.095,.045],'reset':[.775,.07,.095,.045],
          'whole':[.88,.07,.095,.045],'save':[.775,.012,.20,.045]}.items()}
    widgets={}
    status=fig.text(.32,.012,'',fontsize=8,color='#a33320')

    def _unit_name(ds):
        k=ds['key'].lower()
        if 'bus' in k:return 'Frame'
        if 'static' in k or 'ablation' in k:return 'User'
        return 'Trial'

    def render():
        if state['busy']:return
        uname=_unit_name(state['dataset']).lower()
        if not state['matches']:
            status.set_color('#a33320');status.set_text(f'No saved {uname} for these filters. Clear route or change speed/age/LoS.');fig.canvas.draw_idle();return
        status.set_color('#444444');status.set_text(f"{len(state['matches'])} saved {uname}s match · auto-reload every 5 s")
        f=state['matches'][min(state['index'],len(state['matches'])-1)]
        draw(fig,ax_map,ax_bar,viewer,state['dataset'],f,state['percent'],state['training'],state['keep'],state['whole'],state['show_beam'])

    def stop_play():
        if state['playing']:
            state['playing']=False;play_timer.stop()
            if 'play' in widgets:widgets['play'].label.set_text('Play')

    def filters(_=None):
        if state['busy']:return
        stop_play()
        state['matches']=viewer.frames(state['dataset'],widgets['speed'].val,widgets['age'].val,state['route'],state['los'])
        state['index']=0;state['keep']=False
        axes['trial'].clear();n=len(state['matches']);ulbl=_unit_name(state['dataset'])
        widgets['trial']=Slider(axes['trial'],ulbl,0,max(1,n-1),valinit=0,valstep=1)
        widgets['trial'].on_changed(on_trial);render()

    def on_trial(value):state['index']=int(value);render()

    def make_scenario_controls():
        for name,key,preferred,label in [('speed','speed_m_s',args.speed,'Speed m/s'),('age','age_ms',args.age_ms,'Report ms')]:
            values=np.array(sorted({f[key] for f in state['dataset']['frames']}))
            axes[name].clear()
            vmin=0.0
            vmax=float(values.max()) if float(values.max())>0 else 1.0
            vinit=float(values[np.argmin(abs(values-preferred))])
            sl_lbl=f"{label} (fixed)" if len(values)==1 else label
            widgets[name]=Slider(axes[name],sl_lbl,vmin,vmax,valinit=vinit,valstep=values)
            # Show visible discrete snap points along the slider track
            axes[name].plot(values,np.full_like(values,0.5),'o',color='#1f77b4',markersize=4.5,zorder=5,clip_on=False)
            axes[name].set_xticks(values)
            axes[name].set_xticklabels([f"{v:g}" for v in values],fontsize=6.5)
            axes[name].tick_params(axis='x',pad=1,length=3)
            if len(values)==1:widgets[name].set_active(False)
            widgets[name].on_changed(filters)

    def on_dataset(label):
        stop_play()
        state['dataset']=next(d for d in viewer.datasets if d['label']==label);state['route']=None
        state['busy']=True;widgets['route'].set_val('');make_scenario_controls();state['busy']=False;filters()

    def make_datasets():
        axes['datasets'].clear();labels=[d['label'] for d in viewer.datasets]
        current=next((i for i,d in enumerate(viewer.datasets) if d['key']==state['dataset']['key']),0)
        widgets['datasets']=RadioButtons(axes['datasets'],labels,active=current)
        for text in widgets['datasets'].labels:text.set_fontsize(8)
        widgets['datasets'].on_clicked(on_dataset)

    def reload_data(_=None):
        previous=state['dataset']['key'];viewer.reload();state['dataset']=next((d for d in viewer.datasets if d['key']==previous),viewer.datasets[0])
        make_datasets();make_scenario_controls();filters()

    def route_changed(text):
        try:state['route']=int(text) if text.strip() else None
        except ValueError:status.set_text('Route ID must be an integer or blank.');return
        filters()

    def los_changed(label):state['los']=label;filters()
    def options_changed(label):
        key='percent' if label=='Percent' else 'training' if label=='Training points' else 'show_beam'
        state[key]=not state[key];render()
    def random_trial(_):
        if state['matches']:
            state['keep']=True;widgets['trial'].set_val(int(viewer.rng.integers(len(state['matches']))))
    def step_play():
        if not state['playing'] or len(state['matches'])<=1:return
        state['keep']=True
        nxt=(state['index']+1)%len(state['matches'])
        widgets['trial'].set_val(nxt)
    def toggle_play(_):
        if len(state['matches'])<=1:return
        state['playing']=not state['playing']
        widgets['play'].label.set_text('Pause' if state['playing'] else 'Play')
        if state['playing']:play_timer.interval=play_speeds[state['play_speed_idx']][1];play_timer.start()
        else:play_timer.stop()
        fig.canvas.draw_idle()
    def cycle_speed(_):
        state['play_speed_idx']=(state['play_speed_idx']+1)%len(play_speeds)
        mult,ms=play_speeds[state['play_speed_idx']]
        widgets['play_speed'].label.set_text(f'{mult:g}×')
        play_timer.interval=ms
        fig.canvas.draw_idle()
    def reset(_):state['keep']=False;state['whole']=False;render()
    def whole(_):state['keep']=False;state['whole']=True;render()
    def save(_):
        target=ROOT/'outputs/explorer/sf_user_explorer.png';target.parent.mkdir(parents=True,exist_ok=True);fig.savefig(target,dpi=140);status.set_text(f'Saved {target.name}');fig.canvas.draw_idle()
    def scroll(event):
        if event.inaxes is not ax_map or event.xdata is None:return
        factor=.8 if event.button=='up' else 1.25
        for getter,setter,centre in [(ax_map.get_xlim,ax_map.set_xlim,event.xdata),(ax_map.get_ylim,ax_map.set_ylim,event.ydata)]:
            low,high=getter();setter(centre+(low-centre)*factor,centre+(high-centre)*factor)
        state['keep']=True;fig.canvas.draw_idle()
    pan_state={'active':False,'x0':0.0,'y0':0.0}
    def press(event):
        toolbar=getattr(fig.canvas,'toolbar',None)
        if event.button==1 and event.inaxes is ax_map and event.xdata is not None and not (toolbar and str(toolbar.mode)):
            pan_state['active']=True;pan_state['x0']=event.xdata;pan_state['y0']=event.ydata
    def motion(event):
        if not pan_state['active'] or event.inaxes is not ax_map or event.xdata is None:return
        dx=pan_state['x0']-event.xdata;dy=pan_state['y0']-event.ydata
        x0,x1=ax_map.get_xlim();y0,y1=ax_map.get_ylim()
        ax_map.set_xlim(x0+dx,x1+dx);ax_map.set_ylim(y0+dy,y1+dy)
        state['keep']=True;fig.canvas.draw_idle()
    def release(event):
        pan_state['active']=False
        toolbar=getattr(fig.canvas,'toolbar',None)
        if event.inaxes is ax_map and toolbar and str(toolbar.mode):state['keep']=True
    def auto_refresh():
        if viewer.file_signature()!=viewer.signature:
            try:reload_data()
            except (OSError,ValueError,json.JSONDecodeError) as error:status.set_text(f'Reload pending: {error}')
    play_timer=fig.canvas.new_timer(interval=play_speeds[state['play_speed_idx']][1]);play_timer.add_callback(step_play)
    widgets['route']=TextBox(axes['route'],'Route ID ',initial='' if args.route is None else str(args.route));widgets['route'].on_submit(route_changed)
    widgets['los']=RadioButtons(axes['los'],['All','LoS','NLoS']);widgets['los'].on_clicked(los_changed)
    widgets['options']=CheckButtons(axes['options'],['Percent','Training points','Beam fan'],[True,True,True]);widgets['options'].on_clicked(options_changed)
    for name,label,callback in [('play','Play',toggle_play),('play_speed','1×',cycle_speed),('random','Random trial',random_trial),('reload','Reload',reload_data),('reset','Reset view',reset),('whole','Whole scene',whole),('save','Save PNG',save)]:
        widgets[name]=Button(axes[name],label);widgets[name].on_clicked(callback)
    make_datasets();make_scenario_controls();filters()
    fig.canvas.mpl_connect('scroll_event',scroll);fig.canvas.mpl_connect('button_press_event',press)
    fig.canvas.mpl_connect('motion_notify_event',motion);fig.canvas.mpl_connect('button_release_event',release)
    timer=fig.canvas.new_timer(interval=5000);timer.add_callback(auto_refresh);timer.start()
    if args.test_controls:
        for item in viewer.datasets:
            on_dataset(item['label'])
            assert state['matches'],item['label']
            los_changed('NLoS');assert state['matches'],item['label']
            los_changed('All')
            assert len(ax_bar.patches)==len(state['matches'][state['index']]['rates'])
            assert np.isclose(ax_bar.get_lines()[0].get_ydata()[0],100.)
            ax_map.set_xlim(250.,325.);ax_map.set_ylim(-300.,-225.)
            view=(ax_map.get_xlim(),ax_map.get_ylim())
            random_trial(None)
            assert np.allclose(ax_map.get_xlim(),view[0]) and np.allclose(ax_map.get_ylim(),view[1]),item['label']
            if len(state['matches'])>1:
                idx0=state['index'];toggle_play(None);step_play()
                assert state['index']==(idx0+1)%len(state['matches']),item['label']
                assert np.allclose(ax_map.get_xlim(),view[0]) and np.allclose(ax_map.get_ylim(),view[1]),item['label']
                toggle_play(None)
            options_changed('Percent')
            assert np.isclose(ax_bar.get_lines()[0].get_ydata()[0],state['matches'][state['index']]['reference_rate'])
            options_changed('Percent')
        cycle_speed(None);cycle_speed(None);cycle_speed(None)
        options_changed('Beam fan');options_changed('Beam fan')
        route_changed('999999');assert not state['matches']
        route_changed('');assert state['matches']
        options_changed('Percent');options_changed('Percent')
        on_dataset(viewer.choose_dataset('bus_blocker')['label'])
        whole(None);reset(None);reload_data()
        # Advance to a blocked frame so the saved preview showcases the purple MGAP beam fan + bus
        if len(state['matches'])>45:widgets['trial'].set_val(45)
        target=args.save or ROOT/'outputs/explorer/sf_user_explorer_controls.png'
        target.parent.mkdir(parents=True,exist_ok=True);fig.savefig(target,dpi=140);plt.close(fig)
        print(f'All comparisons passed: explicit reference bars in both units, Random trial & Play/Pause preserve map limits, filters and reload; saved {target}')
    else:plt.show()


if __name__=='__main__':main()
