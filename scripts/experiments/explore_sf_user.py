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
        self.heights,self.origin,_=rasterise_by_mesh(scene_xml('san_francisco'),return_ground=True)
        self.building=self.heights>BUILDING_MIN_M
        self.extent=(self.origin[0],self.origin[0]+self.heights.shape[1],self.origin[1],self.origin[1]+self.heights.shape[0])
        route_data=read_npz(ROOT/'outputs/sionna/routes/sf_road_trajectories_r200_n300_seed0.npz')
        self.routes={int(k):route_data['xy'][route_data['traj']==k] for k in np.unique(route_data['traj'])}
        self.bs=route_data['bs_xyz'][:2]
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


def draw(fig,ax_map,ax_bar,viewer,dataset,frame,percent=True,training=True,keep_view=False,whole=False):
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
    ax_map.scatter(*viewer.bs,marker='^',s=100,c='black',label='BS',zorder=5)
    start=np.array(frame['start_xy']);target=np.array(frame['target_xy'])
    ax_map.plot(*np.array([target,viewer.bs]).T,c='black',alpha=.2,lw=.8)
    ax_map.scatter(*start,marker='s',s=65,facecolors='none',edgecolors='#d62728',lw=2,label='Report / stale position',zorder=7)
    for i,(name,xy) in enumerate(frame.get('positions',{}).items()):
        if name=='Stale report':continue
        ax_map.scatter(*xy,marker='o',s=130,facecolors='none',edgecolors=['#2ca02c','#9467bd','#17becf'][i%3],lw=1.6,label=name,zorder=8)
    ax_map.scatter(*target,marker='*',s=140,c='gold',edgecolors='black',lw=.7,label='True data-time position',zorder=9)
    if view is None:
        if whole:view=((viewer.bs[0]-215,viewer.bs[0]+215),(viewer.bs[1]-215,viewer.bs[1]+215))
        else:
            centre=(start+target)/2;span=max(18.,np.linalg.norm(target-start)*1.1)
            view=((centre[0]-span,centre[0]+span),(centre[1]-span,centre[1]+span))
    ax_map.set(xlim=view[0],ylim=view[1],aspect='equal',xlabel='Scene x (m)',ylabel='Scene y (m)')
    ax_map.legend(loc='upper left',fontsize=7,framealpha=.85)
    ax_map.set_title(f"{'Static user' if route is None else 'Route '+str(route)} · sample {frame['anchor']} · {'LoS' if frame['los_end'] else 'NLoS'}\n"
                     f"{frame['speed_m_s']:.3g} m/s · report age {frame['age_ms']:g} ms · endpoint displacement {np.linalg.norm(target-start):.2f} m",fontsize=10)
    reference=frame['reference_rate']
    methods=list(frame['rates'])+[dataset['reference_label']]
    rate=np.r_[list(frame['rates'].values()),reference]
    use_percent=percent and reference>0
    values=100*rate/reference if use_percent else rate
    colors=['#d62728' if 'Stale' in name else '#1f77b4' if 'Predicted' in name else '#9467bd' for name in methods[:-1]]+['#2ca02c']
    bars=ax_bar.bar(np.arange(len(methods)),values,color=colors)
    ax_bar.bar_label(bars,fmt='%.2f',fontsize=9,padding=3)
    ref=100. if use_percent else reference
    ax_bar.axhline(ref,c='black',ls=':',lw=1,label=dataset['reference_label'])
    tick_labels=[textwrap.fill(name,20) for name in methods[:-1]]
    tick_labels.append('Oracle\n(snapshot MRT)' if 'snapshot-MRT' in dataset['reference_label'] else 'Oracle' if dataset['reference_label'].startswith('Oracle') else textwrap.fill(dataset['reference_label'],20))
    ax_bar.set_xticks(np.arange(len(methods)),tick_labels,fontsize=9)
    ax_bar.set_ylabel(('% of oracle reference rate' if dataset['reference_label'].startswith('Oracle') else '% of stated reference rate') if use_percent else 'Rate (bps/Hz)')
    ax_bar.set_ylim(0,max(ref,float(values.max()),1)*1.18)
    ax_bar.legend(loc='upper right',fontsize=7)
    ax_bar.set_title(f"{dataset['label']}\nOracle reference: {reference:.3f} bps/Hz"+('\nWeak channel: percentages can be unstable' if reference<.5 else ''),fontsize=10)
    fig.suptitle('SF user explorer — saved comparisons',fontsize=14,y=.99)
    footer=dataset['notes']+(' '+frame['detail'] if frame.get('detail') else '')
    if hasattr(fig,'_sf_notes'):fig._sf_notes.remove()
    fig._sf_notes=fig.text(.04,.315,textwrap.fill(footer,160),fontsize=8,va='top')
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
    state=dict(dataset=dataset,route=args.route,los='All',keep=False,whole=False,percent=True,training=True,busy=False,matches=matches,index=0)
    axes={name:fig.add_axes(rect) for name,rect in {'datasets':[.025,.025,.285,.26],'speed':[.39,.23,.23,.025],'age':[.39,.17,.23,.025],
          'trial':[.39,.11,.25,.025],'route':[.39,.04,.12,.04],'los':[.665,.145,.09,.13],'options':[.775,.21,.20,.07],
          'random':[.775,.135,.095,.045],'reload':[.88,.135,.095,.045],'reset':[.775,.07,.095,.045],
          'whole':[.88,.07,.095,.045],'save':[.775,.012,.20,.045]}.items()}
    widgets={}
    status=fig.text(.32,.012,'',fontsize=8,color='#a33320')

    def render():
        if state['busy']:return
        if not state['matches']:
            status.set_color('#a33320');status.set_text('No saved trial for these filters. Clear route or change speed/age/LoS.');fig.canvas.draw_idle();return
        status.set_color('#444444');status.set_text(f"{len(state['matches'])} saved trials match · auto-reload every 5 s")
        f=state['matches'][min(state['index'],len(state['matches'])-1)]
        draw(fig,ax_map,ax_bar,viewer,state['dataset'],f,state['percent'],state['training'],state['keep'],state['whole'])

    def filters(_=None):
        if state['busy']:return
        state['matches']=viewer.frames(state['dataset'],widgets['speed'].val,widgets['age'].val,state['route'],state['los'])
        state['index']=0;state['keep']=False
        axes['trial'].clear();n=len(state['matches']);widgets['trial']=Slider(axes['trial'],'Trial',0,max(1,n-1),valinit=0,valstep=1)
        widgets['trial'].on_changed(on_trial);render()

    def on_trial(value):state['index']=int(value);render()

    def make_scenario_controls():
        for name,key,preferred,label in [('speed','speed_m_s',args.speed,'Speed m/s'),('age','age_ms',args.age_ms,'Report ms')]:
            values=np.array(sorted({f[key] for f in state['dataset']['frames']}))
            axes[name].clear();widgets[name]=Slider(axes[name],label,float(values.min()),float(values.max()) if len(values)>1 else float(values[0]+1),valinit=float(values[np.argmin(abs(values-preferred))]),valstep=values)
            if len(values)==1:widgets[name].set_active(False)
            widgets[name].on_changed(filters)

    def on_dataset(label):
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
        key='percent' if label=='Percent' else 'training';state[key]=not state[key];render()
    def random_trial(_):
        if state['matches']:
            state['keep']=True;widgets['trial'].set_val(int(viewer.rng.integers(len(state['matches']))))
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
    def release(event):
        toolbar=getattr(fig.canvas,'toolbar',None)
        if event.inaxes is ax_map and toolbar and str(toolbar.mode):state['keep']=True
    def auto_refresh():
        if viewer.file_signature()!=viewer.signature:
            try:reload_data()
            except (OSError,ValueError,json.JSONDecodeError) as error:status.set_text(f'Reload pending: {error}')
    widgets['route']=TextBox(axes['route'],'Route ID ',initial='' if args.route is None else str(args.route));widgets['route'].on_submit(route_changed)
    widgets['los']=RadioButtons(axes['los'],['All','LoS','NLoS']);widgets['los'].on_clicked(los_changed)
    widgets['options']=CheckButtons(axes['options'],['Percent','Training points'],[True,True]);widgets['options'].on_clicked(options_changed)
    for name,label,callback in [('random','Random trial',random_trial),('reload','Reload',reload_data),('reset','Reset view',reset),('whole','Whole scene',whole),('save','Save PNG',save)]:
        widgets[name]=Button(axes[name],label);widgets[name].on_clicked(callback)
    make_datasets();make_scenario_controls();filters()
    fig.canvas.mpl_connect('scroll_event',scroll);fig.canvas.mpl_connect('button_release_event',release)
    timer=fig.canvas.new_timer(interval=5000);timer.add_callback(auto_refresh);timer.start()
    if args.test_controls:
        for item in viewer.datasets:
            on_dataset(item['label'])
            assert state['matches'],item['label']
            los_changed('NLoS');assert state['matches'],item['label']
            los_changed('All')
            assert len(ax_bar.patches)==len(state['matches'][state['index']]['rates'])+1
            assert np.isclose(ax_bar.patches[-1].get_height(),100.)
            ax_map.set_xlim(250.,325.);ax_map.set_ylim(-300.,-225.)
            view=(ax_map.get_xlim(),ax_map.get_ylim())
            random_trial(None)
            assert np.allclose(ax_map.get_xlim(),view[0]) and np.allclose(ax_map.get_ylim(),view[1]),item['label']
            options_changed('Percent')
            assert np.isclose(ax_bar.patches[-1].get_height(),state['matches'][state['index']]['reference_rate'])
            options_changed('Percent')
        route_changed('999999');assert not state['matches']
        route_changed('');assert state['matches']
        options_changed('Percent');options_changed('Percent')
        on_dataset(viewer.choose_dataset('speed')['label'])
        whole(None);reset(None);reload_data()
        target=args.save or ROOT/'outputs/explorer/sf_user_explorer_controls.png'
        target.parent.mkdir(parents=True,exist_ok=True);fig.savefig(target,dpi=140);plt.close(fig)
        print(f'All comparisons passed: explicit reference bars in both units, Random trial preserves map limits, filters and reload; saved {target}')
    else:plt.show()


if __name__=='__main__':main()
