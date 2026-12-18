"""Map the 20 existing test drives, with an overview and individual panels."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.checks.compare_sionna_scenes import rasterise_by_mesh,scene_xml,BUILDING_MIN_M
from scripts.experiments.evaluate_mobility_sf_ideal import replay,positions_at

OUT=ROOT/'outputs/mobility/sf_ideal_r200_seed1'


def main():
    with np.load(OUT/'positions.npz') as d:
        selected=np.unique(d['route']); anchor_xy=d['xyz'][d['mapping'][:,0],:2];anchor_route=d['route']
    source=ROOT/'outputs/sionna/routes/sf_road_trajectories_r200_n300_seed0.npz'
    with np.load(source) as d: data={k:d[k] for k in d.files}
    routes,_=replay()
    heights,origin,ground=rasterise_by_mesh(scene_xml('san_francisco'),return_ground=True)
    extent=(origin[0],origin[0]+heights.shape[1],origin[1],origin[1]+heights.shape[0])
    bs=data['bs_xyz'][:2]
    names=['Columbus Avenue','Stockton Street','Powell Street','Green Street','Union Street','Vallejo Street','Grant Avenue','Broadway']
    labels=[]
    in_ring=np.linalg.norm(data['xy']-bs,axis=1)<190
    for name in names:
        mask=in_ring & (data['ways_name'][data['way']]==name)
        if not mask.any():continue
        indices=np.flatnonzero(mask);xy=np.median(data['xy'][mask],axis=0)
        heading=float(data['heading'][indices[np.argmin(np.linalg.norm(data['xy'][indices]-xy,axis=1))]])
        angle=(heading+90)%180-90
        labels.append((name,xy,angle))
    colors=plt.get_cmap('tab20')(np.arange(20));paths=[];details=[]
    for route in selected:
        segs,last=routes[int(route)]
        xy=np.array([segs[0][2]]+[s[3] for s in segs if s[1]<=last]+[positions_at(segs,np.array([last]))[0][0]])
        paths.append(xy)
        mask=data['traj']==route;way_ids=list(dict.fromkeys(data['way'][mask].tolist()))
        streets=list(dict.fromkeys(str(data['ways_name'][w]) or '(unnamed)' for w in way_ids))
        details.append(dict(route_id=int(route),streets=streets,duration_s=float(data['t'][mask][-1]),length_m=float(data['s'][mask][-1]),n_evaluation_starts=int((anchor_route==route).sum())))

    def background(ax,small=False):
        ax.set_facecolor('#faf9f6')
        ax.imshow(np.where(heights>BUILDING_MIN_M,1.,np.nan),extent=extent,origin='lower',cmap='Greys',vmin=0,vmax=3,interpolation='nearest',zorder=0)
        ax.add_patch(plt.Circle(bs,200,fill=False,ls='--',lw=.9,color='#555555',zorder=2))
        ax.scatter(*bs,marker='*',s=65 if small else 190,c='#c62828',edgecolors='white',lw=.5,zorder=10)
        ax.set(xlim=(bs[0]-215,bs[0]+215),ylim=(bs[1]-215,bs[1]+215),aspect='equal')
        if small:ax.set_xticks([]);ax.set_yticks([])
        else:
            ax.set(xlabel='Scene east–west coordinate (m)',ylabel='Scene north–south coordinate (m)')
            for name,xy,angle in labels:
                ax.text(*xy,name,rotation=angle,fontsize=8,color='#333333',ha='center',va='center',bbox=dict(facecolor='white',alpha=.8,edgecolor='none',pad=1.5),zorder=8)
            ax.annotate('N',xy=(bs[0]-190,bs[1]+190),xytext=(bs[0]-190,bs[1]+160),arrowprops=dict(arrowstyle='->',color='black'),ha='center',fontsize=10)
            ax.plot([bs[0]+110,bs[0]+160],[bs[1]-195]*2,color='black',lw=2)
            ax.text(bs[0]+135,bs[1]-185,'50 m',ha='center',fontsize=8)

    fig,ax=plt.subplots(figsize=(12,10),constrained_layout=True);background(ax)
    handles=[]
    for number,(route,xy,color) in enumerate(zip(selected,paths,colors)):
        ax.plot(*xy.T,c=color,lw=1.8,alpha=.8,zorder=3)
        ax.scatter(*xy[0],s=25,c=[color],edgecolors='white',lw=.5,zorder=5)
        ax.plot(*xy[-1],marker='x',c=color,ms=5,zorder=5)
        handles.append(Line2D([0],[0],color=color,lw=2,label=f'Route {route}'))
    handles += [Line2D([0],[0],marker='*',color='none',markerfacecolor='#c62828',markersize=12,label='Base station'),Line2D([0],[0],marker='o',color='none',markerfacecolor='gray',markersize=5,label='Drive start'),Line2D([0],[0],marker='x',color='gray',linestyle='none',label='Drive end')]
    ax.legend(handles=handles,loc='upper left',bbox_to_anchor=(1.01,1),fontsize=8,frameon=False)
    ax.set_title('The 20 SF test drives — complete routes within 200 m\nRoutes share streets; buildings shown in grey',fontsize=13)
    fig.savefig(OUT/'selected_routes_map.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(4,5,figsize=(18,15),constrained_layout=True)
    for ax,route,xy,color,detail in zip(axes.flat,selected,paths,colors,details):
        background(ax,small=True)
        ax.plot(*xy.T,lw=2,c=color,zorder=3)
        ax.scatter(*xy[0],s=30,c=[color],edgecolors='black',lw=.5,zorder=5)
        ax.plot(*xy[-1],marker='x',c='black',ms=5,zorder=5)
        anchors=anchor_xy[anchor_route==route]
        ax.scatter(*anchors.T,s=8,c='black',alpha=.7,zorder=4)
        ax.set_title(f'Route {route} · {detail["length_m"]:.0f} m · {detail["duration_s"]:.1f} s',fontsize=10)
    fig.suptitle('Each selected SF drive separately | red star: BS | circle: start | ×: end | black dots: 10 evaluation starts',fontsize=14)
    fig.savefig(OUT/'selected_routes_panels.png',dpi=180);plt.close(fig)
    report=dict(route_source=str(source.relative_to(ROOT)),selection_source=str((OUT/'positions.npz').relative_to(ROOT)),n_routes=len(selected),radius_m=200,bs_xyz_m=data['bs_xyz'].tolist(),note='20 drives, not 20 distinct roads. Full reconstructed original road-speed routes shown; speed sweeps reuse starts on these routes. Black panel dots mark original evaluation starts. Map geometry and labels are from local Sionna/OSM assets, not live road data.',routes=details)
    (OUT/'selected_routes_map.json').write_text(json.dumps(report,indent=2)+'\n')
    assert len(selected)==20 and all(d['n_evaluation_starts']==10 for d in details)
    print('Saved overview, 20-panel map, and route/street metadata.')


if __name__=='__main__':main()
