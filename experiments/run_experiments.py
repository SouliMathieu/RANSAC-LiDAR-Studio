"""Expériences reproductibles sur un fichier réel, sans interface graphique."""
import argparse,sys,time,json,platform
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd, scipy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from src.io import PointCloudLoader
from src.ransac import RANSACPlaneDetector
from src.preprocessing import PointCloudPreprocessor
from src.results import summarize,statistics,labels_for,COLORS

PARAMS=dict(max_iterations=500,min_points=50,confidence=.99,seed=42)
def run(p,threshold):
    det=RANSACPlaneDetector(distance_threshold=threshold,**PARAMS); t=time.perf_counter()
    planes=det.detect_multiple_planes(p,max_planes=6,min_inlier_ratio=.02); elapsed=time.perf_counter()-t
    summary=summarize(p,planes,threshold); summary.update(seuil_m=threshold,temps_ransac_s=elapsed,arret=det.stop_reason,confiance_min_estimee=min((x.confidence_estimate for x in planes),default=None)); return summary,statistics(p,planes),planes

def plot_metrics(df,x,metrics,labels,prefix,out):
    for y,label in metrics:
        fig,ax=plt.subplots(figsize=(7.5,4.5)); ax.plot(df[x],df[y],marker='o',color='#147b92',lw=2); ax.set_xlabel(labels); ax.set_ylabel(label); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(out/f'{prefix}_{y}.png',dpi=300); plt.close(fig)

def cloud_figure(p,planes,out):
    ids=labels_for(p,planes); rng=np.random.default_rng(42); idx=rng.choice(len(p),min(len(p),55000),replace=False); q=p[idx]; lab=ids[idx]; fig=plt.figure(figsize=(13,6.5))
    for i,title in enumerate(['Nuage initial','Nuage segmenté'],1):
        ax=fig.add_subplot(1,2,i,projection='3d')
        if i==1: ax.scatter(*q.T,s=.4,c='#54788c',alpha=.55)
        else:
            for j in range(len(planes)+1):
                z=q[lab==j]; ax.scatter(*z.T,s=.5,c=COLORS[j-1] if j else '#94a3b8',label=f'Plan {j}' if j else 'Résidus',alpha=.65)
            ax.legend(loc='upper left',fontsize=7,markerscale=5)
        ax.set_title(title,pad=8); ax.set_xlabel('X (m)',labelpad=6); ax.set_ylabel('Y (m)',labelpad=6); ax.set_zlabel('Z (m)',labelpad=5); ax.zaxis.set_major_locator(MaxNLocator(nbins=4)); ax.set_box_aspect(np.ptp(p,axis=0)); ax.view_init(elev=19,azim=-60)
    fig.subplots_adjust(left=.025,right=.94,bottom=.08,top=.92,wspace=.13); fig.savefig(out/'nuage_avant_apres.png',dpi=250,bbox_inches='tight',pad_inches=.22); plt.close(fig)
    fig=plt.figure(figsize=(9,6)); ax=fig.add_subplot(projection='3d'); horizontal=[(j,p[plane.inliers,2].mean()) for j,plane in enumerate(planes,1) if abs(plane.normal[2])>.98]; top=max(horizontal,key=lambda x:x[1])[0] if horizontal else -1
    for j in range(1,len(planes)+1):
        if j==top: continue
        z=q[lab==j]; ax.scatter(*z.T,s=.8,c=COLORS[j-1],label=f'Plan {j}',alpha=.7)
    ax.set_box_aspect(np.ptp(p,axis=0)); ax.set_xlabel('X (m)'); ax.set_ylabel('Y (m)'); ax.set_zlabel('Z (m)'); ax.zaxis.set_major_locator(MaxNLocator(nbins=4)); ax.view_init(elev=37,azim=-60); ax.legend(); ax.set_title('Vue intérieure — plan horizontal supérieur masqué'); fig.subplots_adjust(left=.05,right=.9,bottom=.08,top=.9); fig.savefig(out/'vue_interieure.png',dpi=250,bbox_inches='tight',pad_inches=.22); plt.close(fig)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('file',type=Path); parser.add_argument('--out',type=Path,default=Path('data/output/experiments')); parser.add_argument('--mode',choices=['all','sensitivity','preprocessing'],default='all'); args=parser.parse_args(); out=args.out; out.mkdir(parents=True,exist_ok=True)
    loader=PointCloudLoader(); p=loader.load(args.file); print('Chargé',len(p),loader.reader,flush=True); meta=dict(fichier=args.file.name,lecteur=loader.reader,points=len(p),parametres=PARAMS,max_planes=6,min_inlier_ratio=.02,python=platform.python_version(),systeme=platform.platform(),numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,unites='m (hypothèse de coordonnées métriques)',note='Temps sur cette machine; non comparable directement aux mesures Windows.'); (out/'protocole.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf-8')
    base=None
    if args.mode in ('all','sensitivity'):
        rows=[]; details=[]
        for threshold in (.005,.01,.02,.03,.05,.1):
            s,d,planes=run(p,threshold); rows.append(s); details.append(d.assign(seuil_m=threshold)); print(s,flush=True)
            if threshold==.1: base=(s,d,planes); d.to_csv(out/'plans_nuage_complet.csv',index=False); cloud_figure(p,planes,out)
            pd.DataFrame(rows).to_csv(out/'sensitivity_results.csv',index=False); pd.concat(details).to_csv(out/'sensitivity_planes.csv',index=False)
        plot_metrics(pd.DataFrame(rows),'seuil_m',[('taux_pct','Couverture (%)'),('rmsd_global_m','RMSD global (m)'),('temps_ransac_s','Temps RANSAC (s)'),('plans','Plans détectés')],'Seuil de distance (m)','sensibilite',out)
    if args.mode in ('all','preprocessing'):
        pre=PointCloudPreprocessor(); rows=[]; details=[]
        for name,fil,vox in [('Aucun',False,False),('Filtrage',True,False),('Voxel',False,True),('Combiné',True,True)]:
            t=time.perf_counter(); q=p
            if fil: q=pre.remove_outliers_statistical(q,20,2.)
            nfiltered=len(q)
            if vox: q=pre.downsample_voxel(q,.05)
            elapsed=time.perf_counter()-t
            s,d,planes=base if name=='Aucun' and base is not None else run(q,.1)
            s=dict(s,mode=name,points_initiaux=len(p),apres_filtrage=nfiltered,reduction_pct=100*(1-len(q)/len(p)),temps_pretraitement_s=elapsed,temps_total_s=elapsed+s['temps_ransac_s']); rows.append(s); details.append(d.assign(mode=name)); print(s,flush=True)
            pd.DataFrame(rows).to_csv(out/'preprocessing_results.csv',index=False); pd.concat(details).to_csv(out/'preprocessing_planes.csv',index=False)
        plot_metrics(pd.DataFrame(rows),'mode',[('temps_total_s','Temps total (s)'),('taux_pct','Couverture (%)'),('rmsd_global_m','RMSD global (m)')],'Prétraitement','pretraitement',out)
if __name__=='__main__': main()
