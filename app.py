"""RANSAC-LiDAR Studio — interface locale à sept pages."""
import hashlib, io, tempfile, time
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from src.io import PointCloudLoader
from src.preprocessing import PointCloudPreprocessor
from src.ransac import RANSACPlaneDetector
from src.results import COLORS, LABELS, statistics, summarize, make_exports, zip_bytes, labels_for
from src.visualization import figure_cloud, CAMERAS
from src.classification import PlaneClassifier
from src.session_manager import fresh, active_points, commit_import, invalidate as invalidate_state, commit_preprocessing
from src.ui_components import render_metrics as metrics, plot_figure as plot, render_navigation, render_session_status

ROOT=Path(__file__).resolve().parent
PAGES=['Tableau de bord','Importation','Prétraitement','Segmentation RANSAC','Visualisation 3D','Analyse des résultats','Exportation']
FORMATS=['las','laz','xyz','txt','pts','ply','pcd']
st.set_page_config(page_title='RANSAC-LiDAR Studio',page_icon='◈',layout='wide')

if 'project' not in st.session_state: st.session_state.project=fresh()
s=st.session_state.project

def nfmt(n):return f'{n:,}'.replace(',',' ')
def points():return active_points(s)
def loaded():
    if s['original'] is None:st.info('Chargez un fichier dans Importation.');return False
    return True

def result():
    if s['result'] is None: st.info('Lancez une segmentation dans la page correspondante.');return None
    return s['result']

def invalidate():invalidate_state(s)

def bounds():return (s['original'].min(axis=0),s['original'].max(axis=0))

def cloud(p,key,**kwargs):
    fig=figure_cloud(p,bounds=bounds(),**kwargs); plot(fig,key); st.caption(f"{nfmt(fig.layout.meta['points_affiches'])} points affichés sur {nfmt(len(p))} points dans le jeu de données représenté.")

def summary_cards(r):
    a=r['summary'];metrics([('Plans',a['plans']),('Points segmentés',nfmt(a['points_segmentes'])),('Couverture',f"{a['taux_pct']:.2f} %"),('RANSAC',f"{r['time']:.2f} s")]);st.caption(f"Points soumis à RANSAC : {nfmt(a['points_traites'])} · Résidus : {nfmt(a['points_residuels'])} · Arrêt : {r['stop']}")

def page_dashboard():
    st.title('RANSAC-LiDAR Studio');st.caption('SEGMENTATION GÉOMÉTRIQUE 3D  /  PROJET UNIVERSITAIRE')
    st.markdown('**Extraire, analyser et visualiser les surfaces planes d’un nuage de points.** Le moteur RANSAC est développé en NumPy, sans fonction de segmentation externe.')
    metrics([('Fichier',s['name'] or 'Aucun'),('Points chargés',nfmt(len(s['original'])) if s['original'] is not None else '—'),('Points actifs',nfmt(len(points())) if points() is not None else '—')])
    if s['result'] is not None:summary_cards(s['result'])
    st.subheader('Chaîne de traitement');st.markdown('**01 Importation** → **02 Prétraitement** → **03 RANSAC** → **04 Analyse** → **05 Exportation**')
    st.info('Les coordonnées doivent être cartésiennes et métriques. Les seuils dépendent du bruit et de la densité. Les points résiduels ne sont pas nécessairement aberrants.')
    with st.expander('Guide rapide'):
        st.write('Chargez le LAS de la salle E12. Pour le premier essai, gardez le nuage complet et un seuil de 0,10 m. Lancez RANSAC, puis ouvrez Visualisation 3D. Masquez le plan horizontal supérieur pour voir l’intérieur. Comparez ensuite les seuils et les prétraitements. Les paramètres ne sont pas universels.')

def page_import():
    st.title('Importation');st.caption('01 / SOURCE ET CONTRÔLE DES DONNÉES')
    mode=st.radio('Source',['Fichier local (data/input)','Téléversement','Chemin local'],horizontal=True)
    up=None; path=None
    if mode=='Fichier local (data/input)':
        files=sorted(p for p in (ROOT/'data/input').glob('*') if p.is_file() and p.suffix.lower()[1:] in FORMATS)
        name=st.selectbox('Fichier',files,format_func=lambda p:p.name,index=None,placeholder='Choisir un nuage') if files else None
        if not files:st.caption('Copiez vos données dans data/input, ou utilisez une autre source.')
        path=name
    elif mode=='Téléversement':
        st.info('Téléversement limité à 200 Mo. Pour les gros LAS, PTS ou autres fichiers, utilisez Fichier local ou Chemin local : aucun transfert par le navigateur.')
        up=st.file_uploader('Sélectionner un fichier',type=FORMATS,key=f"upload_{st.session_state.get('upload_epoch',0)}")
    else:
        raw=st.text_input('Chemin absolu ou relatif au projet');path=Path(raw.strip().strip('\"')).expanduser() if raw.strip().strip('\"') else None
        if path is not None and not path.is_absolute():path=ROOT/path
    name=Path(up.name).name if up is not None else path.name if path is not None else None
    valid=up is not None or (path is not None and path.is_file())
    if path is not None and not path.is_file():st.warning('Fichier local introuvable.')
    opts={}
    if name and valid and Path(name).suffix.lower() in ('.xyz','.txt','.pts'):
        st.subheader('Structure des colonnes')
        is_pts=Path(name).suffix.lower()=='.pts'
        if up is not None:
            text=bytes(up.getbuffer()[:8192]).decode('utf-8-sig',errors='replace'); lines=[x for x in text.splitlines() if x.strip() and not x.lstrip().startswith('#')][:5]
        else:lines=PointCloudLoader.preview(path)
        st.code('\n'.join(lines),language='text')
        if is_pts:
            st.caption('PTS : le nombre de points en première ligne est reconnu automatiquement. Pour Salle_E12.pts : X/Y/Z = 1/2/3, intensité = 4, RGB = 5/6/7.')
        else:
            st.caption('Indices de colonnes à partir de 1. Pour Salle_E12.xyz, vérifier notamment les colonnes 3, 4, 5 et l’intensité en colonne 6 ; ce fichier n’a pas la même étendue que le LAS.')
        sep=st.selectbox('Séparateur',['Espaces / tabulations',',',';']); delimiter=None if sep.startswith('Espaces') else sep
        possible=next((x for x in lines if len(x.split(delimiter))>=3),''); nc=max(3,len(possible.split(delimiter)))
        default=(3,4,5) if name.lower()=='salle_e12.xyz' and nc>=5 else (1,2,3)
        a,b,c,d=st.columns(4); cols=(a.number_input('X',1,nc,default[0],key=f'textx_{name}_{nc}'),b.number_input('Y',1,nc,default[1],key=f'texty_{name}_{nc}'),c.number_input('Z',1,nc,default[2],key=f'textz_{name}_{nc}')); intensity=d.number_input('Intensité (0 = aucune)',0,nc,6 if name.lower()=='salle_e12.xyz' and nc>=6 else 4 if is_pts and nc>=4 else 0,key=f'texti_{name}_{nc}')
        skip=st.number_input('Lignes d’en-tête à ignorer',0,100,0);opts=dict(columns=tuple(int(x)-1 for x in cols),intensity_column=int(intensity)-1 if intensity else None,delimiter=delimiter,skiprows=int(skip))
        if is_pts:
            if nc>=7 and st.checkbox('Lire les couleurs RGB (0 à 255)',value=True,key=f'rgb_{name}_{nc}'):
                r,g,b=st.columns(3)
                opts['rgb_columns']=tuple(int(x)-1 for x in (r.number_input('Rouge',1,nc,5),g.number_input('Vert',1,nc,6),b.number_input('Bleu',1,nc,7)))
            file_size=up.size if up is not None else path.stat().st_size
            if lines and lines[0].isdigit():st.caption(f"Nombre de points déclaré : {nfmt(int(lines[0]))}")
            mode_pts=st.radio('Mode de lecture PTS',['Échantillon reproductible','Intégral'],index=0 if file_size>200*1024**2 else 1,key=f'pts_mode_{name}',horizontal=True)
            if mode_pts=='Échantillon reproductible':
                opts['max_points']=int(st.number_input('Nombre maximal de points à importer',min_value=3,max_value=5000000,value=1000000,step=100000,key='pts_limit'))
                opts['sampling_seed']=42
                st.caption('Sélection stratifiée dans le fichier, graine 42. Toutes les statistiques porteront sur les points effectivement importés, pas sur le fichier complet.')
            else:
                st.warning('Lecture intégrale : la RAM nécessaire au chargement, au prétraitement et à RANSAC peut être de plusieurs Gio. Pour un fichier de plusieurs dizaines de millions de points, privilégiez un échantillon.')

    if st.button('Charger le nuage',type='primary',disabled=not valid):
        temp=None
        try:
            if up is not None:
                signature=(name,hashlib.sha256(up.getbuffer()).hexdigest(),str(opts));size=up.size
            else:
                path=path.resolve();stat=path.stat();signature=(str(path),stat.st_size,stat.st_mtime_ns,str(opts));size=stat.st_size
            if s['signature']==signature:st.info('Ce fichier et ces options sont déjà chargés.');
            else:
                if up is not None:
                    with tempfile.NamedTemporaryFile(suffix=Path(name).suffix,delete=False) as f:f.write(up.getbuffer());temp=Path(f.name)
                with st.spinner('Lecture et validation du nuage…'):
                    loader=PointCloudLoader(); p=loader.load(temp if temp is not None else path,**opts)
                # Mise à jour atomique du même objet, jamais de référence périmée.
                commit_import(s,p,loader,name,signature,size)
                st.success(f'Nuage chargé : {nfmt(len(p))} points valides.')
        except Exception as exc:st.error(f'Importation impossible : {exc}')
        finally:
            if temp is not None:temp.unlink(missing_ok=True)
    if s['original'] is not None:
        p=s['original']; loader=s['loader']; st.subheader('Informations du fichier')
        metrics([('Nom',s['name']),('Format',loader.file_format or 'Non disponible'),('Taille',f"{s['size']/1024**2:.1f} Mio"),('Points valides',nfmt(len(p)))])
        st.dataframe(pd.DataFrame({'Axe':['X','Y','Z'],'Minimum (m)':p.min(0),'Maximum (m)':p.max(0),'Étendue (m)':np.ptp(p,axis=0)}),hide_index=True,use_container_width=True)
        st.caption(f"Lecteur : {loader.reader} · Points invalides exclus : {loader.invalid_count} · Intensité : {'oui' if loader.intensity is not None else 'non'} · RGB : {'oui' if loader.colors is not None else 'non'} · Classification source : {'oui' if loader.classification is not None else 'non'}")
        if loader.text_records is not None:
            st.caption(f'Points dans le fichier PTS : {nfmt(loader.text_records)} · Lignes sélectionnées : {nfmt(loader.source_count)}')
            if loader.source_count<loader.text_records:st.warning('Importation échantillonnée : les coordonnées et résultats affichés concernent uniquement le sous-ensemble importé.')
        choices=['Altitude','Uniforme']+(['Intensité'] if loader.intensity is not None else [])+(['RGB'] if loader.colors is not None else [])
        color=st.selectbox('Coloration',choices); cloud(p,'import-cloud',budget=25000,color_mode=color,intensity=loader.intensity,rgb=loader.colors)

def page_preprocessing():
    st.title('Prétraitement');st.caption('02 / FILTRAGE ET DENSITÉ')
    if not loaded():return
    prior=s['pre'] or {}
    with st.form('preprocess'):
        c,d=st.columns(2)
        with c:
            fil=st.checkbox('Filtrage statistique',value=prior.get('filtrage',False));k=st.number_input('Nombre de voisins',1,100,prior.get('voisins',20));ratio=st.number_input('Ratio d’écart-type',.1,10.,prior.get('ratio',2.),step=.1)
        with d:
            vox=st.checkbox('Réduction par voxels',value=prior.get('voxelisation',False));v=st.number_input('Taille du voxel (m)',.001,2.,prior.get('voxel_m',.05),step=.005,format='%.3f')
        apply=st.form_submit_button('Appliquer le prétraitement',type='primary')
    if apply:
        try:
            p=s['original']; pre=PointCloudPreprocessor(); t=time.perf_counter()
            with st.spinner('Prétraitement…'):
                q=pre.remove_outliers_statistical(p,int(k),ratio) if fil else p; nf=len(q); q=pre.downsample_voxel(q,v) if vox else q
            if len(q)<3:raise ValueError('Moins de trois points conservés.')
            commit_preprocessing(s,q if fil or vox else None,dict(filtrage=fil,voisins=int(k),ratio=ratio,voxelisation=vox,voxel_m=v,apres_filtrage=nf,temps_s=time.perf_counter()-t));st.success('Prétraitement appliqué. Les anciens résultats RANSAC ont été invalidés.')
        except Exception as exc:st.error(str(exc))
    if st.button('Revenir au nuage original'):
        s.update(processed=None,pre=None);invalidate();st.rerun()
    if s['pre'] is not None:
        p=s['original'];q=points();pre=s['pre'];metrics([('Points initiaux',nfmt(len(p))),('Après filtrage',nfmt(pre['apres_filtrage'])),('Après voxelisation',nfmt(len(q))),('Réduction',f'{100*(1-len(q)/len(p)):.2f} %')]);st.caption(f"Durée : {pre['temps_s']:.2f} s · Le filtrage peut supprimer des points valides ; la voxelisation réduit la densité.")
        if st.checkbox('Comparer avant / après',value=True):
            c,d=st.columns(2)
            with c:st.subheader('Original');cloud(p,'pre-before',budget=10000)
            with d:st.subheader('Traité');cloud(q,'pre-after',budget=10000)

def page_segmentation():
    st.title('Segmentation RANSAC');st.caption('03 / EXTRACTION SÉQUENTIELLE DES PLANS')
    if not loaded():return
    p=points();st.info(f"{nfmt(len(p))} points soumis au calcul · {'Nuage prétraité' if s['processed'] is not None else 'Nuage original'}")
    preset=st.selectbox('Préréglage',['Rapide','Équilibré','Précis','Dernier traitement'])
    default={'Rapide':(.1,500),'Équilibré':(.03,1000),'Précis':(.01,2000),'Dernier traitement':(.1,500)}[preset]
    prev=(s['result'] or {}).get('params',{}) if preset=='Dernier traitement' else {}
    with st.form(f'ransac_{preset}'):
        a,b,c=st.columns(3)
        with a:
            ds=st.number_input('Seuil (m)',.001,2.,float(prev.get('distance_threshold',default[0])),step=.005,format='%.3f',help='Distance orthogonale maximale au plan.')
            it=st.number_input('Itérations maximales',1,100000,int(prev.get('max_iterations',default[1])))
        with b:
            conf=st.number_input('Confiance souhaitée',.01,.9999,float(prev.get('confidence',.99)),step=.001,format='%.4f')
            maxp=st.number_input('Plans maximum',1,20,int(prev.get('max_planes',6)))
        with c:
            minp=st.number_input('Points minimum',3,1000000,int(prev.get('min_points',50)))
            rat=st.number_input('Ratio minimum',0.,1.,float(prev.get('min_inlier_ratio',.02)),step=.005,format='%.3f',help='Proportion minimale du nuage soumis à RANSAC, pas du nuage restant.')
        seed=st.number_input('Graine aléatoire',0,2**31-1,int(prev.get('seed',42))); go=st.form_submit_button('Lancer la segmentation',type='primary')
    if go:
        bar=st.progress(0,text='Recherche du premier plan…');t=time.perf_counter()
        try:
            params=dict(distance_threshold=ds,max_iterations=int(it),min_points=int(minp),confidence=conf,seed=int(seed));det=RANSACPlaneDetector(**params)
            def progress(i,remaining):bar.progress(min(i/int(maxp),1.),text=f'Plan {i} détecté · {nfmt(remaining)} points restants · {time.perf_counter()-t:.2f} s')
            planes=det.detect_multiple_planes(p,int(maxp),rat,progress=progress);elapsed=time.perf_counter()-t;bar.progress(1.,text='Calcul terminé')
            summ=summarize(p,planes,ds);df=statistics(p,planes)
            s.update(result=dict(planes=planes,summary=summ,df=df,time=elapsed,params=dict(params,max_planes=int(maxp),min_inlier_ratio=rat),stop=det.stop_reason,date=datetime.now().isoformat(timespec='seconds')),exports=None)
            st.success('Segmentation terminée.')
        except Exception as exc:st.error(f'Segmentation impossible : {exc}')
    if s['result'] is not None:
        r=s['result'];summary_cards(r)
        if r['planes'] and min(p.confidence_estimate for p in r['planes'])<r['params']['confidence']:st.warning('Pour au moins un plan, la confiance théorique estimée est inférieure à la valeur souhaitée (budget d’itérations limité).')
        if not r['planes']:st.warning('Aucun consensus suffisant : essayez d’autres paramètres.')

def page_visualization():
    st.title('Visualisation 3D');st.caption('04 / EXPLORATION INTERACTIVE')
    if not loaded():return
    r=s['result']; modes=['Nuage original','Nuage prétraité']+(['Nuage segmenté','Plan individuel','Points résiduels','Écart au plan','Comparaison'] if r is not None else [])
    a,b,c,d=st.columns([2,1,1,1]);mode=a.selectbox('Mode',modes,index=2 if r is not None else 0);budget=b.selectbox('Densité',[10000,25000,50000,100000],index=1);size=c.slider('Taille des points',1.,5.,2.,.5);view=d.selectbox('Caméra',list(CAMERAS));opacity=st.slider('Opacité',.1,1.,.85,.05)
    cfg=dict(budget=budget,size=size,opacity=opacity,view=view)
    if mode=='Nuage original':
        l=s['loader'];choices=['Altitude','Uniforme']+(['Intensité'] if l.intensity is not None else [])+(['RGB'] if l.colors is not None else []);color=st.selectbox('Coloration',choices);cloud(s['original'],'original',color_mode=color,intensity=l.intensity,rgb=l.colors,**cfg);return
    if mode=='Nuage prétraité':cloud(points(),'processed',**cfg);return
    p=points();planes=r['planes'];ids=labels_for(p,planes);names={i:f'P{i:02d} · {LABELS[PlaneClassifier().classify(pl)]} · {nfmt(pl.inlier_count)} pts' for i,pl in enumerate(planes,1)}
    hs=[(i,p[pl.inliers,2].mean()) for i,pl in enumerate(planes,1) if PlaneClassifier().classify(pl)=='horizontal'];top=max(hs,key=lambda x:x[1])[0] if len(hs)>=2 else None
    if mode=='Points résiduels':cloud(p[ids==0],'residual',color_mode='Uniforme',**cfg);return
    if mode=='Plan individuel':
        if not planes:st.info('Aucun plan détecté.');return
        selected=[st.selectbox('Plan',list(names),format_func=names.get)];res=False
    else:
        hide=st.checkbox('Masquer le plan horizontal supérieur (plafond probable)',disabled=top is None);selected=st.multiselect('Plans visibles',list(names),default=list(names),format_func=names.get,key='vis_'+str(len(planes)))
        if hide:selected=[i for i in selected if i!=top]
        res=st.checkbox('Afficher les résidus',value=True)
    a,b,c=st.columns(3);norm=a.checkbox('Normales');cent=b.checkbox('Centroïdes');mesh=c.checkbox('Enveloppes planes')
    cfg.update(visible=selected,residual=res,normals=norm,centroids=cent,meshes=mesh,color_mode='Écart au plan' if mode=='Écart au plan' else 'Uniforme')
    if mode=='Comparaison':
        a,b=st.columns(2)
        with a:st.subheader('Original');cloud(s['original'],'compare-original',budget=budget,size=size,opacity=opacity,view=view)
        with b:st.subheader('Segmenté');cloud(p,'compare-segmented',planes=planes,**cfg)
        st.caption('Même vue initiale ; rotations indépendantes.')
    else:cloud(p,'segmented',planes=planes,**cfg)
    if mesh:st.caption('Les surfaces translucides sont des enveloppes convexes projetées, pas une reconstruction exacte.')

def page_analysis():
    st.title('Analyse des résultats');st.caption('05 / INDICATEURS SCIENTIFIQUES');r=result()
    if r is None:return
    summary_cards(r);df=r['df'];p=points();planes=r['planes'];st.caption('Le taux de segmentation est une couverture, pas une exactitude. Le RMSD mesure l’ajustement au modèle ; l’aire convexe peut surestimer les surfaces.')
    if df.empty:return
    st.dataframe(df.style.format(precision=4),use_container_width=True,hide_index=True)
    cmap={str(i):COLORS[(i-1)%len(COLORS)] for i in df.plan};chart=df.assign(Plan=df.plan.astype(str),RMSD_mm=df.rmsd_m*1000)
    a,b=st.columns(2)
    with a:plot(px.bar(chart,x='Plan',y='points',color='Plan',color_discrete_map=cmap,title='Effectifs par plan'),'analysis-count')
    with b:plot(px.bar(chart,x='Plan',y='RMSD_mm',color='Plan',color_discrete_map=cmap,title='RMSD par plan (mm)'),'analysis-rmsd')
    a,b=st.columns(2)
    with a:plot(px.bar(chart,x='Plan',y='aire_convexe_m2',color='Plan',color_discrete_map=cmap,title='Aire convexe (m²)'),'analysis-area')
    with b:plot(px.bar(df.groupby('type').size().reset_index(name='Nombre'),x='type',y='Nombre',title='Orientations'),'analysis-types')
    st.subheader('Détail et distribution des écarts');i=st.selectbox('Plan à examiner',list(range(1,len(planes)+1)));pl=planes[i-1];row=df.iloc[i-1];st.code(pl.equation(),language='text');st.write(f"Normale : {np.round(pl.normal,6)} · Centroïde : ({row.centroide_x:.3f}, {row.centroide_y:.3f}, {row.centroide_z:.3f}) m")
    rr=RANSACPlaneDetector.point_to_plane_distance(p[pl.inliers],pl.normal,pl.d)*1000; counts,edges=np.histogram(rr,bins=40);plot(px.bar(x=(edges[:-1]+edges[1:])/2,y=counts,labels={'x':'Distance (mm)','y':'Effectif'},title='Histogramme de tous les inliers du plan'),'analysis-hist')
    st.subheader('Relations entre plans');relations=[]
    for i,one in enumerate(planes):
        for j,two in enumerate(planes[i+1:],i+1):
            angle=float(np.degrees(np.arccos(np.clip(abs(one.normal@two.normal),0,1)))); relation='Quasi parallèles' if angle<=5 else 'Quasi perpendiculaires' if angle>=85 else 'Obliques'; center=p[one.inliers].mean(0);dist=float(abs(center@two.normal+two.d)) if angle<=5 else None
            relations.append(dict(Paire=f'P{i+1} / P{j+1}',Angle_deg=angle,Relation=relation,Distance_locale_m=dist))
    if relations:st.dataframe(pd.DataFrame(relations),hide_index=True,use_container_width=True);st.caption('Distance locale : centroïde du premier plan vers le second, pour plans quasi parallèles. Elle n’est pas une distance constante pour des plans non strictement parallèles.')
    hs=[pl for pl in planes if PlaneClassifier().classify(pl)=='horizontal']
    if len(hs)>=2:
        xy=p[:,:2].mean(0);z=[-(pl.normal[:2]@xy+pl.d)/pl.normal[2] for pl in hs];st.metric('Écart vertical estimé entre plans extrêmes',f'{max(z)-min(z):.3f} m');st.caption('Évaluation à la position XY moyenne du nuage ; interprétation sol/plafond à confirmer visuellement.')

def page_export():
    st.title('Exportation');st.caption('06 / RÉSULTATS ET TRAÇABILITÉ');r=result()
    if r is None:return
    st.info(f"Export du {'nuage prétraité' if s['processed'] is not None else 'nuage original'} : {nfmt(len(points()))} points. Identifiant 0 = résiduel ; 1…N = plans.")
    if st.button('Préparer les fichiers',type='primary'):
        try:
            meta=dict(fichier=s['name'],date=r['date'],points_originaux=len(s['original']),points_fichier=s['loader'].text_records or s['loader'].source_count,points_selectionnes_import=s['loader'].source_count,limite_import=s['loader'].import_limit,graine_import=s['loader'].import_seed,pretraitement=s['pre'],parametres=r['params'],**r['summary'],temps_ransac_s=r['time'],arret=r['stop']);
            with st.spinner('Création des exports complets…'):s['exports']=make_exports(points(),r['planes'],meta)
        except Exception as exc:st.error(f'Export impossible : {exc}')
    if s['exports'] is not None:
        files=s['exports'];st.download_button('Télécharger l’archive ZIP',zip_bytes(files),'resultats_ransac.zip',mime='application/zip',type='primary')
        for name,data in files.items():st.download_button(f'{name} · {len(data)/1024:.1f} Kio',data,name,key='download_'+name)
        st.caption('HTML autonome : échantillon visuel. XYZ et PLY : tous les points effectivement traités. PDF : fiche synthétique, pas le rapport universitaire.')

page=render_navigation(PAGES,s,nfmt)
if s['loader'] is not None and s['loader'].text_records is not None and s['loader'].source_count<s['loader'].text_records:
    st.caption(f"Source PTS échantillonnée · {nfmt(len(s['original']))} points valides importés sur {nfmt(s['loader'].text_records)} points source. Les traitements portent sur ce sous-ensemble.")
{PAGES[0]:page_dashboard,PAGES[1]:page_import,PAGES[2]:page_preprocessing,PAGES[3]:page_segmentation,PAGES[4]:page_visualization,PAGES[5]:page_analysis,PAGES[6]:page_export}[page]()

render_session_status(s,nfmt)
if st.sidebar.button('Réinitialiser la session',use_container_width=True):
    st.session_state.project=fresh();st.session_state.upload_epoch=st.session_state.get('upload_epoch',0)+1
    st.session_state.navigation_page=PAGES[0];st.rerun()
