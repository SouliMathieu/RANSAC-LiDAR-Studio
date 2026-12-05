"""Statistiques, identifiants cohérents et exports réutilisables (sans Streamlit)."""
import io, json, zipfile
import numpy as np
import pandas as pd
from src.geometry import PlaneGeometry as G
from src.classification import PlaneClassifier
from src.ransac import RANSACPlaneDetector

COLORS=['#38bdf8','#f59e0b','#34d399','#c084fc','#fb7185','#facc15','#60a5fa','#2dd4bf','#f97316','#a3e635','#818cf8','#e879f9','#fda4af','#84cc16','#06b6d4','#eab308','#a78bfa','#f472b6','#fb923c','#4ade80']
LABELS={'horizontal':'Horizontal','vertical':'Vertical','inclined':'Incliné'}
RESIDUAL='#94a3b8'

def labels_for(points,planes,threshold=None):
    labels=np.zeros(len(points),dtype=np.int32)  # 0 résiduel, 1..N plans
    for i,p in enumerate(planes,1):
        idx=np.asarray(p.inliers)
        if idx.ndim!=1 or not np.issubdtype(idx.dtype,np.integer) or len(idx)!=p.inlier_count or np.any(idx<0) or np.any(idx>=len(points)) or len(np.unique(idx))!=len(idx) or np.any(labels[idx]):
            raise ValueError('Indices de segment invalides ou dupliqués.')
        if threshold is not None and np.any(RANSACPlaneDetector.point_to_plane_distance(points[idx],p.normal,p.d)>threshold+1e-9):
            raise ValueError('Inliers hors seuil final.')
        labels[idx]=i
    return labels

def statistics(points,planes):
    rows=[]; classifier=PlaneClassifier()
    for i,p in enumerate(planes,1):
        q=points[p.inliers]; r=RANSACPlaneDetector.point_to_plane_distance(q,p.normal,p.d); center=q.mean(axis=0)
        rows.append(dict(plan=i,type=LABELS[classifier.classify(p)],points=len(q),pourcentage=100*len(q)/len(points),a=p.normal[0],b=p.normal[1],c=p.normal[2],d=p.d,angle_h_deg=G.compute_angle_with_horizontal(p),angle_v_deg=G.compute_angle_with_vertical(p),rmsd_m=float(np.sqrt(np.mean(r*r))),distance_moyenne_m=float(r.mean()),mediane_m=float(np.median(r)),max_m=float(r.max()),aire_convexe_m2=G.compute_plane_area(points,p),centroide_x=center[0],centroide_y=center[1],centroide_z=center[2],iterations=p.iterations,confiance_estimee=p.confidence_estimate))
    return pd.DataFrame(rows,columns=['plan','type','points','pourcentage','a','b','c','d','angle_h_deg','angle_v_deg','rmsd_m','distance_moyenne_m','mediane_m','max_m','aire_convexe_m2','centroide_x','centroide_y','centroide_z','iterations','confiance_estimee'])

def summarize(points,planes,threshold=None):
    ids=labels_for(points,planes,threshold); n=int(np.count_nonzero(ids)); count=len(points)
    return dict(points_traites=count,plans=len(planes),points_segmentes=n,points_residuels=count-n,taux_pct=100*n/count if count else 0.,rmsd_global_m=float(np.sqrt(sum(p.inlier_count*p.rmsd**2 for p in planes)/n)) if n else None)

def xyz_bytes(points,ids=None):
    b=io.StringIO()
    if ids is None: np.savetxt(b,points,fmt='%.9f')
    else: np.savetxt(b,np.column_stack((points,ids)),fmt=['%.9f']*3+['%d'])
    return b.getvalue().encode('utf-8')

def ply_bytes(points,ids=None):
    # Double précision des coordonnées et couleurs RGB explicites.
    ids=np.zeros(len(points),np.int32) if ids is None else np.asarray(ids,dtype=np.int32)
    palette=np.array([[int(c[i:i+2],16) for i in (1,3,5)] for c in [RESIDUAL]+COLORS],dtype=np.uint8)
    rgb=palette[np.where(ids>0,(ids-1)%len(COLORS)+1,0)]
    data=np.empty(len(points),dtype=[('xyz','<f8',(3,)),('rgb','u1',(3,)),('segment_id','<i4')]); data['xyz']=points; data['rgb']=rgb; data['segment_id']=ids
    header=f'ply\nformat binary_little_endian 1.0\nelement vertex {len(points)}\nproperty double x\nproperty double y\nproperty double z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nproperty int segment_id\nend_header\n'
    return header.encode('ascii')+data.tobytes()

def pdf_bytes(meta,df):
    from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4,landscape
    from reportlab.graphics.shapes import Drawing,Rect,String
    from xml.sax.saxutils import escape
    b=io.BytesIO(); styles=getSampleStyleSheet()
    body=styles['BodyText']; body.fontSize=8.5; body.leading=11
    story=[Paragraph('RANSAC-LiDAR Studio — Fiche de résultats',styles['Title'])]
    def fmt(x):
        if isinstance(x,float): return f'{x:.6g}'
        if isinstance(x,dict): return ' ; '.join(f'{k}={fmt(v)}' for k,v in x.items())
        return str(x)
    pairs=[Paragraph(escape(f'{key.replace("_"," ")} : {fmt(value)}'),body) for key,value in meta.items()]
    if len(pairs)%2:pairs.append('')
    info=Table([pairs[i:i+2] for i in range(0,len(pairs),2)],colWidths=[365,365]);info.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),('BACKGROUND',(0,0),(-1,-1),colors.HexColor('#f1f5f9')),('BOTTOMPADDING',(0,0),(-1,-1),4),('TOPPADDING',(0,0),(-1,-1),4)]));story.extend([info,Spacer(1,10)])
    cols=['plan','type','points','pourcentage','rmsd_m','aire_convexe_m2','angle_h_deg']; table=[['Plan','Type','Points','%','RMSD (m)','Aire (m²)','Angle H (°)']]
    for row in df[cols].itertuples(index=False,name=None): table.append([f'{x:.6g}' if isinstance(x,float) else str(x) for x in row])
    t=Table(table,repeatRows=1,colWidths=[50,100,100,95,110,110,110]); t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#172235')),('TEXTCOLOR',(0,0),(-1,0),colors.white),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.whitesmoke,colors.HexColor('#e9eef5')]),('FONTSIZE',(0,0),(-1,-1),9),('BOTTOMPADDING',(0,0),(-1,-1),5)])); story.extend([t,Spacer(1,10)])
    if len(df):
        # Diagramme horizontal compact, proportions calculées sur le jeu traité.
        draw=Drawing(680,45); draw.add(String(0,31,'Répartition des points traités',fontSize=9))
        x=0.; total=float(meta.get('points_traites') or df.points.sum())
        for row in df.itertuples():
            w=680*row.points/total; draw.add(Rect(x,9,w,14,fillColor=colors.HexColor(COLORS[(row.plan-1)%len(COLORS)]),strokeColor=None));
            if w>35:draw.add(String(x+w/2,13,f'P{row.plan}',fontSize=8,textAnchor='middle'))
            x+=w
        if x<680-1e-6:draw.add(Rect(x,9,680-x,14,fillColor=colors.HexColor(RESIDUAL),strokeColor=None))
        story.append(draw)
    story.append(Paragraph('Taux de couverture, pas exactitude de classification. Aire estimée par enveloppe convexe. RMSD : écart au modèle ajusté.',body))
    SimpleDocTemplate(b,pagesize=landscape(A4),leftMargin=40,rightMargin=40,topMargin=28,bottomMargin=28).build(story); return b.getvalue()

def make_exports(points,planes,meta,include_html=True):
    ids=labels_for(points,planes); df=statistics(points,planes)
    files={'segmented_cloud.xyz':xyz_bytes(points,ids),'segmented_cloud.ply':ply_bytes(points,ids),'residual_points.xyz':xyz_bytes(points[ids==0]),'ransac_report.csv':df.to_csv(index=False).encode('utf-8-sig'),'metadata.json':json.dumps(meta,ensure_ascii=False,indent=2,default=str).encode('utf-8'),'resultats.pdf':pdf_bytes(meta,df)}
    for i,p in enumerate(planes,1): files[f'plane_{i:02d}.xyz']=xyz_bytes(points[p.inliers])
    if include_html:
        from src.visualization import figure_cloud
        files['visualisation.html']=figure_cloud(points,planes,budget=50000).to_html(full_html=True,include_plotlyjs=True).encode('utf-8')
    return files

def zip_bytes(files):
    b=io.BytesIO()
    with zipfile.ZipFile(b,'w',zipfile.ZIP_DEFLATED) as z:
        for name,data in files.items(): z.writestr(name,data)
    return b.getvalue()
