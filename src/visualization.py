"""Visualisation 3D autonome. L'échantillonnage ne modifie jamais les résultats."""
import numpy as np
import plotly.graph_objects as go
from src.results import COLORS,RESIDUAL,LABELS,labels_for
from src.classification import PlaneClassifier
from src.ransac import RANSACPlaneDetector
from scipy.spatial import ConvexHull,QhullError

CAMERAS={'Perspective':dict(x=1.5,y=1.5,z=1.05),'Dessus':dict(x=0,y=0,z=2.5),'Dessous':dict(x=0,y=0,z=-2.5),'Face':dict(x=0,y=-2.5,z=0),'Arrière':dict(x=0,y=2.5,z=0),'Gauche':dict(x=-2.5,y=0,z=0),'Droite':dict(x=2.5,y=0,z=0)}

def sample_indices(n,budget,seed=42):
    return np.arange(n) if n<=budget else np.sort(np.random.default_rng(seed).choice(n,budget,replace=False))

def group_budget(counts,budget):
    counts=np.asarray(counts,dtype=int); budget=min(int(budget),int(counts.sum())); a=np.zeros_like(counts)
    if budget==0:return a
    nonempty=np.flatnonzero(counts)
    if budget<len(nonempty): a[nonempty[:budget]]=1; return a
    # Garantir une représentation des segments minoritaires, puis répartir le reste.
    a[nonempty]=np.minimum(counts[nonempty],max(1,min(100,budget//len(nonempty))))
    left=budget-int(a.sum()); avail=counts-a
    if left and avail.sum():
        quota=left*avail/avail.sum(); extra=np.floor(quota).astype(int); a+=extra
        left=budget-int(a.sum())
        for i in np.argsort(-(quota-extra)):
            if not left: break
            if a[i]<counts[i]: a[i]+=1; left-=1
    return a

def figure_cloud(points,planes=None,*,budget=25000,size=2.,opacity=.85,visible=None,residual=True,normals=False,meshes=False,centroids=False,view='Perspective',color_mode='Altitude',intensity=None,rgb=None,title=None,bounds=None):
    points=np.asarray(points); fig=go.Figure(); shown=0
    def trace(q,name,color,**extra):
        nonlocal shown
        shown+=len(q)
        fig.add_trace(go.Scatter3d(x=q[:,0],y=q[:,1],z=q[:,2],mode='markers',name=name,marker=dict(size=size,opacity=opacity,color=color,**extra),hovertemplate='X=%{x:.3f}<br>Y=%{y:.3f}<br>Z=%{z:.3f}<extra>%{fullData.name}</extra>'))
    if planes is None:
        idx=sample_indices(len(points),budget); q=points[idx]; opts={}
        color='#38bdf8'
        if color_mode=='Altitude':color=q[:,2];opts=dict(colorscale='Viridis',showscale=True,colorbar=dict(title='Z (m)'))
        elif color_mode=='Intensité' and intensity is not None:color=intensity[idx];opts=dict(colorscale='Gray',showscale=True,colorbar=dict(title='Intensité'))
        elif color_mode=='RGB' and rgb is not None:
            v=np.asarray(rgb[idx],float); scale=65535 if v.max()>255 else 255 if v.max()>1 else 1; v=np.clip(np.round(v*255/scale),0,255).astype(int); color=[f'rgb({r},{g},{b})' for r,g,b in v]
        trace(q,'Nuage',color,**opts)
    else:
        ids=labels_for(points,planes); selected=list(range(1,len(planes)+1)) if visible is None else list(visible); groups=[(i,planes[i-1].inliers) for i in selected]
        if residual: groups.append((0,np.flatnonzero(ids==0)))
        sizes=group_budget([len(idx) for _,idx in groups],budget)
        for (i,idx),k in zip(groups,sizes):
            if not k:continue
            q=points[idx[sample_indices(len(idx),int(k),42+i)]]
            if i==0:trace(q,'Résidus',RESIDUAL);continue
            plane=planes[i-1]; name=f'P{i:02d} · {LABELS[PlaneClassifier().classify(plane)]}'; color=COLORS[(i-1)%len(COLORS)]
            if color_mode=='Écart au plan':
                trace(q,name,RANSACPlaneDetector.point_to_plane_distance(q,plane.normal,plane.d)*1000,colorscale='Inferno',coloraxis='coloraxis')
            else:trace(q,name,color)
            center=points[idx].mean(axis=0); n=plane.normal
            if centroids:fig.add_trace(go.Scatter3d(x=[center[0]],y=[center[1]],z=[center[2]],mode='markers+text',text=[f'P{i:02d}'],marker=dict(size=5,color=color),showlegend=False))
            if normals:
                end=center+n*max(np.ptp(points,axis=0).max()*.07,.05); v=np.vstack([center,end]); fig.add_trace(go.Scatter3d(x=v[:,0],y=v[:,1],z=v[:,2],mode='lines+markers',line=dict(color=color,width=5),marker=dict(size=[2,5]),name=f'Normale P{i}',showlegend=False))
            if meshes and len(idx)>=3:
                u=np.cross(n,np.eye(3)[np.argmin(np.abs(n))]);u/=np.linalg.norm(u); v=np.cross(n,u); p=points[idx]-center; uv=np.column_stack((p@u,p@v))
                try:
                    hull=ConvexHull(uv); vertices=uv[hull.vertices]; center_proj=center-(center@n+plane.d)*n; xyz=center_proj+vertices[:,0,None]*u+vertices[:,1,None]*v; m=len(xyz)
                    fig.add_trace(go.Mesh3d(x=xyz[:,0],y=xyz[:,1],z=xyz[:,2],i=[0]*(m-2),j=list(range(1,m-1)),k=list(range(2,m)),color=color,opacity=.23,name=f'Enveloppe P{i}',showlegend=False))
                except QhullError:pass
    scene=dict(aspectmode='data',xaxis_title='X (m)',yaxis_title='Y (m)',zaxis_title='Z (m)',camera=dict(eye=CAMERAS[view],up=dict(x=0,y=1,z=0) if view in ('Dessus','Dessous') else dict(x=0,y=0,z=1)),bgcolor='#0B1120')
    if bounds is not None:
        for a,lo,hi in zip('xyz',bounds[0],bounds[1]):scene[a+'axis']=dict(title=f'{a.upper()} (m)',range=[float(lo),float(hi)] if lo!=hi else [float(lo)-.01,float(hi)+.01])
    fig.update_layout(template='plotly_dark',paper_bgcolor='#0B1120',plot_bgcolor='#0B1120',scene=scene,margin=dict(l=0,r=0,t=35,b=0),height=560,title=title or '',legend=dict(orientation='h',y=-.08),uirevision=f'camera-{view}',meta={'points_affiches':shown},coloraxis=dict(colorscale='Inferno',colorbar=dict(title='Écart (mm)')))
    return fig

class PointCloudVisualizer:
    """Interface historique du projet, conservée pour les scripts existants."""
    def __init__(self):self.fig=None
    def plot_point_cloud_plotly(self,points,planes=None,title='Nuage de points'):
        self.fig=figure_cloud(points,planes,title=title);return self.fig
    def color_points_by_plane(self,points,planes):
        ids=labels_for(points,planes); palette=np.array([[int(c[i:i+2],16)/255 for i in (1,3,5)] for c in [RESIDUAL]+COLORS]);return palette[np.where(ids>0,(ids-1)%len(COLORS)+1,0)]
    def plot_point_cloud_matplotlib(self,points,planes=None,title='Nuage de points'):
        import matplotlib.pyplot as plt
        idx=sample_indices(len(points),50000);fig=plt.figure();ax=fig.add_subplot(projection='3d');ax.scatter(*points[idx].T,c=self.color_points_by_plane(points,planes)[idx] if planes else '#38bdf8',s=1);ax.set_title(title);ax.set_box_aspect(np.maximum(np.ptp(points,axis=0),1e-9));return fig
    def plot_point_cloud_open3d(self,points,planes=None):
        import open3d as o3d
        c=o3d.geometry.PointCloud();c.points=o3d.utility.Vector3dVector(points)
        if planes:c.colors=o3d.utility.Vector3dVector(self.color_points_by_plane(points,planes))
        o3d.visualization.draw_geometries([c])
