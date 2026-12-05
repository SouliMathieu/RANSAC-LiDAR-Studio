"""Association géométrique des plans des quatre configurations de prétraitement."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import linear_sum_assignment

def main(out=Path('data/output/experiments')):
    df=pd.read_csv(out/'preprocessing_planes.csv'); ref=df[df['mode']=='Aucun'];rows=[]
    for mode in ('Filtrage','Voxel','Combiné'):
        other=df[df['mode']==mode]
        a=ref[['a','b','c']].to_numpy();b=other[['a','b','c']].to_numpy(); angle=np.degrees(np.arccos(np.clip(np.abs(a@b.T),0,1)))
        c=ref[['centroide_x','centroide_y','centroide_z']].to_numpy(); dist=np.abs(c@b.T+other['d'].to_numpy())
        cost=angle/5+dist/.2
        ii,jj=linear_sum_assignment(cost)
        for i,j in zip(ii,jj):
            r,q=ref.iloc[i],other.iloc[j];rows.append(dict(mode=mode,plan_reference=r.plan,plan_associe=q.plan,angle_deg=angle[i,j],distance_locale_m=dist[i,j],variation_aire_pct=100*(q.aire_convexe_m2/r.aire_convexe_m2-1) if r.aire_convexe_m2 else np.nan,rmsd_reference_m=r.rmsd_m,rmsd_compare_m=q.rmsd_m,association_plausible=bool(angle[i,j]<=5 and dist[i,j]<=.2)))
    pd.DataFrame(rows).to_csv(out/'correspondance_plans.csv',index=False)
if __name__=='__main__':main()
