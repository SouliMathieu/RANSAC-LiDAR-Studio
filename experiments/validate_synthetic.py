"""Validation avec vérité terrain connue et association optimale des segments."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd
from scipy.optimize import linear_sum_assignment
from tests.test_scientific import generate_synthetic_data
from src.ransac import RANSACPlaneDetector
from src.results import labels_for,statistics

def main(out=Path('data/output/experiments')):
    out.mkdir(parents=True,exist_ok=True)
    p,truth=generate_synthetic_data(); gt=np.repeat([1,2,3,0],[200,150,180,100]);det=RANSACPlaneDetector(.1,2000,10,.99,42);planes=det.detect_multiple_planes(p,3,.05);ids=labels_for(p,planes,.1)
    overlap=np.array([[np.count_nonzero((gt==i)&(ids==j)) for j in range(1,len(planes)+1)] for i in (1,2,3)])
    rr,cc=linear_sum_assignment(-overlap); assigned=np.zeros_like(ids); rows=[]
    for a,b in zip(rr,cc):
        i,j=a+1,b+1;assigned[ids==j]=i; tp=int(overlap[a,b]); pred=int(np.count_nonzero(ids==j)); actual=int(np.count_nonzero(gt==i)); precision=tp/pred;recall=tp/actual;pl=planes[j-1];t=truth[i-1];dot=float(pl.normal@t['normal']);sign=1 if dot>=0 else -1
        rows.append(dict(reference=t['type'],plan_detecte=j,tp=tp,points_reference=actual,points_detectes=pred,precision=precision,rappel=recall,f1=2*precision*recall/(precision+recall) if precision+recall else 0,erreur_angle_deg=float(np.degrees(np.arccos(np.clip(abs(dot),0,1)))),ecart_d_m=float(abs(sign*pl.d-t['d']))))
    pd.DataFrame(rows).to_csv(out/'synthetic_validation.csv',index=False);pd.crosstab(pd.Series(gt,name='reference'),pd.Series(assigned,name='prediction'),dropna=False).to_csv(out/'synthetic_confusion.csv');statistics(p,planes).to_csv(out/'synthetic_planes.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__':main()
