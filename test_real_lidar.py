"""Point d'entrée historique : analyse réelle et export complet (sans Streamlit)."""
import argparse,time,json
from pathlib import Path
from src.io import PointCloudLoader
from src.ransac import RANSACPlaneDetector
from src.results import make_exports,summarize

def main():
    parser=argparse.ArgumentParser();parser.add_argument('file',nargs='?',type=Path,default=Path('data/input/Salle_E121M_resampled.las'));parser.add_argument('--out',type=Path,default=Path('data/output/real'));a=parser.parse_args();p=PointCloudLoader().load(a.file);t=time.perf_counter();det=RANSACPlaneDetector(.1,500,50,.99,42);planes=det.detect_multiple_planes(p,6,.02);elapsed=time.perf_counter()-t;s=summarize(p,planes,.1);meta=dict(fichier=a.file.name,**s,seuil_m=.1,seed=42,max_iterations=500,min_points=50,min_inlier_ratio=.02,max_planes=6,confidence=.99,temps_ransac_s=elapsed,arret=det.stop_reason);a.out.mkdir(parents=True,exist_ok=True)
    for name,data in make_exports(p,planes,meta).items():(a.out/name).write_bytes(data)
    print(json.dumps(meta,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
