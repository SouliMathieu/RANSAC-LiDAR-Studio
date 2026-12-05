"""RANSAC séquentiel, implémentation NumPy. Coordonnées métriques non déformées."""
from dataclasses import dataclass
import math
import numpy as np

@dataclass
class Plane:
    normal: np.ndarray
    d: float
    inliers: np.ndarray
    inlier_count: int
    rmsd: float
    iterations: int = 0
    confidence_estimate: float = 0.0

    def equation(self):
        a,b,c = self.normal
        return f'{a:.6f}x {b:+.6f}y {c:+.6f}z {self.d:+.6f} = 0'

class RANSACPlaneDetector:
    def __init__(self, distance_threshold=0.05, max_iterations=1000, min_points=3,
                 confidence=0.99, seed=42):
        if not np.isfinite(distance_threshold) or distance_threshold <= 0:
            raise ValueError('Seuil de distance strictement positif requis.')
        if max_iterations < 1 or min_points < 3 or not 0 < confidence < 1:
            raise ValueError('Paramètres RANSAC invalides.')
        self.distance_threshold=float(distance_threshold)
        self.max_iterations=int(max_iterations)
        self.min_points=int(min_points)
        self.confidence=float(confidence)
        self.seed=seed
        self.stop_reason='Non exécuté'
        self.rng=np.random.default_rng(seed)

    @staticmethod
    def fit_plane(points):
        p=np.asarray(points,dtype=float)
        if p.shape != (3,3) or not np.isfinite(p).all():
            raise ValueError('Trois points 3D finis requis.')
        u,v=p[1]-p[0],p[2]-p[0]
        scale=np.linalg.norm(u)*np.linalg.norm(v)
        n=np.cross(u,v); norm=np.linalg.norm(n)
        if scale == 0 or norm <= 1e-10*scale:
            raise ValueError('Les 3 points sont colinéaires ou confondus.')
        n/=norm
        return n, float(-n@p[0])

    @staticmethod
    def point_to_plane_distance(points, normal, d):
        n=np.asarray(normal,dtype=float); norm=np.linalg.norm(n)
        if norm == 0 or not np.isfinite(norm): raise ValueError('Normale invalide.')
        # einsum évite la surcharge BLAS multithread d'un produit matrice-vecteur.
        return np.abs(np.einsum('ij,j->i',points,n)+d)/norm

    def refine_plane_least_squares(self, points, initial_normal, initial_d):
        p=np.asarray(points,dtype=float)
        center=p.mean(axis=0); q=p-center
        if len(p)<3: return initial_normal, initial_d, float('nan')
        try:
            values,vectors=np.linalg.eigh((q.T@q)/len(q))
            if values[1] <= max(values[-1],1e-300)*1e-12:
                raise np.linalg.LinAlgError('Rang insuffisant')
            n=vectors[:,0]
            if n@initial_normal < 0: n=-n
            d=float(-n@center)
        except np.linalg.LinAlgError:
            n,d=initial_normal,initial_d
        r=self.point_to_plane_distance(p,n,d)
        return n,d,float(np.sqrt(np.mean(r*r)))

    def _required(self,w):
        if w >= 1: return 1
        if w <= 0: return self.max_iterations
        prob=w**3
        if prob <= 0: return self.max_iterations
        return min(self.max_iterations,max(1,math.ceil(math.log1p(-self.confidence)/math.log1p(-prob))))

    @staticmethod
    def _validate(points):
        p=np.asarray(points,dtype=np.float64)
        if p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all():
            raise ValueError('Nuage attendu : tableau N×3 de coordonnées finies.')
        return p

    def detect_plane(self, points):
        p=self._validate(points); total=len(p)
        if total < self.min_points: return None
        # Translation locale, sans changement d'échelle, pour grands offsets.
        origin=p[0]; q=p-origin
        best=None; best_count=0; best_error=float('inf'); limit=self.max_iterations; it=0
        while it < limit:
            it+=1
            try: n,d=self.fit_plane(q[self.rng.choice(total,3,replace=False)])
            except ValueError: continue
            r=self.point_to_plane_distance(q,n,d)
            mask=r<=self.distance_threshold
            count=int(mask.sum())
            if count < self.min_points or count < best_count: continue
            error=float(np.mean(r[mask]**2))
            if count>best_count or error<best_error:
                best=(n,d,np.flatnonzero(mask)); best_count=count; best_error=error
                limit=min(limit,self._required(count/total))
        if best is None: return None
        n,d,idx=best
        # Raffinement et réaffectation. Ne conserver un modèle raffiné que s'il
        # possède un consensus valide; toujours recalculer les distances finales.
        for _ in range(4):
            nr,dr,_=self.refine_plane_least_squares(q[idx],n,d)
            new=np.flatnonzero(self.point_to_plane_distance(q,nr,dr)<=self.distance_threshold)
            if len(new)<self.min_points: break
            stable=np.array_equal(idx,new)
            n,d,idx=nr,dr,new
            if stable: break
        d=float(d-n@origin)
        r=self.point_to_plane_distance(p,n,d)
        idx=np.flatnonzero(r<=self.distance_threshold)
        if len(idx)<self.min_points: return None
        rms=float(np.sqrt(np.mean(r[idx]**2)))
        # Estimation classique (hypothèses de tirages indépendants/non dégénérés).
        w=best_count/total
        conf=1.0 if w>=1 else -math.expm1(it*math.log1p(-w**3))
        return Plane(n,d,idx,len(idx),rms,it,conf)

    def detect_multiple_planes(self, points, max_planes=10, min_inlier_ratio=0.05, progress=None):
        p=self._validate(points)
        if max_planes<1 or not 0<=min_inlier_ratio<=1: raise ValueError('Limites de segmentation invalides.')
        self.rng=np.random.default_rng(self.seed)
        planes=[]; remaining=np.arange(len(p)); self.stop_reason='Nombre maximal de plans atteint'
        required=max(self.min_points,math.ceil(min_inlier_ratio*len(p)))
        for i in range(max_planes):
            if len(remaining)<required:
                self.stop_reason='Points restants sous le minimum requis'; break
            plane=self.detect_plane(p[remaining])
            if plane is None or plane.inlier_count<required:
                self.stop_reason='Aucun consensus suffisant trouvé'; break
            local=plane.inliers
            plane.inliers=remaining[local]
            planes.append(plane)
            mask=np.ones(len(remaining),dtype=bool); mask[local]=False
            remaining=remaining[mask]
            if progress: progress(i+1,len(remaining))
        return planes
