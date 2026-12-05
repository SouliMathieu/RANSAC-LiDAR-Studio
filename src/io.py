"""Import/export LiDAR. Les coordonnées doivent être dans un repère cartésien métrique."""
from pathlib import Path
import struct
import numpy as np

class PointCloudLoader:
    def __init__(self):
        self.points=self.colors=self.normals=self.file_format=self.intensity=self.classification=None
        self.invalid_count=0; self.reader=''; self.source_count=0
        self.text_records=None; self.declared_count=None; self.import_limit=None; self.import_seed=None

    def load_las(self, filepath):
        try:
            import laspy
        except ImportError:
            # Lecteur minimal contrôlé, utile pour LAS 1.0–1.2 non compressé.
            # LAS/LAZ modernes nécessitent laspy et, pour LAZ, lazrs.
            if Path(filepath).suffix.lower()!='.las':
                raise ImportError('Installer laspy[lazrs] pour lire ce fichier.')
            return self._load_las_legacy(filepath)
        las=laspy.read(filepath)
        self.reader='laspy'
        dims=set(las.point_format.dimension_names)
        if 'intensity' in dims: self.intensity=np.array(las.intensity)
        if 'classification' in dims: self.classification=np.array(las.classification)
        if {'red','green','blue'}<=dims:
            self.colors=np.column_stack((las.red,las.green,las.blue))
        return np.column_stack((las.x,las.y,las.z))

    def _load_las_legacy(self,filepath):
        path=Path(filepath)
        with path.open('rb') as f: h=f.read(227)
        if len(h)<227 or h[:4]!=b'LASF' or h[24]!=1 or h[25]>2 or h[104] not in (0,1,2,3):
            raise ValueError('LAS non pris en charge par le lecteur minimal. Installer laspy[lazrs].')
        offset=struct.unpack_from('<I',h,96)[0]; fmt=h[104]
        size,count=struct.unpack_from('<HI',h,105)
        if size < (20,28,26,34)[fmt] or offset<227 or offset+size*count>path.stat().st_size or not count:
            raise ValueError('En-tête LAS invalide ou fichier tronqué/vide.')
        scale=np.array(struct.unpack_from('<3d',h,131)); shift=np.array(struct.unpack_from('<3d',h,155))
        if not np.isfinite(np.r_[scale,shift]).all() or np.any(scale<=0): raise ValueError('Échelles LAS invalides.')
        names=['xyz','intensity','classification']; formats=[('<i4',(3,)),'<u2','u1']; offsets=[0,12,15]
        if fmt in (2,3): names+=['rgb']; formats+=[('<u2',(3,))]; offsets+=[20 if fmt==2 else 28]
        dt=np.dtype(dict(names=names,formats=formats,offsets=offsets,itemsize=size))
        raw=np.memmap(path,dtype=dt,mode='r',offset=offset,shape=(count,))
        p=raw['xyz'].astype(np.float64)*scale+shift
        self.intensity=raw['intensity'].copy(); self.classification=(raw['classification'] & 31).copy()
        if fmt in (2,3): self.colors=raw['rgb'].copy()
        self.reader='NumPy — LAS 1.0 à 1.2 non compressé (formats 0–3)'
        del raw
        return p

    @staticmethod
    def preview(filepath, lines=5):
        result=[]
        with open(filepath,encoding='utf-8-sig',errors='replace') as f:
            for line in f:
                if line.strip() and not line.lstrip().startswith('#'): result.append(line.strip())
                if len(result)>=lines: break
        return result

    def load_xyz(self, filepath, columns=(0,1,2), intensity_column=None, delimiter=None, skiprows=0):
        columns=tuple(columns)
        if len(columns)!=3 or len(set(columns))!=3 or min(columns)<0: raise ValueError('Choisir trois colonnes XYZ distinctes.')
        if intensity_column is not None and (intensity_column<0 or intensity_column in columns): raise ValueError('Colonne intensité invalide.')
        usecols=columns+(() if intensity_column is None else (intensity_column,))
        path=Path(filepath); chunks=[]; block=[]; first=True
        with path.open(encoding='utf-8-sig') as f:
            for i,line in enumerate(f):
                if i<skiprows or not line.strip() or line.lstrip().startswith('#'): continue
                if first and path.suffix.lower()=='.pts':
                    first=False
                    parts=line.split(delimiter)
                    if len(parts)==1 and line.strip().isdigit(): continue
                first=False; block.append(line)
                if len(block)>=100000:
                    chunks.append(np.loadtxt(block,delimiter=delimiter,usecols=usecols,ndmin=2)); block=[]
            if block: chunks.append(np.loadtxt(block,delimiter=delimiter,usecols=usecols,ndmin=2))
        if not chunks: raise ValueError('Fichier texte vide.')
        data=np.concatenate(chunks,axis=0)
        self.reader='NumPy (lecture par blocs)'
        if intensity_column is not None: self.intensity=data[:,3].copy()
        return data[:,:3].copy()

    @staticmethod
    def _pts_rows(filepath, delimiter=None, skiprows=0):
        """Yield point records; recognize the optional integer count header."""
        with Path(filepath).open(encoding='utf-8-sig') as f:
            first=True
            for i,line in enumerate(f):
                if i<skiprows or not line.strip() or line.lstrip().startswith('#'):
                    continue
                if first:
                    first=False
                    if line.strip().isdigit():
                        continue
                yield line

    def load_pts(self, filepath, columns=(0,1,2), intensity_column=None,
                 delimiter=None, skiprows=0, rgb_columns=None, max_points=None,
                 sampling_seed=42):
        """Read a PTS in blocks, with optional reproducible stratified sampling.

        Only selected rows are parsed numerically in sampled mode. All records
        are counted to verify the declared size. Coordinates are not altered.
        """
        columns=tuple(columns); rgb=tuple(rgb_columns or ())
        if len(columns)!=3 or (rgb and len(rgb)!=3):
            raise ValueError('Choisir trois colonnes XYZ et, éventuellement, trois colonnes RGB.')
        cols=columns+(() if intensity_column is None else (intensity_column,))+rgb
        if min(cols)<0 or len(set(cols))!=len(cols):
            raise ValueError('Les colonnes XYZ, intensité et RGB doivent être distinctes et positives.')
        path=Path(filepath); declared=None
        with path.open(encoding='utf-8-sig') as f:
            for i,line in enumerate(f):
                if i<skiprows or not line.strip() or line.lstrip().startswith('#'):continue
                if line.strip().isdigit():declared=int(line.strip())
                break
        self.declared_count=declared
        count=declared if declared is not None else sum(1 for _ in self._pts_rows(path,delimiter,skiprows))
        # Even the shortest valid XYZ record requires at least five characters.
        if count<3 or count>path.stat().st_size//5:
            raise ValueError('Nombre de points PTS déclaré impossible ou fichier vide.')
        if max_points is not None and int(max_points)<3:raise ValueError('Limite de points : minimum 3.')
        target=min(count,int(max_points)) if max_points is not None else count
        self.import_limit=int(max_points) if max_points is not None else None
        self.import_seed=int(sampling_seed) if target<count else None
        self.text_records=count
        # One random record in each disjoint interval of the file. No replacement.
        indices=None
        if target<count:
            edges=np.arange(target+1,dtype=np.int64)*count//target
            indices=np.random.default_rng(sampling_seed).integers(edges[:-1],edges[1:])
        points=np.empty((target,3),dtype=np.float64)
        intensity=np.empty(target,dtype=np.float64) if intensity_column is not None else None
        colors=np.empty((target,3),dtype=np.uint8) if rgb else None
        block=[]; seen=0; written=0
        def consume(lines):
            nonlocal seen,written
            end=seen+len(lines)
            if end>count:raise ValueError(f'En-tête PTS incohérent : plus de {count} points.')
            if indices is not None:
                lo,hi=np.searchsorted(indices,[seen,end]); lines=[lines[int(j-seen)] for j in indices[lo:hi]]
            seen=end
            if not lines:return
            data=np.loadtxt(lines,delimiter=delimiter,usecols=cols,ndmin=2)
            n=len(data); dst=slice(written,written+n); points[dst]=data[:,:3]
            if intensity is not None:intensity[dst]=data[:,3]
            if colors is not None:
                values=data[:,3+(intensity is not None):]
                if not np.isfinite(values).all() or np.any(values<0) or np.any(values>255) or np.any(values!=np.floor(values)):
                    raise ValueError('RGB PTS : valeurs entières de 0 à 255 requises. Désactivez RGB si nécessaire.')
                colors[dst]=values.astype(np.uint8)
            written+=n
        for line in self._pts_rows(path,delimiter,skiprows):
            block.append(line)
            if len(block)>=100000:consume(block);block=[]
        if block:consume(block)
        if seen!=count or written!=target:
            raise ValueError(f'Nombre de points PTS incohérent : {seen} lus, {count} attendus.')
        self.intensity=intensity;self.colors=colors
        self.reader='NumPy — PTS par blocs'+(' (échantillonnage stratifié)' if target<count else ' (intégral)')
        return points

    def load_ply(self,filepath): return self._load_open3d(filepath)
    def load_pcd(self,filepath): return self._load_open3d(filepath)
    def _load_open3d(self,filepath):
        try: import open3d as o3d
        except ImportError as e: raise ImportError('Installer Open3D : python -m pip install open3d') from e
        cloud=o3d.io.read_point_cloud(str(filepath))
        self.reader='Open3D'
        if cloud.has_colors(): self.colors=np.asarray(cloud.colors).copy()
        if cloud.has_normals(): self.normals=np.asarray(cloud.normals).copy()
        return np.asarray(cloud.points).copy()

    def load(self,filepath,**kwargs):
        self.__init__(); ext=Path(filepath).suffix.lower()
        if ext in ('.las','.laz'): p=self.load_las(filepath)
        elif ext=='.pts': p=self.load_pts(filepath,**kwargs)
        elif ext in ('.xyz','.txt'): p=self.load_xyz(filepath,**kwargs)
        elif ext in ('.ply','.pcd'): p=self._load_open3d(filepath)
        else: raise ValueError(f'Format non supporté : {ext}')
        p=np.asarray(p,dtype=np.float64)
        if p.ndim!=2 or p.shape[1]!=3: raise ValueError('Nuage invalide.')
        self.source_count=len(p); mask=np.isfinite(p).all(axis=1); self.invalid_count=int((~mask).sum())
        if mask.sum()<3: raise ValueError('Moins de trois points valides.')
        self.points=p[mask] if self.invalid_count else p
        for attr in ('intensity','classification','colors','normals'):
            v=getattr(self,attr)
            if v is not None and self.invalid_count: setattr(self,attr,v[mask])
        self.file_format=ext[1:].upper()
        return self.points


def save_point_cloud(points, filepath, format=None):
    path=Path(filepath); ext=path.suffix.lower()
    if ext in ('.xyz','.txt','.pts'):
        with path.open('w',encoding='utf-8') as f:
            if ext=='.pts': f.write(f'{len(points)}\n')
            np.savetxt(f,points,fmt='%.9f')
    elif ext=='.ply':
        from src.results import ply_bytes
        path.write_bytes(ply_bytes(points))
    elif ext=='.pcd':
        import open3d as o3d
        c=o3d.geometry.PointCloud(); c.points=o3d.utility.Vector3dVector(points)
        if not o3d.io.write_point_cloud(str(path),c): raise IOError('Échec écriture PCD')
    else: raise ValueError(f'Format de sortie non supporté : {ext}')
