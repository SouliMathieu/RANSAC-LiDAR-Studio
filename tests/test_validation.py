import io,struct,zipfile
from pathlib import Path
import numpy as np
import pytest
from src.ransac import RANSACPlaneDetector as R
from src.io import PointCloudLoader
from src.preprocessing import PointCloudPreprocessor
from src.results import labels_for,summarize,make_exports,zip_bytes,statistics
from src.visualization import figure_cloud,group_budget
from src.geometry import PlaneGeometry
from src.session_manager import fresh,commit_import,commit_preprocessing,active_points
from tests.test_scientific import generate_synthetic_data

@pytest.fixture
def synthetic():
    points,truth=generate_synthetic_data()
    detector=R(.1,2000,10,.99,42); planes=detector.detect_multiple_planes(points,3,.05)
    return points,truth,planes

def test_three_planes_and_inliers(synthetic):
    points,truth,planes=synthetic; assert len(planes)==3
    actual=sorted(round(PlaneGeometry.compute_angle_with_horizontal(p)) for p in planes)
    expected=[0,66,90]; assert np.allclose(actual,expected,atol=2)
    ids=labels_for(points,planes,.1);assert np.count_nonzero(ids)==sum(p.inlier_count for p in planes)
    assert all(p.rmsd<=.1 for p in planes)
    for t in truth:
        plane=max(planes,key=lambda p:abs(p.normal@t['normal']));sign=1 if plane.normal@t['normal']>=0 else -1
        assert abs(plane.normal@t['normal'])>.999
        assert abs(sign*plane.d-t['d'])<.15

def test_reproducible(synthetic):
    p,_,planes=synthetic;other=R(.1,2000,10,.99,42).detect_multiple_planes(p,3,.05)
    assert np.array_equal(labels_for(p,planes),labels_for(p,other))

def test_adaptive_limit_exact_plane():
    rng=np.random.default_rng(7);p=rng.random((100,3));p[:,2]=2
    pl=R(.001,500,3,.99).detect_plane(p);assert pl.iterations==1 and pl.inlier_count==100
    assert R()._required(0)==1000

def test_invalid_degenerate():
    r=R(min_points=3,max_iterations=10)
    assert r.detect_multiple_planes(np.empty((0,3)))==[]
    assert r.detect_plane(np.ones((2,3))) is None
    assert r.detect_plane(np.ones((100,3))) is None
    with pytest.raises(ValueError):r.detect_plane(np.array([[0,0,np.nan],[1,2,3],[2,3,4]]))
    with pytest.raises(ValueError):R(distance_threshold=0)
    p=np.random.default_rng(1).uniform(0,10,(100,3));assert R(.000001,50,20).detect_multiple_planes(p)==[]

def test_text_import_and_state(tmp_path):
    f=tmp_path/'a.pts';f.write_text('4\n0 10 0 0 1 70\n1 11 1 0 1 80\n2 12 0 1 1 90\n3 13 nan 2 1 100\n')
    l=PointCloudLoader();p=l.load(f,columns=(2,3,4),intensity_column=5)
    assert p.shape==(3,3) and l.invalid_count==1 and l.file_format=='PTS';assert list(l.intensity)==[70,80,90]
    state=fresh(); state['result']='old'; same=state;commit_import(state,p,l,'a.pts',1,40);assert same['name']=='a.pts' and same['result'] is None
    state['result']='old';commit_preprocessing(state,p[:2],{});assert state['result'] is None and len(active_points(state))==2
    bad=tmp_path/'bad.xyz';bad.write_text('junk\n');with_error=PointCloudLoader()
    with pytest.raises(ValueError):with_error.load(bad)
    empty=tmp_path/'empty.xyz';empty.touch()
    with pytest.raises(ValueError):with_error.load(empty)

def test_triangle_area():
    p=np.array([[0,0,0],[1,0,0],[0,1,0]],float);pl=R(.001,20).detect_plane(p);assert abs(PlaneGeometry.compute_plane_area(p,pl)-.5)<1e-12

def test_preprocessing():
    p=np.zeros((25,3)); assert len(PointCloudPreprocessor().remove_outliers_statistical(p,20,2))==25
    p=np.array([[0,0,0],[.01,.01,.01],[.2,0,0]]);assert len(PointCloudPreprocessor().downsample_voxel(p,.05))==2

def test_exports_and_plotly(synthetic):
    p,_,planes=synthetic; ids=labels_for(p,planes);f=make_exports(p,planes,{'fichier':'test synthétique','seuil':.1})
    x=np.loadtxt(io.BytesIO(f['segmented_cloud.xyz']));assert len(x)==len(p) and np.array_equal(x[:,3],ids) and np.allclose(x[:,:3],p)
    head,raw=f['segmented_cloud.ply'].split(b'end_header\n',1);assert f'element vertex {len(p)}'.encode() in head and len(raw)==len(p)*31
    dt=np.dtype([('xyz','<f8',(3,)),('rgb','u1',(3,)),('segment_id','<i4')]);assert np.array_equal(np.frombuffer(raw,dtype=dt)['segment_id'],ids)
    assert f['resultats.pdf'].startswith(b'%PDF') and b'plotly' in f['visualisation.html']
    with zipfile.ZipFile(io.BytesIO(zip_bytes(f))) as z:assert z.testzip() is None and set(z.namelist())==set(f)
    for color in ['Uniforme','Écart au plan']:
        fig=figure_cloud(p,planes,budget=200,meshes=True,normals=True,centroids=True,color_mode=color);assert fig.layout.meta['points_affiches']==200
    assert figure_cloud(p[:0],budget=20,color_mode='Uniforme').layout.meta['points_affiches']==0
    assert group_budget([1000,1000,1],100).sum()==100

def test_las_fixture(tmp_path):
    # LAS 1.2, format 0, trois points; vérifie lecture binaire indépendante de laspy.
    file=tmp_path/'test.las';h=bytearray(227);h[:4]=b'LASF';h[24:26]=b'\x01\x02';struct.pack_into('<H',h,94,227);struct.pack_into('<I',h,96,227);struct.pack_into('<HI',h,105,20,3);struct.pack_into('<3d',h,131,.01,.01,.01);struct.pack_into('<3d',h,155,10,20,30)
    dt=np.dtype(dict(names=['xyz','intensity','class'],formats=[('<i4',(3,)),'<u2','u1'],offsets=[0,12,15],itemsize=20));raw=np.zeros(3,dtype=dt);raw['xyz']=[[0,0,0],[100,0,0],[0,100,0]];raw['intensity']=[1,2,3];file.write_bytes(h+raw.tobytes());l=PointCloudLoader();p=l._load_las_legacy(file);assert np.allclose(p,[[10,20,30],[11,20,30],[10,21,30]])
