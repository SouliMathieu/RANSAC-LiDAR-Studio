"""Tests du correctif PTS : sélection des lignes, métadonnées et erreurs."""
import numpy as np
import pytest
from src.io import PointCloudLoader


def test_pts_sample_reproducible(tmp_path):
    path=tmp_path/'cloud.pts'
    path.write_text('100\n'+''.join(f'{i} 1 2 {i+100} {i} 50 90\n' for i in range(100)))
    options=dict(intensity_column=3,rgb_columns=(4,5,6),max_points=20,sampling_seed=42)
    a,b=PointCloudLoader(),PointCloudLoader(); p=a.load(path,**options);q=b.load(path,**options)
    assert np.array_equal(p,q) and len(p)==20 and a.text_records==100
    assert a.source_count==20 and a.declared_count==100 and a.import_seed==42
    assert len(np.unique(p[:,0]))==20 and np.array_equal(a.intensity,p[:,0]+100)
    assert np.array_equal(a.colors[:,0],p[:,0]) and a.colors.dtype==np.uint8
    assert np.array_equal(p[:,0].astype(int)//5,np.arange(20))


def test_pts_no_header_full(tmp_path):
    path=tmp_path/'cloud.pts';path.write_text('# comment\n0 1 2\n1 2 3\n\n2 3 4\n')
    a=PointCloudLoader();p=a.load(path);assert len(p)==3 and a.text_records==3 and a.declared_count is None


@pytest.mark.parametrize('content',['4\n0 1 2\n1 2 3\n2 3 4\n','3\n0 1 2\n1 2 3\n2 3 4\n3 4 5\n'])
def test_pts_bad_count(tmp_path,content):
    path=tmp_path/'bad.pts';path.write_text(content)
    with pytest.raises(ValueError):PointCloudLoader().load(path)
