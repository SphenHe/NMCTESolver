import numpy as np
import pytest

from transport import _exit_distance, _shield_chord, chord, load, model, solve
from verify import quadrature, simplified


def test_source_material_and_dimensions():
    boxes, rates = model(load(),'thick')
    np.testing.assert_array_equal(boxes[0], [2,5,-3,3,-3,3])
    np.testing.assert_array_equal(boxes[2], [25,55,-15,15,-15,15])
    np.testing.assert_allclose(rates[:,:,0], [[.105,.16],[.095,.14]])
    # Opaque material one, transparent second slab: without material in the
    # source, forward rays would still be blocked by slab one. Instead check
    # downscatter in material one using a vanishingly thin first slab.
    data = load()
    data['shield_start'] = 25-1e-10
    data['materials'] = [[0.,0.,8.,0.,0.],[0.]*5]
    groups = solve(data,'base',100_000,11)['groups']
    assert groups['slow']['hits'] > 200
    assert groups['fast']['hits'] < 60


def test_chords():
    box = np.array([2.,5.,-3.,3.,-3.,3.])
    assert chord(box,np.array([7.,0.,0.]),np.array([-1.,0.,0.])) == (2,5)
    assert chord(box,np.array([4.,0.,0.]),np.array([0.,1.,0.])) == (0,3)
    assert chord(box,np.array([7.,0.,0.]),np.array([0.,1.,0.])) == (0,0)


@pytest.mark.parametrize('position, direction', [
    ([3, 0, 0], [1, 0, 0]),       # 从源区正向穿透两层
    ([42, 4, 3], [-1, 0, 0]),     # 反向穿越界面
    ([12, 14, 0], [1, 1, 0]),     # 在第一层内侧漏
    ([3, 0, 0], [1, 0, -3]),      # 到达第一层前侧漏
    ([25, -15, 0], [0, 1, 0]),    # 平行界面
    ([30, 0, 15], [-1, 0, 1]),    # 从边界向外
])
def test_shared_sides_match_box_intersections(position, direction):
    boxes, _ = model(load(), 'thick')
    pos = np.array(position, dtype=float)
    u = np.array(direction, dtype=float)
    u /= np.linalg.norm(u)
    side = _exit_distance(boxes[1], pos, u, 1)
    for box in boxes[1:3]:
        assert _shield_chord(box, pos[0], u[0], side) == chord(box, pos, u)


def test_backscatter_with_asymmetric_source():
    data = load()
    data['source'] = [2., 9., -14., 5., -3., 12.]
    data['materials'] = [[.001, .1, .02, .01, .15], [.001, .1, .01, .01, .1]]
    ref, opt = [solve(data, 'base', 50_000, 1024, fast) for fast in (False, True)]
    assert opt['groups'] == ref['groups']
    assert all(group['hits'] for group in ref['groups'].values())


@pytest.mark.parametrize('case',['base','thick'])
def test_lazy_matches_eager(case):
    data = load()
    a,b = [solve(data,case,100_000,2026,fast) for fast in (False,True)]
    assert a['groups'] == b['groups']
    assert all(g['hits'] > 0 for g in a['groups'].values())


@pytest.mark.parametrize('case',['base','thick'])
def test_pure_absorption(case):
    data = simplified()
    groups = solve(data,case,400_000,7,True)['groups']
    ref = quadrature(data,case,6)
    assert abs(groups['fast']['flux']-ref) < 4*groups['fast']['se']
    assert groups['slow']['hits'] == 0
    assert groups['slow']['rse'] is None


def test_reject_invalid_inputs():
    data = load()
    data['base']['shield_end'] = 48
    with pytest.raises(ValueError):
        solve(data,'base',10,0)
    with pytest.raises(ValueError):
        solve(load(),'base',1,0)


def test_cli_nested_output(tmp_path, monkeypatch):
    import h5py
    from main import main
    from transport import DEFAULT

    path = tmp_path / 'output' / 'data' / 'sample.h5'
    monkeypatch.setattr('sys.argv', ['main.py', '--config', str(DEFAULT),
                                     '--histories', '100', '--output', str(path)])
    main()
    with h5py.File(path) as f:
        assert f.attrs['histories'] == 100
        assert 'fast/flux' in f and 'slow/rse' in f
