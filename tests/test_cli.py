import sys

import h5py

from main import main
from postprocess import precision


def test_precision_requires_both_groups():
    groups = {'fast': {'rse': .02}, 'slow': {'rse': .1}}
    result = precision(groups, 100, .05)
    assert not result['target_met'] and result['estimated_histories'] == 400
    groups['slow']['rse'] = None
    result = precision(groups, 100, .05)
    assert not result['target_met'] and result['estimated_histories'] is None


def test_thick_overrides_and_replot(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    args = ['main.py', '--case', 'thick', '--optimized', '--histories', '10']
    monkeypatch.setattr(sys, 'argv', args + ['--skip-plot'])
    main()
    folder = tmp_path / 'output/q6_thick_optimized_10_317'
    path, = (folder / 'data').glob('*.h5')
    with h5py.File(path) as f:
        assert f.attrs['seed'] == 317 and not f.attrs['target_met']
    stamp = path.stat().st_mtime_ns
    monkeypatch.setattr(sys, 'argv', args + ['--skip-calc'])
    main()
    assert (folder / 'figures' / (path.stem + '.png')).is_file()
    assert path.stat().st_mtime_ns == stamp
