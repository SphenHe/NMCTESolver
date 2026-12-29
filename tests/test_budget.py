import json
import sys

import pytest


@pytest.mark.parametrize('budgets, expected', [([10, 4, 8, 8], 8), ([4], None)])
def test_first_measured_budget(tmp_path, monkeypatch, budgets, expected):
    # 仅检验评测统计，不依赖真实 CPU 耗时和蒙特卡洛随机波动。
    benchmark = pytest.importorskip('benchmark')
    if not hasattr(benchmark.os, 'sched_setaffinity'):
        pytest.skip('Linux benchmark')
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, 'argv', ['benchmark.py', '--budgets', *map(str, budgets)])
    monkeypatch.setattr(benchmark.os, 'sched_setaffinity', lambda *args: None)
    monkeypatch.setattr(benchmark.subprocess, 'check_output', lambda *args, **kw: 'test')
    monkeypatch.setattr(benchmark, 'solve', lambda *args: None)
    calls = []

    def fake_run(data, case, n, seed, fast):
        calls.append((n, fast))
        return dict(groups={'fast': {'rse': .03}, 'slow': {'rse': .05 if n >= 8 else .08}},
                    seconds=1. if fast else 2., peak_MiB=80.)

    monkeypatch.setattr(benchmark, 'run', fake_run)
    benchmark.main()
    report = json.loads((tmp_path/'results/precision.json').read_text())
    assert len(calls) == 6*len(set(budgets))
    first = report['first_tested_budget_meeting_target']
    if expected is None:
        assert first is None
    else:
        assert first['histories'] == expected
        assert first['median_s'] == {'reference': 2., 'optimized': 1.}
