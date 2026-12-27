"""固定样本统计：分别报告观测精度和按 N⁻¹ᐟ² 外推的成本。"""
import math
from pathlib import Path

import h5py


def precision(groups, histories, target):
    if not 0 < target < 1:
        raise ValueError('target_rse 应在 0 和 1 之间')
    errors = [groups[g]['rse'] for g in ('fast', 'slow')]
    worst = None if None in errors else max(errors)
    return dict(target_rse=target, target_met=worst is not None and worst <= target,
                estimated_histories=None if worst is None else max(2, math.ceil(histories*(worst/target)**2)))


def run_case(data, source, case, *, histories=None, seed=None, method=None, output=None, skip_calc=False):
    method = method or data.get('method', 'reference')
    if method not in ('reference', 'optimized'):
        raise ValueError('method 应为 reference 或 optimized')
    n = data[case].get('histories', 2_000_000) if histories is None else histories
    seed = data[case].get('seed', 127) if seed is None else seed
    name = f"{data.get('title', 'q6')}_{case}_{method}_{n}_{seed}"
    if Path(name).name != name or type(n) is not int or type(seed) is not int:
        raise ValueError('title 不能包含路径，粒子数和种子必须为整数')
    path = Path(output) if output else Path('output') / name / 'data' / (name + '.h5')
    if skip_calc:
        return path, None

    from transport import solve
    target = data.get('target_rse', .05)
    if not 0 < target < 1:
        raise ValueError('target_rse 应在 0 和 1 之间')
    result = solve(data, case, n, seed, method == 'optimized')
    result.update(precision(result['groups'], n, target))
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, 'w') as f:
        f.attrs.update(input_toml=source, flux_unit='n cm^-2 s^-1', method=method)
        for key, value in result.items():
            if key != 'groups' and value is not None:
                f.attrs[key] = value
        for group, values in result['groups'].items():
            g = f.create_group(group)
            for key, value in values.items():
                g[key] = value if value is not None else float('nan')
    return path, result
