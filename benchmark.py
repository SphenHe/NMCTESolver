"""Linux 单核基准；--budgets 在加厚工况逐档实测，不把外推当成实测。"""
import argparse
import json
import multiprocessing as mp
import os
import platform
import resource
import statistics
import subprocess
import time
from pathlib import Path

for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ[key] = '1'

import numba
import numpy as np
from transport import load, solve
from postprocess import precision


def measure(pipe, data, case, n, seed, fast):
    start = time.perf_counter()
    row = solve(data, case, n, seed, fast)
    row['seconds'] = time.perf_counter() - start
    row['peak_MiB'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    pipe.send(row)
    pipe.close()


def run(data, case, n, seed, fast):
    ctx = mp.get_context('fork')
    rx, tx = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=measure, args=(tx, data, case, n, seed, fast))
    proc.start()
    tx.close()
    try:
        row = rx.recv()
    finally:
        rx.close()
        proc.join()
    if proc.exitcode:
        raise RuntimeError(proc.exitcode)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--budgets', nargs='+', type=int, metavar='N',
                        help='仅测加厚工况，指定一组源粒子数；按升序去重')
    args = parser.parse_args()
    if args.budgets and min(args.budgets) < 2:
        parser.error('每个样本量必须至少为 2')
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    data = load()
    for fast in (False, True):
        solve(data, 'thick', 100, 0, fast)
    env = dict(cpu=cpu, hardware=subprocess.check_output(['lscpu'], text=True),
               ram_GiB=os.sysconf('SC_PHYS_PAGES')*os.sysconf('SC_PAGE_SIZE')/2**30,
               python=platform.python_version(), numpy=np.__version__, numba=numba.__version__,
               os=platform.platform(), precision='float64', threads=1,
               jit='numba njit(cache=True), fastmath=False, parallel=False')
    results = {}
    if args.budgets:
        cases = [('thick', n) for n in sorted(set(args.budgets))]
    else:
        cases = [(case, data[case]['histories']) for case in ('base', 'thick')]
    first_met = None
    for case, n in cases:
        # 各档从同一个种子重新开始，共享样本前缀；三次计时不增加有效样本数。
        seed = data[case]['seed']
        runs = {'reference': [], 'optimized': []}
        for repeat in range(3):
            order = (False, True) if repeat % 2 == 0 else (True, False)
            for fast in order:
                row = run(data, case, n, seed, fast)
                runs['optimized' if fast else 'reference'].append(row)
                print(case, n, fast, row['seconds'], row['peak_MiB'], flush=True)
        ref = runs['reference'][0]['groups']
        if not all(row['groups'] == ref for rows in runs.values() for row in rows):
            raise RuntimeError(f'{case} N={n}: 两种跟踪方法的计分不一致')
        times = {k: statistics.median(r['seconds'] for r in v) for k, v in runs.items()}
        check = precision(ref, n, data.get('target_rse', .05))
        count = check['estimated_histories']
        check['estimated_seconds'] = {
            k: t * count / n if count is not None else None for k, t in times.items()
        }
        peak = {k: statistics.median(r['peak_MiB'] for r in v) for k, v in runs.items()}
        key = str(n) if args.budgets else case
        results[key] = dict(runs=runs, median_s=times, median_peak_MiB=peak, precision=check,
                            speedup=times['reference'] / times['optimized'])
        if args.budgets and first_met is None and check['target_met']:
            first_met = dict(histories=n, median_s=times, median_peak_MiB=peak)
        print(ref, times, results[key]['speedup'], flush=True)
    report = dict(env=env, results=results)
    if args.budgets:
        report['first_tested_budget_meeting_target'] = first_met
        print('首个两群达标的受测档位：', first_met)
    Path('results').mkdir(exist_ok=True)
    name = 'precision.json' if args.budgets else 'benchmark.json'
    (Path('results') / name).write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
