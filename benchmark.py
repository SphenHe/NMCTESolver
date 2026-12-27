"""Linux: isolate each measured run in a fork after warm-up."""
import json
import multiprocessing as mp
import os
import platform
import resource
import statistics
import subprocess
import time
from pathlib import Path

import numba
import numpy as np
from transport import load, solve
from postprocess import precision


def measure(pipe, data, case, n, seed, fast):
    start = time.perf_counter()
    row = solve(data, case, n, seed, fast)
    row['seconds'] = time.perf_counter()-start
    row['peak_MiB'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    pipe.send(row)
    pipe.close()


def run(data, case, n, seed, fast):
    ctx = mp.get_context('fork')
    rx, tx = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=measure, args=(tx,data,case,n,seed,fast))
    proc.start()
    tx.close()
    row = rx.recv()
    proc.join()
    if proc.exitcode:
        raise RuntimeError(proc.exitcode)
    return row


def main():
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    data = load()
    solve(data,'base',100,0)
    env = dict(cpu=cpu, hardware=subprocess.check_output(['lscpu'], text=True),
               ram_GiB=os.sysconf('SC_PHYS_PAGES')*os.sysconf('SC_PAGE_SIZE')/2**30,
               python=platform.python_version(), numpy=np.__version__, numba=numba.__version__,
               os=platform.platform())
    results = {}
    for case, n, seed in [('base',2_000_000,127), ('thick',10_000_000,317)]:
        runs = {'reference':[], 'optimized':[]}
        for repeat in range(3):
            for fast in ([False,True] if repeat%2 == 0 else [True,False]):
                row = run(data, case, n, seed, fast)
                runs['optimized' if fast else 'reference'].append(row)
                print(case,fast,row['seconds'],row['peak_MiB'],flush=True)
        ref = runs['reference'][0]['groups']
        assert all(row['groups']==ref for rows in runs.values() for row in rows)
        times = {k:statistics.median(r['seconds'] for r in v) for k,v in runs.items()}
        check = precision(ref, n, data.get('target_rse', .05))
        count = check['estimated_histories']
        check['estimated_seconds'] = {k: t*count/n if count is not None else None for k, t in times.items()}
        peak = {k: statistics.median(r['peak_MiB'] for r in v) for k, v in runs.items()}
        results[case] = dict(runs=runs, median_s=times, median_peak_MiB=peak, precision=check,
                             speedup=times['reference']/times['optimized'])
        print(ref, results[case]['speedup'],flush=True)
    Path('results').mkdir(exist_ok=True)
    Path('results/benchmark.json').write_text(json.dumps(dict(env=env,results=results),indent=2))


if __name__ == '__main__':
    main()
