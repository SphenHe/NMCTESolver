"""用格林函数体积积分分别检验纯吸收和单次降群，不依赖历史计算结果。"""
import argparse
import json
from pathlib import Path

import numpy as np
from transport import load, solve


def quadrature(data, case, order):
    # 源点和探测点各有三个坐标，按坐标轴配对后计算六维体积平均。
    nodes, weights = np.polynomial.legendre.leggauss(order)
    c = data[case]
    src, d = data['source'], data['detector_half_width']
    bounds = [*src,*c['detector'],-d,d,-d,d]
    coords = [(a+b)/2 + nodes*(b-a)/2 for a,b in zip(bounds[::2], bounds[1::2])]
    dx, dy, dz = [(coords[i+3][:,None]-coords[i]).ravel() for i in range(3)]
    # 每个区间的归一化高斯权重为 weights/2，因此每对坐标除以 4。
    w = np.outer(weights, weights).ravel()/4
    r2 = dx[:,None,None]**2 + dy[None,:,None]**2 + dz[None,None,:]**2
    # tau 是法向光学厚度；斜穿整层时需乘以 R/Δx，即方向余弦的倒数。
    tau = data['materials'][1][0]*(c['shield_end']-data['interface'])
    f = np.exp(-tau*np.sqrt(r2)/dx[:,None,None])/r2
    return float(data['strength']*np.einsum('i,j,k,ijk',w,w,w,f)/(4*np.pi))


def simplified():
    data = load()
    data['materials'] = [[0.]*5,[0.04,0.,0.,0.,0.]]
    return data


def _box_nodes(bounds, orders):
    """返回三维体积平均的积分点和归一化权重。"""
    axes, weights = [], []
    for (lo, hi), order in zip(bounds, orders):
        x, w = np.polynomial.legendre.leggauss(order)
        axes.append((lo+hi)/2 + x*(hi-lo)/2)
        weights.append(w/2)
    points = np.array(np.meshgrid(*axes, indexing='ij')).reshape(3, -1)
    return points, np.einsum('i,j,k->ijk', *weights).ravel()


def _mean_kernel(points, box, depth):
    """对盒内一端取平均，另一端逐块计算，避免一次构造完整九维积分数组。"""
    (x, y, z), weights = box
    result = np.empty(points.shape[1])
    for i in range(0, result.size, 128):
        a, b, c = points[:, i:i+128, None]
        dx = abs(x-a)
        r2 = dx**2 + (y-b)**2 + (z-c)**2
        kernel = np.exp(-depth(a)*np.sqrt(r2)/dx)/r2
        result[i:i+128] = np.einsum('ij,j->i', kernel, weights)
    return result/(4*np.pi)


def downscatter_integral(data, case, order, slab_order):
    """第一层及源区真空，第二层只允许吸收或快转慢，故无二次散射贡献。"""
    absorb, elastic, down, slow_absorb, slow_elastic = data['materials'][1]
    if any(data['materials'][0]) or elastic or slow_elastic:
        raise ValueError('积分只适用于材料一真空、材料二无群内散射的模型')
    src = data['source']
    d, h = data['detector_half_width'], data['half_width']
    start, end = data['interface'], data[case]['shield_end']
    source = _box_nodes(zip(src[::2], src[1::2]), [order]*3)
    detector = _box_nodes([data[case]['detector'], (-d, d), (-d, d)], [order]*3)
    points, weights = _box_nodes([(start, end), (-h, h), (-h, h)],
                                 [slab_order//2, slab_order, slab_order])
    total = absorb + down
    fast = detector[1] @ _mean_kernel(detector[0], source, lambda x: total*(end-start))
    # 给定降群点，入射与出射传播核可分别积分；只对碰撞体积求积分而非均值。
    incoming = _mean_kernel(points, source, lambda x: total*(x-start))
    outgoing = _mean_kernel(points, detector, lambda x: slow_absorb*(end-x))
    slow = down*(end-start)*(2*h)**2 * (weights @ (incoming*outgoing))
    return {'fast': float(data['strength']*fast), 'slow': float(data['strength']*slow)}


def check_downscatter(histories):
    model = load()
    model['materials'] = [[0.]*5, [.015, 0., .04, .06, 0.]]
    results = {}
    for case, seed in [('base', 8217), ('thick', 8291)]:
        refs = [dict(order=k, slab_order=m, **downscatter_integral(model, case, k, m))
                for k, m in [(6, 24), (8, 36), (10, 48)]]
        row = solve(model, case, histories, seed, True)
        errors = {}
        for group, score in row['groups'].items():
            ref = refs[-1][group]
            # 升阶变化只衡量积分稳定性，不是严格误差界；零标准误差时 z 未定义。
            errors[group] = dict(reference=ref, order_change=abs(refs[-2][group]/ref-1),
                                 relative_error=score['flux']/ref-1, rse=score['rse'],
                                 z=(score['flux']-ref)/score['se'] if score['se'] else None)
        results[case] = dict(mc=row, quadrature=refs, errors=errors)
    return results


def check_absorption(histories):
    model = simplified()
    results = {}
    for case, seed in [('base',807),('thick',809)]:
        low, high = (quadrature(model,case,k) for k in (6,10))
        row = solve(model,case,histories,seed,True)
        g = row['groups']['fast']
        results[case] = dict(mc=row,order6=low,order10=high,
                             relative_error=g['flux']/high-1,
                             z=(g['flux']-high)/g['se'] if g['se'] else None)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--downscatter', action='store_true', help='检验无碰撞快群和一次降群慢群')
    parser.add_argument('--histories', type=int, help='每个工况的源历史数（纯吸收默认 300 万，降群默认 2000 万）')
    args = parser.parse_args()
    if args.histories is not None and args.histories < 2:
        parser.error('--histories 至少为 2')
    if args.downscatter:
        results = check_downscatter(args.histories or 20_000_000)
        output = Path('results/downscatter.json')
    else:
        results = check_absorption(args.histories or 3_000_000)
        output = Path('results/validation.json')
    text = json.dumps(results, indent=2)
    output.parent.mkdir(exist_ok=True)
    output.write_text(text, encoding='utf-8')
    print(text)
