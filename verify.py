"""用纯吸收格林函数的体积积分验证几何、衰减和计分归一化，不检验散射。"""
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


if __name__ == '__main__':
    model = simplified()
    results = {}
    for case, seed in [('base',807),('thick',809)]:
        low, high = (quadrature(model,case,k) for k in (6,10))
        row = solve(model,case,3_000_000,seed,True)
        g = row['groups']['fast']
        results[case] = dict(mc=row,order6=low,order10=high,
                             relative_error=g['flux']/high-1,z=(g['flux']-high)/g['se'])
    text = json.dumps(results, indent=2)
    Path('results').mkdir(exist_ok=True)
    Path('results/validation.json').write_text(text)
    print(text)
