"""双群模拟输运：按射线穿越顺序消耗光学厚度，按源粒子历史统计径迹。"""
import math
import tomllib
from pathlib import Path

import numpy as np
from numba import njit

DEFAULT = Path(__file__).parent / 'input/Two-Layer-Shield-3D.toml'


def load(path=DEFAULT):
    with open(path, 'rb') as stream:
        return tomllib.load(stream)


def model(data, case):
    """按 x 顺序构造源区、两层屏蔽和探测区。源区也参与输运，探测区只计分。"""
    """盒子依次为源区、两层屏蔽和探测区，源区和第一层使用同一种材料。"""
    c, h, d = data[case], data['half_width'], data['detector_half_width']
    a, b = data['shield_start'], data['interface']
    src = data['source']
    if not (0 < src[0] < src[1] < a < b < c['shield_end'] < c['detector'][0]
            < c['detector'][1] < c['right'] and 0 < d <= h and data['strength'] > 0
            and all(-h <= src[i] < src[i+1] <= h for i in (2, 4))):
        raise ValueError('Expected ordered boxes within vacuum boundaries')
    boxes = np.array([src, [a,b,-h,h,-h,h], [b,c['shield_end'],-h,h,-h,h],
                      [*c['detector'],-d,d,-d,d]], dtype=float)
    xs = np.asarray(data['materials'], dtype=float)
    if xs.shape != (2,5) or not np.isfinite(xs).all() or (xs < 0).any():
        raise ValueError('Expected two rows of five nonnegative cross sections')
    # 每群依次存总截面、吸收阈值和群内散射上限，碰撞时只需一次抽样。
    rates = np.array([[[u+v+w,u,u+v], [j+k,j,j+k]] for u,v,w,j,k in xs])
    return boxes, rates


@njit(cache=True)
def chord(box, pos, direction):
    """返回正向射线在长方体内的距离区间；未相交则返回 (0, 0)。"""
    lo, hi = 0., math.inf
    for i in range(3):
        a, b = box[2*i]-pos[i], box[2*i+1]-pos[i]
        if direction[i] == 0.:
            if a > 0 or b < 0:
                return 0., 0.
        else:
            t, s = a/direction[i], b/direction[i]
            lo, hi = max(lo, min(t,s)), min(hi, max(t,s))
            if hi <= lo:
                return 0., 0.
    return lo, hi


@njit(cache=True, inline='always')
def _exit_distance(box, pos, u, first_axis):
    """从盒内出发，只需计算沿运动方向到各出射面的距离。"""
    distance = math.inf
    for i in range(first_axis, 3):
        if u[i] != 0.:
            face = 2*i + int(u[i] > 0.)
            distance = min(distance, (box[face] - pos[i])/u[i])
    return distance


@njit(cache=True, inline='always')
def _shield_chord(box, x, ux, side):
    """两层屏蔽共用侧壁，仅按各自的 x 端面裁剪同一段射线。"""
    if ux > 0.:
        lo = (box[0] - x)/ux if x < box[0] else 0.
        hi = (box[1] - x)/ux
    elif ux < 0.:
        lo = (box[1] - x)/ux if x > box[1] else 0.
        hi = (box[0] - x)/ux
    elif box[0] <= x <= box[1]:
        lo, hi = 0., side
    else:
        return 0., 0.
    hi = min(hi, side)
    if hi <= lo:
        return 0., 0.
    return lo, hi


@njit(cache=True)
def direction_sample(u):
    """均匀抽取 x 方向余弦与方位角，得到球面各向同性方向。"""
    u[0] = 2*np.random.random()-1
    r = math.sqrt(1-u[0]**2)
    phi = 2*math.pi*np.random.random()
    u[1], u[2] = r*math.cos(phi), r*math.sin(phi)


@njit(cache=True)
def sample(boxes, rates, n, seed, fast):
    """每次外循环跟踪一个源粒子。fast 仅选择求交算法，能群用 g=0、1 表示。"""
    np.random.seed(seed)
    pos, u = np.empty(3), np.empty(3)
    intervals = np.empty((4,2))
    scores = np.zeros((2, 3))  # 各群径迹长度和、平方和、命中数
    for _ in range(n):
        for axis in range(3):
            a, b = boxes[0,2*axis], boxes[0,2*axis+1]
            pos[axis] = a + (b-a)*np.random.random()
        g = 0
        region = 0
        while True:
            direction_sample(u)
            # 一次自由飞行只抽一次光学厚度。跨界扣除 Σt·ℓ，真空间隙不消耗厚度。
            tau = -math.log1p(-np.random.random())
            forward = u[0] >= 0
            side = math.inf
            if not fast:
                for k in range(4):
                    intervals[k,0], intervals[k,1] = chord(boxes[k], pos, u)
            # 快速路径从所在材料开始；反向散射仍须检查能否重新进入源区。
            start = region if fast else (0 if forward else 2)
            stop, step = (3, 1) if forward else (-1, -1)
            for k in range(start, stop, step):
                if not fast:
                    lo, hi = intervals[k, 0], intervals[k, 1]
                elif k == 0:
                    if region == 0:
                        lo, hi = 0., _exit_distance(boxes[0], pos, u, 0)
                    else:
                        lo, hi = chord(boxes[0], pos, u)
                else:
                    if side == math.inf:
                        side = _exit_distance(boxes[1], pos, u, 1)
                    lo, hi = _shield_chord(boxes[k], pos[0], u[0], side)
                # 源区和第一层使用材料一，只有第二层使用材料二。
                m = int(k == 2)
                total = rates[m,g,0]
                depth = total*(hi-lo)
                if tau < depth:
                    region = k
                    # pos 仍是本次飞行的起点；lo 包含到达当前材料前的全部路程。
                    distance = lo + tau/total
                    for axis in range(3):
                        pos[axis] += distance*u[axis]
                    break
                tau -= depth
            else:
                # for 正常结束才到这里；若在材料中碰撞，break 会跳到下方反应抽样。
                # 探测器下游无材料，每条历史最多一段径迹。先出侧壁则不可能命中。
                if forward and (not fast or pos[0] + side*u[0] >= boxes[3, 0]):
                    if fast:
                        lo, hi = chord(boxes[3], pos, u)
                    else:
                        lo, hi = intervals[3,0], intervals[3,1]
                    length = hi-lo
                    scores[g,0] += length
                    scores[g,1] += length**2
                    scores[g,2] += length > 0
                break
            # 按累计截面选择吸收、群内散射或降群。慢群的第二阈值等于总截面。
            p = np.random.random()*total
            if p < rates[m,g,1]:
                break
            if p >= rates[m,g,2]:
                g = 1
    return scores


def solve(data, case, n, seed, fast=False):
    """探测器平均通量为 Q·⟨ℓ⟩/V，单位 n/(cm²·s)。RSE 是相对标准误差。"""
    if n < 2 or not 0 <= seed < 2**32:
        raise ValueError('Need N >= 2 and an unsigned 32-bit seed')
    boxes, rates = model(data, case)
    sums = sample(boxes, rates, n, seed, fast)
    scale = data['strength']/np.prod(boxes[3,1::2]-boxes[3,::2])
    groups = {}
    for label, (s, ss, hits) in zip(('fast','slow'), sums):
        # 样本单位是源粒子历史，未命中也计入 n；零命中时无法估计相对误差。
        mean = s/n
        se = math.sqrt(max(0., (ss-s*mean)/(n*(n-1))))
        groups[label] = dict(flux=float(scale*mean), se=float(scale*se),
                             rse=float(se/mean) if mean else None, hits=int(hits))
    return dict(case=case, histories=n, seed=seed, optimized=fast, groups=groups)
