"""读取探测器统计，误差棒表示一个标准误差。"""
import math

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot(path, figure):
    fig, ax = plt.subplots(figsize=(7, 3.2), layout='constrained')
    with h5py.File(path) as f:
        for i, group in enumerate(('fast', 'slow')):
            values = f[group]
            flux, se, rse = (values[key][()] for key in ('flux', 'se', 'rse'))
            if math.isfinite(rse):
                ax.barh(i, flux, xerr=se, height=.48, capsize=5, color=('#226b77', '#b5683b')[i])
                label = f'{flux:.3e}  ({rse:.2%} RSE)'
            else:
                label = 'No hits — RSE undefined'
            ax.annotate(label, (flux + se, i), xytext=(9, 0), textcoords='offset points', va='center')
        ax.set_title(f"{f.attrs['case'].capitalize()} detector · {f.attrs['histories']:,} histories")
    ax.set_yticks([0, 1], ['Fast', 'Slow'])
    ax.set_ylim(1.55, -.55)
    ax.set_xlim(0, max(0., ax.get_xlim()[1])*1.85 or 1.)
    ax.set_xlabel('Mean flux (n cm⁻² s⁻¹) ± 1 SE')
    figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure, dpi=160)
    plt.close(fig)
