"""从 TOML 运行双群固定源蒙特卡洛算例。"""
import argparse
import json
from pathlib import Path
import tomllib


def main():
    parser = argparse.ArgumentParser(description='双群蒙特卡洛固定源输运求解器')
    parser.add_argument('--config', '--input', type=Path, default=Path(__file__).parent / 'input/Two-Layer-Shield-3D.toml', help='配置文件路径')
    parser.add_argument('--case', choices=['base', 'thick'], default='base', help='基础或加厚工况')
    parser.add_argument('--histories', type=int, help='源粒子数')
    parser.add_argument('--seed', type=int, help='随机数种子')
    parser.add_argument('--target-rse', type=float, help='两群相对标准误差目标，例如 0.05；不提前停止')
    method = parser.add_mutually_exclusive_group()
    method.add_argument('--method', choices=['reference', 'optimized'], help='完整求交或按需跟踪')
    method.add_argument('--optimized', dest='method', action='store_const', const='optimized', help='等价于 --method optimized')
    parser.add_argument('--output', type=Path, help='指定 HDF5 文件路径')
    parser.add_argument('--skip-plot', action='store_true', help='仅计算')
    parser.add_argument('--skip-calc', action='store_true', help='从已有 HDF5 绘图')
    args = parser.parse_args()
    from postprocess import run_case
    try:
        if args.skip_calc and args.output is not None:
            path = args.output
        else:
            source = args.config.read_text(encoding='utf-8')
            data = tomllib.loads(source)
            if args.target_rse is not None:
                data['target_rse'] = args.target_rse
            path, result = run_case(data, source, args.case, histories=args.histories, seed=args.seed,
                                    method=args.method, output=args.output, skip_calc=args.skip_calc)
            if not args.skip_calc:
                print(json.dumps(result, indent=2))
        if not path.is_file():
            raise FileNotFoundError(path)
        if not args.skip_plot:
            from plot_transport import plot
            figure = path.with_suffix('.png') if args.output else path.parents[1] / 'figures' / (path.stem + '.png')
            plot(path, figure)
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
