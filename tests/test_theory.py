import pytest

from transport import load, solve
from verify import downscatter_integral, quadrature, simplified


@pytest.mark.parametrize('case', ['base', 'thick'])
def test_zero_downscatter_limit(case):
    # 降群截面为零时，快群应退化成独立的六维纯吸收积分。
    data = simplified()
    data['strength'] = 3.5
    data['source'][2:4] = [-1., 2.]
    data['detector_half_width'] = 4.
    ref = downscatter_integral(data, case, 5, 12)
    assert ref['fast'] == pytest.approx(quadrature(data, case, 5), rel=1e-12, abs=0)
    assert ref['slow'] == 0


@pytest.mark.parametrize('case', ['base', 'thick'])
def test_downscatter_consistency(case):
    data = load()
    data['materials'] = [[0.]*5, [.015, 0., .04, .06, 0.]]
    low = downscatter_integral(data, case, 4, 16)
    ref = downscatter_integral(data, case, 6, 24)
    groups = solve(data, case, 200_000, 251, True)['groups']
    for group, g in groups.items():
        assert low[group] == pytest.approx(ref[group], rel=1e-4, abs=0)
        assert g['hits'] > 0
        assert abs(g['flux'] - ref[group]) < 5*g['se']


def test_reject_multiple_scattering():
    with pytest.raises(ValueError):
        downscatter_integral(load(), 'base', 4, 12)
