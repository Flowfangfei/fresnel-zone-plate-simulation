"""传播器自测:
T1: CZT 缩放菲涅尔 vs 直接矩阵积分(小阵列, 严格参考)
T2: 带限角谱(AS) vs CZT 在相同 z 的一致性(波带片出口面)
T3: 轴上强度: AS 步进 vs 汉克尔积分; 焦点位置 vs 理论; 效率 vs 1/pi^2
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from zoneplate import transmittance_radial, zone_radii, aperture_radius
from propagators import (BandLimitedAS, scaled_fresnel_czt, hankel_on_axis,
                         hankel_radial, centered_coords, radial_profile,
                         unshifted_coords)

NM = 1e-6
rng = np.random.default_rng(7)


def t1_czt_vs_direct():
    # 直接参考: U2(x2) = C * chirp(x2) * sum U1 chirp(x1) exp(-i 2pi x1 x2/(lam z)) dx1
    lam, z = 532 * NM, 150.0
    n1, n2, dx1, dx2 = 128, 96, 0.02, 0.005
    x1 = centered_coords(n1, dx1)
    x2 = centered_coords(n2, dx2)
    X1, Y1 = np.meshgrid(x1, x1)
    X2, Y2 = np.meshgrid(x2, x2)
    U1 = np.exp(-(X1 ** 2 + Y1 ** 2) / 0.3 ** 2) * np.exp(1j * 2 * np.pi * (X1 + Y1) / 0.5)
    U1 = U1 + 0.3 * rng.standard_normal(U1.shape)
    # 参考: 可分离矩阵 Fx[p,m] = exp(-2i pi x2_p x1_m/(lam z))
    k = 2 * np.pi / lam
    g = U1 * np.exp(1j * np.pi * (X1 ** 2 + Y1 ** 2) / (lam * z)) * dx1 * dx1
    Fx = np.exp(-2j * np.pi * np.outer(x2, x1) / (lam * z))
    tmp = g @ Fx.T          # 对 x 轴
    tmp = Fx @ tmp          # 对 y 轴? 注意坐标对称: 两次变换分别作用于两个轴
    pref = np.exp(1j * k * z) / (1j * lam * z)
    ref = pref * np.exp(1j * np.pi * (X2 ** 2 + Y2 ** 2) / (lam * z)) * tmp
    U2, x2o = scaled_fresnel_czt(U1, dx1, dx2, z, lam, n2)
    err = np.abs(U2 - ref) / np.abs(ref).max()
    print(f"T1 CZT vs direct: max rel err = {err.max():.3e}")
    assert err.max() < 1e-6, "CZT 与直接积分不符"
    assert np.allclose(x2o, x2)


def t2_as_vs_czt():
    # C03 出口面, z=200 mm 处比较中心区域
    lam_i = 532 * NM
    lam_d, fd, nz = 632.8 * NM, 200.0, 60
    R = aperture_radius(632.8, 200.0, nz)
    n, dx = 2048, 8e-3
    x = centered_coords(n, dx)
    xu = unshifted_coords(n, dx)
    X, Y = np.meshgrid(xu, xu)
    t = transmittance_radial(np.hypot(X, Y), 632.8, 200.0, nz, dx_edge=dx)
    U0 = t.astype(np.complex64)
    z = 200.0
    as_prop = BandLimitedAS(n, dx, lam_i)
    U_as = np.fft.fftshift(as_prop.step(U0, z))
    dx2 = 4e-3
    n2 = 1024
    U_czt, x2 = scaled_fresnel_czt(np.fft.fftshift(U0), dx, dx2, z, lam_i, n2)
    # 在 CZT 网格上比较: AS 三次插值到 x2
    from scipy.ndimage import map_coordinates
    idx = (x2 - x[0]) / dx
    II, JJ = np.meshgrid(idx, idx, indexing="ij")
    re = map_coordinates(U_as.real, [II, JJ], order=3)
    im = map_coordinates(U_as.imag, [II, JJ], order=3)
    U_as_i = re + 1j * im
    num = np.linalg.norm(np.abs(U_as_i) ** 2 - np.abs(U_czt) ** 2)
    den = np.linalg.norm(np.abs(U_czt) ** 2)
    print(f"T2 AS vs CZT @z=200mm: rel L2(I) = {num/den:.3e}, "
          f"peak I: AS={np.abs(U_as_i).max()**2:.4f} CZT={np.abs(U_czt).max()**2:.4f}")
    assert num / den < 0.02, "AS 与 CZT 不一致"


def t3_axis_and_focus():
    lam_i = 532 * NM
    R = aperture_radius(532.0, 200.0, 60)
    # 汉克尔轴上曲线(精确闭式)
    edges = zone_radii(532.0, 200.0, 60)
    nr = 8192
    r = np.linspace(0, R * 1.05, nr)
    t_r = transmittance_radial(r, 532.0, 200.0, 60)
    z_arr = np.arange(5.0, 300.0, 1.0)
    U0z = hankel_on_axis(edges, z_arr, lam_i)
    I0z = np.abs(U0z) ** 2
    z_peak = z_arr[np.argmax(I0z)]
    print(f"T3 hankel on-axis peak z = {z_peak:.1f} mm (理论 200), Imax = {I0z.max():.2f}")
    assert abs(z_peak - 200.0) < 2.0
    # 焦平面效率: EE(艾里半径) / 入射功率
    n_out = 1024
    r_out = np.linspace(0, 0.3, n_out)
    Uf = hankel_radial(t_r, r, r_out, 200.0, lam_i)
    airy = 1.22 * lam_i * 200.0 / (2 * R)
    P_in = np.pi * R ** 2
    ee = np.trapezoid(2 * np.pi * r_out * np.abs(Uf) ** 2, r_out)
    ee_airy = np.trapezoid(2 * np.pi * r_out[r_out <= airy] * np.abs(Uf[r_out <= airy]) ** 2,
                           r_out[r_out <= airy])
    print(f"T3 airy radius = {airy*1e3:.2f} um, EE(airy)/P_in = {ee_airy/P_in:.4f} "
          f"(理论 ~ 0.101*0.838=0.0846), EE(0.3mm)/P_in = {ee/P_in:.4f}")
    assert 0.05 < ee_airy / P_in < 0.12
    # AS 步进轴上曲线对比
    n, dx = 2048, 6e-3
    xu = unshifted_coords(n, dx)
    X, Y = np.meshgrid(xu, xu)
    U = transmittance_radial(np.hypot(X, Y), 532.0, 200.0, 60, dx_edge=dx).astype(np.complex64)
    prop = BandLimitedAS(n, dx, lam_i)
    P0 = np.sum(np.abs(U) ** 2) * dx * dx
    zs = list(range(5, 301, 5))
    I_as, P_as = [], []
    z_cur = 0.0
    for zt in zs:
        U = prop.step(U, zt - z_cur)
        z_cur = zt
        I_as.append(abs(U[0, 0]) ** 2)  # 非移位序中心像素在索引 0
        P_as.append(np.sum(np.abs(U) ** 2) * dx * dx)
    I_as = np.array(I_as)
    P_as = np.array(P_as)
    z_peak_as = zs[int(np.argmax(I_as))]
    I_hk = np.abs(hankel_on_axis(edges, np.array(zs, float), lam_i)) ** 2
    rel = np.abs(I_as / I_as.max() - I_hk / I_hk.max())
    rel_far = rel[np.array(zs) >= 100]
    print(f"T3 AS peak z = {z_peak_as} mm, AS vs Hankel 归一化轴上强度最大偏差 = {rel.max():.3e} "
          f"(z>=100mm: {rel_far.max():.3e}), P 波动 = {(P_as.max()-P_as.min())/P0*100:.3f}%")
    # 注: f/3, f/5 高阶焦点为针尖状峰(精确解与主焦等高), 6um 粗网格对其欠采样属预期;
    # 主焦区(z>=100mm)偏差需 <1%. 轴上曲线与焦点检测采用精确闭式解.
    assert abs(z_peak_as - 200.0) <= 5.0
    assert rel_far.max() < 0.01
    assert (P_as.max() - P_as.min()) / P0 < 0.01
    print("全部自测通过.")


if __name__ == "__main__":
    t1_czt_vs_direct()
    t2_as_vs_czt()
    t3_axis_and_focus()
