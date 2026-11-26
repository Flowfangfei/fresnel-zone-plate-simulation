"""菲涅尔波带片模型: 二值振幅型, 第一带透光(奇数带开、偶数带闭), 带外不透光."""
import numpy as np

NM2MM = 1e-6


def zone_radii(lambda_d_nm, f_d_mm, n_zones, formula="exact"):
    """带边界半径 r_n (mm), n=1..n_zones.
    exact:    r_n = sqrt(n*ld*fd + (n*ld/2)^2)
    paraxial: r_n = sqrt(n*ld*fd)
    """
    ld = lambda_d_nm * NM2MM
    n = np.arange(1, n_zones + 1, dtype=float)
    if formula == "exact":
        return np.sqrt(n * ld * f_d_mm + (n * ld / 2.0) ** 2)
    return np.sqrt(n * ld * f_d_mm)


def aperture_radius(lambda_d_nm, f_d_mm, n_zones, formula="exact"):
    return zone_radii(lambda_d_nm, f_d_mm, n_zones, formula)[-1]


def transmittance_radial(r, lambda_d_nm, f_d_mm, n_zones, formula="exact",
                         first_zone="open", dx_edge=None):
    """径向透过函数 t(r), r 单位 mm.
    dx_edge: 若给定(像素尺寸 mm), 对距带边界 < dx/2 的像素按亚像素覆盖率
    线性加权(1D 径向近似), 消除二值硬边的像素化噪声; 否则纯 0/1."""
    edges = zone_radii(lambda_d_nm, f_d_mm, n_zones, formula)
    r = np.asarray(r, dtype=float)
    ar = np.abs(r)
    idx = np.searchsorted(edges, ar, side="right")  # 0..n_zones
    t = np.zeros_like(r, dtype=float)
    inside = idx < n_zones
    parity_open = (idx % 2 == 0) if first_zone == "open" else (idx % 2 == 1)
    t[inside & parity_open] = 1.0
    if dx_edge is not None and dx_edge > 0:
        half = dx_edge / 2.0
        for n, e in enumerate(edges, start=1):  # 边界 r_n: 内侧带 n, 外侧带 n+1(最外边界外侧不透光)
            m = np.abs(ar - e) < half
            if not m.any():
                continue
            inside_open = (n % 2 == 1) if first_zone == "open" else (n % 2 == 0)
            outside_open = ((n + 1) % 2 == 1) if first_zone == "open" else ((n + 1) % 2 == 0)
            if n >= n_zones:
                outside_open = False   # 口径外不透光
            frac = (e - ar[m]) / dx_edge + 0.5   # 像素在 r<r_n 一侧的覆盖比例
            cov = np.where(inside_open, frac, 0.0) + np.where(outside_open, 1.0 - frac, 0.0)
            t[m] = np.clip(cov, 0.0, 1.0)
        # 口径外缘(r_N)之外不透光已包含; 注意 r=0 中心无特殊处理
    return t


def transmittance_xy(x, y, lambda_d_nm, f_d_mm, n_zones, formula="exact",
                     first_zone="open"):
    r = np.hypot(x, y)
    return transmittance_radial(r, lambda_d_nm, f_d_mm, n_zones, formula, first_zone)


def predicted_focus(lambda_d_nm, f_d_mm, lambda_i_nm):
    """f_actual ≈ f_design * lambda_design / lambda_illumination (仅用于定扫描范围)."""
    return f_d_mm * lambda_d_nm / lambda_i_nm


def airy_radius_mm(lambda_i_nm, f_mm, diameter_mm, factor=1.22):
    return factor * lambda_i_nm * NM2MM * f_mm / diameter_mm
