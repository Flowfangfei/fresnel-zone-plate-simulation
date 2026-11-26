"""指标提取: 数值焦距、峰值强度、横向/轴向 FWHM、第一旁瓣比、包围能量、功率守恒.
逐案例写 derived/CXX_metrics.csv, 汇总写 cases/all_metrics.csv.
"""
import csv
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import NM2MM, load_global_config, load_cases, case_dir, ROOT
from propagators import radial_profile, centered_coords


def _parabola_vertex(z, y, i):
    """三点抛物线顶点(支持非均匀 z 间距)."""
    if i <= 0 or i >= len(y) - 1:
        return float(z[i]), float(y[i])
    zs = np.asarray(z, float)
    a, b, c0 = np.polyfit(zs[i - 1:i + 2], y[i - 1:i + 2], 2)
    if a >= 0:
        return float(z[i]), float(y[i])
    zv = -b / (2 * a)
    dz = min(abs(zs[i + 1] - zs[i]), abs(zs[i] - zs[i - 1]))
    if abs(zv - zs[i]) > dz:
        return float(z[i]), float(y[i])
    return float(zv), float(a * zv * zv + b * zv + c0)


def _fwhm(x, y, peak_frac=0.5):
    """插值半高宽; 返回 (fwhm, x_left, x_right), 失败返回 nan."""
    y = np.asarray(y, float)
    x = np.asarray(x, float)
    i = int(np.argmax(y))
    thr = y[i] * peak_frac
    jl = np.flatnonzero(y[:i] <= thr)
    jr = np.flatnonzero(y[i:] <= thr)
    if len(jl) == 0 or len(jr) == 0:
        return np.nan, np.nan, np.nan
    jl = jl[-1]
    jr = jr[0] + i
    xl = np.interp(thr, [y[jl], y[jl + 1]], [x[jl], x[jl + 1]])
    xr = np.interp(thr, [y[jr], y[jr + 1]], [x[jr], x[jr + 1]])
    return float(xr - xl), float(xl), float(xr)


def case_metrics(c, cfg):
    cdir = case_dir(c)
    out = {"case_id": c["case_id"], "lambda_d_nm": c["lambda_d_nm"],
           "f_d_mm": c["f_d_mm"], "lambda_i_nm": c["lambda_i_nm"],
           "category": c["category"]}
    with h5py.File(cdir / "raw" / "case.h5", "r") as h:
        a = h.attrs
        R, airy = a["R_mm"], a["airy_radius_mm"]
        P_in, P0 = a["P_incident"], a["P_exit"]
        f_pred, z_pre = a["f_pred_mm"], a["z_num_mm"]
        out.update(R_mm=R, f_pred_mm=f_pred, airy_radius_um=airy * 1e3,
                   P_incident=P_in, P_exit_ratio=P0 / P_in)
        # ---- L2 加密平面轴上曲线 -> 数值焦距/轴向 FWHM/峰值强度
        g2 = h["L2"]
        zs, ion = [], []
        for name in g2:
            zt = g2[name].attrs["z_mm"]
            if abs(zt - z_pre) > 35:
                continue
            U = g2[name]["U"][:]
            n2 = U.shape[0]
            ion.append(abs(U[n2 // 2, n2 // 2]) ** 2)
            zs.append(zt)
        zs, ion = np.array(zs), np.array(ion)
        order = np.argsort(zs)
        zs, ion = zs[order], ion[order]
        i = int(np.argmax(ion))
        z_num, I_peak = _parabola_vertex(zs, ion, i)
        dof, dz_l, dz_r = _fwhm(zs, ion)
        out.update(z_num_mm=z_num, I_peak=float(I_peak),
                   I_peak_per_P_in=float(I_peak / P_in),
                   axial_fwhm_mm=dof,
                   focus_err_vs_pred_mm=z_num - f_pred,
                   focus_err_vs_pred_pct=(z_num - f_pred) / f_pred * 100)
        # ---- 焦平面径向剖面 -> 横向 FWHM / 第一旁瓣 / 包围能量
        name = min(g2, key=lambda k: abs(g2[k].attrs["z_mm"] - z_num))
        U = g2[name]["U"][:]
        x = g2[name]["x_mm"][:]
        r, prof = radial_profile(U, x, x, bin_width=(x[1] - x[0]) / 4)
        I0 = prof[0] if prof[0] >= prof.max() else prof.max()
        fw, _, _ = _fwhm(np.concatenate([-r[::-1], r[1:]]),
                         np.concatenate([prof[::-1], prof[1:]]))
        # 第一旁瓣: 主瓣第一极小值之后的最大
        d = np.diff(np.sign(np.diff(prof)))
        mins = np.flatnonzero(d > 0) + 1
        maxs = np.flatnonzero(d < 0) + 1
        side_ratio, side_r = np.nan, np.nan
        if len(mins) and len(maxs):
            m1 = mins[0]
            cand = maxs[maxs > m1]
            if len(cand):
                j = cand[0]
                if r[j] < cfg["metrics"]["sidelobe_search_max_r"] * airy:
                    side_ratio = float(prof[j] / I0)
                    side_r = float(r[j])
        # 包围能量
        dx2 = x[1] - x[0]
        X, Y = np.meshgrid(x, x)
        rr = np.hypot(X, Y)
        I2 = np.abs(U) ** 2
        ee_airy = float(I2[rr <= airy].sum() * dx2 ** 2)
        ee_3airy = float(I2[rr <= 3 * airy].sum() * dx2 ** 2)
        out.update(z_focus_plane=g2[name].attrs["z_mm"],
                   transverse_fwhm_um=fw * 1e3 if fw == fw else np.nan,
                   first_sidelobe_ratio=side_ratio, first_sidelobe_r_um=side_r * 1e3,
                   EE_airy=ee_airy, EE_airy_per_P_in=ee_airy / P_in,
                   EE_airy_per_P_exit=ee_airy / P0,
                   EE_3airy_per_P_in=ee_3airy / P_in)
        # ---- 功率守恒
        s = h["summary"]
        out["power_fluctuation_pct"] = float(s.attrs["power_fluctuation_pct"])
        out["edge_energy_ratio_max"] = float(s["edge_energy_ratio"][:].max())
        if "l2_dual_res_err" in s:
            out["l2_dual_res_err_max"] = float(s["l2_dual_res_err"][:].max())
            out["l2_dual_res_err_median"] = float(np.median(s["l2_dual_res_err"][:]))
        # 精确轴上曲线的理论参照
        out["z_num_prescan_exact"] = float(z_pre)
        out["axial_fwhm_prescan_mm"] = float(a["axial_fwhm_prescan_mm"])
        # 峰值强度精确闭式参照(理想波带片, 与数值网格无关)
        gp = h["prescan"]
        zp, Ip = gp["z_mm"][:], gp["I_onaxis_exact"][:]
        win = (zp >= z_num - 5) & (zp <= z_num + 5)
        out["I_peak_exact_closed_form"] = float(Ip[win].max())
    return out


def main():
    cfg = load_global_config()
    fields = ["case_id", "lambda_d_nm", "f_d_mm", "lambda_i_nm", "category",
              "R_mm", "f_pred_mm", "z_num_mm", "z_num_prescan_exact",
              "focus_err_vs_pred_mm", "focus_err_vs_pred_pct",
              "I_peak", "I_peak_per_P_in", "I_peak_exact_closed_form", "transverse_fwhm_um",
              "axial_fwhm_mm", "axial_fwhm_prescan_mm",
              "first_sidelobe_ratio", "first_sidelobe_r_um",
              "airy_radius_um", "EE_airy_per_P_in", "EE_airy_per_P_exit",
              "EE_3airy_per_P_in", "P_incident", "P_exit_ratio",
              "power_fluctuation_pct", "edge_energy_ratio_max",
              "l2_dual_res_err_max", "l2_dual_res_err_median", "z_focus_plane"]
    rows = []
    for c in load_cases():
        try:
            m = case_metrics(c, cfg)
        except FileNotFoundError:
            continue
        rows.append(m)
        p = case_dir(c) / "derived" / f"{c['case_id']}_metrics.csv"
        with open(p, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["metric", "value"])
            for k in fields:
                if k in m:
                    w.writerow([k, m[k]])
        print("metrics:", c["case_id"])
    if rows:
        p = ROOT / "cases" / "all_metrics.csv"
        with open(p, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        print("summary ->", p)


if __name__ == "__main__":
    main()
