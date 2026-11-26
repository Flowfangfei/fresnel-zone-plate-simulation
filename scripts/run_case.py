"""单案例流水线:
1) 轴对称精确轴上预扫描(闭式解) -> 主焦点定位 + 自动延长判定
2) z 平面清单: 5mm 主网格 ∪ 焦点±30mm 加密(1mm/0.5mm) ∪ 强制关键平面
3) L0 带限角谱逐步推进(全场), 焦点区 L2 缩放菲涅尔(CZT)细算 + 双分辨率误差
4) 原始数据(真实坐标+复振幅)与派生显示帧写入 raw/case.h5 与 derived/display.h5
"""
import sys
import time
from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (NM2MM, load_global_config, case_dir, RunLog)
from zoneplate import (zone_radii, aperture_radius, transmittance_radial,
                       predicted_focus, airy_radius_mm)
from propagators import (BandLimitedAS, scaled_fresnel_czt, hankel_on_axis,
                         centered_coords, unshifted_coords)

C64 = np.complex64
F32 = np.float32


# ------------------------------------------------------------------ z 清单
def prescan_axis(edges, lam_i, z_max_init, f_pred, log):
    """精确轴上曲线(0.5mm 步长) + 主焦点定位 + 自动延长."""
    z_max = z_max_init
    while True:
        z_arr = np.arange(2.0, z_max + 1e-9, 0.5)
        I = np.abs(hankel_on_axis(edges, z_arr, lam_i)) ** 2
        # 主焦点: f_pred ±25% 窗口内的最高峰(+1 级主焦点), 避免 f/3,f/5 高阶峰混淆
        win = (z_arr >= 0.75 * f_pred) & (z_arr <= 1.30 * f_pred)
        if not win.any():
            raise RuntimeError("f_pred 窗口为空")
        i_pk = np.flatnonzero(win)[np.argmax(I[win])]
        z_pk, I_pk = z_arr[i_pk], I[i_pk]
        ok_past = z_max >= z_pk + 50.0
        decayed = I[z_arr >= z_pk + 50.0].max() <= 0.5 * I_pk if ok_past else False
        not_edge = i_pk < len(z_arr) - 5
        log.step("prescan", z_max=round(z_max, 1), z_peak=round(float(z_pk), 2),
                 I_peak=round(float(I_pk), 1), ok_past=bool(ok_past),
                 decayed=bool(decayed))
        if ok_past and decayed and not_edge:
            break
        z_max += 100.0
        if z_max > 3000:
            raise RuntimeError("自动延长超过 3000 mm, 仍未满足主峰判据")
    # 亚采样精度: 峰附近抛物线拟合
    i = i_pk
    if 0 < i < len(z_arr) - 1:
        y0, y1, y2 = I[i - 1], I[i], I[i + 1]
        denom = (y0 - 2 * y1 + y2)
        dz = 0.5 * (y0 - y2) / denom * 0.5 if abs(denom) > 0 else 0.0
        z_num = float(z_arr[i] + np.clip(dz, -0.5, 0.5))
    else:
        z_num = float(z_pk)
    # 轴向 FWHM (焦深): 只围绕主峰的连续区域(f/3,f/5 高阶峰与主焦等高, 不能全局取)
    half = 0.5 * I_pk
    i_l = int(i_pk)
    while i_l > 0 and I[i_l] >= half:
        i_l -= 1
    i_r = int(i_pk)
    while i_r < len(z_arr) - 1 and I[i_r] >= half:
        i_r += 1
    if i_r > i_l + 1:
        zl = z_arr[i_l] + (half - I[i_l]) * (z_arr[i_l + 1] - z_arr[i_l]) / (I[i_l + 1] - I[i_l])
        zr = z_arr[i_r - 1] + (half - I[i_r - 1]) * (z_arr[i_r] - z_arr[i_r - 1]) / (I[i_r] - I[i_r - 1])
        dof = float(zr - zl)
    else:
        dof = np.nan
    return z_arr, I, z_num, dof, z_max


def build_z_list(cfg, z_max, z_num, f_d, dof, log):
    p = cfg["propagation"]
    dz_main = p["dz_main_mm"]
    zs = set(np.round(np.arange(p["z_start_mm"], z_max + 1e-9, dz_main), 3))
    half_r = p["refine_half_range_mm"]
    if dof < p["refine_fine_dof_threshold_mm"]:
        dz_fine = p["dz_refine_fine_mm"]
        fine_half = min(half_r, max(3.0 * dof, 15.0))
        zs.update(np.round(np.arange(z_num - fine_half, z_num + fine_half + 1e-9, dz_fine), 3))
        zs.update(np.round(np.arange(z_num - half_r, z_num + half_r + 1e-9, 1.0), 3))
        log.step("refine_plan", mode="0.5mm+1mm", dof=round(dof, 2))
    else:
        zs.update(np.round(np.arange(z_num - half_r, z_num + half_r + 1e-9,
                                     p["dz_refine_mm"]), 3))
        log.step("refine_plan", mode="1mm", dof=round(dof, 2))
    key = {"fd/5": f_d / 5, "fd/4": f_d / 4, "fd/3": f_d / 3, "fd/2": f_d / 2,
           "fd": f_d, "fnum": z_num}
    for d in (5, 10, 20, 30):
        key[f"fnum+{d}"] = z_num + d
        key[f"fnum-{d}"] = z_num - d
    for name, zk in list(key.items()):
        if zk < p["z_start_mm"]:
            key.pop(name)
    zs.update(np.round(list(key.values()), 3))
    z_list = np.sort(np.array([z for z in zs if p["z_start_mm"] - 1e-9 <= z <= z_max + 1e-9]))
    return z_list, key


# ------------------------------------------------------------------ 显示工具
def resample_complex(U, x_src, x_dst, order=3):
    idx = (x_dst - x_src[0]) / (x_src[1] - x_src[0])
    II, JJ = np.meshgrid(idx, idx, indexing="ij")
    re = map_coordinates(U.real, [II, JJ], order=order, mode="nearest")
    im = map_coordinates(U.imag, [II, JJ], order=order, mode="nearest")
    return re + 1j * im


def downsample_intensity(I, x_src, x_dst):
    """抗混叠降采样: 先裁剪到目标视场, 高斯预滤波, 再重采样."""
    dsrc = x_src[1] - x_src[0]
    ddst = x_dst[1] - x_dst[0]
    ratio = ddst / dsrc
    margin = max(4, int(4 * ratio))
    i0 = max(int((x_dst[0] - x_src[0]) / dsrc) - margin, 0)
    i1 = min(int((x_dst[-1] - x_src[0]) / dsrc) + margin + 2, len(x_src))
    Ic = I[i0:i1, i0:i1]
    xc = x_src[i0:i1]
    if ratio > 1.5:
        Ic = gaussian_filter(Ic, sigma=ratio / 2.0)
    idx = (x_dst - xc[0]) / dsrc
    II, JJ = np.meshgrid(idx, idx, indexing="ij")
    return map_coordinates(Ic, [II, JJ], order=1, mode="nearest")


def cosine_blend_w(x2, half_fov, f_in, f_out):
    r = np.abs(x2)
    w = np.ones_like(r)
    r1, r2 = f_in * half_fov, f_out * half_fov
    m = (r > r1) & (r < r2)
    w[m] = 0.5 * (1 + np.cos(np.pi * (r[m] - r1) / (r2 - r1)))
    w[r >= r2] = 0.0
    return w


# ------------------------------------------------------------------ 主流程
def run_case(c, cfg, quick=False):
    t0 = time.time()
    cdir = case_dir(c)
    for sub in ("raw", "derived", "figures", "animation"):
        (cdir / sub).mkdir(parents=True, exist_ok=True)
    log = RunLog(c["case_id"])

    lam_d = c["lambda_d_nm"] * NM2MM
    lam_i = c["lambda_i_nm"] * NM2MM
    f_d, nz = c["f_d_mm"], cfg["physics"]["n_zones"]
    formula = cfg["physics"]["radius_formula"]
    edges = zone_radii(c["lambda_d_nm"], f_d, nz, formula)
    R = edges[-1]
    D = 2 * R
    f_pred = predicted_focus(c["lambda_d_nm"], f_d, c["lambda_i_nm"])
    airy = airy_radius_mm(c["lambda_i_nm"], f_pred, D, cfg["metrics"]["airy_factor"])

    # ---- L0 网格(非移位序推进, 输出时移位)
    g0 = cfg["grid_l0"]
    dx0 = g0["dx_um"] * 1e-3
    n0 = g0["n"] if f_d >= 600 else 4608          # fd=200: FOV 27.6mm 足够
    x0 = centered_coords(n0, dx0)                 # 中心排序坐标(用于展示/存储)
    x0u = unshifted_coords(n0, dx0)
    X0u, Y0u = np.meshgrid(x0u, x0u)
    t2d = transmittance_radial(np.hypot(X0u, Y0u), c["lambda_d_nm"], f_d, nz, formula,
                               dx_edge=dx0)
    U0 = (t2d * cfg["physics"]["incident_amplitude"]).astype(C64)
    del X0u, Y0u, t2d
    P0 = float(np.sum(np.abs(U0) ** 2) * dx0 ** 2)
    P_in = float(np.pi * R ** 2 * cfg["physics"]["incident_amplitude"] ** 2)
    log.step("setup", R_mm=round(R, 4), n0=n0, dx0_um=dx0 * 1e3,
             P0=round(P0, 3), P_in=round(P_in, 3))

    # ---- 预扫描与 z 清单
    z_arr, I_ax, z_num, dof, z_max = prescan_axis(edges, lam_i, c["z_max_init_mm"],
                                                  f_pred, log)
    z_list, key_planes = build_z_list(cfg, z_max, z_num, f_d, dof, log)
    key_zvals = {round(v, 3): k for k, v in key_planes.items()}
    log.step("z_list", n_planes=len(z_list), z_max=round(z_max, 1),
             z_num=round(z_num, 2), n_key=len(key_zvals))

    # ---- L2 参数
    g2 = cfg["grid_l2"]
    zoom_fov = float(np.clip(cfg["display"]["zoom_fov_airy_radii"] * airy, 1.0, 3.0))
    dx2 = zoom_fov / (g2["n_out"] * 1.25)          # L2 FOV = 1.25 * zoom_fov
    dx2 = float(np.clip(dx2, g2["dx_out_min_um"] * 1e-3, g2["dx_out_max_um"] * 1e-3))
    n2 = g2["n_out"]
    l2_fov = n2 * dx2
    l2_zmin = f_pred - g2["apply_range_mm"]
    l2_zmax = f_pred + g2["apply_range_mm"]
    fwhm_pred_um = airy / 2.4 * 1e3
    log.step("l2_plan", dx2_um=round(dx2 * 1e3, 3), l2_fov_mm=round(l2_fov, 3),
             px_per_fwhm=round(fwhm_pred_um / (dx2 * 1e3), 1),
             z_range=[round(l2_zmin, 1), round(l2_zmax, 1)])

    # ---- 显示网格
    dp = cfg["display"]
    frame_n = dp["frame_n"]
    full_fov = dp["full_fov_factor"] * D
    x_full = centered_coords(frame_n, full_fov / frame_n)
    x_zoom = centered_coords(frame_n, zoom_fov / frame_n)

    # ---- HDF5
    h5raw = h5py.File(cdir / "raw" / "case.h5", "w")
    h5dsp = h5py.File(cdir / "derived" / "display.h5", "w")
    meta = dict(case_id=c["case_id"], lambda_d_nm=c["lambda_d_nm"],
                lambda_i_nm=c["lambda_i_nm"], f_d_mm=f_d, n_zones=nz,
                radius_formula=formula, first_zone=cfg["physics"]["first_zone"],
                zone_type=cfg["physics"]["zone_type"],
                R_mm=R, f_pred_mm=f_pred, z_num_mm=z_num, axial_fwhm_prescan_mm=dof,
                airy_radius_mm=airy, incident_amplitude=cfg["physics"]["incident_amplitude"],
                P_incident=P_in, P_exit=P0)
    for k, v in meta.items():
        h5raw.attrs[k] = v
        h5dsp.attrs[k] = v
    g = h5raw.create_group("exit_face")
    g.attrs.update(z_mm=0.0, dx_mm=dx0, fov_mm=n0 * dx0, grid_level="L0",
                   algorithm="zone_plate_transmittance")
    g.create_dataset("x_mm", data=x0.astype(F32))
    n_crop = cfg["grid_l0"]["save_crop_n"]
    c0 = n0 // 2
    h = n_crop // 2
    U0c = np.fft.fftshift(U0)
    g.create_dataset("U", data=U0c[c0 - h:c0 + h, c0 - h:c0 + h].astype(C64))
    g.create_dataset("x_crop_mm", data=x0[c0 - h:c0 + h].astype(F32))
    g.create_dataset("zone_edges_mm", data=edges.astype(F32))

    # 轴上精确曲线(预扫描)保存
    g = h5raw.create_group("prescan")
    g.create_dataset("z_mm", data=z_arr.astype(F32))
    g.create_dataset("I_onaxis_exact", data=I_ax.astype(F32))
    g.attrs.update(note="closed-form on-axis intensity of ideal zone plate (Fresnel)")

    d_full = h5dsp.create_group("full")
    d_zoom = h5dsp.create_group("zoom")
    d_full.attrs.update(fov_mm=full_fov, frame_n=frame_n)
    d_zoom.attrs.update(fov_mm=zoom_fov, frame_n=frame_n)
    d_full.create_dataset("x_mm", data=x_full.astype(F32))
    d_zoom.create_dataset("x_mm", data=x_zoom.astype(F32))
    for name, grp, xx in (("full", d_full, x_full), ("zoom", d_zoom, x_zoom)):
        ds = grp.create_dataset("I", shape=(len(z_list) + 1, frame_n, frame_n),
                                dtype=F32, chunks=(1, frame_n, frame_n),
                                compression="gzip", compression_opts=1)
        grp.create_dataset("z_mm", data=np.concatenate([[0.0], z_list]).astype(F32))
    # 出口面显示帧
    d_full["I"][0] = downsample_intensity(np.abs(U0c) ** 2, x0, x_full).astype(F32)
    d_zoom["I"][0] = downsample_intensity(np.abs(U0c) ** 2, x0, x_zoom).astype(F32)
    del U0c

    g_l0 = h5raw.create_group("L0")
    g_l2 = h5raw.create_group("L2")
    g_l0.attrs.update(dx_mm=dx0, n=n0, fov_mm=n0 * dx0,
                      algorithm="band_limited_angular_spectrum(Matsushima-Shimobaba)",
                      save_crop_n=n_crop)
    g_l2.attrs.update(n_out=n2, dx_out_mm=dx2, fov_mm=l2_fov,
                      algorithm="scaled_fresnel_czt(Bluestein)",
                      z_range_mm=[l2_zmin, l2_zmax])

    # ---- 推进
    prop = BandLimitedAS(n0, dx0, lam_i)
    U = U0
    z_cur = 0.0
    ax_I = np.zeros(len(z_list), dtype=F32)
    P_arr = np.zeros(len(z_list), dtype=F32)
    edge_arr = np.zeros(len(z_list), dtype=F32)
    l2_err = {}
    x2 = centered_coords(n2, dx2)
    w_blend = cosine_blend_w(x2, l2_fov / 2, cfg["blend"]["inner_frac"],
                             cfg["blend"]["outer_frac"])
    W2 = w_blend[:, None] * w_blend[None, :]
    uin_cache = {}

    def get_U_in(dx_in):
        key = round(float(dx_in), 9)
        if key not in uin_cache:
            n_in = g2["n_in"]
            x_in = centered_coords(n_in, dx_in)
            uin_cache[key] = transmittance_radial(
                np.hypot(x_in[:, None], x_in[None, :]),
                c["lambda_d_nm"], f_d, nz, formula, dx_edge=dx_in).astype(C64)
        return uin_cache[key]

    for ip, zt in enumerate(z_list):
        U = prop.step(U, zt - z_cur)
        z_cur = zt
        Uc = np.fft.fftshift(U)            # 输出统一用中心排序
        P_now = float(np.sum(np.abs(U) ** 2) * dx0 ** 2)
        P_arr[ip] = P_now
        ax_I[ip] = abs(U[0, 0]) ** 2       # 非移位序中心像素在索引 0
        # 边缘能量比(最外 2.5% 宽度边框带; 物理窗口边缘在中心排序数组的边框)
        m = int(0.025 * n0)
        edge_P = float(np.sum(np.abs(Uc[:m, :]) ** 2) + np.sum(np.abs(Uc[-m:, :]) ** 2) +
                       np.sum(np.abs(Uc[:, :m]) ** 2) + np.sum(np.abs(Uc[:, -m:]) ** 2)) * dx0 ** 2
        edge_arr[ip] = edge_P / max(P_now, 1e-30)
        # L0 原始保存(中心裁剪)
        gp = g_l0.create_group(f"z{ip:04d}")
        gp.attrs.update(z_mm=float(zt), dx_mm=dx0, fov_mm=n_crop * dx0, grid_level="L0",
                        algorithm="band_limited_angular_spectrum",
                        power=P_now, edge_energy_ratio=edge_arr[ip],
                        key_plane=key_zvals.get(round(zt, 3), ""),
                        elapsed_s=round(time.time() - t0, 2))
        gp.create_dataset("U", data=Uc[c0 - h:c0 + h, c0 - h:c0 + h])
        gp.create_dataset("x_mm", data=x0[c0 - h:c0 + h].astype(F32))
        is_key = round(zt, 3) in key_zvals
        if is_key:
            Icrop = np.abs(Uc[c0 - h:c0 + h, c0 - h:c0 + h]) ** 2
            gp.create_dataset("I", data=Icrop.astype(F32))
            gp.create_dataset("phi", data=np.angle(Uc[c0 - h:c0 + h, c0 - h:c0 + h]).astype(F32))

        # ---- L2 细层
        use_l2 = (l2_zmin - 1e-9 <= zt <= l2_zmax + 1e-9) or (is_key and zt >= 30.0)
        if use_l2:
            dx_in = min(g2["dx_in_um"] * 1e-3, 0.6 * lam_i * zt / (2 * R))
            U_in = get_U_in(dx_in)
            U2, x2o = scaled_fresnel_czt(U_in, dx_in, dx2, zt, lam_i, n2)
            # 双分辨率误差: L0 插值到 L2 网格, 中心区域比较
            U0i = resample_complex(Uc, x0, x2o)
            num = np.linalg.norm(np.abs(U0i) ** 2 - np.abs(U2) ** 2)
            den = np.linalg.norm(np.abs(U2) ** 2) + 1e-30
            l2_err[round(float(zt), 3)] = float(num / den)
            gp = g_l2.create_group(f"z{ip:04d}")
            gp.attrs.update(z_mm=float(zt), dx_mm=dx2, fov_mm=l2_fov, grid_level="L2",
                            algorithm="scaled_fresnel_czt", dx_in_mm=dx_in,
                            n_in=g2["n_in"],
                            dual_res_rel_l2=l2_err[round(float(zt), 3)],
                            key_plane=key_zvals.get(round(zt, 3), ""))
            gp.create_dataset("U", data=U2)
            gp.create_dataset("x_mm", data=x2o.astype(F32))
            I_l2 = np.abs(U2) ** 2
            gp.create_dataset("I", data=I_l2.astype(F32))
            gp.create_dataset("phi", data=np.angle(U2).astype(F32))
            # 融合显示帧(复振幅余弦窗融合)
            U_fused = W2 * U2 + (1 - W2) * U0i
            d_zoom["I"][ip + 1] = downsample_intensity(np.abs(U_fused) ** 2,
                                                       x2o, x_zoom).astype(F32)
        else:
            d_zoom["I"][ip + 1] = downsample_intensity(np.abs(Uc) ** 2, x0, x_zoom).astype(F32)
        d_full["I"][ip + 1] = downsample_intensity(np.abs(Uc) ** 2, x0, x_full).astype(F32)

    # ---- 汇总 1D 数据
    s = h5raw.create_group("summary")
    s.create_dataset("z_mm", data=z_list.astype(F32))
    s.create_dataset("I_onaxis_L0", data=ax_I)
    s.create_dataset("power", data=P_arr)
    s.create_dataset("edge_energy_ratio", data=edge_arr)
    s.attrs.update(P_exit=P0, P_incident=P_in,
                   power_fluctuation_pct=float((P_arr.max() - P_arr.min()) / P0 * 100))
    if l2_err:
        zs_e = sorted(l2_err)
        s.create_dataset("l2_dual_res_z", data=np.array(zs_e, dtype=F32))
        s.create_dataset("l2_dual_res_err", data=np.array([l2_err[z] for z in zs_e], dtype=F32))
    h5raw.close()
    h5dsp.close()

    log.check("power_fluctuation_pct", value=float((P_arr.max() - P_arr.min()) / P0 * 100),
              threshold_pct=cfg["validation"]["power_tol_pct"])
    if l2_err:
        log.check("l2_dual_res_rel_l2", max=float(np.max(list(l2_err.values()))),
                  median=float(np.median(list(l2_err.values()))))
    log.step("done", minutes=round((time.time() - t0) / 60, 1))
    log.save(cdir / "run_log.json")
    return {"case_id": c["case_id"], "z_num": z_num, "dof": dof, "z_max": z_max,
            "n_planes": len(z_list)}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="C01")
    args = ap.parse_args()
    cfg = load_global_config()
    from common import load_cases
    c = next(cc for cc in load_cases() if cc["case_id"] == args.case)
    run_case(c, cfg)
