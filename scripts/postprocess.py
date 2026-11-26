"""后处理: x-z 传播图、关键平面图、功率/网格曲线、动图(MP4+GIF)、跨案例对比图.
用法: python postprocess.py [case_id ...]   (缺省处理全部)
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import NM2MM, load_global_config, load_cases, case_dir, ROOT
from zoneplate import zone_radii, transmittance_radial

plt.rcParams["font.family"] = ["DejaVu Sans"]
DB_FLOOR = -40.0


# ---------------------------------------------------------------- 动图帧渲染
def _render_frame(args):
    I_db, extent, title, vmax, vmin = args
    fig, ax = plt.subplots(figsize=(5.2, 4.6), dpi=154)
    ax.imshow(I_db, extent=extent, origin="lower", cmap="inferno",
              vmin=vmin, vmax=vmax, aspect="equal")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title(title, fontsize=9)
    fig.colorbar(ax.images[0], ax=ax, label="10log10(I/Imax) dB", shrink=0.85)
    fig.tight_layout()
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    img = buf[:, :, :3].copy()
    plt.close(fig)
    return img


def make_animation(c, cfg, kind, h5dsp, outdir):
    """kind: 'full' 或 'zoom'. 统一画布/物理标尺/色标(案例全局 Imax 归一)."""
    grp = h5dsp[kind]
    I_all = grp["I"]
    z_all = grp["z_mm"][:]
    x = grp["x_mm"][:]
    Imax = float(I_all[:].max())
    extent = [x[0], x[-1], x[0], x[-1]]
    cid = c["case_id"]
    tasks = []
    for i in range(len(z_all)):
        I_db = 10 * np.log10(np.maximum(I_all[i], 1e-30) / Imax)
        title = (f"{cid}  ld={c['lambda_d_nm']:g}nm fd={c['f_d_mm']:g}mm "
                 f"li={c['lambda_i_nm']:g}nm | z={z_all[i]:.1f}mm ({kind})")
        tasks.append((I_db.astype(np.float32), extent, title, 0.0, DB_FLOOR))
    mp4 = outdir / f"{cid}_xy_propagation_{kind}.mp4"
    import imageio.v2 as imageio
    with imageio.get_writer(mp4, fps=cfg["display"]["fps"], codec="libx264",
                            quality=7, macro_block_size=2) as wr:
        with ProcessPoolExecutor(max_workers=8) as ex:
            for img in ex.map(_render_frame, tasks, chunksize=4):
                wr.append_data(img)
    # GIF 预览(抽帧+降分辨率)
    gif = outdir / f"{cid}_xy_propagation_{kind}_preview.gif"
    frames = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for img in ex.map(_render_frame, tasks[::4], chunksize=2):
            frames.append(img[::2, ::2])
    imageio.mimsave(gif, frames, duration=1000 / cfg["display"]["fps"] * 4 / 1000, loop=0)
    return mp4, gif


# ---------------------------------------------------------------- 静态图
def fig_xz(c, h5raw, h5dsp, figdir):
    cid = c["case_id"]
    for kind in ("full", "zoom"):
        grp = h5dsp[kind]
        I = grp["I"][:]
        z = grp["z_mm"][:]
        x = grp["x_mm"][:]
        cx = I.shape[2] // 2
        xz = I[:, :, cx].T  # (nx, nz)
        Imax = xz.max()
        extent = [z[0], z[-1], x[0], x[-1]]
        for scale in ("linear", "log"):
            fig, ax = plt.subplots(figsize=(10, 4.2))
            if scale == "linear":
                img = ax.imshow(xz / Imax, extent=extent, origin="lower",
                                aspect="auto", cmap="inferno", vmin=0, vmax=1)
                lab = "I/Imax"
            else:
                img = ax.imshow(10 * np.log10(np.maximum(xz, 1e-30) / Imax),
                                extent=extent, origin="lower", aspect="auto",
                                cmap="inferno", vmin=DB_FLOOR, vmax=0)
                lab = "10log10(I/Imax) dB"
            z_num = h5raw.attrs["z_num_mm"]
            f_pred = h5raw.attrs["f_pred_mm"]
            ax.axvline(f_pred, color="cyan", ls="--", lw=1, label=f"f_pred={f_pred:.1f}mm")
            ax.axvline(z_num, color="lime", ls=":", lw=1.2, label=f"z_num={z_num:.1f}mm")
            ax.legend(loc="upper right", fontsize=8)
            ax.set_xlabel("z (mm)")
            ax.set_ylabel("x (mm)")
            ax.set_title(f"{cid} x-z propagation ({kind}, {scale})  "
                         f"ld={c['lambda_d_nm']:g}nm fd={c['f_d_mm']:g}mm li={c['lambda_i_nm']:g}nm")
            fig.colorbar(img, ax=ax, label=lab)
            fig.tight_layout()
            fig.savefig(figdir / f"{cid}_xz_{kind}_{scale}.png", dpi=140)
            plt.close(fig)


def fig_key_planes(c, h5raw, figdir):
    cid = c["case_id"]
    g2 = h5raw["L2"]
    g0 = h5raw["L0"]
    made = []
    for grp, layer in ((g2, "L2"), (g0, "L0")):
        for name in grp:
            key = grp[name].attrs.get("key_plane", "")
            if not key:
                continue
            zt = grp[name].attrs["z_mm"]
            if "I" in grp[name]:
                I = grp[name]["I"][:]
            else:
                I = np.abs(grp[name]["U"][:]) ** 2
            x = grp[name]["x_mm"][:]
            Imax = I.max()
            extent = [x[0], x[-1], x[0], x[-1]]
            for scale in ("linear", "log"):
                fig, ax = plt.subplots(figsize=(5.4, 4.8))
                if scale == "linear":
                    img = ax.imshow(I / Imax, extent=extent, origin="lower",
                                    cmap="inferno", vmin=0, vmax=1)
                    lab = "I/Imax"
                else:
                    img = ax.imshow(10 * np.log10(np.maximum(I, 1e-30) / Imax),
                                    extent=extent, origin="lower", cmap="inferno",
                                    vmin=DB_FLOOR, vmax=0)
                    lab = "dB"
                ax.set_title(f"{cid} z={zt:.1f}mm [{key}] ({layer}, {scale})", fontsize=9)
                ax.set_xlabel("x (mm)")
                ax.set_ylabel("y (mm)")
                fig.colorbar(img, ax=ax, label=lab, shrink=0.85)
                fig.tight_layout()
                safe = key.replace("/", "_")
                fig.savefig(figdir / f"{cid}_z{zt:06.1f}mm_{safe}_{layer}_{scale}.png", dpi=130)
                plt.close(fig)
            made.append((key, zt, layer))
    return made


def fig_power_and_grid(c, h5raw, figdir):
    cid = c["case_id"]
    s = h5raw["summary"]
    z = s["z_mm"][:]
    P = s["power"][:]
    P0 = s.attrs["P_exit"]
    # 网格计划: 各平面激活的层及采样间距
    g0, g2 = h5raw["L0"], h5raw["L2"]
    z_l2 = sorted(g2[k].attrs["z_mm"] for k in g2)
    dx_l0 = g0.attrs["dx_mm"] * 1e3
    dx_l2 = g2.attrs["dx_out_mm"] * 1e3 if len(z_l2) else np.nan
    fig, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
    ax[0].plot(z, P / P0, lw=1)
    ax[0].set_ylabel("P(z)/P(0+)")
    tol = 0.005
    ax[0].axhline(1 + tol, color="r", ls="--", lw=0.8)
    ax[0].axhline(1 - tol, color="r", ls="--", lw=0.8, label="±0.5%")
    ax[0].set_ylim(0.98, 1.02)
    ax[0].legend(fontsize=8)
    ax[0].set_title(f"{cid} power / on-axis / grid plan")
    # 轴上: 精确曲线 + L0 采样
    g = h5raw["prescan"]
    zp, Ip = g["z_mm"][:], g["I_onaxis_exact"][:]
    ax[1].semilogy(zp, Ip / Ip.max(), lw=1.2, label="exact on-axis (closed form)")
    Ia = s["I_onaxis_L0"][:]
    ax[1].semilogy(z, Ia / max(Ip.max(), Ia.max()), ".", ms=2, alpha=0.5,
                   label="L0 center pixel")
    ax[1].axvline(h5raw.attrs["f_pred_mm"], color="cyan", ls="--", lw=1, label="f_pred")
    ax[1].axvline(h5raw.attrs["z_num_mm"], color="lime", ls=":", lw=1, label="z_num")
    ax[1].set_ylabel("norm. I(0,z)")
    ax[1].legend(fontsize=8)
    # 网格层级 vs z
    ax[2].plot(z, np.full_like(z, dx_l0), "|", ms=8, label=f"L0 dx={dx_l0:.0f}um")
    if len(z_l2):
        ax[2].plot(z_l2, np.full_like(z_l2, dx_l2), "|", ms=8,
                   label=f"L2 dx={dx_l2:.2f}um")
    ax[2].set_ylabel("active layer dx (um)")
    ax[2].set_xlabel("z (mm)")
    ax[2].set_yscale("log")
    ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figdir / f"{cid}_power_onaxis.png", dpi=140)
    plt.close(fig)
    # 边缘能量比 + 双分辨率误差
    fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    ax[0].semilogy(z, np.maximum(s["edge_energy_ratio"][:], 1e-12), lw=1)
    ax[0].set_ylabel("edge energy ratio")
    ax[0].set_title(f"{cid} edge truncation & dual-resolution error")
    if "l2_dual_res_err" in s:
        ax[1].semilogy(s["l2_dual_res_z"][:], s["l2_dual_res_err"][:], ".", ms=3)
    ax[1].set_ylabel("L2 vs L0 rel L2")
    ax[1].set_xlabel("z (mm)")
    fig.tight_layout()
    fig.savefig(figdir / f"{cid}_error_checks.png", dpi=140)
    plt.close(fig)


def fig_transmittance(cfg, cases, outdir):
    """波带片透过函数图及径向剖面(每种波带片一张)."""
    done = set()
    for c in cases:
        keyp = (c["lambda_d_nm"], c["f_d_mm"])
        if keyp in done:
            continue
        done.add(keyp)
        edges = zone_radii(c["lambda_d_nm"], c["f_d_mm"], cfg["physics"]["n_zones"])
        R = edges[-1]
        r = np.linspace(0, R * 1.05, 4000)
        t = transmittance_radial(r, *keyp, cfg["physics"]["n_zones"])
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        th = np.linspace(0, 2 * np.pi, 720)
        rr = np.linspace(0, R * 1.05, 800)
        R2, T2 = np.meshgrid(rr, th)
        t2 = transmittance_radial(R2, *keyp, cfg["physics"]["n_zones"])
        ax[0].imshow(t2, extent=[-R * 1.05, R * 1.05, -R * 1.05, R * 1.05],
                     origin="lower", cmap="gray")
        ax[0].set_title(f"transmittance  ld={keyp[0]:g}nm fd={keyp[1]:g}mm  R={R:.3f}mm")
        ax[1].plot(r * 1e3, t, lw=0.8)
        ax[1].set_xlabel("r (um)")
        ax[1].set_ylabel("t(r)")
        ax[1].set_title("radial profile (outer 20%)" )
        ax[1].set_xlim(R * 0.8 * 1e3, R * 1.05 * 1e3)
        fig.tight_layout()
        fig.savefig(outdir / f"fzp_transmittance_ld{keyp[0]:g}_fd{keyp[1]:g}.png", dpi=140)
        plt.close(fig)


def fig_compare_pairs(cfg, cases, outdir):
    """同一波带片 匹配 vs 交叉照明 并排比较(焦平面径向剖面 + 轴上曲线)."""
    pairs = [("C01", "C02"), ("C03", "C04"), ("C05", "C06"), ("C07", "C08")]
    byid = {c["case_id"]: c for c in cases}
    for a, b in pairs:
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        for cc, style in ((byid[a], "-"), (byid[b], "--")):
            with h5py.File(case_dir(cc) / "raw" / "case.h5", "r") as h:
                g = h["prescan"]
                zp, Ip = g["z_mm"][:], g["I_onaxis_exact"][:]
                ax[0].semilogy(zp, Ip / Ip.max(), style, lw=1.2,
                               label=f"{cc['case_id']} li={cc['lambda_i_nm']:g}")
                ax[0].set_xlim(0, min(h.attrs["z_num_mm"] * 1.6, zp[-1]))
                # 焦平面径向剖面
                g2 = h["L2"]
                name = min(g2, key=lambda k: abs(g2[k].attrs["z_mm"] - h.attrs["z_num_mm"]))
                U = g2[name]["U"][:]
                x = g2[name]["x_mm"][:]
                from propagators import radial_profile
                r, prof = radial_profile(U, x, x)
                ax[1].semilogy(r * 1e3, prof / prof.max(), style, lw=1.2,
                               label=f"{cc['case_id']} @z={g2[name].attrs['z_mm']:.0f}mm")
        ax[0].set_xlabel("z (mm)")
        ax[0].set_ylabel("norm. I(0,z)")
        ax[0].legend(fontsize=8)
        ax[0].set_title(f"{a} vs {b}: on-axis (ld={byid[a]['lambda_d_nm']:g} fd={byid[a]['f_d_mm']:g})")
        ax[1].set_xlabel("r (um)")
        ax[1].set_ylabel("norm. I(r)")
        ax[1].legend(fontsize=8)
        ax[1].set_title("focal radial profile")
        fig.tight_layout()
        fig.savefig(outdir / f"compare_{a}_{b}.png", dpi=140)
        plt.close(fig)


# ---------------------------------------------------------------- 主入口
def postprocess_case(c, cfg, with_anim=True):
    cdir = case_dir(c)
    figdir = cdir / "figures"
    anidir = cdir / "animation"
    with h5py.File(cdir / "raw" / "case.h5", "r") as h5raw, \
         h5py.File(cdir / "derived" / "display.h5", "r") as h5dsp:
        fig_xz(c, h5raw, h5dsp, figdir)
        fig_key_planes(c, h5raw, figdir)
        fig_power_and_grid(c, h5raw, figdir)
        print(f"[{c['case_id']}] figures done", flush=True)
        if with_anim:
            for kind in ("full", "zoom"):
                mp4, gif = make_animation(c, cfg, kind, h5dsp, anidir)
                print(f"[{c['case_id']}] animation {kind} -> {mp4.name}", flush=True)


if __name__ == "__main__":
    cfg = load_global_config()
    cases = load_cases()
    only = sys.argv[1:] or None
    cases = [c for c in cases if only is None or c["case_id"] in only]
    fig_transmittance(cfg, cases, ROOT / "cases")
    for c in cases:
        postprocess_case(c, cfg)
    if only is None:
        fig_compare_pairs(cfg, cases, ROOT / "cases")
    print("postprocess done")
