"""修复 zoom 显示帧(方形延拓伪影) + 波长色单色动图. 原产物一律不动.
修复原理: zoom 帧 = L0 全场铺底(无延拓) + L2 块径向圆窗 w(r) 融合,
融合块只贴入其有效视域内部(边缘留过渡带), 不做任何域外延拓.
动图: 明暗=10log10(I/Imax)(-40..0 dB), 色调=照明波长对应的可见光颜色(Bruton 近似).
输出: derived/display_fixed.h5, figures/*_fixed.png, animation/*_mono_wl.mp4/.gif
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import map_coordinates, gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_global_config, load_cases, case_dir
from run_case import downsample_intensity, resample_complex

DB_FLOOR = -40.0
F32 = np.float32


def wavelength_to_rgb(nm):
    """可见光波长->近似 RGB (Bruton 简化版)."""
    l = nm
    if l < 440:   r, g, b = -(l - 440) / 60.0, 0.0, 1.0
    elif l < 490: r, g, b = 0.0, (l - 440) / 50.0, 1.0
    elif l < 510: r, g, b = 0.0, 1.0, -(l - 510) / 20.0
    elif l < 580: r, g, b = (l - 510) / 70.0, 1.0, 0.0
    elif l < 645: r, g, b = 1.0, -(l - 645) / 65.0, 0.0
    else:         r, g, b = 1.0, 0.0, 0.0
    return (r, g, b)


def rebuild_case_frames(c, cfg):
    """从 raw 数据重建 zoom 帧(L0 铺底 + L2 径向融合), full 帧原样复制."""
    cdir = case_dir(c)
    h5raw = h5py.File(cdir / "raw" / "case.h5", "r")
    h5old = h5py.File(cdir / "derived" / "display.h5", "r")
    h5new = h5py.File(cdir / "derived" / "display_fixed.h5", "w")
    for k, v in h5old.attrs.items():
        h5new.attrs[k] = v
    # full 帧无延拓问题, 原样复制
    h5old.copy("full", h5new)
    # zoom 帧重建
    g_old = h5old["zoom"]
    x_zoom = g_old["x_mm"][:]
    frame_n = len(x_zoom)
    z_all = g_old["z_mm"][:]
    g_new = h5new.create_group("zoom")
    for k, v in g_old.attrs.items():
        g_new.attrs[k] = v
    g_new.attrs["fix"] = ("L0 铺底 + L2 径向圆窗 w(r) 融合, 零域外延拓; "
                          "原 display.h5 存在 L2 方形块边缘延拓伪影")
    g_new.create_dataset("x_mm", data=x_zoom)
    g_new.create_dataset("z_mm", data=z_all)
    ds = g_new.create_dataset("I", shape=(len(z_all), frame_n, frame_n), dtype=F32,
                              chunks=(1, frame_n, frame_n), compression="gzip",
                              compression_opts=1)
    g0, g2 = h5raw["L0"], h5raw["L2"]
    blend = cfg["blend"]
    for ip in range(len(z_all)):
        if ip == 0:  # 出口面
            Uc = h5raw["exit_face"]["U"][:]
            x_c = h5raw["exit_face"]["x_crop_mm"][:]
            ds[0] = downsample_intensity(np.abs(Uc) ** 2, x_c, x_zoom).astype(F32)
            continue
        name = f"z{ip - 1:04d}"
        U0 = g0[name]["U"][:]
        x0 = g0[name]["x_mm"][:]
        I_base = downsample_intensity(np.abs(U0) ** 2, x0, x_zoom)
        if name in g2:
            U2 = g2[name]["U"][:]
            x2 = g2[name]["x_mm"][:]
            half = g2[name].attrs["fov_mm"] / 2.0
            # 径向圆窗融合(替代原可分离方窗)
            rr = np.hypot(x2[:, None], x2[None, :])
            r1, r2 = blend["inner_frac"] * half, blend["outer_frac"] * half
            w = np.ones(rr.shape)
            m = (rr > r1) & (rr < r2)
            w[m] = 0.5 * (1 + np.cos(np.pi * (rr[m] - r1) / (r2 - r1)))
            w[rr >= r2] = 0.0
            U0i = resample_complex(U0, x0, x2)
            U_fused = w * U2 + (1 - w) * U0i
            I_f = np.abs(U_fused) ** 2
            # 仅贴入 L2 有效视域内部(0.90-0.98 half 为过渡带), 零延拓
            dx2 = x2[1] - x2[0]
            idx = (x_zoom - x2[0]) / dx2
            II, JJ = np.meshgrid(idx, idx, indexing="ij")
            I_map = map_coordinates(I_f, [II, JJ], order=1, mode="nearest")
            X, Y = np.meshgrid(x_zoom, x_zoom)
            rr_z = np.hypot(X, Y)
            ra, rb = 0.90 * half, 0.98 * half
            alpha = np.ones_like(rr_z)
            mb = (rr_z > ra) & (rr_z < rb)
            alpha[mb] = 0.5 * (1 + np.cos(np.pi * (rr_z[mb] - ra) / (rb - ra)))
            alpha[rr_z >= rb] = 0.0
            I_base = alpha * I_map + (1 - alpha) * I_base
        ds[ip] = I_base.astype(F32)
    h5raw.close()
    h5old.close()
    h5new.close()
    print(f"[{c['case_id']}] display_fixed.h5 rebuilt", flush=True)


# ---------------------------------------------------------------- 动图
def _render(args):
    I_db, extent, title, rgb = args
    cmap = LinearSegmentedColormap.from_list("wl", [(0, 0, 0), tuple(rgb)])
    fig, ax = plt.subplots(figsize=(5.2, 4.6), dpi=154)
    ax.imshow(I_db, extent=extent, origin="lower", cmap=cmap,
              vmin=DB_FLOOR, vmax=0.0, aspect="equal")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("y (mm)")
    ax.set_title(title, fontsize=9)
    fig.colorbar(ax.images[0], ax=ax, label="10log10(I/Imax) dB", shrink=0.85)
    fig.tight_layout()
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
    plt.close(fig)
    return img


def make_wl_animation(c, cfg, kind):
    cdir = case_dir(c)
    rgb = wavelength_to_rgb(c["lambda_i_nm"])
    with h5py.File(cdir / "derived" / "display_fixed.h5", "r") as h:
        grp = h[kind]
        I_all = grp["I"][:]
        z_all = grp["z_mm"][:]
        x = grp["x_mm"][:]
    Imax = float(I_all.max())
    extent = [x[0], x[-1], x[0], x[-1]]
    cid = c["case_id"]
    tasks = []
    for i in range(len(z_all)):
        I_db = (10 * np.log10(np.maximum(I_all[i], 1e-30) / Imax)).astype(F32)
        title = (f"{cid}  li={c['lambda_i_nm']:g}nm (wavelength-tinted mono) | "
                 f"z={z_all[i]:.1f}mm ({kind})")
        tasks.append((I_db, extent, title, rgb))
    anidir = cdir / "animation"
    mp4 = anidir / f"{cid}_xy_propagation_{kind}_mono_wl.mp4"
    import imageio.v2 as imageio
    with imageio.get_writer(mp4, fps=cfg["display"]["fps"], codec="libx264",
                            quality=7, macro_block_size=2) as wr:
        with ProcessPoolExecutor(max_workers=8) as ex:
            for img in ex.map(_render, tasks, chunksize=4):
                wr.append_data(img)
    gif = anidir / f"{cid}_xy_propagation_{kind}_mono_wl_preview.gif"
    frames = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for img in ex.map(_render, tasks[::4], chunksize=2):
            frames.append(img[::2, ::2])
    imageio.mimsave(gif, frames, duration=4 / cfg["display"]["fps"], loop=0)
    print(f"[{cid}] {kind} mono-wavelength video done", flush=True)


def fig_xz_fixed(c):
    """用修复后的 zoom 帧重绘 x-z 图(_fixed 后缀)."""
    cdir = case_dir(c)
    cid = c["case_id"]
    with h5py.File(cdir / "derived" / "display_fixed.h5", "r") as hd, \
         h5py.File(cdir / "raw" / "case.h5", "r") as hr:
        grp = hd["zoom"]
        I = grp["I"][:]
        z = grp["z_mm"][:]
        x = grp["x_mm"][:]
        z_num = hr.attrs["z_num_mm"]
        f_pred = hr.attrs["f_pred_mm"]
    cx = I.shape[2] // 2
    xz = I[:, :, cx].T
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
        ax.axvline(f_pred, color="cyan", ls="--", lw=1, label=f"f_pred={f_pred:.1f}mm")
        ax.axvline(z_num, color="lime", ls=":", lw=1.2, label=f"z_num={z_num:.1f}mm")
        ax.legend(loc="upper right", fontsize=8)
        ax.set_xlabel("z (mm)")
        ax.set_ylabel("x (mm)")
        ax.set_title(f"{cid} x-z propagation (zoom-fixed, {scale})  "
                     f"ld={c['lambda_d_nm']:g}nm fd={c['f_d_mm']:g}mm li={c['lambda_i_nm']:g}nm")
        fig.colorbar(img, ax=ax, label=lab)
        fig.tight_layout()
        fig.savefig(cdir / "figures" / f"{cid}_xz_zoom_{scale}_fixed.png", dpi=140)
        plt.close(fig)
    print(f"[{cid}] xz fixed figures done", flush=True)


if __name__ == "__main__":
    cfg = load_global_config()
    cases = load_cases()
    argv = [a for a in sys.argv[1:] if not a.startswith("--")]
    only = argv or None
    cases = [c for c in cases if only is None or c["case_id"] in only]
    if "--videos-only" not in sys.argv:
        for c in cases:
            rebuild_case_frames(c, cfg)
            fig_xz_fixed(c)
    for c in cases:
        for kind in ("full", "zoom"):
            make_wl_animation(c, cfg, kind)
    print("all fixed outputs done")
