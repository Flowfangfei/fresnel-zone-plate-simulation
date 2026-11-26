"""单色(灰度明暗)动图: 读取已有 display.h5 显示帧, 灰度色标重渲染, 不改动原产物.
用法: python make_gray_animation.py [case_id] [full|zoom]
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
from common import load_global_config, load_cases, case_dir

DB_FLOOR = -40.0


def _render(args):
    I_db, extent, title = args
    fig, ax = plt.subplots(figsize=(5.2, 4.6), dpi=154)
    ax.imshow(I_db, extent=extent, origin="lower", cmap="gray",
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


def main():
    cid = sys.argv[1] if len(sys.argv) > 1 else "C01"
    kind = sys.argv[2] if len(sys.argv) > 2 else "zoom"
    cfg = load_global_config()
    c = next(cc for cc in load_cases() if cc["case_id"] == cid)
    cdir = case_dir(c)
    with h5py.File(cdir / "derived" / "display.h5", "r") as h:
        grp = h[kind]
        I_all = grp["I"][:]
        z_all = grp["z_mm"][:]
        x = grp["x_mm"][:]
    Imax = float(I_all.max())
    extent = [x[0], x[-1], x[0], x[-1]]
    tasks = []
    for i in range(len(z_all)):
        I_db = (10 * np.log10(np.maximum(I_all[i], 1e-30) / Imax)).astype(np.float32)
        title = (f"{cid} mono  ld={c['lambda_d_nm']:g}nm fd={c['f_d_mm']:g}mm "
                 f"li={c['lambda_i_nm']:g}nm | z={z_all[i]:.1f}mm ({kind})")
        tasks.append((I_db, extent, title))
    out = cdir / "animation" / f"{cid}_xy_propagation_{kind}_mono.mp4"
    import imageio.v2 as imageio
    with imageio.get_writer(out, fps=cfg["display"]["fps"], codec="libx264",
                            quality=7, macro_block_size=2) as wr:
        with ProcessPoolExecutor(max_workers=8) as ex:
            for img in ex.map(_render, tasks, chunksize=4):
                wr.append_data(img)
    # GIF 预览
    gif = cdir / "animation" / f"{cid}_xy_propagation_{kind}_mono_preview.gif"
    frames = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for img in ex.map(_render, tasks[::4], chunksize=2):
            frames.append(img[::2, ::2])
    imageio.mimsave(gif, frames, duration=4 / cfg["display"]["fps"], loop=0)
    print("written:", out)
    print("written:", gif)


if __name__ == "__main__":
    main()
