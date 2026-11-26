"""从既有显示数据生成中文 r-z（带符号径向截面）光强图。

用法：
    python scripts/localize_xz_figure.py C01
    python scripts/localize_xz_figure.py C01 --kind full --scale log

默认生成 full 与 zoom 两张对数光强图；英文原图保持不变。
"""
import argparse
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as font_manager
import matplotlib.pyplot as plt
import numpy as np

from common import case_dir, load_cases


DB_FLOOR = -40.0


def chinese_font():
    """选择本机可用的中文字体，并返回 Matplotlib 字体属性。"""
    candidates = (
        Path("C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/simhei.ttf"),
        Path("C:/Windows/Fonts/simsun.ttc"),
    )
    for path in candidates:
        if path.exists():
            return font_manager.FontProperties(fname=path)
    raise RuntimeError("未找到中文字体；请安装微软雅黑、黑体或宋体。")


def draw(case, kind, scale):
    cdir = case_dir(case)
    display_path = cdir / "derived" / "display_fixed.h5"
    raw_path = cdir / "raw" / "case.h5"
    font = chinese_font()

    with h5py.File(display_path, "r") as display, h5py.File(raw_path, "r") as raw:
        group = display[kind]
        center_y = group["I"].shape[2] // 2
        intensity_rz = group["I"][:, :, center_y].T
        z_mm = group["z_mm"][:]
        signed_r_mm = group["x_mm"][:]
        predicted_focus_mm = float(raw.attrs["f_pred_mm"])
        numerical_focus_mm = float(raw.attrs["z_num_mm"])

    intensity_max = float(intensity_rz.max())
    extent = [z_mm[0], z_mm[-1], signed_r_mm[0], signed_r_mm[-1]]
    fig, ax = plt.subplots(figsize=(10, 4.2))

    if scale == "linear":
        image = ax.imshow(
            intensity_rz / intensity_max,
            extent=extent,
            origin="lower",
            aspect="auto",
            cmap="inferno",
            vmin=0,
            vmax=1,
        )
        colorbar_label = r"归一化光强  $I/I_{\mathrm{max}}$"
        scale_title = "线性标度"
    else:
        image = ax.imshow(
            10 * np.log10(np.maximum(intensity_rz, 1e-30) / intensity_max),
            extent=extent,
            origin="lower",
            aspect="auto",
            cmap="inferno",
            vmin=DB_FLOOR,
            vmax=0,
        )
        colorbar_label = r"归一化光强  $10\lg(I/I_{\mathrm{max}})$（dB）"
        scale_title = "对数标度"

    ax.axvline(
        predicted_focus_mm,
        color="cyan",
        linestyle="--",
        linewidth=1,
        label=f"理论预测焦距：{predicted_focus_mm:.1f} mm",
    )
    ax.axvline(
        numerical_focus_mm,
        color="lime",
        linestyle=":",
        linewidth=1.2,
        label=f"数值焦点位置：{numerical_focus_mm:.1f} mm",
    )
    ax.legend(loc="upper right", prop=font, fontsize=8)
    ax.set_xlabel("轴向距离 z（mm）", fontproperties=font)
    ax.set_ylabel("径向坐标 r（mm）", fontproperties=font)

    view_title = "全视场" if kind == "full" else "焦区放大"
    ax.set_title(
        f"{case['case_id']} 经典菲涅尔波带片 r-z 面光强分布（{view_title}，{scale_title}）\n"
        f"设计波长 λd={case['lambda_d_nm']:g} nm，设计焦距 fd={case['f_d_mm']:g} mm，"
        f"照明波长 λi={case['lambda_i_nm']:g} nm",
        fontproperties=font,
        fontsize=12,
    )
    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label(colorbar_label, fontproperties=font)
    fig.tight_layout()

    fixed = "_fixed" if kind == "zoom" else ""
    output = cdir / "figures" / f"{case['case_id']}_rz_{kind}_{scale}{fixed}_zh.png"
    fig.savefig(output, dpi=140)
    plt.close(fig)
    print(output)
    return output


def main():
    parser = argparse.ArgumentParser(description="生成中文 r-z 面光强分布图")
    parser.add_argument("case_id", nargs="?", default="C01")
    parser.add_argument("--kind", choices=("full", "zoom", "all"), default="all")
    parser.add_argument("--scale", choices=("linear", "log", "all"), default="log")
    args = parser.parse_args()

    cases = {case["case_id"]: case for case in load_cases()}
    if args.case_id not in cases:
        raise SystemExit(f"未知案例：{args.case_id}")

    kinds = ("full", "zoom") if args.kind == "all" else (args.kind,)
    scales = ("linear", "log") if args.scale == "all" else (args.scale,)
    for kind in kinds:
        for scale in scales:
            draw(cases[args.case_id], kind, scale)


if __name__ == "__main__":
    main()
