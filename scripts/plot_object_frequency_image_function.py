"""把 OIS01 物距—频率—像距全因子数据绘制成二元函数图像。"""

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT
from localize_xz_figure import chinese_font


DEFAULT_INPUT = (
    ROOT
    / "object_image_sweeps"
    / "OIS01_ld632.8_fd200"
    / "derived"
    / "OIS01_object_frequency_image_distances.csv"
)
DEFAULT_OUTPUT = (
    ROOT
    / "object_image_sweeps"
    / "OIS01_ld632.8_fd200"
    / "figures"
    / "OIS01_object_frequency_image_function.png"
)


def load_grid(path):
    """读取全因子 CSV，并重建以物距和频率为坐标的规则网格。"""
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {
        "object_distance_mm",
        "frequency_thz",
        "wavelength_nm",
        "simulated_image_distance_mm",
    }
    if not rows or not required.issubset(rows[0]):
        missing = sorted(required.difference(rows[0] if rows else []))
        raise ValueError(f"CSV 缺少必要字段：{missing}")

    object_distances = np.array(
        sorted({float(row["object_distance_mm"]) for row in rows}), dtype=float
    )
    frequencies = np.array(
        sorted({float(row["frequency_thz"]) for row in rows}), dtype=float
    )
    if len(rows) != object_distances.size * frequencies.size:
        raise ValueError("CSV 不是完整的物距×频率全因子网格")

    u_index = {value: index for index, value in enumerate(object_distances)}
    nu_index = {value: index for index, value in enumerate(frequencies)}
    image_distance = np.full((object_distances.size, frequencies.size), np.nan)
    wavelength = np.full(frequencies.size, np.nan)
    for row in rows:
        u = float(row["object_distance_mm"])
        nu = float(row["frequency_thz"])
        i = u_index[u]
        j = nu_index[nu]
        if np.isfinite(image_distance[i, j]):
            raise ValueError(f"发现重复网格点：u={u}, nu={nu}")
        image_distance[i, j] = float(row["simulated_image_distance_mm"])
        wavelength[j] = float(row["wavelength_nm"])

    if not np.isfinite(image_distance).all() or not np.isfinite(wavelength).all():
        raise ValueError("网格中存在缺失或非有限数值")
    return object_distances, frequencies, wavelength, image_distance


def draw(input_path, output_path):
    u, nu, wavelength, v = load_grid(input_path)
    frequency_grid, object_grid = np.meshgrid(nu, u)
    font = chinese_font()
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(14.5, 7.2))
    grid = fig.add_gridspec(1, 2, width_ratios=(1.15, 1.0))

    surface_axis = fig.add_subplot(grid[0, 0], projection="3d")
    surface = surface_axis.plot_surface(
        object_grid,
        frequency_grid,
        v,
        cmap="viridis",
        rstride=1,
        cstride=1,
        linewidth=0.15,
        antialiased=True,
        alpha=0.96,
    )
    base = float(v.min() - 0.08 * np.ptp(v))
    surface_axis.contour(
        object_grid,
        frequency_grid,
        v,
        levels=12,
        zdir="z",
        offset=base,
        cmap="viridis",
        linewidths=0.8,
    )
    surface_axis.set_zlim(base, float(v.max() * 1.025))
    surface_axis.set_xlabel("物距 u（mm）", fontproperties=font, labelpad=9)
    surface_axis.set_ylabel("入射频率 ν（THz）", fontproperties=font, labelpad=9)
    surface_axis.set_zlabel("数值像距 v（mm）", fontproperties=font, labelpad=9)
    surface_axis.set_title("二元函数曲面", fontproperties=font, pad=14)
    surface_axis.view_init(elev=27, azim=-132)
    surface_axis.grid(True, alpha=0.25)
    colorbar = fig.colorbar(surface, ax=surface_axis, shrink=0.64, pad=0.08)
    colorbar.set_label("数值像距 v（mm）", fontproperties=font)

    slice_axis = fig.add_subplot(grid[0, 1])
    selected = np.unique(
        np.rint(np.linspace(0, nu.size - 1, 5)).astype(int)
    )
    colors = plt.get_cmap("viridis")(np.linspace(0.08, 0.92, selected.size))
    for color, index in zip(colors, selected):
        label = f"{nu[index]:.1f} THz（{wavelength[index]:.1f} nm）"
        slice_axis.plot(
            u,
            v[:, index],
            color=color,
            linewidth=2.0,
            marker="o",
            markersize=3.2,
            markevery=4,
            label=label,
        )
    slice_axis.set_xlabel("物距 u（mm）", fontproperties=font)
    slice_axis.set_ylabel("数值像距 v（mm）", fontproperties=font)
    slice_axis.set_title("固定频率下的 v(u) 曲线", fontproperties=font)
    slice_axis.grid(True, alpha=0.25)
    slice_axis.legend(prop=font, fontsize=9, frameon=False)

    for axis in (surface_axis, slice_axis):
        for label in axis.get_xticklabels() + axis.get_yticklabels():
            label.set_fontproperties(font)
    for label in surface_axis.get_zticklabels():
        label.set_fontproperties(font)

    fig.suptitle(
        "物距—频率—像距函数图像（衍射模拟，48×48 全因子网格）",
        fontproperties=font,
        fontsize=18,
    )
    fig.subplots_adjust(left=0.03, right=0.985, bottom=0.10, top=0.88, wspace=0.18)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    svg_path = output_path.with_suffix(".svg")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)
    return {
        "input": str(input_path),
        "png": str(output_path),
        "svg": str(svg_path),
        "grid_shape": [int(u.size), int(nu.size)],
        "object_distance_range_mm": [float(u.min()), float(u.max())],
        "frequency_range_thz": [float(nu.min()), float(nu.max())],
        "simulated_image_distance_range_mm": [float(v.min()), float(v.max())],
    }


def main():
    parser = argparse.ArgumentParser(description="绘制OIS01物距—频率—像距二元函数图像")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    print(json.dumps(draw(args.input.resolve(), args.output.resolve()), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
