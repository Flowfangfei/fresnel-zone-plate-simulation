"""绘制固定632.8 nm入射下物距倒数与像距倒数的线性关系。"""

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT
from localize_xz_figure import chinese_font


DEFAULT_INPUT = (
    ROOT
    / "object_image_sweeps"
    / "OIS01_ld632.8_fd200"
    / "derived"
    / "OIS01_object_distance_image_metrics.csv"
)
DEFAULT_OUTPUT = (
    ROOT
    / "object_image_sweeps"
    / "OIS01_ld632.8_fd200"
    / "figures"
    / "OIS01_reciprocal_object_image_relation.png"
)
DEFAULT_STATISTICS = (
    ROOT
    / "object_image_sweeps"
    / "OIS01_ld632.8_fd200"
    / "derived"
    / "OIS01_reciprocal_object_image_statistics.json"
)


def load_data(path):
    """读取固定设计波长入射的逐物距像距结果。"""
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {
        "object_distance_mm",
        "formula_image_distance_mm",
        "simulated_image_distance_mm",
    }
    if not rows or not required.issubset(rows[0]):
        missing = sorted(required.difference(rows[0] if rows else []))
        raise ValueError(f"CSV缺少必要字段：{missing}")

    object_distance_mm = np.array(
        [float(row["object_distance_mm"]) for row in rows], dtype=float
    )
    formula_image_distance_mm = np.array(
        [float(row["formula_image_distance_mm"]) for row in rows], dtype=float
    )
    simulated_image_distance_mm = np.array(
        [float(row["simulated_image_distance_mm"]) for row in rows], dtype=float
    )
    values = np.column_stack(
        [object_distance_mm, formula_image_distance_mm, simulated_image_distance_mm]
    )
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("物距和像距必须全部为正的有限数值")
    if np.unique(object_distance_mm).size != object_distance_mm.size:
        raise ValueError("物距数据存在重复值")
    return object_distance_mm, formula_image_distance_mm, simulated_image_distance_mm


def linear_fit(x, y):
    """对y=intercept+slope*x做普通最小二乘，并返回95%区间。"""
    design = np.column_stack([np.ones_like(x), x])
    coefficients, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    fitted = design @ coefficients
    residual = y - fitted
    sample_count = y.size
    degrees_of_freedom = sample_count - design.shape[1]
    sum_squared_error = float(np.sum(residual**2))
    mean_squared_error = sum_squared_error / degrees_of_freedom
    covariance = mean_squared_error * np.linalg.inv(design.T @ design)
    standard_error = np.sqrt(np.diag(covariance))
    critical = float(t.ppf(0.975, degrees_of_freedom))
    confidence_interval = np.column_stack(
        [coefficients - critical * standard_error, coefficients + critical * standard_error]
    )
    total_sum_squares = float(np.sum((y - np.mean(y)) ** 2))
    r_squared = 1.0 - sum_squared_error / total_sum_squares
    return {
        "intercept": float(coefficients[0]),
        "slope": float(coefficients[1]),
        "intercept_standard_error": float(standard_error[0]),
        "slope_standard_error": float(standard_error[1]),
        "intercept_ci95": confidence_interval[0].tolist(),
        "slope_ci95": confidence_interval[1].tolist(),
        "r_squared": float(r_squared),
        "fitted": fitted,
        "residual": residual,
    }


def draw(input_path, output_path, statistics_path):
    u_mm, formula_v_mm, simulated_v_mm = load_data(input_path)

    # 1000/mm等于m^-1；采用m^-1后理论截距1/f=5 m^-1，坐标数值更直观。
    inverse_u_m = 1000.0 / u_mm
    inverse_formula_v_m = 1000.0 / formula_v_mm
    inverse_simulated_v_m = 1000.0 / simulated_v_mm
    fit = linear_fit(inverse_u_m, inverse_simulated_v_m)

    order = np.argsort(inverse_u_m)
    x = inverse_u_m[order]
    y = inverse_simulated_v_m[order]
    y_formula = inverse_formula_v_m[order]
    y_fit = fit["intercept"] + fit["slope"] * x

    font = chinese_font()
    plt.rcParams["axes.unicode_minus"] = False
    fig, axis = plt.subplots(figsize=(8.6, 8.0))
    axis.plot(
        x,
        y_formula,
        color="#222222",
        linestyle="--",
        linewidth=2.0,
        label=r"理论直线：$1/v=5-1/u$",
        zorder=1,
    )
    axis.plot(
        x,
        y_fit,
        color="#d62728",
        linewidth=1.8,
        label="数值结果线性拟合",
        zorder=2,
    )
    axis.scatter(
        x,
        y,
        s=34,
        color="#1f77b4",
        edgecolor="white",
        linewidth=0.55,
        label="衍射模拟像距",
        zorder=3,
    )

    annotation = (
        r"拟合：$1/v="
        f"{fit['intercept']:.6f}"
        f"{fit['slope']:+.6f}"
        r"(1/u)$"
        "\n"
        f"$R^2={fit['r_squared']:.9f}$"
        "\n"
        rf"$f_{{\mathrm{{fit}}}}={1000.0 / fit['intercept']:.3f}\ \mathrm{{mm}}$"
    )
    axis.text(
        0.04,
        0.05,
        annotation,
        transform=axis.transAxes,
        va="bottom",
        ha="left",
        fontsize=12,
        fontproperties=font,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.88, "edgecolor": "0.75"},
    )
    axis.set_xlabel(r"物距倒数 $1/u$（$\mathrm{m}^{-1}$）", fontproperties=font, fontsize=14)
    axis.set_ylabel(r"像距倒数 $1/v$（$\mathrm{m}^{-1}$）", fontproperties=font, fontsize=14)
    axis.set_title(
        "固定632.8 nm入射下的物距—像距倒数关系",
        fontproperties=font,
        fontsize=17,
        pad=14,
    )
    axis.grid(True, alpha=0.22)
    axis.legend(prop=font, fontsize=11, frameon=False, loc="upper right")
    axis.set_aspect("equal", adjustable="box")
    axis.margins(x=0.045, y=0.045)
    for label in axis.get_xticklabels() + axis.get_yticklabels():
        label.set_fontproperties(font)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    statistics_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=240, bbox_inches="tight")
    svg_path = output_path.with_suffix(".svg")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)

    theory_residual = inverse_simulated_v_m - inverse_formula_v_m
    statistics = {
        "schema": "fzp-reciprocal-object-image-fit/v1",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "source": str(input_path),
        "illumination_wavelength_nm": 632.8,
        "design_wavelength_nm": 632.8,
        "design_focal_length_mm": 200.0,
        "sample_count": int(u_mm.size),
        "object_distance_range_mm": [float(u_mm.min()), float(u_mm.max())],
        "simulated_image_distance_range_mm": [
            float(simulated_v_mm.min()),
            float(simulated_v_mm.max()),
        ],
        "axis_units": "m^-1",
        "theory": {"intercept_m_inverse": 5.0, "slope": -1.0},
        "fit": {
            key: value
            for key, value in fit.items()
            if key not in {"fitted", "residual"}
        },
        "fitted_focal_length_mm": float(1000.0 / fit["intercept"]),
        "slope_relative_difference_pct": float(
            (fit["slope"] - (-1.0)) / (-1.0) * 100.0
        ),
        "intercept_relative_difference_pct": float(
            (fit["intercept"] - 5.0) / 5.0 * 100.0
        ),
        "theory_reciprocal_residual_rmse_m_inverse": float(
            np.sqrt(np.mean(theory_residual**2))
        ),
        "theory_reciprocal_residual_max_abs_m_inverse": float(
            np.max(np.abs(theory_residual))
        ),
        "outputs": {"png": str(output_path), "svg": str(svg_path)},
    }
    with statistics_path.open("w", encoding="utf-8") as handle:
        json.dump(statistics, handle, ensure_ascii=False, indent=2)
    return statistics


def main():
    parser = argparse.ArgumentParser(description="绘制OIS01物距—像距倒数线性关系")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--statistics", type=Path, default=DEFAULT_STATISTICS)
    args = parser.parse_args()
    result = draw(
        args.input.resolve(), args.output.resolve(), args.statistics.resolve()
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
