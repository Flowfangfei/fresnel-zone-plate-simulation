"""有限物距下菲涅尔波带片的 r-z 动图与物距-频率像距统计验证。

默认研究 632.8 nm、200 mm、60 带的二值振幅型菲涅尔波带片。固定设计波长
时生成随物距变化的 r-z 光强动图；随后对物距与入射频率的全因子网格逐点用
轴上菲涅尔衍射积分寻找主像位置，并在倒数变量中检验二元成像关系。
"""
import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy.special import j0
from scipy.stats import t as student_t

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, load_global_config
from fix_display_and_video import wavelength_to_rgb
from localize_xz_figure import chinese_font
from zoneplate import transmittance_radial, zone_radii


C_NM_THz = 299792.458
DB_FLOOR = -40.0
STUDY_ID = "OIS01"


def parabola_vertex(x, y, index):
    """以峰值及相邻两点做抛物线细化。"""
    if index <= 0 or index >= len(y) - 1:
        return float(x[index]), float(y[index])
    coefficients = np.polyfit(x[index - 1:index + 2], y[index - 1:index + 2], 2)
    a, b, c = coefficients
    if a >= 0:
        return float(x[index]), float(y[index])
    vertex = -b / (2.0 * a)
    if vertex < x[index - 1] or vertex > x[index + 1]:
        return float(x[index]), float(y[index])
    return float(vertex), float(a * vertex * vertex + b * vertex + c)


def open_annulus_radii_squared(edges):
    boundaries = np.concatenate([[0.0], np.asarray(edges, dtype=float) ** 2])
    zone_number = np.arange(1, len(boundaries))
    opened = zone_number % 2 == 1
    return boundaries[:-1][opened], boundaries[1:][opened]


def finite_object_on_axis(edges, z_mm, wavelength_mm, object_distance_mm):
    """有限物距球面波照明下的轴上菲涅尔场（省略全局纯相位）。

    入射球面波在近轴条件下带来 exp[i*pi*r^2/(lambda*u)]，传播到 z 又带来
    exp[i*pi*r^2/(lambda*z)]。分带常数透过率使每个开环带仍可解析积分。
    """
    z = np.atleast_1d(np.asarray(z_mm, dtype=float))
    u = float(object_distance_mm)
    ra2, rb2 = open_annulus_radii_squared(edges)
    alpha = (np.pi / wavelength_mm) * (1.0 / u + 1.0 / z[:, None])
    annulus_sum = np.sum(
        np.exp(1j * alpha * rb2[None, :])
        - np.exp(1j * alpha * ra2[None, :]),
        axis=1,
    )
    return -(u / (u + z)) * annulus_sum


def effective_focal_length_mm(design_wavelength_nm, design_focus_mm, wavelength_nm):
    return design_focus_mm * design_wavelength_nm / wavelength_nm


def formula_image_distance_mm(object_distance_mm, effective_focus_mm):
    inverse_image = 1.0 / effective_focus_mm - 1.0 / object_distance_mm
    if np.any(inverse_image <= 0):
        raise ValueError("当前参数中存在物距不大于有效焦距的组合，不能形成正实像。")
    return 1.0 / inverse_image


def simulated_image_distance(edges, wavelength_mm, object_distance_mm, predicted_mm, samples):
    z = np.linspace(0.90 * predicted_mm, 1.10 * predicted_mm, samples)
    intensity = np.abs(
        finite_object_on_axis(edges, z, wavelength_mm, object_distance_mm)
    ) ** 2
    index = int(np.argmax(intensity))
    image_distance, peak = parabola_vertex(z, intensity, index)
    if index in (0, len(z) - 1):
        raise RuntimeError(
            f"像距峰值落在搜索边界：u={object_distance_mm}, prediction={predicted_mm}"
        )
    return image_distance, peak


def red_colormap(wavelength_nm):
    rgb = np.asarray(wavelength_to_rgb(wavelength_nm), dtype=float)
    return LinearSegmentedColormap.from_list(
        "design_red",
        [(0.0, (0.0, 0.0, 0.0)), (0.68, tuple(0.55 * rgb)), (1.0, tuple(rgb))],
    )


def compute_object_rz_sweep(args, output_dir, edges, n_zones):
    object_distance_mm = np.linspace(args.object_min_mm, args.object_max_mm, args.frames)
    wavelength_nm = args.design_wavelength_nm
    wavelength_mm = wavelength_nm * 1e-6
    effective_focus = effective_focal_length_mm(
        args.design_wavelength_nm, args.design_focus_mm, wavelength_nm
    )
    predicted_image_mm = formula_image_distance_mm(object_distance_mm, effective_focus)
    simulated_image_mm = np.empty_like(object_distance_mm)

    aperture_radius = float(edges[-1])
    aperture_r = np.linspace(0.0, aperture_radius, args.aperture_samples)
    dr = aperture_r[1] - aperture_r[0]
    weights = aperture_r * dr
    weights[[0, -1]] *= 0.5
    transmittance = transmittance_radial(
        aperture_r,
        args.design_wavelength_nm,
        args.design_focus_mm,
        n_zones,
        formula="exact",
        first_zone="open",
    )

    z_mm = np.linspace(args.z_min_mm, args.z_max_mm, args.z_samples)
    signed_r_mm = np.linspace(-args.r_max_mm, args.r_max_mm, args.r_samples)
    abs_r = np.abs(signed_r_mm)
    q_max = 1.03 * args.r_max_mm / (wavelength_mm * args.z_min_mm)
    q_per_mm = np.linspace(0.0, q_max, args.q_samples)
    hankel_matrix = (
        j0(2.0 * np.pi * q_per_mm[:, None] * aperture_r[None, :])
        * weights[None, :]
    ).astype(np.float32)

    propagation_phase = np.exp(
        1j * np.pi * aperture_r[:, None] ** 2 / (wavelength_mm * z_mm[None, :])
    ).astype(np.complex64)
    intensity_db = np.empty(
        (args.frames, args.r_samples, args.z_samples), dtype=np.float32
    )
    axial_curve_rel_l2 = np.empty(args.frames, dtype=float)

    for frame, (u, prediction) in enumerate(zip(object_distance_mm, predicted_image_mm)):
        illumination_phase = np.exp(
            1j * np.pi * aperture_r ** 2 / (wavelength_mm * u)
        ).astype(np.complex64)
        aperture_field = (
            transmittance[:, None] * illumination_phase[:, None] * propagation_phase
        ).astype(np.complex64)
        transformed = hankel_matrix @ aperture_field

        field = np.empty((args.r_samples, args.z_samples), dtype=np.complex64)
        for z_index, z_value in enumerate(z_mm):
            query_q = abs_r / (wavelength_mm * z_value)
            radial_integral = np.interp(query_q, q_per_mm, transformed[:, z_index])
            field[:, z_index] = (
                2.0 * np.pi / (wavelength_mm * z_value)
            ) * radial_integral

        intensity = np.abs(field) ** 2
        intensity_db[frame] = np.clip(
            10.0 * np.log10(np.maximum(intensity, 1e-30) / intensity.max()),
            DB_FLOOR,
            0.0,
        ).astype(np.float32)

        simulated_image_mm[frame], _ = simulated_image_distance(
            edges, wavelength_mm, u, prediction, args.focus_samples
        )
        quadrature_axis = np.abs(
            (2.0 * np.pi / (wavelength_mm * z_mm)) * transformed[0]
        ) ** 2
        exact_axis = np.abs(finite_object_on_axis(edges, z_mm, wavelength_mm, u)) ** 2
        quadrature_axis /= quadrature_axis.max()
        exact_axis /= exact_axis.max()
        axial_curve_rel_l2[frame] = float(
            np.linalg.norm(quadrature_axis - exact_axis) / np.linalg.norm(exact_axis)
        )

        if frame == 0 or (frame + 1) % 8 == 0 or frame + 1 == args.frames:
            print(
                f"r-z 计算 {frame + 1:02d}/{args.frames}: "
                f"物距 {u:.2f} mm，数值像距 {simulated_image_mm[frame]:.3f} mm",
                flush=True,
            )

    derived = output_dir / "derived"
    derived.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        derived / f"{STUDY_ID}_rz_object_distance_sweep.npz",
        object_distance_mm=object_distance_mm,
        z_mm=z_mm,
        r_mm=signed_r_mm,
        intensity_db=intensity_db,
        predicted_image_distance_mm=predicted_image_mm,
        simulated_image_distance_mm=simulated_image_mm,
        axial_curve_rel_l2=axial_curve_rel_l2,
    )
    with open(
        derived / f"{STUDY_ID}_object_distance_image_metrics.csv",
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "frame",
                "object_distance_mm",
                "formula_image_distance_mm",
                "simulated_image_distance_mm",
                "simulation_minus_formula_mm",
                "relative_error_pct",
                "axial_curve_rel_l2",
            ]
        )
        for index in range(args.frames):
            residual = simulated_image_mm[index] - predicted_image_mm[index]
            writer.writerow(
                [
                    index,
                    object_distance_mm[index],
                    predicted_image_mm[index],
                    simulated_image_mm[index],
                    residual,
                    100.0 * residual / predicted_image_mm[index],
                    axial_curve_rel_l2[index],
                ]
            )
    return {
        "object_distance_mm": object_distance_mm,
        "z_mm": z_mm,
        "r_mm": signed_r_mm,
        "intensity_db": intensity_db,
        "predicted_image_mm": predicted_image_mm,
        "simulated_image_mm": simulated_image_mm,
        "axial_curve_rel_l2": axial_curve_rel_l2,
    }


def compute_factorial_study(args, output_dir, edges):
    object_distance_mm = np.linspace(args.object_min_mm, args.object_max_mm, args.frames)
    frequency_thz = np.linspace(args.frequency_min_thz, args.frequency_max_thz, args.frames)
    wavelength_nm = C_NM_THz / frequency_thz
    effective_focus_mm = effective_focal_length_mm(
        args.design_wavelength_nm, args.design_focus_mm, wavelength_nm
    )

    simulated = np.empty((len(object_distance_mm), len(frequency_thz)), dtype=float)
    predicted = np.empty_like(simulated)
    peak_intensity = np.empty_like(simulated)
    rows = []
    total = simulated.size
    count = 0
    for i, u in enumerate(object_distance_mm):
        predicted[i] = formula_image_distance_mm(u, effective_focus_mm)
        for j, (frequency, wavelength) in enumerate(zip(frequency_thz, wavelength_nm)):
            simulated[i, j], peak_intensity[i, j] = simulated_image_distance(
                edges,
                wavelength * 1e-6,
                u,
                predicted[i, j],
                args.focus_samples,
            )
            residual = simulated[i, j] - predicted[i, j]
            rows.append(
                [
                    i,
                    j,
                    u,
                    frequency,
                    wavelength,
                    effective_focus_mm[j],
                    predicted[i, j],
                    simulated[i, j],
                    residual,
                    100.0 * residual / predicted[i, j],
                    peak_intensity[i, j],
                ]
            )
            count += 1
        if i == 0 or (i + 1) % 8 == 0 or i + 1 == len(object_distance_mm):
            print(f"全因子像距 {count:04d}/{total}", flush=True)

    derived = output_dir / "derived"
    derived.mkdir(parents=True, exist_ok=True)
    csv_path = derived / f"{STUDY_ID}_object_frequency_image_distances.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "object_index",
                "frequency_index",
                "object_distance_mm",
                "frequency_thz",
                "wavelength_nm",
                "effective_focal_length_mm",
                "formula_image_distance_mm",
                "simulated_image_distance_mm",
                "simulation_minus_formula_mm",
                "relative_error_pct",
                "peak_intensity_arb",
            ]
        )
        writer.writerows(rows)
    np.savez_compressed(
        derived / f"{STUDY_ID}_object_frequency_image_distances.npz",
        object_distance_mm=object_distance_mm,
        frequency_thz=frequency_thz,
        wavelength_nm=wavelength_nm,
        effective_focal_length_mm=effective_focus_mm,
        formula_image_distance_mm=predicted,
        simulated_image_distance_mm=simulated,
        peak_intensity_arb=peak_intensity,
    )
    return {
        "object_distance_mm": object_distance_mm,
        "frequency_thz": frequency_thz,
        "wavelength_nm": wavelength_nm,
        "effective_focus_mm": effective_focus_mm,
        "predicted": predicted,
        "simulated": simulated,
        "csv_path": csv_path,
    }


def bivariate_regression(data, args, output_dir):
    u_grid, frequency_grid = np.meshgrid(
        data["object_distance_mm"], data["frequency_thz"], indexing="ij"
    )
    y = (1.0 / data["simulated"]).ravel()
    inverse_u = (1.0 / u_grid).ravel()
    inverse_frequency = (1.0 / frequency_grid).ravel()
    x = np.column_stack([np.ones_like(y), inverse_u, inverse_frequency])
    beta, _, _, _ = np.linalg.lstsq(x, y, rcond=None)
    fitted = x @ beta
    residual = y - fitted
    n, p = x.shape
    dof = n - p
    sse = float(residual @ residual)
    sigma2 = sse / dof
    covariance = sigma2 * np.linalg.inv(x.T @ x)
    standard_error = np.sqrt(np.diag(covariance))
    t_critical = float(student_t.ppf(0.975, dof))
    ci_low = beta - t_critical * standard_error
    ci_high = beta + t_critical * standard_error
    sst = float(np.sum((y - y.mean()) ** 2))
    r_squared = 1.0 - sse / sst
    adjusted_r_squared = 1.0 - (1.0 - r_squared) * (n - 1) / dof

    theoretical_frequency_coefficient = (
        C_NM_THz / (args.design_focus_mm * args.design_wavelength_nm)
    )
    theory = np.array([0.0, -1.0, theoretical_frequency_coefficient])
    object_coefficient_ci_relative_pct = np.sort(
        100.0 * (np.array([ci_low[1], ci_high[1]]) / theory[1] - 1.0)
    )
    frequency_coefficient_ci_relative_pct = np.sort(
        100.0 * (np.array([ci_low[2], ci_high[2]]) / theory[2] - 1.0)
    )
    formula_residual_mm = data["simulated"] - data["predicted"]
    relative_formula_residual = formula_residual_mm / data["predicted"]

    statistics = {
        "schema": "fzp-object-frequency-bivariate-validation/v1",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "response": "1 / simulated_image_distance_mm",
        "predictors": ["1", "1 / object_distance_mm", "1 / frequency_thz"],
        "fitted_equation": "1/v = beta0 + beta_u/u + beta_nu/nu",
        "theoretical_equation": "1/v = -1/u + [c/(f_d*lambda_d)]/nu",
        "sample_count": n,
        "degrees_of_freedom": dof,
        "coefficients": {
            "intercept_per_mm": {
                "estimate": float(beta[0]),
                "theory": float(theory[0]),
                "standard_error": float(standard_error[0]),
                "ci95": [float(ci_low[0]), float(ci_high[0])],
            },
            "inverse_object_distance": {
                "estimate": float(beta[1]),
                "theory": float(theory[1]),
                "relative_difference_pct": float(100.0 * (beta[1] / theory[1] - 1.0)),
                "standard_error": float(standard_error[1]),
                "ci95": [float(ci_low[1]), float(ci_high[1])],
            },
            "inverse_frequency_thz_per_mm": {
                "estimate": float(beta[2]),
                "theory": float(theory[2]),
                "relative_difference_pct": float(100.0 * (beta[2] / theory[2] - 1.0)),
                "standard_error": float(standard_error[2]),
                "ci95": [float(ci_low[2]), float(ci_high[2])],
            },
        },
        "fit_metrics_reciprocal_space": {
            "r_squared": float(r_squared),
            "adjusted_r_squared": float(adjusted_r_squared),
            "rmse_per_mm": float(np.sqrt(np.mean(residual ** 2))),
        },
        "formula_error_image_space": {
            "mean_mm": float(formula_residual_mm.mean()),
            "rmse_mm": float(np.sqrt(np.mean(formula_residual_mm ** 2))),
            "median_abs_mm": float(np.median(np.abs(formula_residual_mm))),
            "max_abs_mm": float(np.max(np.abs(formula_residual_mm))),
            "mean_relative_pct": float(100.0 * relative_formula_residual.mean()),
            "rmse_relative_pct": float(
                100.0 * np.sqrt(np.mean(relative_formula_residual ** 2))
            ),
            "max_abs_relative_pct": float(
                100.0 * np.max(np.abs(relative_formula_residual))
            ),
        },
        "engineering_equivalence_check": {
            "coefficient_relative_margin_pct": 1.0,
            "inverse_object_distance_ci95_relative_difference_pct": [
                float(object_coefficient_ci_relative_pct[0]),
                float(object_coefficient_ci_relative_pct[1]),
            ],
            "inverse_frequency_ci95_relative_difference_pct": [
                float(frequency_coefficient_ci_relative_pct[0]),
                float(frequency_coefficient_ci_relative_pct[1]),
            ],
            "passed": bool(
                np.max(np.abs(object_coefficient_ci_relative_pct)) < 1.0
                and np.max(np.abs(frequency_coefficient_ci_relative_pct)) < 1.0
            ),
            "note": "1% 为本研究采用的工程等效带，不是随机实验显著性阈值。",
        },
        "interpretation_note": (
            "样本是确定性衍射模拟网格；标准误与95%区间用于量化网格内拟合稳定性，"
            "不代表独立随机实验的不确定度。"
        ),
    }
    stats_path = output_dir / "derived" / f"{STUDY_ID}_bivariate_statistics.json"
    with open(stats_path, "w", encoding="utf-8") as file:
        json.dump(statistics, file, ensure_ascii=False, indent=2)
    return statistics, beta, np.column_stack([ci_low, ci_high])


def render_rz_keyframes(data, args, output_dir, font):
    indices = [0, len(data["object_distance_mm"]) // 2, len(data["object_distance_mm"]) - 1]
    fig, axes = plt.subplots(
        1, 3, figsize=(15, 4.8), sharex=True, sharey=True, layout="constrained"
    )
    image = None
    for axis, index in zip(axes, indices):
        image = axis.imshow(
            data["intensity_db"][index],
            extent=[args.z_min_mm, args.z_max_mm, -args.r_max_mm, args.r_max_mm],
            origin="lower",
            aspect="auto",
            cmap=red_colormap(args.design_wavelength_nm),
            vmin=DB_FLOOR,
            vmax=0.0,
        )
        axis.axvline(
            data["simulated_image_mm"][index], color="cyan", linestyle="--", linewidth=1
        )
        axis.set_title(
            f"物距 {data['object_distance_mm'][index]:.1f} mm\n"
            f"数值像距 {data['simulated_image_mm'][index]:.2f} mm",
            fontproperties=font,
            fontsize=11,
        )
        axis.set_xlabel("轴向距离 z（mm）", fontproperties=font)
    axes[0].set_ylabel("径向坐标 r（mm）", fontproperties=font)
    fig.suptitle(
        "红光设计菲涅尔波带片的 r-z 面光强随物距变化",
        fontproperties=font,
        fontsize=14,
    )
    colorbar = fig.colorbar(image, ax=axes, fraction=0.025, pad=0.02, shrink=0.92)
    colorbar.set_label(
        r"归一化光强  $10\lg(I/I_{\mathrm{max}})$（dB）", fontproperties=font
    )
    figures = output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    path = figures / f"{STUDY_ID}_rz_object_distance_keyframes.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def render_rz_animation(data, args, output_dir, font):
    animation = output_dir / "animation"
    animation.mkdir(parents=True, exist_ok=True)
    mp4_path = animation / f"{STUDY_ID}_rz_object_distance_sweep_mono_wl.mp4"
    gif_path = animation / f"{STUDY_ID}_rz_object_distance_sweep_mono_wl_preview.gif"

    fig, axis = plt.subplots(figsize=(10.8, 6.2), dpi=120)
    image = axis.imshow(
        data["intensity_db"][0],
        extent=[args.z_min_mm, args.z_max_mm, -args.r_max_mm, args.r_max_mm],
        origin="lower",
        aspect="auto",
        cmap=red_colormap(args.design_wavelength_nm),
        vmin=DB_FLOOR,
        vmax=0.0,
    )
    image_line = axis.axvline(
        data["simulated_image_mm"][0],
        color="cyan",
        linestyle="--",
        linewidth=1.2,
        label="数值主像面",
    )
    axis.legend(loc="upper right", prop=font, fontsize=9)
    axis.set_xlabel("轴向距离 z（mm）", fontproperties=font)
    axis.set_ylabel("径向坐标 r（mm）", fontproperties=font)
    title = axis.set_title(
        "红光设计菲涅尔波带片 r-z 面光强随物距变化\n"
        f"设计波长 {args.design_wavelength_nm:g} nm，设计焦距 "
        f"{args.design_focus_mm:g} mm｜物距 {data['object_distance_mm'][0]:.2f} mm｜"
        f"公式像距 {data['predicted_image_mm'][0]:.2f} mm，"
        f"数值像距 {data['simulated_image_mm'][0]:.2f} mm",
        fontproperties=font,
        fontsize=11,
    )
    colorbar = fig.colorbar(image, ax=axis)
    colorbar.set_label(
        r"归一化光强  $10\lg(I/I_{\mathrm{max}})$（dB）", fontproperties=font
    )
    fig.tight_layout(pad=1.2)

    forward = list(range(len(data["object_distance_mm"])))
    sequence = forward + forward[-2:0:-1]
    gif_frames = []
    with imageio.get_writer(
        mp4_path,
        fps=args.fps,
        codec="libx264",
        quality=8,
        macro_block_size=2,
    ) as writer:
        for sequence_index, frame in enumerate(sequence):
            u = data["object_distance_mm"][frame]
            predicted = data["predicted_image_mm"][frame]
            simulated = data["simulated_image_mm"][frame]
            image.set_data(data["intensity_db"][frame])
            image_line.set_xdata([simulated, simulated])
            title.set_text(
                "红光设计菲涅尔波带片 r-z 面光强随物距变化\n"
                f"设计波长 {args.design_wavelength_nm:g} nm，设计焦距 "
                f"{args.design_focus_mm:g} mm｜物距 {u:.2f} mm｜"
                f"公式像距 {predicted:.2f} mm，数值像距 {simulated:.2f} mm"
            )
            fig.canvas.draw()
            frame_rgb = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
            writer.append_data(frame_rgb)
            if sequence_index % 2 == 0:
                gif_frames.append(frame_rgb[::2, ::2])
    imageio.mimsave(gif_path, gif_frames, duration=2.0 / args.fps, loop=0)
    plt.close(fig)
    return mp4_path, gif_path


def render_statistical_figures(data, statistics, beta, ci, args, output_dir, font):
    figures = output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    extent = [
        data["frequency_thz"][0],
        data["frequency_thz"][-1],
        data["object_distance_mm"][0],
        data["object_distance_mm"][-1],
    ]
    residual = data["simulated"] - data["predicted"]

    fig, axes = plt.subplots(2, 2, figsize=(13, 10), layout="constrained")
    image0 = axes[0, 0].imshow(
        data["simulated"], extent=extent, origin="lower", aspect="auto", cmap="viridis"
    )
    axes[0, 0].set_title("衍射模拟得到的像距", fontproperties=font)
    axes[0, 0].set_ylabel("物距 u（mm）", fontproperties=font)
    cb0 = fig.colorbar(image0, ax=axes[0, 0])
    cb0.set_label("数值像距 v（mm）", fontproperties=font)

    limit = float(np.max(np.abs(residual)))
    image1 = axes[0, 1].imshow(
        residual,
        extent=extent,
        origin="lower",
        aspect="auto",
        cmap="coolwarm",
        vmin=-limit,
        vmax=limit,
    )
    axes[0, 1].set_title("数值像距减公式像距", fontproperties=font)
    cb1 = fig.colorbar(image1, ax=axes[0, 1])
    cb1.set_label("像距残差（mm）", fontproperties=font)

    axes[1, 0].scatter(
        data["predicted"].ravel(), data["simulated"].ravel(), s=7, alpha=0.35
    )
    low = float(min(data["predicted"].min(), data["simulated"].min()))
    high = float(max(data["predicted"].max(), data["simulated"].max()))
    axes[1, 0].plot([low, high], [low, high], "k--", linewidth=1)
    axes[1, 0].set_aspect("equal", adjustable="box")
    axes[1, 0].set_xlim(low, high)
    axes[1, 0].set_ylim(low, high)
    axes[1, 0].set_xlabel("公式像距（mm）", fontproperties=font)
    axes[1, 0].set_ylabel("数值像距（mm）", fontproperties=font)
    axes[1, 0].set_title("公式与衍射模拟对照", fontproperties=font)

    theory_frequency = C_NM_THz / (args.design_focus_mm * args.design_wavelength_nm)
    estimates = np.array([beta[1], beta[2] / theory_frequency])
    lows = np.array([ci[1, 0], ci[2, 0] / theory_frequency])
    highs = np.array([ci[1, 1], ci[2, 1] / theory_frequency])
    theory_scaled = np.array([-1.0, 1.0])
    positions = np.arange(2)
    axes[1, 1].errorbar(
        positions,
        estimates,
        yerr=np.vstack([estimates - lows, highs - estimates]),
        fmt="o",
        capsize=5,
        label="回归估计与 95% 区间",
    )
    axes[1, 1].scatter(positions, theory_scaled, marker="x", s=80, color="red", label="公式值")
    axes[1, 1].set_xticks(positions, [r"$1/u$ 系数", r"$1/\nu$ 归一化系数"], fontproperties=font)
    axes[1, 1].set_title(
        f"倒数域二元回归，$R^2$={statistics['fit_metrics_reciprocal_space']['r_squared']:.8f}",
        fontproperties=font,
    )
    axes[1, 1].legend(prop=font, fontsize=9)
    axes[1, 1].grid(alpha=0.25)

    for axis in axes[0, :]:
        axis.set_xlabel("入射频率 ν（THz）", fontproperties=font)
    path = figures / f"{STUDY_ID}_bivariate_formula_validation.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def write_config(args, output_dir, n_zones, rz_data):
    config = {
        "schema": "fzp-object-image-frequency-study/v1",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "study_id": STUDY_ID,
        "design_wavelength_nm": args.design_wavelength_nm,
        "design_focus_mm": args.design_focus_mm,
        "n_zones": n_zones,
        "first_zone": "open",
        "zone_boundary_formula": "exact",
        "illumination_model": "paraxial spherical wave from an on-axis point object",
        "propagation_model": "axisymmetric scalar Fresnel-Hankel diffraction",
        "object_distance_range_mm": [args.object_min_mm, args.object_max_mm],
        "frequency_range_thz": [args.frequency_min_thz, args.frequency_max_thz],
        "grid_shape": [args.frames, args.frames],
        "factorial_combinations": args.frames * args.frames,
        "rz_display": {
            "z_range_mm": [args.z_min_mm, args.z_max_mm],
            "r_range_mm": [-args.r_max_mm, args.r_max_mm],
            "db_range": [DB_FLOOR, 0.0],
            "normalization": "each object-distance frame normalized to its own maximum",
            "max_axial_curve_relative_l2": float(rz_data["axial_curve_rel_l2"].max()),
        },
        "image_distance_definition": (
            "parabolic refinement of the strongest on-axis intensity peak in "
            "0.90 to 1.10 times the formula prediction"
        ),
    }
    path = output_dir / "derived" / f"{STUDY_ID}_config.json"
    with open(path, "w", encoding="utf-8") as file:
        json.dump(config, file, ensure_ascii=False, indent=2)
    return path


def parse_args():
    parser = argparse.ArgumentParser(description="生成有限物距 r-z 动图及二元像距统计验证")
    parser.add_argument("--design-wavelength-nm", type=float, default=632.8)
    parser.add_argument("--design-focus-mm", type=float, default=200.0)
    parser.add_argument("--object-min-mm", type=float, default=300.0)
    parser.add_argument("--object-max-mm", type=float, default=1200.0)
    parser.add_argument("--frequency-min-thz", type=float, default=C_NM_THz / 632.8)
    parser.add_argument("--frequency-max-thz", type=float, default=C_NM_THz / 532.0)
    parser.add_argument("--frames", type=int, default=48)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--z-min-mm", type=float, default=180.0)
    parser.add_argument("--z-max-mm", type=float, default=680.0)
    parser.add_argument("--z-samples", type=int, default=401)
    parser.add_argument("--r-max-mm", type=float, default=0.8)
    parser.add_argument("--r-samples", type=int, default=321)
    parser.add_argument("--aperture-samples", type=int, default=2048)
    parser.add_argument("--q-samples", type=int, default=320)
    parser.add_argument("--focus-samples", type=int, default=1601)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_global_config()
    n_zones = int(cfg["physics"]["n_zones"])
    edges = zone_radii(args.design_wavelength_nm, args.design_focus_mm, n_zones)
    output_dir = ROOT / "object_image_sweeps" / "OIS01_ld632.8_fd200"
    output_dir.mkdir(parents=True, exist_ok=True)

    rz_data = compute_object_rz_sweep(args, output_dir, edges, n_zones)
    factorial_data = compute_factorial_study(args, output_dir, edges)
    statistics, beta, ci = bivariate_regression(factorial_data, args, output_dir)
    font = chinese_font()
    keyframes = render_rz_keyframes(rz_data, args, output_dir, font)
    mp4, gif = render_rz_animation(rz_data, args, output_dir, font)
    statistical_figure = render_statistical_figures(
        factorial_data, statistics, beta, ci, args, output_dir, font
    )
    config = write_config(args, output_dir, n_zones, rz_data)

    if float(rz_data["axial_curve_rel_l2"].max()) > 0.02:
        raise RuntimeError(
            f"r-z 轴上曲线相对 L2 误差过大：{rz_data['axial_curve_rel_l2'].max():.4f}"
        )
    print(
        json.dumps(
            {
                "mp4": str(mp4),
                "gif": str(gif),
                "keyframes": str(keyframes),
                "statistical_figure": str(statistical_figure),
                "factorial_csv": str(factorial_data["csv_path"]),
                "statistics": str(
                    output_dir / "derived" / f"{STUDY_ID}_bivariate_statistics.json"
                ),
                "config": str(config),
                "max_rz_axial_curve_rel_l2": float(rz_data["axial_curve_rel_l2"].max()),
                "r_squared": statistics["fit_metrics_reciprocal_space"]["r_squared"],
                "formula_rmse_mm": statistics["formula_error_image_space"]["rmse_mm"],
                "formula_max_abs_relative_pct": statistics["formula_error_image_space"][
                    "max_abs_relative_pct"
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
