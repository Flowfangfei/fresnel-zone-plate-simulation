"""生成红光设计菲涅尔波带片的 r-z 面入射频率扫描动图。

默认参数对应项目中的红光设计波带片：设计波长 632.8 nm、设计焦距 200 mm。
入射频率按等间隔从 632.8 nm 对应频率扫描至 532 nm 对应频率。每一帧均由
轴对称标量菲涅尔-汉克尔积分重新计算，不对已有端点图像做插值。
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, load_global_config
from fix_display_and_video import wavelength_to_rgb
from localize_xz_figure import chinese_font
from propagators import hankel_on_axis
from zoneplate import transmittance_radial, zone_radii


C_NM_THz = 299792.458
DB_FLOOR = -40.0


def parabola_vertex(x, y, index):
    if index <= 0 or index >= len(y) - 1:
        return float(x[index]), float(y[index])
    a, b, c = np.polyfit(x[index - 1:index + 2], y[index - 1:index + 2], 2)
    if a >= 0:
        return float(x[index]), float(y[index])
    xv = -b / (2 * a)
    return float(xv), float(a * xv * xv + b * xv + c)


def exact_focus(edges, wavelength_mm, predicted_focus_mm):
    z = np.linspace(0.9 * predicted_focus_mm, 1.1 * predicted_focus_mm, 2001)
    intensity = np.abs(hankel_on_axis(edges, z, wavelength_mm)) ** 2
    return parabola_vertex(z, intensity, int(np.argmax(intensity)))[0]


def wavelength_colormap(wavelength_nm):
    rgb = np.asarray(wavelength_to_rgb(wavelength_nm), dtype=float)
    return LinearSegmentedColormap.from_list(
        f"wl_{wavelength_nm:.1f}",
        [(0.0, (0.0, 0.0, 0.0)), (0.68, tuple(0.55 * rgb)), (1.0, tuple(rgb))],
    )


def compute_sweep(args, output_dir):
    cfg = load_global_config()
    n_zones = int(cfg["physics"]["n_zones"])
    edges = zone_radii(args.design_wavelength_nm, args.design_focus_mm, n_zones)
    aperture_radius = float(edges[-1])

    frequency_thz = np.linspace(args.frequency_min_thz, args.frequency_max_thz, args.frames)
    wavelength_nm = C_NM_THz / frequency_thz
    z_mm = np.linspace(args.z_min_mm, args.z_max_mm, args.z_samples)
    signed_r_mm = np.linspace(-args.r_max_mm, args.r_max_mm, args.r_samples)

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

    min_wavelength_mm = wavelength_nm.min() * 1e-6
    q_max = 1.03 * args.r_max_mm / (min_wavelength_mm * args.z_min_mm)
    q_per_mm = np.linspace(0.0, q_max, args.q_samples)
    hankel_matrix = (
        j0(2.0 * np.pi * q_per_mm[:, None] * aperture_r[None, :])
        * weights[None, :]
    ).astype(np.float32)

    intensity_db = np.empty(
        (args.frames, args.r_samples, args.z_samples), dtype=np.float32
    )
    predicted_focus_mm = np.empty(args.frames, dtype=float)
    numerical_focus_mm = np.empty(args.frames, dtype=float)
    axial_curve_rel_l2 = np.empty(args.frames, dtype=float)

    abs_r = np.abs(signed_r_mm)
    radial_squared = aperture_r[:, None] ** 2
    for frame, (frequency, wavelength) in enumerate(zip(frequency_thz, wavelength_nm)):
        wavelength_mm = wavelength * 1e-6
        phase = np.exp(
            1j * np.pi * radial_squared / (wavelength_mm * z_mm[None, :])
        )
        aperture_field = (transmittance[:, None] * phase).astype(np.complex64)
        transformed = hankel_matrix @ aperture_field

        field = np.empty((args.r_samples, args.z_samples), dtype=np.complex64)
        for z_index, z_value in enumerate(z_mm):
            query_q = abs_r / (wavelength_mm * z_value)
            radial_integral = np.interp(query_q, q_per_mm, transformed[:, z_index])
            field[:, z_index] = (2.0 * np.pi / (wavelength_mm * z_value)) * radial_integral

        intensity = np.abs(field) ** 2
        frame_max = float(intensity.max())
        intensity_db[frame] = np.clip(
            10.0 * np.log10(np.maximum(intensity, 1e-30) / frame_max),
            DB_FLOOR,
            0.0,
        ).astype(np.float32)

        predicted_focus_mm[frame] = (
            args.design_focus_mm * args.design_wavelength_nm / wavelength
        )
        numerical_focus_mm[frame] = exact_focus(
            edges, wavelength_mm, predicted_focus_mm[frame]
        )

        quadrature_axis = np.abs(
            (2.0 * np.pi / (wavelength_mm * z_mm)) * transformed[0]
        ) ** 2
        exact_axis = np.abs(hankel_on_axis(edges, z_mm, wavelength_mm)) ** 2
        quadrature_axis /= quadrature_axis.max()
        exact_axis /= exact_axis.max()
        axial_curve_rel_l2[frame] = float(
            np.linalg.norm(quadrature_axis - exact_axis) / np.linalg.norm(exact_axis)
        )

        if frame == 0 or (frame + 1) % 8 == 0 or frame + 1 == args.frames:
            print(
                f"计算 {frame + 1:02d}/{args.frames}: "
                f"{frequency:.2f} THz, {wavelength:.2f} nm, "
                f"焦点 {numerical_focus_mm[frame]:.3f} mm",
                flush=True,
            )

    derived_dir = output_dir / "derived"
    derived_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        derived_dir / "FS01_rz_frequency_sweep.npz",
        frequency_thz=frequency_thz,
        wavelength_nm=wavelength_nm,
        z_mm=z_mm,
        r_mm=signed_r_mm,
        intensity_db=intensity_db,
        predicted_focus_mm=predicted_focus_mm,
        numerical_focus_mm=numerical_focus_mm,
        axial_curve_rel_l2=axial_curve_rel_l2,
    )

    with open(derived_dir / "FS01_frequency_metrics.csv", "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "frame",
                "frequency_thz",
                "wavelength_nm",
                "predicted_focus_mm",
                "numerical_focus_mm",
                "focus_minus_prediction_mm",
                "axial_curve_rel_l2",
            ]
        )
        for index in range(args.frames):
            writer.writerow(
                [
                    index,
                    frequency_thz[index],
                    wavelength_nm[index],
                    predicted_focus_mm[index],
                    numerical_focus_mm[index],
                    numerical_focus_mm[index] - predicted_focus_mm[index],
                    axial_curve_rel_l2[index],
                ]
            )

    metadata = {
        "schema": "fzp-rz-frequency-sweep/v1",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "design_wavelength_nm": args.design_wavelength_nm,
        "design_focus_mm": args.design_focus_mm,
        "n_zones": n_zones,
        "first_zone": "open",
        "model": "axisymmetric scalar Fresnel-Hankel integral",
        "frequency_spacing": "linear in THz",
        "frequency_min_thz": args.frequency_min_thz,
        "frequency_max_thz": args.frequency_max_thz,
        "wavelength_endpoints_nm": [float(wavelength_nm[0]), float(wavelength_nm[-1])],
        "z_range_mm": [args.z_min_mm, args.z_max_mm],
        "r_range_mm": [-args.r_max_mm, args.r_max_mm],
        "db_range": [DB_FLOOR, 0.0],
        "aperture_samples": args.aperture_samples,
        "q_samples": args.q_samples,
        "z_samples": args.z_samples,
        "r_samples": args.r_samples,
        "frames": args.frames,
        "normalization": "each frequency frame normalized to its own global maximum",
        "color": "brightness encodes intensity; hue uses incident wavelength RGB",
    }
    with open(derived_dir / "FS01_config.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)

    return {
        "frequency_thz": frequency_thz,
        "wavelength_nm": wavelength_nm,
        "z_mm": z_mm,
        "r_mm": signed_r_mm,
        "intensity_db": intensity_db,
        "predicted_focus_mm": predicted_focus_mm,
        "numerical_focus_mm": numerical_focus_mm,
        "axial_curve_rel_l2": axial_curve_rel_l2,
    }


def render_keyframes(data, args, output_dir, font):
    indices = [0, len(data["frequency_thz"]) // 2, len(data["frequency_thz"]) - 1]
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
            cmap="inferno",
            vmin=DB_FLOOR,
            vmax=0.0,
        )
        axis.axvline(data["numerical_focus_mm"][index], color="cyan", linestyle="--", linewidth=1)
        axis.set_title(
            f"{data['frequency_thz'][index]:.1f} THz（{data['wavelength_nm'][index]:.1f} nm）\n"
            f"数值焦点 {data['numerical_focus_mm'][index]:.2f} mm",
            fontproperties=font,
            fontsize=11,
        )
        axis.set_xlabel("轴向距离 z（mm）", fontproperties=font)
    axes[0].set_ylabel("径向坐标 r（mm）", fontproperties=font)
    fig.suptitle(
        "红光设计菲涅尔波带片的 r-z 面光强随入射频率变化",
        fontproperties=font,
        fontsize=14,
    )
    colorbar = fig.colorbar(image, ax=axes, fraction=0.025, pad=0.02, shrink=0.92)
    colorbar.set_label(r"归一化光强  $10\lg(I/I_{\mathrm{max}})$（dB）", fontproperties=font)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    path = figures_dir / "FS01_rz_frequency_sweep_keyframes.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def render_animation(data, args, output_dir, font):
    animation_dir = output_dir / "animation"
    animation_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = animation_dir / "FS01_rz_frequency_sweep_mono_wl.mp4"
    gif_path = animation_dir / "FS01_rz_frequency_sweep_mono_wl_preview.gif"

    fig, axis = plt.subplots(figsize=(10.8, 6.2), dpi=120)
    image = axis.imshow(
        data["intensity_db"][0],
        extent=[args.z_min_mm, args.z_max_mm, -args.r_max_mm, args.r_max_mm],
        origin="lower",
        aspect="auto",
        cmap=wavelength_colormap(data["wavelength_nm"][0]),
        vmin=DB_FLOOR,
        vmax=0.0,
    )
    focus_line = axis.axvline(
        data["numerical_focus_mm"][0],
        color="cyan",
        linestyle="--",
        linewidth=1.2,
        label="数值主焦点",
    )
    axis.legend(loc="upper right", prop=font, fontsize=9)
    axis.set_xlabel("轴向距离 z（mm）", fontproperties=font)
    axis.set_ylabel("径向坐标 r（mm）", fontproperties=font)
    title = axis.set_title(
        "红光设计菲涅尔波带片 r-z 面光强随入射频率变化\n"
        f"设计波长 {args.design_wavelength_nm:g} nm，设计焦距 {args.design_focus_mm:g} mm｜"
        f"入射频率 {data['frequency_thz'][0]:.2f} THz（波长 {data['wavelength_nm'][0]:.2f} nm）｜"
        f"数值焦点 {data['numerical_focus_mm'][0]:.2f} mm",
        fontproperties=font,
        fontsize=12,
    )
    colorbar = fig.colorbar(image, ax=axis)
    colorbar.set_label(
        r"归一化光强  $10\lg(I/I_{\mathrm{max}})$（dB）",
        fontproperties=font,
    )
    fig.tight_layout(pad=1.2)

    forward = list(range(len(data["frequency_thz"])))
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
            frequency = data["frequency_thz"][frame]
            wavelength = data["wavelength_nm"][frame]
            focus = data["numerical_focus_mm"][frame]
            image.set_data(data["intensity_db"][frame])
            image.set_cmap(wavelength_colormap(wavelength))
            focus_line.set_xdata([focus, focus])
            title.set_text(
                "红光设计菲涅尔波带片 r-z 面光强随入射频率变化\n"
                f"设计波长 {args.design_wavelength_nm:g} nm，设计焦距 {args.design_focus_mm:g} mm｜"
                f"入射频率 {frequency:.2f} THz（波长 {wavelength:.2f} nm）｜"
                f"数值焦点 {focus:.2f} mm"
            )
            fig.canvas.draw()
            frame_rgb = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
            writer.append_data(frame_rgb)
            if sequence_index % 2 == 0:
                gif_frames.append(frame_rgb[::2, ::2])

    imageio.mimsave(gif_path, gif_frames, duration=2.0 / args.fps, loop=0)
    plt.close(fig)
    return mp4_path, gif_path


def validate_endpoints(data, args):
    metrics_path = ROOT / "cases" / "all_metrics.csv"
    references = {}
    with open(metrics_path, encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            if (
                abs(float(row["lambda_d_nm"]) - args.design_wavelength_nm) < 1e-6
                and abs(float(row["f_d_mm"]) - args.design_focus_mm) < 1e-6
            ):
                references[round(float(row["lambda_i_nm"]), 1)] = float(row["z_num_prescan_exact"])

    endpoint_errors = {}
    for index in (0, len(data["wavelength_nm"]) - 1):
        key = round(float(data["wavelength_nm"][index]), 1)
        if key in references:
            endpoint_errors[str(key)] = float(data["numerical_focus_mm"][index] - references[key])

    if len(endpoint_errors) != 2 or max(abs(value) for value in endpoint_errors.values()) > 0.05:
        raise RuntimeError(f"端点焦距验证失败：{endpoint_errors}")
    if float(data["axial_curve_rel_l2"].max()) > 0.02:
        raise RuntimeError(
            f"径向积分轴上曲线误差过大：{data['axial_curve_rel_l2'].max():.4f}"
        )
    return endpoint_errors


def parse_args():
    parser = argparse.ArgumentParser(description="生成菲涅尔波带片 r-z 面入射频率扫描动图")
    parser.add_argument("--design-wavelength-nm", type=float, default=632.8)
    parser.add_argument("--design-focus-mm", type=float, default=200.0)
    parser.add_argument("--frequency-min-thz", type=float, default=C_NM_THz / 632.8)
    parser.add_argument("--frequency-max-thz", type=float, default=C_NM_THz / 532.0)
    parser.add_argument("--frames", type=int, default=48)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--z-min-mm", type=float, default=100.0)
    parser.add_argument("--z-max-mm", type=float, default=320.0)
    parser.add_argument("--z-samples", type=int, default=221)
    parser.add_argument("--r-max-mm", type=float, default=0.6)
    parser.add_argument("--r-samples", type=int, default=361)
    parser.add_argument("--aperture-samples", type=int, default=2048)
    parser.add_argument("--q-samples", type=int, default=320)
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = ROOT / "frequency_sweeps" / "FS01_ld632.8_fd200"
    output_dir.mkdir(parents=True, exist_ok=True)
    data = compute_sweep(args, output_dir)
    endpoint_errors = validate_endpoints(data, args)
    font = chinese_font()
    keyframes = render_keyframes(data, args, output_dir, font)
    mp4, gif = render_animation(data, args, output_dir, font)
    print(
        json.dumps(
            {
                "mp4": str(mp4),
                "gif": str(gif),
                "keyframes": str(keyframes),
                "endpoint_focus_errors_mm": endpoint_errors,
                "max_axial_curve_rel_l2": float(data["axial_curve_rel_l2"].max()),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
