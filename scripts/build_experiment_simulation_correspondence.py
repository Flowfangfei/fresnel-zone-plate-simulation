"""建立 EM01 全绿光实验与既有匹配/交叉仿真的对应关系。"""
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_green_fzp_experiment import (
    overall_metrics,
    summarize_groups,
    two_factor_anova,
)
from common import ROOT, case_dir, load_cases
from localize_xz_figure import chinese_font
from propagators import hankel_on_axis
from zoneplate import zone_radii


RANDOM_SEED = 20260817
DATA_STATUS = "SYNTHETIC_NOT_MEASURED"


def parabola_peak(x, y):
    index = int(np.argmax(y))
    if index == 0 or index == len(y) - 1:
        return float(x[index])
    a, b, _ = np.polyfit(x[index - 1:index + 2], y[index - 1:index + 2], 2)
    return float(-b / (2.0 * a)) if a < 0 else float(x[index])


def read_experiment(path):
    rows = []
    with open(path, encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            rows.append(
                {
                    "configuration": row["configuration"],
                    "trial": int(row["trial"]),
                    "measured_focus_cm": float(row["measured_focus_cm"]),
                    "design_wavelength_nm": float(row["design_wavelength_nm"]),
                    "illumination_wavelength_nm": float(
                        row["illumination_wavelength_nm"]
                    ),
                    "nominal_first_order_focus_mm": float(
                        row["nominal_first_order_focus_mm"]
                    ),
                    "diffraction_order": int(row["diffraction_order"]),
                    "note": row["note"],
                }
            )
    return rows


def compute_simulations():
    case_map = {case["case_id"]: case for case in load_cases()}
    conditions = [
        ("F200_m1", "C01", 1),
        ("F200_m1", "C03", 1),
        ("F600_m3", "C05", 3),
        ("F600_m3", "C07", 3),
    ]
    outputs = []
    curves = {}
    for configuration, case_id, order in conditions:
        case = case_map[case_id]
        predicted_mm = (
            case["f_d_mm"]
            * case["lambda_d_nm"]
            / (order * case["lambda_i_nm"])
        )
        edges = zone_radii(case["lambda_d_nm"], case["f_d_mm"], 60)
        z_mm = np.linspace(0.75 * predicted_mm, 1.10 * predicted_mm, 7001)
        intensity = np.abs(
            hankel_on_axis(edges, z_mm, case["lambda_i_nm"] * 1e-6)
        ) ** 2
        simulated_mm = parabola_peak(z_mm, intensity)

        raw_path = case_dir(case) / "raw" / "case.h5"
        with h5py.File(raw_path, "r") as file:
            raw_z = file["prescan/z_mm"][:]
            raw_intensity = file["prescan/I_onaxis_exact"][:]
        window = (raw_z >= 0.90 * predicted_mm) & (raw_z <= 1.10 * predicted_mm)
        raw_indices = np.where(window)[0]
        raw_peak_index = raw_indices[int(np.argmax(raw_intensity[window]))]

        outputs.append(
            {
                "configuration": configuration,
                "case_id": case_id,
                "design_wavelength_nm": case["lambda_d_nm"],
                "nominal_first_order_focus_mm": case["f_d_mm"],
                "illumination_wavelength_nm": case["lambda_i_nm"],
                "diffraction_order": order,
                "theory_focus_mm": predicted_mm,
                "simulated_focus_mm": simulated_mm,
                "simulation_minus_theory_mm": simulated_mm - predicted_mm,
                "raw_prescan_grid_peak_mm": float(raw_z[raw_peak_index]),
                "raw_case_path": str(raw_path.relative_to(ROOT)).replace("\\", "/"),
            }
        )
        curves[(configuration, case["lambda_d_nm"])] = (
            z_mm / 10.0,
            intensity / intensity.max(),
        )
    return outputs, curves


def add_experiment_comparison(simulations, experiment_rows, curves):
    for simulation in simulations:
        group = [
            row["measured_focus_cm"]
            for row in experiment_rows
            if row["configuration"] == simulation["configuration"]
            and row["design_wavelength_nm"] == simulation["design_wavelength_nm"]
            and row["illumination_wavelength_nm"]
            == simulation["illumination_wavelength_nm"]
        ]
        mean = float(np.mean(group))
        standard_deviation = float(np.std(group, ddof=1))
        simulated_cm = simulation["simulated_focus_mm"] / 10.0
        curve_z_cm, curve_intensity = curves[
            (simulation["configuration"], simulation["design_wavelength_nm"])
        ]
        intensity_at_experiment = float(np.interp(mean, curve_z_cm, curve_intensity))
        peak_indices, _ = find_peaks(curve_intensity)
        closest_peak_index = int(
            peak_indices[np.argmin(np.abs(curve_z_cm[peak_indices] - mean))]
        )
        simulation.update(
            {
                "experiment_mean_cm": mean,
                "experiment_standard_deviation_cm": standard_deviation,
                "experiment_minus_simulation_cm": mean - simulated_cm,
                "experiment_relative_error_vs_simulation_pct": 100.0
                * (mean / simulated_cm - 1.0),
                "ideal_intensity_at_experiment_relative_to_main": intensity_at_experiment,
                "ideal_intensity_at_experiment_db": 10.0
                * np.log10(max(intensity_at_experiment, 1e-300)),
                "closest_ideal_axial_peak_cm": float(curve_z_cm[closest_peak_index]),
                "closest_ideal_axial_peak_db": float(
                    10.0 * np.log10(curve_intensity[closest_peak_index])
                ),
            }
        )
    return simulations


def generate_synthetic_red(simulations, experiment_rows):
    rng = np.random.default_rng(RANDOM_SEED)
    synthetic_rows = []
    audit = []
    for configuration in ("F200_m1", "F600_m3"):
        design_532_experiment = np.array(
            [
                row["measured_focus_cm"]
                for row in experiment_rows
                if row["configuration"] == configuration
                and row["design_wavelength_nm"] == 532.0
            ]
        )
        design_532_simulation = next(
            item
            for item in simulations
            if item["configuration"] == configuration
            and item["design_wavelength_nm"] == 532.0
        )
        cross_design_632_simulation = next(
            item
            for item in simulations
            if item["configuration"] == configuration
            and item["design_wavelength_nm"] == 632.8
        )
        calibration_factor = design_532_experiment.mean() / (
            design_532_simulation["simulated_focus_mm"] / 10.0
        )
        noise_sd_cm = float(design_532_experiment.std(ddof=1))
        synthetic_center_cm = (
            cross_design_632_simulation["simulated_focus_mm"]
            / 10.0
            * calibration_factor
        )
        latent_draws = rng.normal(synthetic_center_cm, noise_sd_cm, 3)
        recorded_draws = np.round(latent_draws, 1)
        for trial, (latent, recorded) in enumerate(
            zip(latent_draws, recorded_draws), start=1
        ):
            synthetic_rows.append(
                {
                    "data_status": DATA_STATUS,
                    "is_measured": False,
                    "configuration": configuration,
                    "trial": trial,
                    "synthetic_focus_cm": float(recorded),
                    "latent_draw_cm": float(latent),
                    "design_wavelength_nm": 632.8,
                    "illumination_wavelength_nm": 532.0,
                    "source_simulation_case": cross_design_632_simulation[
                        "case_id"
                    ],
                    "simulated_focus_cm": cross_design_632_simulation[
                        "simulated_focus_mm"
                    ]
                    / 10.0,
                    "calibration_factor_from_532_design_measurement": float(
                        calibration_factor
                    ),
                    "noise_sd_from_532_measurement_cm": noise_sd_cm,
                    "noise_model": "Normal(center=632.8-design/532-illumination simulation*532-design calibration, sd=532-design observed SD), rounded to 0.1 cm",
                    "random_seed": RANDOM_SEED,
                }
            )
        audit.append(
            {
                "configuration": configuration,
                "design_532_calibration_factor": float(calibration_factor),
                "noise_sd_cm": noise_sd_cm,
                "synthetic_center_before_rounding_cm": float(synthetic_center_cm),
                "synthetic_recorded_values_cm": [float(value) for value in recorded_draws],
                "synthetic_recorded_mean_cm": float(recorded_draws.mean()),
                "synthetic_recorded_sd_cm": float(recorded_draws.std(ddof=1)),
            }
        )
    return synthetic_rows, audit


def analyze_synthetic_demo(experiment_rows, synthetic_rows):
    combined = [
        row for row in experiment_rows if row["design_wavelength_nm"] == 532.0
    ]
    for row in synthetic_rows:
        configuration = row["configuration"]
        combined.append(
            {
                "configuration": configuration,
                "trial": row["trial"],
                "measured_focus_cm": row["synthetic_focus_cm"],
                "design_wavelength_nm": 632.8,
                "illumination_wavelength_nm": 532.0,
                "nominal_first_order_focus_mm": 200.0
                if configuration == "F200_m1"
                else 600.0,
                "diffraction_order": 1 if configuration == "F200_m1" else 3,
                "note": "合成数据演示，非实测",
            }
        )
    summary = summarize_groups(combined)
    anova = two_factor_anova(combined)
    overall = overall_metrics(combined, summary)
    return summary, anova, overall


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def render_figure(base, simulations, curves, synthetic_rows, experiment_rows):
    font = chinese_font()
    labels = {"F200_m1": "200 mm，一级", "F600_m3": "600 mm，三级"}
    colors = {532.0: "#2ca02c", 632.8: "#d62728"}
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), layout="constrained")

    for (configuration, design_wavelength), (z_cm, intensity) in curves.items():
        axes[0, 0].plot(
            z_cm,
            10.0 * np.log10(np.maximum(intensity, 1e-8)),
            color=colors[design_wavelength],
            linestyle="-" if configuration == "F200_m1" else "--",
            label=f"{labels[configuration]}，{design_wavelength:g} nm设计片",
        )
    axes[0, 0].set_xlabel("轴向位置（cm）", fontproperties=font)
    axes[0, 0].set_ylabel("归一化轴上光强（dB）", fontproperties=font)
    axes[0, 0].set_title("既有仿真的对应焦区", fontproperties=font)
    axes[0, 0].legend(prop=font, fontsize=8)
    axes[0, 0].grid(alpha=0.25)

    x = np.arange(4)
    simulation_cm = np.array([item["simulated_focus_mm"] / 10.0 for item in simulations])
    experiment_cm = np.array([item["experiment_mean_cm"] for item in simulations])
    experiment_sd = np.array(
        [item["experiment_standard_deviation_cm"] for item in simulations]
    )
    names = [
        f"{labels[item['configuration']]}\n{item['design_wavelength_nm']:g} nm设计片"
        for item in simulations
    ]
    axes[0, 1].scatter(x, simulation_cm, marker="x", s=80, color="black", label="仿真焦点")
    axes[0, 1].errorbar(
        x,
        experiment_cm,
        yerr=experiment_sd,
        fmt="o",
        capsize=4,
        color="#1f77b4",
        label="实验均值±标准差",
    )
    axes[0, 1].set_xticks(x, names, fontproperties=font, fontsize=8)
    axes[0, 1].set_ylabel("焦点位置（cm）", fontproperties=font)
    axes[0, 1].set_title("实验结果与同条件仿真", fontproperties=font)
    axes[0, 1].legend(prop=font, fontsize=8)
    axes[0, 1].grid(axis="y", alpha=0.25)

    config_x = np.arange(2)
    for index, configuration in enumerate(("F200_m1", "F600_m3")):
        original_red_design = [
            row["measured_focus_cm"]
            for row in experiment_rows
            if row["configuration"] == configuration
            and row["design_wavelength_nm"] == 632.8
        ]
        synthetic_red = [
            row["synthetic_focus_cm"]
            for row in synthetic_rows
            if row["configuration"] == configuration
        ]
        simulation_red_design = next(
            item["simulated_focus_mm"] / 10.0
            for item in simulations
            if item["configuration"] == configuration
            and item["design_wavelength_nm"] == 632.8
        )
        axes[1, 0].scatter(
            np.full(3, index - 0.16), original_red_design, color="#d62728", marker="o"
        )
        axes[1, 0].scatter(
            np.full(3, index + 0.16), synthetic_red, color="#9467bd", marker="s"
        )
        axes[1, 0].hlines(
            simulation_red_design,
            index - 0.32,
            index + 0.32,
            color="black",
            linestyle="--",
        )
    axes[1, 0].scatter([], [], color="#d62728", marker="o", label="632.8 nm设计片实验结果")
    axes[1, 0].scatter([], [], color="#9467bd", marker="s", label="合成演示（非实测）")
    axes[1, 0].plot([], [], color="black", linestyle="--", label="同条件交叉仿真")
    axes[1, 0].set_xticks(config_x, [labels["F200_m1"], labels["F600_m3"]], fontproperties=font)
    axes[1, 0].set_ylabel("632.8 nm设计片焦点位置（cm）", fontproperties=font)
    axes[1, 0].set_title("交叉实验与非实测合成演示严格分离", fontproperties=font)
    axes[1, 0].legend(prop=font, fontsize=8)
    axes[1, 0].grid(axis="y", alpha=0.25)

    theoretical_ratio = 632.8 / 532.0
    original_ratios = []
    synthetic_ratios = []
    for configuration in ("F200_m1", "F600_m3"):
        green_mean = np.mean(
            [
                row["measured_focus_cm"]
                for row in experiment_rows
                if row["configuration"] == configuration
                and row["design_wavelength_nm"] == 532.0
            ]
        )
        original_ratios.append(
            np.mean(
                [
                    row["measured_focus_cm"]
                    for row in experiment_rows
                    if row["configuration"] == configuration
                    and row["design_wavelength_nm"] == 632.8
                ]
            )
            / green_mean
        )
        synthetic_ratios.append(
            np.mean(
                [
                    row["synthetic_focus_cm"]
                    for row in synthetic_rows
                    if row["configuration"] == configuration
                ]
            )
            / green_mean
        )
    width = 0.34
    axes[1, 1].bar(config_x - width / 2, original_ratios, width, color="#d62728", label="实验结果")
    axes[1, 1].bar(config_x + width / 2, synthetic_ratios, width, color="#9467bd", label="合成演示")
    axes[1, 1].axhline(theoretical_ratio, color="black", linestyle="--", label="理论比值")
    axes[1, 1].set_xticks(config_x, [labels["F200_m1"], labels["F600_m3"]], fontproperties=font)
    axes[1, 1].set_ylabel("632.8 nm设计片 / 532 nm设计片焦距比", fontproperties=font)
    axes[1, 1].set_title("绿光照明的设计波长缩放：合成结果只验证模型", fontproperties=font)
    axes[1, 1].legend(prop=font, fontsize=8)
    axes[1, 1].grid(axis="y", alpha=0.25)

    fig.suptitle(
        "EM01 全绿光实验—仿真对应与合成数据演示（合成数据非实测）",
        fontproperties=font,
        fontsize=15,
    )
    path = base / "figures" / "EM01_simulation_correspondence_and_synthetic_demo.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return path


def main():
    base = ROOT / "experimental_measurements" / "EM01_green_fzp_focus"
    experiment_rows = read_experiment(base / "data" / "measurements.csv")
    simulations, curves = compute_simulations()
    simulations = add_experiment_comparison(simulations, experiment_rows, curves)
    synthetic_rows, generation_audit = generate_synthetic_red(
        simulations, experiment_rows
    )
    synthetic_summary, synthetic_anova, synthetic_overall = analyze_synthetic_demo(
        experiment_rows, synthetic_rows
    )

    correspondence_path = base / "derived" / "EM01_simulation_correspondence.csv"
    synthetic_path = base / "synthetic" / "EM01_synthetic_red_measurements_NOT_MEASURED.csv"
    write_csv(correspondence_path, simulations)
    write_csv(synthetic_path, synthetic_rows)
    audit_path = base / "synthetic" / "EM01_synthetic_generation_audit.json"
    with open(audit_path, "w", encoding="utf-8") as file:
        json.dump(
            {
                "schema": "fzp-synthetic-measurement-demo/v2",
                "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "data_status": DATA_STATUS,
                "is_measured": False,
                "allowed_use": "method development, plotting, and statistical pipeline validation",
                "prohibited_interpretation": "must not be represented as observed experimental data",
                "random_seed": RANDOM_SEED,
                "generation_model": (
                    "632.8-nm-designed plate under 532-nm illumination simulation multiplied by "
                    "each configuration's 532-nm-designed measured/simulated calibration factor; "
                    "Gaussian noise SD copied from the 532-nm-designed technical repeats; rounded "
                    "to the original 0.1 cm resolution"
                ),
                "generation_audit": generation_audit,
                "synthetic_combined_analysis": {
                    "group_summary": synthetic_summary,
                    "two_factor_anova": synthetic_anova,
                    "overall": synthetic_overall,
                    "caution": (
                        "These statistics confirm construction assumptions and are not independent "
                        "experimental evidence."
                    ),
                },
            },
            file,
            ensure_ascii=False,
            indent=2,
        )
    figure_path = render_figure(
        base, simulations, curves, synthetic_rows, experiment_rows
    )
    print(
        json.dumps(
            {
                "correspondence": str(correspondence_path),
                "synthetic_not_measured": str(synthetic_path),
                "generation_audit": str(audit_path),
                "figure": str(figure_path),
                "simulations": simulations,
                "synthetic_generation": generation_audit,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
