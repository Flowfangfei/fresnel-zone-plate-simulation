"""分析固定 532 nm 绿光照明下不同设计波长波带片的重复焦距测量。"""
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import f as f_distribution
from scipy.stats import t as student_t
from scipy.stats import ttest_1samp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT
from localize_xz_figure import chinese_font


STUDY_ID = "EM01"


def read_measurements(path):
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


def group_rows(rows):
    grouped = {}
    for row in rows:
        key = (row["configuration"], row["design_wavelength_nm"])
        grouped.setdefault(key, []).append(row)
    return grouped


def summarize_groups(rows):
    grouped = group_rows(rows)
    summary = []
    t_critical = float(student_t.ppf(0.975, 2))
    for (configuration, design_wavelength), group in sorted(grouped.items()):
        values = np.array([row["measured_focus_cm"] for row in group], dtype=float)
        first = group[0]
        nominal_order_focus_cm = (
            first["nominal_first_order_focus_mm"]
            / first["diffraction_order"]
            / 10.0
        )
        illumination_wavelength = first["illumination_wavelength_nm"]
        theoretical_focus_cm = (
            nominal_order_focus_cm
            * first["design_wavelength_nm"]
            / illumination_wavelength
        )
        mean = float(values.mean())
        standard_deviation = float(values.std(ddof=1))
        sem = standard_deviation / np.sqrt(len(values))
        confidence_half_width = t_critical * sem
        test = ttest_1samp(values, theoretical_focus_cm)
        implied_design_wavelength_nm = (
            mean
            * 10.0
            * first["diffraction_order"]
            * illumination_wavelength
            / first["nominal_first_order_focus_mm"]
        )
        summary.append(
            {
                "configuration": configuration,
                "design_wavelength_nm": design_wavelength,
                "illumination_wavelength_nm": illumination_wavelength,
                "nominal_first_order_focus_mm": first[
                    "nominal_first_order_focus_mm"
                ],
                "diffraction_order": first["diffraction_order"],
                "note": first["note"],
                "n": len(values),
                "mean_focus_cm": mean,
                "standard_deviation_cm": standard_deviation,
                "sem_cm": sem,
                "ci95_low_cm": mean - confidence_half_width,
                "ci95_high_cm": mean + confidence_half_width,
                "range_cm": float(values.max() - values.min()),
                "cv_pct": 100.0 * standard_deviation / mean,
                "nominal_order_focus_cm": nominal_order_focus_cm,
                "bias_vs_nominal_cm": mean - nominal_order_focus_cm,
                "relative_error_vs_nominal_pct": 100.0
                * (mean / nominal_order_focus_cm - 1.0),
                "theoretical_focus_cm": theoretical_focus_cm,
                "bias_vs_theory_cm": mean - theoretical_focus_cm,
                "relative_error_vs_theory_pct": 100.0
                * (mean / theoretical_focus_cm - 1.0),
                "one_sample_t_vs_theory": float(test.statistic),
                "one_sample_p_vs_theory": float(test.pvalue),
                "implied_design_wavelength_nm": implied_design_wavelength_nm,
            }
        )
    return summary


def two_factor_anova(rows, response_key="measured_focus_cm", response_label="focus_cm"):
    configurations = sorted({row["configuration"] for row in rows})
    design_wavelengths = sorted({row["design_wavelength_nm"] for row in rows})
    grouped = group_rows(rows)
    n = len(next(iter(grouped.values())))
    values = np.array([row[response_key] for row in rows])
    grand_mean = float(values.mean())
    configuration_means = {
        configuration: np.mean(
            [
                row[response_key]
                for row in rows
                if row["configuration"] == configuration
            ]
        )
        for configuration in configurations
    }
    design_wavelength_means = {
        design_wavelength: np.mean(
            [
                row[response_key]
                for row in rows
                if row["design_wavelength_nm"] == design_wavelength
            ]
        )
        for design_wavelength in design_wavelengths
    }
    cell_means = {
        (configuration, design_wavelength): np.mean(
            [row[response_key] for row in grouped[(configuration, design_wavelength)]]
        )
        for configuration in configurations
        for design_wavelength in design_wavelengths
    }

    ss_configuration = len(design_wavelengths) * n * sum(
        (configuration_means[value] - grand_mean) ** 2
        for value in configurations
    )
    ss_design_wavelength = len(configurations) * n * sum(
        (design_wavelength_means[value] - grand_mean) ** 2
        for value in design_wavelengths
    )
    ss_interaction = n * sum(
        (
            cell_means[(configuration, design_wavelength)]
            - configuration_means[configuration]
            - design_wavelength_means[design_wavelength]
            + grand_mean
        )
        ** 2
        for configuration in configurations
        for design_wavelength in design_wavelengths
    )
    ss_error = sum(
        sum(
            (
                row[response_key]
                - cell_means[(configuration, design_wavelength)]
            )
            ** 2
            for row in grouped[(configuration, design_wavelength)]
        )
        for configuration in configurations
        for design_wavelength in design_wavelengths
    )
    df_configuration = len(configurations) - 1
    df_design_wavelength = len(design_wavelengths) - 1
    df_interaction = df_configuration * df_design_wavelength
    df_error = len(configurations) * len(design_wavelengths) * (n - 1)
    ms_error = ss_error / df_error

    effects = []
    for name, ss, df in (
        ("configuration", ss_configuration, df_configuration),
        ("design_wavelength", ss_design_wavelength, df_design_wavelength),
        ("configuration_x_design_wavelength", ss_interaction, df_interaction),
    ):
        mean_square = ss / df
        f_value = mean_square / ms_error
        effects.append(
            {
                "effect": name,
                "sum_squares": float(ss),
                "df": int(df),
                "mean_square": float(mean_square),
                "f_value": float(f_value),
                "p_value": float(f_distribution.sf(f_value, df, df_error)),
                "partial_eta_squared": float(ss / (ss + ss_error)),
            }
        )
    return {
        "design": "balanced 2 x 2 factorial with 3 technical repeats per cell",
        "response": response_label,
        "grand_mean_cm": grand_mean,
        "configuration_means_cm": {
            key: float(value) for key, value in configuration_means.items()
        },
        "design_wavelength_means": {
            str(key): float(value) for key, value in design_wavelength_means.items()
        },
        "interaction_difference_in_differences_cm": float(
            (
                cell_means[("F600_m3", 632.8)]
                - cell_means[("F600_m3", 532.0)]
            )
            - (
                cell_means[("F200_m1", 632.8)]
                - cell_means[("F200_m1", 532.0)]
            )
        ),
        "error": {
            "sum_squares": float(ss_error),
            "df": int(df_error),
            "mean_square": float(ms_error),
        },
        "effects": effects,
        "caution": (
            "重复测量是技术重复；小样本方差分析的 p 值只描述本数据集。"
            "配置因子同时改变名义一级焦距和观察级次，设计波长因子同时改变波带片。"
        ),
    }


def overall_metrics(rows, summary):
    values = np.array([row["measured_focus_cm"] for row in rows], dtype=float)
    theory = np.array(
        [
            row["nominal_first_order_focus_mm"]
            / row["diffraction_order"]
            / 10.0
            * row["design_wavelength_nm"]
            / row["illumination_wavelength_nm"]
            for row in rows
        ],
        dtype=float,
    )
    residual = values - theory
    within_sse = sum(
        (item["n"] - 1) * item["standard_deviation_cm"] ** 2
        for item in summary
    )
    within_df = sum(item["n"] - 1 for item in summary)
    pooled_within_sd = np.sqrt(within_sse / within_df)

    by_key = {
        (item["configuration"], item["design_wavelength_nm"]): item
        for item in summary
    }
    expected_ratio = 632.8 / 532.0
    design_wavelength_contrasts = []
    for configuration in ("F200_m1", "F600_m3"):
        green = by_key[(configuration, 532.0)]["mean_focus_cm"]
        red = by_key[(configuration, 632.8)]["mean_focus_cm"]
        design_wavelength_contrasts.append(
            {
                "configuration": configuration,
                "design_532_mean_cm": green,
                "design_632_8_mean_cm": red,
                "observed_design_focus_ratio": red / green,
                "theoretical_design_focus_ratio": expected_ratio,
                "ratio_relative_difference_pct": 100.0
                * ((red / green) / expected_ratio - 1.0),
                "design_632_8_minus_532_mean_cm": red - green,
            }
        )
    return {
        "sample_count": len(rows),
        "group_count": len(summary),
        "illumination_wavelength_nm": 532.0,
        "mean_bias_vs_theory_cm": float(residual.mean()),
        "mae_vs_theory_cm": float(np.mean(np.abs(residual))),
        "rmse_vs_theory_cm": float(np.sqrt(np.mean(residual ** 2))),
        "mape_vs_theory_pct": float(100.0 * np.mean(np.abs(residual / theory))),
        "pooled_within_group_sd_cm": float(pooled_within_sd),
        "repeatability_limit_95_cm": float(2.8 * pooled_within_sd),
        "design_wavelength_contrasts": design_wavelength_contrasts,
    }


def write_outputs(base, rows, summary, anova, residual_anova, overall):
    derived = base / "derived"
    derived.mkdir(parents=True, exist_ok=True)
    summary_path = derived / f"{STUDY_ID}_group_summary.csv"
    with open(summary_path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        writer.writerows(summary)
    statistics = {
        "schema": "fzp-experimental-focus-analysis/v2",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "design_wavelengths_nm": [532.0, 632.8],
        "illumination_wavelength_nm": 532.0,
        "interpretation": (
            "all groups use 532 nm illumination; the 632.8 nm-designed plates are "
            "cross-illuminated. Expected focus is fd*lambda_d/(order*lambda_i)."
        ),
        "overall": overall,
        "two_factor_anova_raw_focus": anova,
        "two_factor_anova_theory_residual": residual_anova,
    }
    stats_path = derived / f"{STUDY_ID}_statistics.json"
    with open(stats_path, "w", encoding="utf-8") as file:
        json.dump(statistics, file, ensure_ascii=False, indent=2)
    return summary_path, stats_path


def render_figure(base, rows, summary, overall):
    font = chinese_font()
    figures = base / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    by_key = {
        (item["configuration"], item["design_wavelength_nm"]): item
        for item in summary
    }
    configurations = ["F200_m1", "F600_m3"]
    labels = ["200 mm，一级", "600 mm，三级"]
    colors = {532.0: "#2ca02c", 632.8: "#d62728"}
    offsets = {532.0: -0.13, 632.8: 0.13}
    x = np.arange(2)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), layout="constrained")
    for design_wavelength in (532.0, 632.8):
        means = np.array(
            [
                by_key[(configuration, design_wavelength)]["mean_focus_cm"]
                for configuration in configurations
            ]
        )
        sd = np.array(
            [
                by_key[(configuration, design_wavelength)]["standard_deviation_cm"]
                for configuration in configurations
            ]
        )
        positions = x + offsets[design_wavelength]
        axes[0, 0].errorbar(
            positions,
            means,
            yerr=sd,
            fmt="o",
            color=colors[design_wavelength],
            capsize=4,
            label=f"{design_wavelength:g} nm设计片（均值±标准差）",
        )
        for index, configuration in enumerate(configurations):
            values = [
                row["measured_focus_cm"]
                for row in rows
                if row["configuration"] == configuration
                and row["design_wavelength_nm"] == design_wavelength
            ]
            jitter = np.linspace(-0.035, 0.035, len(values))
            axes[0, 0].scatter(
                positions[index] + jitter,
                values,
                s=25,
                facecolors="white",
                edgecolors=colors[design_wavelength],
                zorder=3,
            )
    axes[0, 0].axhline(
        20.0, color=colors[532.0], linestyle="--", linewidth=1,
        label="532 nm设计片理论 20.000 cm",
    )
    axes[0, 0].axhline(
        20.0 * 632.8 / 532.0, color=colors[632.8], linestyle="--", linewidth=1,
        label="632.8 nm设计片理论 23.789 cm",
    )
    axes[0, 0].set_xticks(x, labels, fontproperties=font)
    axes[0, 0].set_ylabel("实测焦点位置（cm）", fontproperties=font)
    axes[0, 0].set_title("重复测量与理论位置", fontproperties=font)
    axes[0, 0].legend(prop=font, fontsize=8)
    axes[0, 0].grid(axis="y", alpha=0.25)

    width = 0.34
    for design_wavelength, shift in ((532.0, -width / 2), (632.8, width / 2)):
        errors = [
            by_key[(configuration, design_wavelength)][
                "relative_error_vs_theory_pct"
            ]
            for configuration in configurations
        ]
        axes[0, 1].bar(
            x + shift,
            errors,
            width,
            color=colors[design_wavelength],
            label=f"{design_wavelength:g} nm设计片",
        )
    axes[0, 1].axhline(0.0, color="black", linewidth=0.8)
    axes[0, 1].set_xticks(x, labels, fontproperties=font)
    axes[0, 1].set_ylabel("相对绿光照明理论焦点的误差（%）", fontproperties=font)
    axes[0, 1].set_title("固定532 nm照明下的准确度", fontproperties=font)
    axes[0, 1].legend(prop=font)
    axes[0, 1].grid(axis="y", alpha=0.25)

    checks = overall["design_wavelength_contrasts"]
    observed_ratio = [item["observed_design_focus_ratio"] for item in checks]
    theoretical_ratio = checks[0]["theoretical_design_focus_ratio"]
    axes[1, 0].bar(x, observed_ratio, width=0.55, color="#9467bd", label="实测设计片焦距比")
    axes[1, 0].axhline(
        theoretical_ratio,
        color="black",
        linestyle="--",
        label=f"理论比值 {theoretical_ratio:.3f}",
    )
    axes[1, 0].set_xticks(x, labels, fontproperties=font)
    axes[1, 0].set_ylabel("632.8 nm设计片 / 532 nm设计片焦距比", fontproperties=font)
    axes[1, 0].set_title("绿光照明下的设计波长缩放关系", fontproperties=font)
    axes[1, 0].legend(prop=font)
    axes[1, 0].grid(axis="y", alpha=0.25)

    for item in summary:
        marker = "o" if item["design_wavelength_nm"] == 532.0 else "s"
        axes[1, 1].scatter(
            item["bias_vs_theory_cm"],
            item["standard_deviation_cm"],
            color=colors[item["design_wavelength_nm"]],
            marker=marker,
            s=70,
        )
        text_offset = (
            (5, -30)
            if item["configuration"] == "F200_m1"
            and item["design_wavelength_nm"] == 632.8
            else (5, 5)
        )
        axes[1, 1].annotate(
            f"{labels[configurations.index(item['configuration'])]}\n{item['design_wavelength_nm']:g} nm设计片",
            (item["bias_vs_theory_cm"], item["standard_deviation_cm"]),
            xytext=text_offset,
            textcoords="offset points",
            fontproperties=font,
            fontsize=8,
        )
    axes[1, 1].axvline(0.0, color="black", linestyle="--", linewidth=0.8)
    axes[1, 1].set_xlabel("相对绿光照明理论焦点的偏差（cm）", fontproperties=font)
    axes[1, 1].set_ylabel("组内标准差（cm）", fontproperties=font)
    axes[1, 1].set_title("准确度与重复性分离", fontproperties=font)
    axes[1, 1].grid(alpha=0.25)

    fig.suptitle("固定532 nm绿光照明的菲涅尔波带片焦距实验分析", fontproperties=font, fontsize=15)
    path = figures / f"{STUDY_ID}_focus_measurement_analysis.png"
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return path


def main():
    base = ROOT / "experimental_measurements" / "EM01_green_fzp_focus"
    rows = read_measurements(base / "data" / "measurements.csv")
    summary = summarize_groups(rows)
    anova = two_factor_anova(rows, response_label="measured_focus_cm")
    residual_rows = []
    for row in rows:
        theory_cm = (
            row["nominal_first_order_focus_mm"]
            / row["diffraction_order"]
            / 10.0
            * row["design_wavelength_nm"]
            / row["illumination_wavelength_nm"]
        )
        residual_row = dict(row)
        residual_row["theory_residual_cm"] = row["measured_focus_cm"] - theory_cm
        residual_rows.append(residual_row)
    residual_anova = two_factor_anova(
        residual_rows,
        response_key="theory_residual_cm",
        response_label="measured_minus_theory_cm",
    )
    overall = overall_metrics(rows, summary)
    summary_path, stats_path = write_outputs(
        base, rows, summary, anova, residual_anova, overall
    )
    figure_path = render_figure(base, rows, summary, overall)
    print(
        json.dumps(
            {
                "summary": str(summary_path),
                "statistics": str(stats_path),
                "figure": str(figure_path),
                "pooled_within_sd_cm": overall["pooled_within_group_sd_cm"],
                "design_wavelength_contrasts": overall[
                    "design_wavelength_contrasts"
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
