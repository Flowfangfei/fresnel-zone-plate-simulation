"""Generate and verify a pure binary Fresnel zone-plate mask.

The script reads an existing case and the global physics settings, then calls
the project's canonical ``zoneplate.py`` implementation. White pixels are open
and black pixels are opaque. The default output is the C01 mask.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from zoneplate import transmittance_radial, zone_radii


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = PROJECT_ROOT / "config"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def load_case(case_id: str) -> tuple[dict, dict]:
    with (CONFIG_DIR / "global.yaml").open("r", encoding="utf-8") as stream:
        config = yaml.safe_load(stream)

    with (CONFIG_DIR / "cases.csv").open("r", encoding="utf-8-sig", newline="") as stream:
        cases = list(csv.DictReader(stream))

    try:
        case = next(item for item in cases if item["case_id"] == case_id)
    except StopIteration as exc:
        raise ValueError(f"Unknown case_id: {case_id}") from exc

    return config, case


def locate_case_directory(case_id: str) -> Path:
    matches = sorted((PROJECT_ROOT / "cases").glob(f"{case_id}_*"))
    matches = [path for path in matches if path.is_dir()]
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected one case directory for {case_id}, found {len(matches)}: {matches}"
        )
    return matches[0]


def render_mask(
    wavelength_nm: float,
    focus_mm: float,
    n_zones: int,
    formula: str,
    first_zone: str,
    size_px: int,
    margin_fraction: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if size_px < 3 or size_px % 2 == 0:
        raise ValueError("size_px must be an odd integer of at least 3")
    if margin_fraction < 0.0:
        raise ValueError("margin_fraction must be non-negative")

    edges_mm = zone_radii(wavelength_nm, focus_mm, n_zones, formula)
    canvas_radius_mm = float(edges_mm[-1]) * (1.0 + margin_fraction)
    coordinate_mm = np.linspace(
        -canvas_radius_mm,
        canvas_radius_mm,
        size_px,
        dtype=np.float64,
    )

    mask = np.empty((size_px, size_px), dtype=np.uint8)
    for row_index, y_mm in enumerate(coordinate_mm):
        radial_mm = np.hypot(coordinate_mm, y_mm)
        transmission = transmittance_radial(
            radial_mm,
            wavelength_nm,
            focus_mm,
            n_zones,
            formula=formula,
            first_zone=first_zone,
            dx_edge=None,
        )
        mask[row_index] = np.rint(255.0 * transmission).astype(np.uint8)

    return mask, coordinate_mm, edges_mm


def verify_mask(
    mask: np.ndarray,
    coordinate_mm: np.ndarray,
    edges_mm: np.ndarray,
    wavelength_nm: float,
    focus_mm: float,
    n_zones: int,
    formula: str,
    first_zone: str,
) -> dict:
    if formula != "exact":
        raise AssertionError("This verified artifact requires the exact radius formula")
    if first_zone != "open":
        raise AssertionError("This project condition requires the first zone to be open")
    if n_zones != 60:
        raise AssertionError("This project condition requires 60 zones")

    wavelength_mm = wavelength_nm * 1.0e-6
    zone_number = np.arange(1, n_zones + 1, dtype=np.float64)
    independently_calculated_edges = np.sqrt(
        zone_number * wavelength_mm * focus_mm
        + (zone_number * wavelength_mm / 2.0) ** 2
    )
    edge_error_mm = np.max(np.abs(edges_mm - independently_calculated_edges))
    if edge_error_mm > 1.0e-12:
        raise AssertionError(f"Zone boundary formula mismatch: {edge_error_mm} mm")
    if not np.all(np.diff(edges_mm) > 0.0):
        raise AssertionError("Zone boundaries are not strictly increasing")

    inner_edges_mm = np.concatenate(([0.0], edges_mm[:-1]))
    midpoints_mm = 0.5 * (inner_edges_mm + edges_mm)
    midpoint_transmission = transmittance_radial(
        midpoints_mm,
        wavelength_nm,
        focus_mm,
        n_zones,
        formula=formula,
        first_zone=first_zone,
        dx_edge=None,
    )
    expected_midpoint_transmission = (np.arange(1, n_zones + 1) % 2 == 1).astype(float)
    if not np.array_equal(midpoint_transmission, expected_midpoint_transmission):
        raise AssertionError("Open/closed zone parity verification failed")

    outside_transmission = transmittance_radial(
        np.array([np.nextafter(edges_mm[-1], np.inf), edges_mm[-1] * 1.01]),
        wavelength_nm,
        focus_mm,
        n_zones,
        formula=formula,
        first_zone=first_zone,
        dx_edge=None,
    )
    if not np.array_equal(outside_transmission, np.zeros(2)):
        raise AssertionError("Transmission outside the aperture is not zero")

    unique_values = np.unique(mask)
    if not np.array_equal(unique_values, np.array([0, 255], dtype=np.uint8)):
        raise AssertionError(f"Raster is not binary: {unique_values.tolist()}")

    center = mask.shape[0] // 2
    if coordinate_mm[center] != 0.0 or mask[center, center] != 255:
        raise AssertionError("The exact center must be an open white pixel")
    if np.any(mask[[0, 0, -1, -1], [0, -1, 0, -1]] != 0):
        raise AssertionError("All four corners must be opaque black")

    positive_axis = mask[center, center:]
    transition_indices = np.flatnonzero(positive_axis[1:] != positive_axis[:-1]) + 1
    expected_internal_edges = edges_mm[:-1]
    if transition_indices.size != expected_internal_edges.size:
        raise AssertionError(
            f"Expected {expected_internal_edges.size} internal transitions, "
            f"found {transition_indices.size}"
        )
    transition_radii_mm = coordinate_mm[center + transition_indices]
    pixel_pitch_mm = float(coordinate_mm[1] - coordinate_mm[0])
    maximum_transition_error_mm = float(
        np.max(np.abs(transition_radii_mm - expected_internal_edges))
    )
    if maximum_transition_error_mm > pixel_pitch_mm + 1.0e-12:
        raise AssertionError(
            "Raster transitions deviate from the analytic boundaries by more than one pixel"
        )

    return {
        "status": "passed",
        "analytic_boundary_count": int(edges_mm.size),
        "open_zone_count": int(np.count_nonzero(expected_midpoint_transmission == 1.0)),
        "closed_zone_count": int(np.count_nonzero(expected_midpoint_transmission == 0.0)),
        "maximum_formula_error_mm": float(edge_error_mm),
        "positive_axis_internal_transition_count": int(transition_indices.size),
        "maximum_raster_transition_error_um": maximum_transition_error_mm * 1000.0,
        "pixel_pitch_um": pixel_pitch_mm * 1000.0,
        "center_pixel": int(mask[center, center]),
        "corner_pixels": [
            int(mask[0, 0]),
            int(mask[0, -1]),
            int(mask[-1, 0]),
            int(mask[-1, -1]),
        ],
        "unique_pixel_values": [int(value) for value in unique_values],
        "outside_aperture_transmission": [
            float(value) for value in outside_transmission
        ],
    }


def write_boundaries_csv(path: Path, edges_mm: np.ndarray) -> None:
    inner_edges_mm = np.concatenate(([0.0], edges_mm[:-1]))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "zone_number",
                "state",
                "transmittance",
                "inner_radius_mm",
                "outer_radius_mm",
                "zone_width_um",
            ]
        )
        for number, inner_mm, outer_mm in zip(
            range(1, len(edges_mm) + 1), inner_edges_mm, edges_mm
        ):
            is_open = number % 2 == 1
            writer.writerow(
                [
                    number,
                    "open" if is_open else "closed",
                    1 if is_open else 0,
                    f"{inner_mm:.12f}",
                    f"{outer_mm:.12f}",
                    f"{(outer_mm - inner_mm) * 1000.0:.9f}",
                ]
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", default="C01", help="Case ID from config/cases.csv")
    parser.add_argument("--size", type=int, default=4097, help="Odd square raster size")
    parser.add_argument(
        "--margin-fraction",
        type=float,
        default=0.02,
        help="Opaque margin outside the aperture, as a fraction of aperture radius",
    )
    parser.add_argument("--output", type=Path, help="Optional PNG output path")
    args = parser.parse_args()

    config, case = load_case(args.case)
    physics = config["physics"]
    if physics["zone_type"] != "amplitude":
        raise AssertionError("Only the project's binary amplitude mask is supported")

    wavelength_nm = float(case["lambda_d_nm"])
    focus_mm = float(case["f_d_mm"])
    n_zones = int(physics["n_zones"])
    formula = str(physics["radius_formula"])
    first_zone = str(physics["first_zone"])

    if args.output is None:
        output_png = (
            locate_case_directory(args.case)
            / "figures"
            / f"{args.case}_zone_plate_mask.png"
        )
    else:
        output_png = args.output.resolve()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    output_csv = output_png.with_name(f"{output_png.stem}_boundaries.csv")
    output_json = output_png.with_name(f"{output_png.stem}_metadata.json")

    mask, coordinate_mm, edges_mm = render_mask(
        wavelength_nm,
        focus_mm,
        n_zones,
        formula,
        first_zone,
        args.size,
        args.margin_fraction,
    )
    verification = verify_mask(
        mask,
        coordinate_mm,
        edges_mm,
        wavelength_nm,
        focus_mm,
        n_zones,
        formula,
        first_zone,
    )

    Image.fromarray(mask, mode="L").save(output_png, format="PNG", compress_level=9)
    write_boundaries_csv(output_csv, edges_mm)

    metadata = {
        "schema": "fzp-zone-mask/v1",
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "case_id": args.case,
        "mask_type": "binary-amplitude-fresnel-zone-plate",
        "pixel_semantics": {"255": "open, transmittance 1", "0": "opaque, transmittance 0"},
        "parameters": {
            "design_wavelength_nm": wavelength_nm,
            "design_focus_mm": focus_mm,
            "illumination_wavelength_nm": float(case["lambda_i_nm"]),
            "zone_count": n_zones,
            "first_zone": first_zone,
            "open_zones": "odd",
            "closed_zones": "even",
            "outside_aperture": "opaque",
            "boundary_formula": "r_n = sqrt(n*lambda_d*f_d + (n*lambda_d/2)^2)",
            "formula_length_unit": "mm",
        },
        "geometry": {
            "aperture_radius_mm": float(edges_mm[-1]),
            "aperture_diameter_mm": float(2.0 * edges_mm[-1]),
            "first_boundary_radius_mm": float(edges_mm[0]),
            "outermost_zone_width_um": float((edges_mm[-1] - edges_mm[-2]) * 1000.0),
            "canvas_half_width_mm": float(abs(coordinate_mm[-1])),
        },
        "raster": {
            "width_px": int(mask.shape[1]),
            "height_px": int(mask.shape[0]),
            "mode": "8-bit grayscale binary",
            "sampling": "analytic transmission evaluated at pixel centers; no antialiasing",
            "pixel_pitch_um": float((coordinate_mm[1] - coordinate_mm[0]) * 1000.0),
        },
        "sources": [
            "config/cases.csv",
            "config/global.yaml",
            "scripts/zoneplate.py",
            "scripts/make_zone_plate_mask.py",
        ],
        "artifacts": {
            "image": output_png.relative_to(PROJECT_ROOT).as_posix(),
            "image_sha256": sha256_file(output_png),
            "boundary_table": output_csv.relative_to(PROJECT_ROOT).as_posix(),
            "boundary_table_sha256": sha256_file(output_csv),
        },
        "verification": verification,
    }
    output_json.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
