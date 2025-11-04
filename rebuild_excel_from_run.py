import os
import json
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd


def parse_filename_from_dirname(dirname: str) -> Dict[str, str]:
    """
    Lightweight parser to extract DOI, Figure, Sub-figure from a directory name.
    Mirrors the behavior of plextract.app.parse_filename but without importing heavy modules.
    """
    name_without_ext = dirname
    parts = name_without_ext.split("_")

    result = {
        "doi": "/",
        "figure": "/",
        "sub_figure": "/",
    }

    if len(parts) >= 2:
        fig_idx = -1
        for i, part in enumerate(parts):
            if part.lower().startswith("fig"):
                fig_idx = i
                break

        if fig_idx > 0:
            result["doi"] = "_".join(parts[:fig_idx])
            result["figure"] = parts[fig_idx]
            if fig_idx + 1 < len(parts):
                result["sub_figure"] = "_".join(parts[fig_idx + 1 :])
        else:
            result["doi"] = parts[0]
            if len(parts) > 1:
                result["figure"] = "_".join(parts[1:])
    elif len(parts) == 1:
        result["doi"] = parts[0]

    return result


def format_coordinates(points: List[Tuple[float, float]]) -> str:
    if not points:
        return ""
    sorted_points = sorted(points, key=lambda p: p[0])
    return "\n".join(f"{x:.6f} {y:.6f}" for x, y in sorted_points)


def smart_title(text: str) -> str:
    if not text:
        return ""
    # Minimal cleanup similar to plextract.output_formatter.smart_remove_spaces(title)
    text = text.replace(" ( ", "(").replace(" )", ")")
    text = text.replace("( ", "(").replace(" )", ")")
    # Handle common units spacing
    text = text.replace("° C", "℃").replace("°C", "℃")
    return " ".join(text.split()).strip()


def rebuild_excel_for_run(run_dir: str, output_filename: str = "extractor.xlsx") -> str:
    run_path = Path(run_dir)
    if not run_path.exists() or not run_path.is_dir():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    rows: List[Dict[str, str]] = []

    for item in sorted(run_path.iterdir()):
        if not item.is_dir():
            continue

        dirname = item.name
        info = parse_filename_from_dirname(dirname)

        converted_dir = item / "converted_datapoints"
        vlm_dir = item / "vlm_matching"

        data_with_legends_path = converted_dir / "data_with_legends.json"
        data_json_path = converted_dir / "data.json"
        vlm_json_path = vlm_dir / "vlm_legend_matching.json"

        if not converted_dir.exists() or not data_json_path.exists():
            # Skip if essential data missing
            continue

        # Load data.json
        with open(data_json_path, "r", encoding="utf-8") as f:
            data_dict = json.load(f)  # { line_x: [[x,y], ...], ... }

        # Load VLM results (preferred for labels)
        vlm_legends: Dict[str, str] = {}
        vlm_x_label = ""
        vlm_y_label = ""
        if vlm_json_path.exists():
            try:
                with open(vlm_json_path, "r", encoding="utf-8") as f:
                    vlm_data = json.load(f)
                vlm_legends = vlm_data.get("legends", {}) or {}
                vlm_x_label = vlm_data.get("x_label", "") or ""
                vlm_y_label = vlm_data.get("y_label", "") or ""
            except Exception:
                pass

        # If data_with_legends exists, it already contains legends; but we still enforce VLM x/y labels
        # Build rows per line
        for line_key, pts in data_dict.items():
            legend_text = vlm_legends.get(line_key, line_key)

            # Support two data formats: list of [x, y] or list of {"x":..., "y":...}
            parsed_points: List[Tuple[float, float]] = []
            for p in pts:
                if isinstance(p, dict) and "x" in p and "y" in p:
                    parsed_points.append((float(p["x"]), float(p["y"])) )
                elif isinstance(p, (list, tuple)) and len(p) >= 2:
                    parsed_points.append((float(p[0]), float(p[1])))
                else:
                    # Skip malformed point
                    continue

            row = {
                "DOI": info["doi"],
                "Figure": info["figure"],
                "Sub-figure": info["sub_figure"],
                "Legend": legend_text.replace(" ", ""),  # legend compact
                "X-label": smart_title(vlm_x_label),
                "Y-label": smart_title(vlm_y_label),
                "Values": format_coordinates(parsed_points),
                "Note": "",
            }
            rows.append(row)

    df = pd.DataFrame(
        rows,
        columns=[
            "DOI",
            "Figure",
            "Sub-figure",
            "Legend",
            "X-label",
            "Y-label",
            "Values",
            "Note",
        ],
    )

    out_path = str(Path(run_dir) / output_filename)
    df.to_excel(out_path, index=False, engine="openpyxl")
    return out_path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Rebuild extractor.xlsx from an existing run directory using VLM axis labels.")
    parser.add_argument("run_dir", help="Path to the run directory (e.g., output_results/run_xxx)")
    parser.add_argument("--output", default="extractor.xlsx", help="Output Excel filename (default: extractor.xlsx)")
    args = parser.parse_args()

    path = rebuild_excel_for_run(args.run_dir, args.output)
    print(f"✅ Excel rebuilt at: {path}")


