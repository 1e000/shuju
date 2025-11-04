import csv
import json
from pathlib import Path
from typing import Dict, List


def parse_region_shape_attributes(attr_str: str) -> List[Dict[str, int]]:
    """
    Parse VIA CSV region_shape_attributes JSON string with keys:
    - name: "polygon"
    - all_points_x: [...]
    - all_points_y: [...]
    Return list of {x,y} points.
    """
    try:
        data = json.loads(attr_str)
    except Exception:
        return []
    if not isinstance(data, dict):
        return []
    xs = data.get("all_points_x", [])
    ys = data.get("all_points_y", [])
    if not isinstance(xs, list) or not isinstance(ys, list) or len(xs) != len(ys):
        return []
    points = []
    for x, y in zip(xs, ys):
        try:
            points.append({"x": int(round(x)), "y": int(round(y))})
        except Exception:
            continue
    return points


def convert_via_csv_to_pmc_task6(csv_path: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    # filename -> list of lines (each line = list of {x,y})
    file_to_lines: Dict[str, List[List[Dict[str, int]]]] = {}

    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            filename = row.get("filename")
            attr = row.get("region_shape_attributes", "{}")
            if not filename:
                continue
            points = parse_region_shape_attributes(attr)
            if not points:
                continue
            file_to_lines.setdefault(filename, []).append(points)

    for filename, lines in file_to_lines.items():
        task6 = {
            "task6": {
                "output": {
                    "data series": [{"name": f"line_{i+1}"} for i in range(len(lines))],
                    "visual elements": {
                        "lines": lines
                    }
                }
            }
        }
        out_path = output_dir / f"{Path(filename).stem}.json"
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(task6, f, ensure_ascii=False)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Convert VIA CSV to PMC/task6 JSONs (one per image)")
    parser.add_argument("input", type=str, help="Path to VIA CSV file")
    parser.add_argument("--out-dir", type=str, default="pmc_task6_csv", help="Output directory")
    args = parser.parse_args()

    convert_via_csv_to_pmc_task6(Path(args.input), Path(args.out_dir))
    print(f"Converted to PMC/task6 JSONs at: {args.out_dir}")




