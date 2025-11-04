import json
from pathlib import Path
from typing import Dict, List, Any


def _segmentation_to_points_list(segmentation: List[List[float]]) -> List[List[Dict[str, int]]]:
    """
    Convert COCO polygon segmentation(s) into list of lines, where each line is a list of {x,y} points.

    - segmentation: List of polygons. VIA-COCO may provide a single polygon list per instance.
    - Returns: List of lines (each line is a list of point dicts)
    """
    lines: List[List[Dict[str, int]]] = []
    for poly in segmentation:
        # poly is [x1, y1, x2, y2, ...]
        if not isinstance(poly, list) or len(poly) < 4:
            continue
        pts: List[Dict[str, int]] = []
        # ensure even length
        n = len(poly) - (len(poly) % 2)
        for i in range(0, n, 2):
            x = int(round(poly[i]))
            y = int(round(poly[i + 1]))
            pts.append({"x": x, "y": y})
        if len(pts) >= 2:
            lines.append(pts)
    return lines


def convert_via_coco_to_pmc_task6(input_json_path: Path, output_dir: Path) -> None:
    with input_json_path.open("r", encoding="utf-8") as f:
        coco = json.load(f)

    # Build image_id -> file_name mapping
    images = coco.get("images", [])
    image_id_to_name: Dict[Any, str] = {}
    for img in images:
        image_id_to_name[img.get("id")] = img.get("file_name")

    # Group annotations by image file_name (robust to duplicate IDs in VIA-COCO)
    ann_by_image_name: Dict[str, List[Dict[str, Any]]] = {}
    for ann in coco.get("annotations", []):
        img_id = ann.get("image_id")
        file_name = image_id_to_name.get(img_id, f"image_{img_id}.jpg")
        ann_by_image_name.setdefault(file_name, []).append(ann)

    output_dir.mkdir(parents=True, exist_ok=True)

    for file_name, ann_list in ann_by_image_name.items():
        # Use file_name stem to distinguish images
        stem = Path(file_name).stem

        # For each annotation instance, get its polygon(s) and convert to a line
        lines: List[List[Dict[str, int]]] = []
        for ann in ann_list:
            seg = ann.get("segmentation", [])
            # COCO allows list of lists; normalize to List[List[float]]
            if seg and isinstance(seg[0], (int, float)):
                seg = [seg]  # wrap single polygon
            instance_lines = _segmentation_to_points_list(seg)
            lines.extend(instance_lines)

        # Build minimal PMC/task6 JSON compatible with parse_line_data_pmc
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

        out_path = output_dir / f"{stem}.json"
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(task6, f, ensure_ascii=False)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Convert VIA-COCO to PMC/task6 JSONs (one per image)")
    parser.add_argument("input", type=str, help="Path to VIA-COCO JSON file")
    parser.add_argument("--out-dir", type=str, default="pmc_task6", help="Directory to write PMC/task6 JSONs")
    args = parser.parse_args()

    input_json = Path(args.input)
    out_dir = Path(args.out_dir)
    convert_via_coco_to_pmc_task6(input_json, out_dir)
    print(f"Converted to PMC/task6 JSONs at: {out_dir}")


