import json
import pandas as pd
import pytesseract
from PIL import Image
import numpy as np


def extract_axis_titles_from_json(label_coords_path, image_path):
    """
    从 label_coordinates.json 中提取坐标轴标题区域并进行 OCR 识别

    Args:
        label_coords_path: label_coordinates.json 文件路径
        image_path: 原始图像路径

    Returns:
        x_title: X轴标题文本
        y_title: Y轴标题文本
    """
    # 1. 读取检测结果
    with open(label_coords_path, 'r') as f:
        coords = json.load(f)

    # 2. 提取 X 轴标题坐标（直接使用 x_title_0）
    x_title_coords = coords.get("x_title_0")

    # 3. 提取 Y 轴标题坐标（合并多个 y_title 框，取最大包围框）
    y_title_keys = [k for k in coords.keys() if k.startswith("y_title_")]
    if y_title_keys:
        y_title_boxes = [coords[k] for k in y_title_keys]
        # 计算最大包围框：[min_x1, min_y1, max_x2, max_y2]
        y_title_coords = [
            min(box[0] for box in y_title_boxes),
            min(box[1] for box in y_title_boxes),
            max(box[2] for box in y_title_boxes),
            max(box[3] for box in y_title_boxes)
        ]
    else:
        y_title_coords = None

    # 4. 对标题区域进行 OCR 识别
    img = Image.open(image_path)

    # X 轴标题识别
    x_title = ""
    if x_title_coords:
        x1, y1, x2, y2 = [int(c) for c in x_title_coords]
        x_title_img = img.crop((x1, y1, x2, y2))
        # 预处理：灰度化 + 二值化（提升识别精度）
        x_title_img = x_title_img.convert("L")
        x_title_img = x_title_img.point(lambda x: 0 if x < 180 else 255, "1")
        # OCR 识别（保留字母、数字、括号、单位符号）
        custom_config = r'--oem 3 --psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789().,/-'
        x_title = pytesseract.image_to_string(x_title_img, config=custom_config).strip()

    # Y 轴标题识别（垂直文本需旋转）
    y_title = ""
    if y_title_coords:
        x1, y1, x2, y2 = [int(c) for c in y_title_coords]
        y_title_img = img.crop((x1, y1, x2, y2))
        # 旋转90度（Y轴标题通常垂直排列）
        y_title_img = y_title_img.rotate(90, expand=True)
        # 预处理
        y_title_img = y_title_img.convert("L")
        y_title_img = y_title_img.point(lambda x: 0 if x < 180 else 255, "1")
        # OCR 识别（支持上下标符号）
        custom_config = r'--oem 3 --psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789().,/-¹²³⁻'
        y_title = pytesseract.image_to_string(y_title_img, config=custom_config).strip()

    return x_title, y_title


def fill_titles_to_csv(csv_path, x_title, y_title):
    """
    将识别的标题填入 CSV 表格的 x-label 和 y-label 列

    Args:
        csv_path: extractor.csv 文件路径
        x_title: X轴标题
        y_title: Y轴标题
    """
    # 读取现有表格
    df = pd.read_csv(csv_path)

    # 填充标题列（若为空或 NaN）
    if "x-label" not in df.columns:
        df["x-label"] = ""
    if "y-label" not in df.columns:
        df["y-label"] = ""

    df["x-label"] = x_title
    df["y-label"] = y_title

    # 保存更新后的表格
    df.to_csv(csv_path, index=False)
    print(f"✅ 已成功填充标题：")
    print(f"   x-label = '{x_title}'")
    print(f"   y-label = '{y_title}'")
    print(f"   保存路径: {csv_path}")


# ============ 主执行流程 ============
if __name__ == "__main__":
    # 配置文件路径（请根据实际路径修改）
    label_coords_path = "/root/autodl-tmp/extract-line-chart-data-main/output_results/run_a46a399f/input1/chartdete/label_coordinates.json"
    image_path = "/root/autodl-tmp/input1.jpeg"
    csv_path = "/root/autodl-tmp/extract-line-chart-data-main/output_results/run_a46a399f/input1/extractor.csv"

    # 步骤1：从检测结果中提取标题区域并 OCR 识别
    x_title, y_title = extract_axis_titles_from_json(label_coords_path, image_path)

    # 步骤2：填充到表格
    fill_titles_to_csv(csv_path, x_title, y_title)