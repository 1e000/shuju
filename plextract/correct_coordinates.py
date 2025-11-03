
"""
坐标校正模块（本地版）
"""
import os
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import re
import numpy as np


def parse_tick_value(text):
    """
    解析刻度标签为数值（支持多种格式）

    支持格式：
    - 标准数字：1.5, 100, -0.5
    - 科学计数法：1e-9, 2.5E3, 1.5e-10
    - 指数格式：10^-3, 10^2
    - 乘法格式：1.5×10^-3, 2×10^5

    Args:
        text: 刻度标签字符串

    Returns:
        float: 解析后的数值，失败返回 None
    """
    text = str(text).strip()

    # 处理空值
    if not text or text.lower() in ['nan', 'none', '']:
        return None

    # 方法 1：Python 原生科学计数法（1e-9, 2.5E3）
    try:
        return float(text)
    except ValueError:
        pass

    # 方法 2：10^x 格式（10^-3, 10^2）
    match = re.match(r'^10\^([+-]?\d+)$', text)
    if match:
        exponent = int(match.group(1))
        return 10.0 ** exponent

    # 方法 3：a×10^b 格式（1.5×10^-3, 2×10^5）
    match = re.match(r'^([\d.]+)\s*[×x]\s*10\^([+-]?\d+)$', text)
    if match:
        base = float(match.group(1))
        exponent = int(match.group(2))
        return base * (10.0 ** exponent)

    # 方法 4：处理千分位逗号（1,000 → 1000）
    try:
        return float(text.replace(',', ''))
    except ValueError:
        pass

    print(f"    ⚠️  无法解析刻度值: '{text}'")
    return None



def is_log_scale(axis_label: str, tick_values: list) -> bool:
    """
    判断坐标轴是否为对数刻度

    判断依据：
    1. 标签中包含 "log" 关键词
    2. 刻度值包含科学计数法（如 1E-10, 1E-4）
    3. 刻度值跨越多个数量级

    Args:
        axis_label: 坐标轴标签
        tick_values: 刻度值列表

    Returns:
        bool: 是否为对数刻度
    """
    # 1. 检查标签
    if axis_label and "log" in axis_label.lower():
        return True

    # 2. 检查刻度值格式（科学计数法）
    if any(isinstance(v, str) and ("e-" in v.lower() or "e+" in v.lower()) for v in tick_values):
        return True

    # 3. 检查数值范围（跨越3个以上数量级）
    try:
        numeric_values = [float(v) for v in tick_values if v and float(v) > 0]
        if len(numeric_values) >= 2:
            max_val = max(numeric_values)
            min_val = min(numeric_values)
            if max_val / min_val > 1000:  # 跨越3个数量级
                return True
    except:
        pass

    return False


def correct_x_axis(x_pixels: list, x_tick_pixels: list, x_tick_values: list, x_label: str = "") -> list:
    """
    修正X轴坐标（支持线性和对数刻度）

    Args:
        x_pixels: 待转换的像素X坐标列表
        x_tick_pixels: X轴刻度的像素位置
        x_tick_values: X轴刻度的实际值
        x_label: X轴标签（用于判断是否为对数刻度）

    Returns:
        list: 修正后的X坐标值
    """
    if not x_tick_pixels or not x_tick_values:
        return x_pixels

    # 判断是否为对数坐标轴
    is_log = is_log_scale(x_label, x_tick_values)

    # 转换刻度值为浮点数
    try:
        tick_values = np.array([float(v) for v in x_tick_values], dtype=np.float64)
        tick_pixels = np.array(x_tick_pixels, dtype=np.float64)
    except:
        print("⚠️ X轴刻度值转换失败，使用原始像素坐标")
        return x_pixels

    if is_log:
        # 对数刻度：转换为对数空间进行拟合
        # 避免 log(0) 错误
        tick_values = np.where(tick_values > 0, tick_values, 1e-10)
        log_tick_values = np.log10(tick_values)

        # 线性拟合：像素 -> log(值)
        coeffs = np.polyfit(tick_pixels, log_tick_values, deg=1)
        poly_func = np.poly1d(coeffs)

        # 转换目标像素坐标
        x_pixels_array = np.array(x_pixels, dtype=np.float64)
        log_x_values = poly_func(x_pixels_array)

        # 转换回真实值：10^log(x)
        x_values = np.power(10, log_x_values)

        # print(f"✅ X轴使用对数刻度转换")
        # print(f"   刻度范围: {tick_values.min():.2e} ~ {tick_values.max():.2e}")

    else:
        # 线性刻度：直接线性拟合
        coeffs = np.polyfit(tick_pixels, tick_values, deg=1)
        poly_func = np.poly1d(coeffs)

        x_pixels_array = np.array(x_pixels, dtype=np.float64)
        x_values = poly_func(x_pixels_array)

        print(f"✅ X轴使用线性刻度转换")
        print(f"   刻度范围: {tick_values.min():.2f} ~ {tick_values.max():.2f}")

    return x_values.tolist()


def correct_y_axis(y_pixels: list, y_tick_pixels: list, y_tick_values: list, y_label: str = "") -> list:
    """
    修正Y轴坐标（支持线性和对数刻度）

    Args:
        y_pixels: 待转换的像素Y坐标列表
        y_tick_pixels: Y轴刻度的像素位置
        y_tick_values: Y轴刻度的实际值
        y_label: Y轴标签（用于判断是否为对数刻度）

    Returns:
        list: 修正后的Y坐标值
    """
    if not y_tick_pixels or not y_tick_values:
        return y_pixels

    # 判断是否为对数坐标轴
    is_log = is_log_scale(y_label, y_tick_values)

    # 转换刻度值为浮点数
    try:
        tick_values = np.array([float(v) for v in y_tick_values], dtype=np.float64)
        tick_pixels = np.array(y_tick_pixels, dtype=np.float64)
    except:
        print("⚠️ Y轴刻度值转换失败，使用原始像素坐标")
        return y_pixels

    if is_log:
        # 对数刻度
        tick_values = np.where(tick_values > 0, tick_values, 1e-10)
        log_tick_values = np.log10(tick_values)

        coeffs = np.polyfit(tick_pixels, log_tick_values, deg=1)
        poly_func = np.poly1d(coeffs)

        y_pixels_array = np.array(y_pixels, dtype=np.float64)
        log_y_values = poly_func(y_pixels_array)
        y_values = np.power(10, log_y_values)

        print(f"✅ Y轴使用对数刻度转换")
        print(f"   刻度范围: {tick_values.min():.2e} ~ {tick_values.max():.2e}")

    else:
        # 线性刻度
        coeffs = np.polyfit(tick_pixels, tick_values, deg=1)
        poly_func = np.poly1d(coeffs)

        y_pixels_array = np.array(y_pixels, dtype=np.float64)
        y_values = poly_func(y_pixels_array)

        print(f"✅ Y轴使用线性刻度转换")
        print(f"   刻度范围: {tick_values.min():.2f} ~ {tick_values.max():.2f}")

    return y_values.tolist()


def is_log_scale(axis_label: str, tick_values: list) -> bool:
    """
    判断坐标轴是否为对数刻度

    判断依据：
    1. 标签中包含 "log" 关键词
    2. 刻度值包含科学计数法（如 1E-10, 1E-4）
    3. 刻度值跨越多个数量级

    Args:
        axis_label: 坐标轴标签（如 "Time (s)"）
        tick_values: 刻度值列表（如 [1e-10, 1e-8, 1e-6]）

    Returns:
        bool: 是否为对数刻度
    """
    # 1. 检查标签
    if axis_label and "log" in axis_label.lower():
        return True

    # 2. 检查刻度值格式（科学计数法）
    if any(isinstance(v, str) and ("e-" in str(v).lower() or "e+" in str(v).lower()) for v in tick_values):
        return True

    # 3. 检查数值范围（跨越3个以上数量级）
    try:
        numeric_values = [float(v) for v in tick_values if v and float(v) > 0]
        if len(numeric_values) >= 2:
            max_val = max(numeric_values)
            min_val = min(numeric_values)
            if max_val / min_val > 1000:  # 跨越3个数量级
                return True
    except:
        pass

    return False


def sort_and_check_labels(
        label_coordinates: dict,
        axis_label_texts: dict,
        img_key: str,
        x_label: str = "",
        y_label: str = ""
):
    """
    排序并检查坐标标签（修复版）

    关键修复：
    1. X/Y 轴都按像素位置排序（保证空间顺序）
    2. 排序后验证物理值的单调性（检测配对错误）
    """
    print(f"\n  🔍 开始整理刻度标签...")

    # ========================================
    # 第一步：提取所有刻度的 (key, pixel, value) 三元组
    # ========================================
    x_labels_raw = []  # [(key, pixel_x, text), ...]
    y_labels_raw = []  # [(key, pixel_y, text), ...]

    for key, text in axis_label_texts.items():
        if "xlabel" in key and key in label_coordinates:
            coords = label_coordinates[key]
            if len(coords) >= 4:
                pixel_x = (coords[0] + coords[2]) / 2  # 中心点 X 坐标
                x_labels_raw.append((key, pixel_x, text))
                print(f"    📍 {key}: 像素X={pixel_x:.1f}, OCR='{text}'")

        elif "ylabel" in key and key in label_coordinates:
            coords = label_coordinates[key]
            if len(coords) >= 4:
                pixel_y = (coords[1] + coords[3]) / 2  # 中心点 Y 坐标
                y_labels_raw.append((key, pixel_y, text))
                print(f"    📍 {key}: 像素Y={pixel_y:.1f}, OCR='{text}'")

    # ========================================
    # 第二步：按像素位置排序（X 和 Y 轴都是！）
    # ========================================
    x_labels_raw.sort(key=lambda x: x[1])  # 按 pixel_x 升序
    y_labels_raw.sort(key=lambda x: x[1])  # 按 pixel_y 升序（图像坐标系，Y 向下）

    print(f"\n  📊 排序后的刻度（按像素位置）:")
    print(f"    X 轴 ({len(x_labels_raw)} 个):")
    for key, pixel, text in x_labels_raw:
        print(f"      {key}: 像素={pixel:.1f}, OCR='{text}'")

    print(f"    Y 轴 ({len(y_labels_raw)} 个):")
    for key, pixel, text in y_labels_raw:
        print(f"      {key}: 像素={pixel:.1f}, OCR='{text}'")

    # ========================================
    # 第三步：转换为 (pixel, value) 格式并验证
    # ========================================
    x_labels = []
    y_labels = []

    for key, pixel, text in x_labels_raw:
        try:
            value = float(text)
            x_labels.append((pixel, value))
        except ValueError:
            print(f"    ⚠️  {key}: 无法转换 '{text}' 为数值，跳过")

    for key, pixel, text in y_labels_raw:
        try:
            value = float(text)
            y_labels.append((pixel, value))
        except ValueError:
            print(f"    ⚠️  {key}: 无法转换 '{text}' 为数值，跳过")

    # ========================================
    # 第四步：验证单调性（检测配对错误）
    # ========================================
    print(f"\n  🔍 验证刻度单调性:")

    # 验证 X 轴
    if len(x_labels) >= 2:
        x_pixels = [p for p, _ in x_labels]
        x_values = [v for _, v in x_labels]
        x_monotonic = all(x_values[i] <= x_values[i + 1] for i in range(len(x_values) - 1))

        print(f"    X 轴:")
        print(f"      像素: {x_pixels[0]:.1f} → {x_pixels[-1]:.1f}")
        print(f"      值: {x_values[0]:.2e} → {x_values[-1]:.2e}")
        print(f"      单调性: {'✅ 单调递增' if x_monotonic else '❌ 非单调'}")

        if not x_monotonic:
            print(f"      ⚠️  警告：X 轴刻度值非单调递增，可能存在 OCR 错误！")

    # 验证 Y 轴
    if len(y_labels) >= 2:
        y_pixels = [p for p, _ in y_labels]
        y_values = [v for _, v in y_labels]

        # ✅ 关键：图像坐标系中，Y 像素向下，物理 Y 应该向上
        # 所以排序后（像素从小到大），物理值应该从大到小
        y_monotonic_decreasing = all(y_values[i] >= y_values[i + 1] for i in range(len(y_values) - 1))

        print(f"    Y 轴:")
        print(f"      像素: {y_pixels[0]:.1f} (顶部) → {y_pixels[-1]:.1f} (底部)")
        print(f"      值: {y_values[0]:.2f} → {y_values[-1]:.2f}")
        print(f"      单调性: {'✅ 单调递减' if y_monotonic_decreasing else '❌ 非单调/递增'}")

        if not y_monotonic_decreasing:
            print(f"      ⚠️  警告：Y 轴刻度值未单调递减！")
            print(f"          期望：像素向下（增大）时，值向上（减小）")
            print(
                f"          实际：{'单调递增' if all(y_values[i] <= y_values[i + 1] for i in range(len(y_values) - 1)) else '乱序'}")

    # ========================================
    # 第五步：检测对数坐标轴
    # ========================================
    x_values = [val for _, val in x_labels]
    y_values = [val for _, val in y_labels]

    x_is_log = is_log_scale(x_label, x_values)
    y_is_log = is_log_scale(y_label, y_values)

    if x_is_log:
        print(f"  🔍 检测到 X 轴为对数坐标")
    if y_is_log:
        print(f"  🔍 检测到 Y 轴为对数坐标")

    return {
        "xs": x_labels,
        "ys": y_labels,
        "x_is_log": x_is_log,
        "y_is_log": y_is_log
    }


def calc_conversion(coord_val_map: dict):
    """
    计算像素到真实值的转换系数

    Returns:
        {
            "x": {"slope": ..., "intercept": ..., "is_log": bool, "tick_values": [...]},
            "y": {"slope": ..., "intercept": ..., "is_log": bool, "tick_values": [...]}
        }
    """

    def get_best_fit(points, is_log=False, direction="x"):
        if len(points) < 2:
            raise ValueError(f"Need at least 2 points for {direction}-axis conversion")

        pixels = np.array([p[0] for p in points])
        values = np.array([p[1] for p in points])

        if is_log:
            # ✅ 对数轴：先对值取对数，再线性拟合
            log_values = np.log10(np.maximum(values, 1e-10))  # 避免 log(0)
            slope, intercept = np.polyfit(pixels, log_values, 1)
        else:
            # 线性轴：直接拟合
            slope, intercept = np.polyfit(pixels, values, 1)

        return {"slope": slope, "intercept": intercept, "is_log": is_log}

    x_conversion = get_best_fit(
        coord_val_map["xs"],
        is_log=coord_val_map.get("x_is_log", False)
    )
    y_conversion = get_best_fit(
        coord_val_map["ys"],
        is_log=coord_val_map.get("y_is_log", False),
        direction="y"
    )

    # ✅ 提取刻度值（从 coord_val_map 中获取）
    x_tick_values = [v for _, v in coord_val_map["xs"]]
    y_tick_values = [v for _, v in coord_val_map["ys"]]

    # ✅ 添加 tick_values 到返回结果
    x_conversion["tick_values"] = x_tick_values
    y_conversion["tick_values"] = y_tick_values

    return {"x": x_conversion, "y": y_conversion}


# def convert_data_points(
#         conversions: dict,
#         output_dir: str,
#         chartdete_pred: dict,
#         lineformer_result: dict,
#         min_samples: int = 128
# ):
#     print("  📊 转换数据点坐标...")
#
#     all_lineseries = lineformer_result.get("points_array", [])
#     converted_lineseries = {}
#     all_curves = []
#
#     x_conv = conversions["x"]
#     y_conv = conversions["y"]
#
#     for idx, line_points in enumerate(all_lineseries):
#         series_name = f"line_{idx}"
#         converted_points = []
#
#         for point in line_points:
#             # ✅ 直接使用原始像素坐标（不减去 origin）
#             pixel_x = point[0]
#             pixel_y = point[1]
#
#             # ✅ 应用转换系数
#             if x_conv.get("is_log", False):
#                 log_x = pixel_x * x_conv["slope"] + x_conv["intercept"]
#                 real_x = 10 ** log_x
#             else:
#                 real_x = pixel_x * x_conv["slope"] + x_conv["intercept"]
#
#             if y_conv.get("is_log", False):
#                 log_y = pixel_y * y_conv["slope"] + y_conv["intercept"]
#                 real_y = 10 ** log_y
#             else:
#                 real_y = pixel_y * y_conv["slope"] + y_conv["intercept"]
#
#             converted_points.append((real_x, real_y))
#
#         # 后续处理保持不变...
#         converted_points.sort(key=lambda p: p[0])
#
#         # 采样处理
#         num_points = len(converted_points)
#         if num_points < min_samples:
#             # 插值补点
#             new_points = []
#             for i in range(len(converted_points) - 1):
#                 x1, y1 = converted_points[i]
#                 x2, y2 = converted_points[i + 1]
#                 new_points.append((x1, y1))
#
#                 num_insert = max(1, (min_samples - num_points) // (len(converted_points) - 1))
#                 for j in range(1, num_insert + 1):
#                     t = j / (num_insert + 1)
#                     x_interp = x1 + t * (x2 - x1)
#                     y_interp = y1 + t * (y2 - y1)
#                     new_points.append((x_interp, y_interp))
#
#             new_points.append(converted_points[-1])
#             converted_points = sorted(new_points, key=lambda p: p[0])[:min_samples]
#
#         elif num_points > min_samples:
#             step = num_points / min_samples
#             converted_points = [converted_points[int(i * step)] for i in range(min_samples)]
#
#         converted_lineseries[series_name] = [{"x": x, "y": y} for x, y in converted_points]
#
#         all_curves.append({
#             "sample": series_name,
#             "point_coordinates": converted_points
#         })
#
#     # 保存和可视化部分保持不变
#     dest_folder = os.path.join(output_dir, "converted_datapoints")
#     os.makedirs(dest_folder, exist_ok=True)
#
#     json_path = os.path.join(dest_folder, "data.json")
#     with open(json_path, "w") as f:
#         json.dump(converted_lineseries, f, indent=4)
#
#     plt.figure(figsize=(10, 6))
#     for series_name, points in converted_lineseries.items():
#         x_vals = [p["x"] for p in points]
#         y_vals = [p["y"] for p in points]
#         plt.plot(x_vals, y_vals, label=series_name, marker='o', markersize=2)
#
#     plt.xlabel("X-axis")
#     plt.ylabel("Y-axis")
#     plt.legend()
#     plt.grid(True, alpha=0.3)
#
#     plot_path = os.path.join(dest_folder, "plot.png")
#     plt.savefig(plot_path, dpi=150, bbox_inches='tight')
#     plt.close()
#
#     print(f"  ✅ 数据已保存至: {json_path}")
#     print(f"  ✅ 可视化已保存至: {plot_path}")
#
#     return all_curves
def convert_data_points(
        conversions: dict,
        output_dir: str,
        chartdete_pred: dict,
        lineformer_result: dict,
        min_samples: int = 128
):
    """
    转换数据点（像素 → 物理坐标）

    ✅ 修复内容：
    1. 对数坐标轴使用对数空间插值
    2. 可视化时使用对数刻度
    """
    print("  📊 转换数据点坐标...")

    print(f"\n  🔍 检查 conversions 结构:")
    print(
        f"      X 轴: slope={conversions['x'].get('slope')}, intercept={conversions['x'].get('intercept')}, is_log={conversions['x'].get('is_log')}")
    print(f"      X 刻度值: {conversions['x'].get('tick_values', '❌ 缺失')}")
    print(
        f"      Y 轴: slope={conversions['y'].get('slope')}, intercept={conversions['y'].get('intercept')}, is_log={conversions['y'].get('is_log')}")
    print(f"      Y 刻度值: {conversions['y'].get('tick_values', '❌ 缺失')}\n")

    all_lineseries = lineformer_result.get("points_array", [])
    converted_lineseries = {}
    all_curves = []

    x_conv = conversions["x"]
    y_conv = conversions["y"]

    # ✅ 获取对数轴标志
    x_is_log = x_conv.get("is_log", False)
    y_is_log = y_conv.get("is_log", False)

    for idx, line_points in enumerate(all_lineseries):
        series_name = f"line_{idx}"
        converted_points = []

        # ========================
        # 1. 像素坐标 → 物理坐标
        # ========================
        for point in line_points:
            pixel_x = point[0]
            pixel_y = point[1]

            # 应用转换系数
            if x_is_log:
                log_x = pixel_x * x_conv["slope"] + x_conv["intercept"]
                real_x = 10 ** log_x
            else:
                real_x = pixel_x * x_conv["slope"] + x_conv["intercept"]

            if y_is_log:
                log_y = pixel_y * y_conv["slope"] + y_conv["intercept"]
                real_y = 10 ** log_y
            else:
                real_y = pixel_y * y_conv["slope"] + y_conv["intercept"]

            converted_points.append((real_x, real_y))

        # 按 X 排序
        converted_points.sort(key=lambda p: p[0])

        # ========================
        # 2. 采样处理（插值/降采样）
        # ========================
        num_points = len(converted_points)

        if num_points < min_samples:
            # ✅ 插值补点（根据坐标轴类型选择插值空间）
            new_points = []
            for i in range(len(converted_points) - 1):
                x1, y1 = converted_points[i]
                x2, y2 = converted_points[i + 1]
                new_points.append((x1, y1))

                num_insert = max(1, (min_samples - num_points) // (len(converted_points) - 1))

                for j in range(1, num_insert + 1):
                    t = j / (num_insert + 1)

                    # ✅ X 轴插值（对数空间或线性空间）
                    if x_is_log and x1 > 0 and x2 > 0:
                        # 对数空间插值：log(x) = (1-t)*log(x1) + t*log(x2)
                        log_x1 = np.log10(x1)
                        log_x2 = np.log10(x2)
                        log_x_interp = log_x1 + t * (log_x2 - log_x1)
                        x_interp = 10 ** log_x_interp
                    else:
                        # 线性空间插值
                        x_interp = x1 + t * (x2 - x1)

                    # ✅ Y 轴插值（同理）
                    if y_is_log and y1 > 0 and y2 > 0:
                        log_y1 = np.log10(y1)
                        log_y2 = np.log10(y2)
                        log_y_interp = log_y1 + t * (log_y2 - log_y1)
                        y_interp = 10 ** log_y_interp
                    else:
                        y_interp = y1 + t * (y2 - y1)

                    new_points.append((x_interp, y_interp))

            new_points.append(converted_points[-1])
            converted_points = sorted(new_points, key=lambda p: p[0])[:min_samples]

        elif num_points > min_samples:
            # 降采样
            step = num_points / min_samples
            converted_points = [converted_points[int(i * step)] for i in range(min_samples)]

        # 保存结果
        converted_lineseries[series_name] = [{"x": x, "y": y} for x, y in converted_points]

        all_curves.append({
            "sample": series_name,
            "point_coordinates": converted_points
        })

    # ========================
    # 3. 保存数据
    # ========================
    dest_folder = os.path.join(output_dir, "converted_datapoints")
    os.makedirs(dest_folder, exist_ok=True)

    json_path = os.path.join(dest_folder, "data.json")
    with open(json_path, "w") as f:
        json.dump(converted_lineseries, f, indent=4)

    # ========================
    # 4. ✅ 修复：可视化使用正确的刻度和标签
    # ========================
    fig, ax = plt.subplots(figsize=(12, 8))

    # 绘制曲线
    colors = plt.cm.tab10(np.linspace(0, 1, len(converted_lineseries)))
    for idx, (series_name, points) in enumerate(converted_lineseries.items()):
        x_vals = [p["x"] for p in points]
        y_vals = [p["y"] for p in points]
        ax.plot(x_vals, y_vals,
                label=series_name,
                marker='o',
                markersize=2,
                linewidth=1.5,
                color=colors[idx],
                alpha=0.8)

    # ✅ 获取原始刻度值（从 conversions 中提取）
    x_tick_values = sorted([v for v in x_conv.get("tick_values", [])])
    y_tick_values = sorted([v for v in y_conv.get("tick_values", [])])

    # ✅ 设置坐标轴类型和刻度
    if x_is_log:
        ax.set_xscale('log')
        if x_tick_values:
            # 使用原始刻度值
            ax.set_xticks(x_tick_values)
            ax.set_xticklabels([f"{v:.0e}" for v in x_tick_values], rotation=45)
        ax.set_xlabel("X-axis (log scale)", fontsize=12, fontweight='bold')
    else:
        if x_tick_values:
            ax.set_xticks(x_tick_values)
            ax.set_xticklabels([f"{v:.2f}" for v in x_tick_values], rotation=45)
        ax.set_xlabel("X-axis", fontsize=12, fontweight='bold')

    if y_is_log:
        ax.set_yscale('log')
        if y_tick_values:
            ax.set_yticks(y_tick_values)
            ax.set_yticklabels([f"{v:.0e}" for v in y_tick_values])
        ax.set_ylabel("Y-axis (log scale)", fontsize=12, fontweight='bold')
    else:
        if y_tick_values:
            ax.set_yticks(y_tick_values)
            ax.set_yticklabels([f"{v:.2f}" for v in y_tick_values])
        ax.set_ylabel("Y-axis", fontsize=12, fontweight='bold')

    # ✅ 设置坐标轴范围（使用刻度的最小/最大值）
    if x_tick_values:
        x_min, x_max = min(x_tick_values), max(x_tick_values)
        if x_is_log:
            ax.set_xlim(x_min * 0.8, x_max * 1.2)
        else:
            margin = (x_max - x_min) * 0.05
            ax.set_xlim(x_min - margin, x_max + margin)

    if y_tick_values:
        y_min, y_max = min(y_tick_values), max(y_tick_values)
        if y_is_log:
            ax.set_ylim(y_min * 0.8, y_max * 1.2)
        else:
            margin = (y_max - y_min) * 0.05
            ax.set_ylim(y_min - margin, y_max + margin)

    # 网格和图例
    ax.grid(True, alpha=0.3, which='both', linestyle='--', linewidth=0.5)
    ax.legend(loc='best', framealpha=0.9, fontsize=10)
    ax.set_title("Converted Data (Real Coordinates)", fontsize=14, fontweight='bold')

    plt.tight_layout()
    plot_path = os.path.join(dest_folder, "plot.png")
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"  ✅ 可视化已保存至: {plot_path}")

    # ✅ 新增：打印数据范围验证
    if all_curves:
        first_curve = all_curves[0]['point_coordinates']
        x_vals = [p[0] for p in first_curve]
        y_vals = [p[1] for p in first_curve]
        print(f"  📊 第一条曲线数据范围:")
        print(f"      X: {min(x_vals):.2e} ~ {max(x_vals):.2e}")
        print(f"      Y: {min(y_vals):.2e} ~ {max(y_vals):.2e}")

    return all_curves


def correct_coordinates(
    img_path: str,
    output_dir: str,
    chartdete_pred: dict,
    lineformer_pred: dict,
    axis_label_texts: dict,
    min_samples: int = 128,
    x_label: str = "",  # ✅ 新增参数
    y_label: str = ""   # ✅ 新增参数
):
    """
    坐标校正主函数（本地版）

    Args:
        img_path: 输入图像路径
        output_dir: 输出目录
        chartdete_pred: ChartDete 检测结果（包含 label_coordinates）
        lineformer_pred: LineFormer 提取结果
        min_samples: 每条曲线的最小采样点数
        axis_label_texts: OCR 识别的轴标签文本
        x_label: X轴标题（用于判断对数刻度）
        y_label: Y轴标题（用于判断对数刻度）

    Returns:
        校正后的结果字典
    """
    print("  🎯 开始坐标校正...")

    # ========================
    # 1. 验证输入数据
    # ========================
    if not axis_label_texts:
        print("    ⚠️  未提供 OCR 标签数据")
        return {"curves": []}

    # 获取 label_coordinates（从 chartdete_pred 或单独传入）
    label_coordinates = chartdete_pred.get("label_coordinates", {})
    if not label_coordinates:
        print("    ⚠️  缺少 label_coordinates，无法进行坐标校正")
        return {"curves": []}

    # ========================
    # 2. 排序并检查标签
    # ========================
    try:
        coord_val_map = sort_and_check_labels(
            label_coordinates=label_coordinates,
            axis_label_texts=axis_label_texts,
            img_key=os.path.basename(img_path),
            x_label=x_label,  # ✅ 传入X轴标题
            y_label=y_label   # ✅ 传入Y轴标题
        )

        if not coord_val_map["xs"] or not coord_val_map["ys"]:
            print("    ⚠️  X 或 Y 轴标签解析失败")
            return {"curves": []}

        print(f"    📊 X 轴标签数量: {len(coord_val_map['xs'])}")
        print(f"    📊 Y 轴标签数量: {len(coord_val_map['ys'])}")

        # ✅ 显示对数轴检测结果
        if coord_val_map.get("x_is_log"):
            x_values = [val for _, val in coord_val_map["xs"]]
            print(f"    🔍 检测到 X 轴为对数坐标（刻度: {x_values}）")
        if coord_val_map.get("y_is_log"):
            y_values = [val for _, val in coord_val_map["ys"]]
            print(f"    🔍 检测到 Y 轴为对数坐标（刻度: {y_values}）")

    except Exception as e:
        print(f"    ⚠️  标签排序失败: {e}")
        return {"curves": []}

    # ========================
    # 3. 计算转换系数
    # ========================
    try:
        conversions = calc_conversion(coord_val_map)
        x_log_info = " (对数轴)" if conversions['x'].get('is_log') else ""
        y_log_info = " (对数轴)" if conversions['y'].get('is_log') else ""
        print(
            f"    📐 X 轴转换: slope={conversions['x']['slope']:.6f}, intercept={conversions['x']['intercept']:.6f}{x_log_info}")
        print(
            f"    📐 Y 轴转换: slope={conversions['y']['slope']:.6f}, intercept={conversions['y']['intercept']:.6f}{y_log_info}")
    except Exception as e:
        print(f"    ⚠️  转换系数计算失败: {e}")
        return {"curves": []}

    # ========================
    # 4. 转换数据点
    # ========================
    try:
        corrected_curves = convert_data_points(
            conversions=conversions,
            output_dir=output_dir,
            chartdete_pred=chartdete_pred,
            lineformer_result=lineformer_pred,
            min_samples=min_samples
        )

        print(f"  ✅ 坐标校正完成，共 {len(corrected_curves)} 条曲线")

        # 返回符合要求的结果格式
        return {
            "figure_name": os.path.basename(img_path),
            "curves": corrected_curves
        }

    except Exception as e:
        print(f"    ❌ 数据点转换失败: {e}")
        import traceback
        traceback.print_exc()
        return {"curves": []}