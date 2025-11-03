
import os
import gc
import torch
import cv2
import uuid
import json
import numpy as np
from tqdm import tqdm
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import re  # ✅ 新增：用于文本提取正则

from .local_config import INPUT_DIR, OUTPUT_DIR
from .chartdete import ChartDete
from .lineformer import LineFormer
from .correct_coordinates import correct_coordinates
from .ocr_labels import ocr_axis_labels, get_ocr_model , crop_and_ocr# ✅ 新增：crop_and_ocr
from .output_formatter import format_output_excel
from .vlm_legend_matcher import process_single_chart_with_vlm


def verify_coordinate_scaling(img_path, lineformer_result, chartdete_result):
    """验证坐标缩放是否正确"""
    img = cv2.imread(img_path)
    h, w = img.shape[:2]

    # 检查 1：曲线坐标是否在图像范围内
    for curve in lineformer_result["dataseries"]:
        points = np.array(curve["points"])
        if len(points) == 0:
            continue

        max_x, max_y = points.max(axis=0)
        min_x, min_y = points.min(axis=0)

        # ❌ 坐标超出图像范围 10% 以上 → 缩放有问题
        if max_x > w * 1.1 or max_y > h * 1.1:
            print(f"    ⚠️  曲线坐标超出图像范围！")
            print(f"       图像尺寸: {w}x{h}")
            print(f"       坐标范围: X=[{min_x:.1f}, {max_x:.1f}], Y=[{min_y:.1f}, {max_y:.1f}]")
            return False

        if min_x < -10 or min_y < -10:
            print(f"    ⚠️  曲线坐标为负值！")
            return False

    # 检查 2：ChartDete 检测框是否在范围内
    plot_area = chartdete_result.get("plot_area", [])
    if plot_area:
        x1, y1, x2, y2 = plot_area
        if x2 > w * 1.1 or y2 > h * 1.1:
            print(f"    ⚠️  plot_area 超出图像范围！")
            print(f"       plot_area: {plot_area}")
            return False

    print(f"    ✅ 坐标缩放验证通过")
    return True

def clear_gpu_memory():
    """清理 GPU 显存"""
    gc.collect()
    torch.cuda.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.synchronize()

def validate_curve_data(curves: List[dict]) -> bool:
    """验证曲线数据是否符合要求"""
    for i, curve in enumerate(curves):
        points = curve.get("point_coordinates", [])

        # 检查 1: 至少 128 个点
        if len(points) < 128:
            print(f"    ⚠️  曲线 {i} 只有 {len(points)} 个点（要求 ≥128）")
            return False

        # 检查 2: X 坐标是否递增
        x_coords = [p[0] for p in points]
        if not all(x_coords[i] <= x_coords[i + 1] for i in range(len(x_coords) - 1)):
            print(f"    ⚠️  曲线 {i} 的 X 坐标未按升序排列")
            return False

        # 检查 3: 是否有重复点（可能是 100% 重合）
        if len(points) != len(set(points)):
            print(f"    ⚠️  曲线 {i} 存在重复点")
            return False

    return True


def extract_legend_labels(chartdete_result: dict, img_path: str, ocr_model) -> List[str]:
    """
    从 ChartDete 的 legend_label_X 坐标区域提取图例文本（增强版 + 调试）

    Args:
        chartdete_result: ChartDete 检测结果
        img_path: 原始图像路径
        ocr_model: TrOCR 模型实例

    Returns:
        图例文本列表，如 ["9Cr2WVTa", "As tempered", "9Cr"]
    """
    labels = []

    # 🔍 调试 1：检查输入
    print(f"\n    [DEBUG] extract_legend_labels 开始:")
    print(f"      - img_path: {img_path}")
    print(f"      - chartdete_result keys 总数: {len(chartdete_result.keys())}")

    # 读取图像
    img = cv2.imread(img_path)
    if img is None:
        print(f"    ⚠️  无法读取图像: {img_path}")
        return labels

    # 🔍 调试 2：图像信息
    h, w = img.shape[:2]
    print(f"      - 图像尺寸: {w}x{h}")

    # 查找所有 legend_label_X 字段
    legend_keys = sorted([k for k in chartdete_result.keys() if k.startswith("legend_label_")])

    # 🔍 调试 3：检查所有 legend 相关键
    all_legend_keys = [k for k in chartdete_result.keys() if 'legend' in k.lower()]
    print(f"      - 所有 legend 相关键: {len(all_legend_keys)} 个")
    if all_legend_keys:
        for key in sorted(all_legend_keys):
            value = chartdete_result[key]
            if isinstance(value, list) and len(value) >= 4:
                print(f"        * {key}: [{value[0]:.1f}, {value[1]:.1f}, {value[2]:.1f}, {value[3]:.1f}]")
            else:
                print(f"        * {key}: {value}")

    # 🔍 调试 4：legend_label 键的数量
    print(f"      - legend_label_ 键数量: {len(legend_keys)}")

    if not legend_keys:
        print(f"    ⚠️  未找到 legend_label_X 字段，无法提取图例")
        print(f"    💡 可能原因:")
        print(f"       1. ChartDete 未检测到图例区域")
        print(f"       2. 图例检测置信度过低被过滤")
        print(f"       3. 图例区域被识别为其他类型（如 text_area）")
        return labels

    print(f"  📌 找到 {len(legend_keys)} 个图例区域，开始 OCR 识别...")

    for key in legend_keys:
        try:
            # 获取图例文本区域坐标（x1, y1, x2, y2）
            coords = chartdete_result[key]

            # 🔍 调试 5：每个 legend_label 的详细信息
            print(f"\n      [处理] {key}:")
            print(f"        - 原始坐标: {coords}")

            if len(coords) < 4:
                print(f"        ⚠️  坐标格式错误（长度 < 4）")
                continue

            x1, y1, x2, y2 = map(int, coords[:4])
            print(f"        - 整数坐标: [{x1}, {y1}, {x2}, {y2}]")

            # 校验坐标合理性（避免越界）
            x1_orig, y1_orig = x1, y1
            x2_orig, y2_orig = x2, y2

            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            if (x1, y1, x2, y2) != (x1_orig, y1_orig, x2_orig, y2_orig):
                print(f"        ⚠️  坐标被裁剪: [{x1}, {y1}, {x2}, {y2}]")

            bbox_w, bbox_h = x2 - x1, y2 - y1
            print(f"        - 区域尺寸: {bbox_w}x{bbox_h}")

            if bbox_w < 5 or bbox_h < 5:
                print(f"        ⚠️  区域过小，跳过")
                continue

            # 🔍 调试 6：保存裁剪区域（用于检查）
            # debug_crop = img[y1:y2, x1:x2]
            # debug_path = f"/tmp/debug_legend_{key}.png"
            # cv2.imwrite(debug_path, debug_crop)
            # print(f"        📁 裁剪区域已保存: {debug_path}")

            # ✅ 使用增强版 crop_and_ocr（支持扩展边界框 + 图像增强）
            from plextract.ocr_labels import crop_and_ocr

            print(f"        🔤 开始 OCR 识别（expand_ratio=0.3）...")

            raw_text = crop_and_ocr(
                img_path=img_path,
                coords=[x1, y1, x2, y2],
                ocr_model=ocr_model,
                is_vertical=False,
                expand_ratio=0.3,  # ✅ 图例扩展 30%（文字可能被裁切）
                use_trocr=True  # ✅ 图例使用 TrOCR
            )

            print(f"\n     [{key}] 调试信息:")
            print(f"       📥 OCR 原始输出: '{raw_text}'")
            print(f"       📥 类型: {type(raw_text)}, 长度: {len(raw_text) if raw_text else 0}")

            if not raw_text:
                print(f"       ❌ OCR 返回空，跳过")
                continue

            # 检查是否经过了错误的后处理
            if hasattr(raw_text, '__dict__'):
                print(f"       ⚠️  raw_text 不是字符串！实际类型: {type(raw_text)}")

            cleaned_text = clean_legend_text(raw_text)

            print(f"       📤 清洗后输出: '{cleaned_text}'")
            print(f"       📤 长度: {len(cleaned_text) if cleaned_text else 0}")

            # 检查字符变化
            if raw_text and cleaned_text:
                if raw_text != cleaned_text:
                    print(f"       🔄 字符变化:")
                    for i, (old, new) in enumerate(zip(raw_text, cleaned_text)):
                        if old != new:
                            print(f"          位置 {i}: '{old}' → '{new}'")

            if not cleaned_text:
                print(f"       ❌ 清洗后为空，跳过")
                continue

            labels.append(cleaned_text)

            # 显示识别结果
            if raw_text.strip() != cleaned_text:
                print(f"        ✅ 最终结果: {raw_text.strip()} → {cleaned_text}")
            else:
                print(f"        ✅ 最终结果: {cleaned_text}")

        except Exception as e:
            print(f"        ❌ 处理失败: {e}")
            import traceback
            traceback.print_exc()
            continue

    print(f"\n  ✅ 图例识别完成，共提取 {len(labels)} 个标签")
    if labels:
        for i, label in enumerate(labels):
            print(f"     - 图例 {i + 1}: '{label}'")

    return labels

def clean_legend_text(text: str) -> str:
    """
    智能清洗图例文本

    规则：
    1. 去除首尾空格
    2. 将多个连续空格替换为单个空格
    3. 去除数字与单位之间的空格（如 "9 Cr" → "9Cr"）
    4. 保留单词间的空格（如 "As tempered" 保持不变）
    """
    import re

    # 去除首尾空格
    text = text.strip()

    # 将多个空格替换为单个空格
    text = re.sub(r'\s+', ' ', text)

    # 去除数字与字母之间的空格（如 "9 Cr" → "9Cr"）
    text = re.sub(r'(\d)\s+([A-Za-z])', r'\1\2', text)

    # 去除字母与数字之间的空格（如 "Cr 2" → "Cr2"）
    text = re.sub(r'([A-Za-z])\s+(\d)', r'\1\2', text)

    # 可选：去除特殊标点前后的空格（如 "W ." → "W."）
    text = re.sub(r'\s+([.,;:])', r'\1', text)

    return text


def match_legends_to_curves(legends: List[str], curves: List[dict]) -> List[dict]:
    """
    将图例标签匹配到曲线

    策略：
    1. 如果图例数量 == 曲线数量：完美匹配
    2. 如果图例数量 < 曲线数量：前N条用图例，后面用默认命名
    3. 如果图例数量 > 曲线数量：只用前N个图例

    Args:
        legends: 图例标签列表
        curves: 曲线数据列表

    Returns:
        List[dict]: 更新了 sample 字段的曲线列表
    """
    if not legends:
        print(f"    ⚠️  无图例，使用默认命名")
        for i, curve in enumerate(curves):
            curve["sample"] = f"line_{i}"
        return curves

    if len(legends) == len(curves):
        # 完美匹配
        for i, curve in enumerate(curves):
            curve["sample"] = legends[i]
        print(f"    ✅ 图例完美匹配: {len(legends)} 个标签")
    elif len(legends) < len(curves):
        # 图例不够
        for i, curve in enumerate(curves):
            if i < len(legends):
                curve["sample"] = legends[i]
            else:
                curve["sample"] = f"line_{i}"
        print(f"    ⚠️  图例不足({len(legends)} < {len(curves)})，部分使用默认命名")
    else:
        # 图例过多
        for i, curve in enumerate(curves):
            curve["sample"] = legends[i]
        print(f"    ⚠️  图例过多({len(legends)} > {len(curves)})，只使用前 {len(curves)} 个")

    return curves


def detect_subfigures_simple(chartdete_result: dict) -> List[str]:
    """
    简单检测组合图中的子图标签（最多支持 4 个子图）

    策略：
    1. 通过多个 y_axis_area/x_axis_area 判断组合图
    2. 生成默认子图标签 (a), (b), (c), (d)
    3. 最多支持 4 个子图

    Args:
        chartdete_result: ChartDete 检测结果

    Returns:
        List[str]: 子图标签列表，如 ["(a)", "(b)"] 或 ["/"]
    """
    # 统计轴区域数量
    y_axis_count = sum(1 for key in chartdete_result.keys() if "y_axis_area" in key)
    x_axis_count = sum(1 for key in chartdete_result.keys() if "x_axis_area" in key)

    if y_axis_count > 1 or x_axis_count > 1:
        # 取轴数量的最大值，但不超过 4
        max_subfigs = min(max(y_axis_count, x_axis_count), 4)
        subfig_labels = [f"({chr(97 + i)})" for i in range(max_subfigs)]  # (a), (b), (c), (d)

        print(f"    🔍 检测到组合图: {y_axis_count} 个Y轴, {x_axis_count} 个X轴")
        print(f"    📋 推断子图标签: {subfig_labels}")
        return subfig_labels

    return ["/"]  # 单图情况


def parse_filename(filename: str) -> dict:
    """
    解析文件名，提取 DOI, Figure, Sub-figure

    格式1: {DOI}_{Figure}_{Sub-figure}.jpg
    格式2: {DOI}_{Figure}.jpg

    返回: {"doi": str, "figure": str, "sub_figure": str}
    """
    # 去除扩展名
    name_without_ext = filename.rsplit('.', 1)[0]

    # 使用下划线分割
    parts = name_without_ext.split('_')

    result = {
        "doi": "/",
        "figure": "/",
        "sub_figure": "/"
    }

    if len(parts) >= 2:
        # DOI 通常是第一部分（可能包含多个下划线）
        # Figure 通常是 "Fig.X" 格式
        # Sub-figure 通常是 "(a)" 或 "a" 格式

        # 找到 Fig 的位置
        fig_idx = -1
        for i, part in enumerate(parts):
            if part.lower().startswith('fig'):
                fig_idx = i
                break

        if fig_idx > 0:
            # DOI 是 Fig 之前的所有部分
            result["doi"] = '_'.join(parts[:fig_idx])

            # Figure 是 Fig 部分
            result["figure"] = parts[fig_idx]

            # Sub-figure 是 Fig 之后的部分（如果存在）
            if fig_idx + 1 < len(parts):
                result["sub_figure"] = '_'.join(parts[fig_idx + 1:])
        else:
            # 如果没有找到 Fig，则第一部分为 DOI，其余为 Figure
            result["doi"] = parts[0]
            if len(parts) > 1:
                result["figure"] = '_'.join(parts[1:])
    elif len(parts) == 1:
        # 只有一个部分，视为 DOI
        result["doi"] = parts[0]

    return result





def extract_axis_title(axis_label_texts: dict, axis: str) -> str:
    """
    从 OCR 结果中提取坐标轴标题

    Args:
        axis_label_texts: OCR识别结果（来自 ocr_labels.py，包含 x_title/y_title）
        axis: "x" 或 "y"

    Returns:
        坐标轴标题文本（如 "Time(h)"、"Capacity(mAh g⁻¹)"）
    """
    if not axis_label_texts:
        return ""

    # ✅ 直接读取 ocr_labels.py 输出的标题
    title_key = f"{axis}_title"  # x_title 或 y_title

    if title_key in axis_label_texts:
        title = axis_label_texts[title_key]
        if title and title.strip():
            return title.strip()

    # 默认值（标题识别失败时返回空字符串）
    return ""


def process_single_image(
        img_name: str,
        img_path: str,
        img_output_dir: str,
        chartdete: ChartDete,
        lineformer: LineFormer,
        ocr_model
):
    """
    处理单张图像，返回结果字典

    Returns:
        dict: {
            "doi": str,              # 从文件名解析
            "figure": str,           # 从文件名解析
            "sub_figure": str,       # 从文件名解析
            "figure_title": str,     # 从图像中OCR提取
            "x_label": str,          # X轴标题
            "y_label": str,          # Y轴标题
            "curves": list           # 曲线数据列表
        }
    """
    chartdete_output = os.path.join(img_output_dir, "chartdete")
    lineformer_output = os.path.join(img_output_dir, "lineformer")
    os.makedirs(chartdete_output, exist_ok=True)
    os.makedirs(lineformer_output, exist_ok=True)

    # ✅ 解析文件名（提取 DOI, Figure, Sub-figure）
    filename_info = parse_filename(img_name)
    # print(f"    📄 文件名解析:")
    # print(f"       DOI: {filename_info['doi']}")
    # print(f"       Figure: {filename_info['figure']}")
    # print(f"       Sub-figure: {filename_info['sub_figure']}")

    # ✅ 初始化图题为空
    figure_title = ""

    try:
        # ========================================
        # Step 1: 图表元素检测（ChartDete）
        # ========================================
        print(f"  🔍 Step 1: 检测图表元素...")
        chartdete_result = chartdete.detect(img_path, output_dir=img_output_dir)

        # print("\n🔍 ChartDete 检测到的键名（用于排查图例）：")
        # for key in sorted(chartdete_result.keys()):
        #     print(f"  - {key}")  # 输出类似：legend_area、legend_label_0、legend_text 等

        # ✅ 提取图题（从 title_area）
        if "title_area" in chartdete_result and chartdete_result["title_area"]:
            title_coords = chartdete_result["title_area"]
            # 确保坐标格式正确 [x1, y1, x2, y2]
            if len(title_coords) >= 4:
                figure_title = crop_and_ocr(
                    img_path=img_path,
                    coords=title_coords[:4],
                    ocr_model=ocr_model
                ).strip()
                print(f"    📝 提取图题: {figure_title if figure_title else '无'}")

        # ✅ 关键修复：确保 plot_area 存在
        if "plot_area" not in chartdete_result or not chartdete_result["plot_area"]:
            print(f"    ⚠️  未检测到 plot_area，尝试从图像推算...")
            img = cv2.imread(img_path)
            h, w = img.shape[:2]
            margin = 50  # 边距像素
            chartdete_result["plot_area"] = [margin, margin, w - margin, h - margin]
            print(f"    📐 推算的 plot_area: {chartdete_result['plot_area']}")

        # ✅ 检测子图（只调用一次）
        subfig_labels = detect_subfigures_simple(chartdete_result)

        if filename_info['sub_figure'] != "/":
            detected_subfig = filename_info['sub_figure']
        elif len(subfig_labels) == 1:
            detected_subfig = subfig_labels[0]
        else:
            detected_subfig = subfig_labels[0]
            # print(f"    ⚠️  检测到多个子图但文件名未指定，默认使用: {detected_subfig}")

        # ✅ 提取图例（新增，无需额外模型）
        legend_labels = extract_legend_labels(
            chartdete_result=chartdete_result,
            img_path=img_path,
            ocr_model=ocr_model  # 传入 OCR 模型
        )

        clear_gpu_memory()

        # ========================================
        # Step 1.5: OCR 识别轴标签文本
        # ========================================
        print(f"  🔤 Step 1.5: OCR 识别轴标签...")
        axis_label_texts = ocr_axis_labels(
            img_path=img_path,  # 使用原始图像
            label_coordinates=chartdete_result,
            output_dir=img_output_dir,
            ocr_model=ocr_model
        )

        # ✅ 整合 label_coordinates（用于后续坐标校正）
        label_coordinates = {}
        for key in chartdete_result.keys():
            if "xlabel" in key or "ylabel" in key:
                label_coordinates[key] = chartdete_result[key]

        chartdete_result["label_coordinates"] = label_coordinates

        clear_gpu_memory()

        # ========================================
        # Step 2: 曲线提取（LineFormer）
        # ========================================
        print(f"  📈 Step 2: 提取曲线数据...")
        lineformer_result = lineformer.extract_lines(img_path, to_clean=False)

        # 可视化曲线提取结果
        vis_path = os.path.join(lineformer_output, "visualization.png")
        lineformer.visualize(img_path, lineformer_result["dataseries"], vis_path)
        clear_gpu_memory()

        # ========================================
        # Step 3: 坐标校正（像素坐标 → 物理坐标）
        # ========================================
        print(f"  🎯 Step 3: 校正坐标...")

        # ✅ 提取轴标题（用于判断对数刻度）
        x_label = axis_label_texts.get("x_title", "")
        y_label = axis_label_texts.get("y_title", "")

        corrected_result = correct_coordinates(
            img_path=img_path,
            output_dir=img_output_dir,
            chartdete_pred=chartdete_result,
            lineformer_pred=lineformer_result,
            axis_label_texts=axis_label_texts,
            min_samples=128,
            x_label=x_label,  # ✅ 新增：传入X轴标签
            y_label=y_label  # ✅ 新增：传入Y轴标签
        )

        # ========================================
        # Step 3.5: 匹配图例到曲线
        # ========================================
        print(f"  🔗 Step 3.5: 匹配图例到曲线...")
        curves = corrected_result.get("curves", [])
        curves = match_legends_to_curves(legend_labels, curves)

        # ========================================
        # Step 3.6: VLM 图例匹配（增强版）
        # ========================================
        print(f"  🤖 Step 3.6: VLM 图例匹配...")
        try:
            vlm_result = process_single_chart_with_vlm(
                original_image_path=img_path,
                output_dir=img_output_dir
            )
            
            # 如果 VLM 匹配成功，更新曲线图例和轴标签
            if vlm_result and vlm_result.get("legends"):
                legends = vlm_result.get("legends", {})
                print(f"    ✅ VLM 匹配到 {len(legends)} 个图例")
                # 根据 VLM 结果更新曲线的 sample 字段
                # VLM 返回的键是 line_0, line_1 等，对应 curves 列表的索引
                for idx, curve in enumerate(curves):
                    curve_id = f"line_{idx}"
                    if curve_id in legends:
                        curve["sample"] = legends[curve_id]
                        print(f"       {curve_id} → {legends[curve_id]}")
                
                # 更新轴标签（如果 VLM 提取到了）
                vlm_x_label = vlm_result.get("x_label", "")
                vlm_y_label = vlm_result.get("y_label", "")
                if vlm_x_label and not x_label:
                    x_label = vlm_x_label
                    print(f"       X-axis label from VLM: {vlm_x_label}")
                if vlm_y_label and not y_label:
                    y_label = vlm_y_label
                    print(f"       Y-axis label from VLM: {vlm_y_label}")
        except Exception as e:
            print(f"    ⚠️  VLM 匹配失败，使用 OCR 结果: {e}")
            # 继续使用 OCR 提取的图例

        # ✅ 构建输出结果（符合新的 Excel 格式）
        result = {
            # 从文件名解析的字段
            "doi": filename_info["doi"],
            "figure": filename_info["figure"],
            "sub_figure": detected_subfig,  # ✅ 使用检测到的子图标签

            # 从图像中提取的字段
            "figure_title": figure_title,  # 图题（从 title_area 提取）
            "x_label": x_label,  # X轴标题
            "y_label": y_label,  # Y轴标题

            # 曲线数据
            "curves": curves  # ✅ 使用已匹配图例的 curves
        }

        print(f"✅ {img_name} 处理完成")
        print(f"    📊 提取到 {len(result['curves'])} 条曲线")

        if not validate_curve_data(curves):
            print(f"    ⚠️  曲线数据验证失败，请检查")

        print(f"✅ {img_name} 处理完成")
        print(f"    📊 提取到 {len(result['curves'])} 条曲线")
        for i, curve in enumerate(result['curves']):
            print(f"       曲线 {i}: {curve['sample']} ({len(curve['point_coordinates'])} 个点)")

        return result

    except Exception as e:
        print(f"❌ {img_name} 处理失败: {str(e)}")
        import traceback
        traceback.print_exc()

        # 返回失败结果（保留基本信息）
        return {
            "doi": filename_info["doi"],
            "figure": filename_info["figure"],
            "sub_figure": filename_info["sub_figure"],
            "figure_title": "",
            "x_label": "",
            "y_label": "",
            "curves": []
        }



def main():
    """本地批量处理主函数"""
    print("=" * 60)
    print("📊 材料曲线图数据提取系统 - 本地版（改进版）")
    print("=" * 60)

    run_id = str(uuid.uuid4())[:8]
    base_output = os.path.join(OUTPUT_DIR, f"run_{run_id}")
    os.makedirs(base_output, exist_ok=True)

    input_files = [
        f for f in os.listdir(INPUT_DIR)
        if f.lower().endswith(('.png', '.jpg', '.jpeg'))
    ]

    if not input_files:
        print(f"⚠️  未找到输入图片，请将图片放入: {INPUT_DIR}")
        return

    print(f"\n📁 找到 {len(input_files)} 张图片待处理")
    print(f"📂 输出目录: {base_output}\n")

    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128'

    # 初始化模型
    try:
        print("🔄 正在加载模型...")
        chartdete = ChartDete()
        lineformer = LineFormer()
        ocr_model = get_ocr_model()
        clear_gpu_memory()
        print("✅ 所有模型加载完成\n")
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        import traceback
        traceback.print_exc()
        return

    # 批量处理
    success_count = 0
    fail_count = 0
    all_results = []

    for idx, img_name in enumerate(tqdm(input_files, desc="处理进度"), 1):
        print(f"\n{'=' * 60}")
        print(f"[{idx}/{len(input_files)}] 处理: {img_name}")
        print(f"{'=' * 60}")

        img_path = os.path.join(INPUT_DIR, img_name)
        img_output_dir = os.path.join(base_output, Path(img_name).stem)
        os.makedirs(img_output_dir, exist_ok=True)

        try:
            clear_gpu_memory()
            result = process_single_image(
                img_name=img_name,
                img_path=img_path,
                img_output_dir=img_output_dir,
                chartdete=chartdete,
                lineformer=lineformer,
                ocr_model=ocr_model
            )
            all_results.append(result)
            success_count += 1

        except torch.cuda.OutOfMemoryError:
            print(f"❌ {img_name} 显存不足，跳过...")
            fail_count += 1
            clear_gpu_memory()
            continue

        except Exception as e:
            print(f"❌ {img_name} 处理失败: {e}")
            import traceback
            traceback.print_exc()
            fail_count += 1
            clear_gpu_memory()
            continue

    # 生成Excel结果
    if all_results:
        excel_path = os.path.join(base_output, "extractor.xlsx")
        try:
            format_output_excel(all_results, output_path=excel_path)
            print(f"\n📊 Excel 结果已生成: {excel_path}")
        except Exception as e:
            print(f"\n⚠️  Excel 生成失败: {e}")

    # 统计信息
    print(f"\n{'=' * 60}")
    print(f"🎉 处理完成！")
    print(f"   ✅ 成功: {success_count}/{len(input_files)}")
    print(f"   ❌ 失败: {fail_count}/{len(input_files)}")
    print(f"📂 结果保存在: {base_output}")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()