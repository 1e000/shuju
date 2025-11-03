"""
输出格式化模块 - 生成比赛要求的 Excel 文件
"""
import pandas as pd
import re
from typing import List, Dict, Tuple


def format_temperature_unit(text: str) -> str:
    """
    修正摄氏度单位的各种错误格式

    常见错误：
    - "圈+C" → "℃"
    - "°+C" → "℃"
    - "C°" → "℃"
    - "°C" → "℃"
    - "圈C" → "℃"

    Args:
        text: 原始文本
    Returns:
        修正后的文本
    """
    if not text:
        return ""

    # 替换所有可能的错误格式
    replacements = [
        ("圈+C", "℃"),
        ("°+C", "℃"),
        ("C°", "℃"),
        ("°C", "℃"),
        ("圈C", "℃"),
        ("° C", "℃"),
        ("圈 C", "℃"),
        ("oC", "℃"),  # 字母o误识别为度数符号
        ("0C", "℃"),  # 数字0误识别为度数符号
    ]

    for old, new in replacements:
        text = text.replace(old, new)

    return text


def smart_remove_spaces(text: str, text_type: str = "auto") -> str:
    """
    智能清理OCR识别结果中的空格

    根据文本类型智能判断是否保留空格：
    - 数字/刻度值：移除所有空格（如 "8 0 0" → "800"）
    - 图例标签：移除所有空格（如 "9 Cr 1 W" → "9Cr1W"）
    - 坐标轴标题：保留单词间空格，移除多余空格（如 "Strain  Rate" → "Strain Rate"）

    Args:
        text: OCR原始识别结果
        text_type: 文本类型 ("number", "legend", "title", "auto")

    Returns:
        清理后的文本
    """
    if not text:
        return ""

    # 自动判断文本类型
    if text_type == "auto":
        # 判断是否为纯数字/科学计数法（包含空格的数字）
        if re.search(r'^[\d\s.\-eE^×°]+$', text):
            text_type = "number"
        # 判断是否为图例（混合数字+字母，长度<20）
        elif re.search(r'[\da-zA-Z]', text) and len(text) < 20:
            text_type = "legend"
        else:
            text_type = "title"

    # 根据类型处理
    if text_type == "number":
        # 数字：移除所有空格
        text = text.replace(" ", "")

    elif text_type == "legend":
        # 图例：移除所有空格
        text = text.replace(" ", "")
        # ✅ 修正摄氏度符号
        text = format_temperature_unit(text)

    elif text_type == "title":
        # 标题：保留有意义的空格
        # 1. 移除括号内外多余空格
        text = text.replace(" ( ", "(").replace(" )", ")")
        text = text.replace("( ", "(").replace(" )", ")")

        # 2. 处理单位符号前的空格（如 "Rate (s -1)" → "Rate (s⁻¹)"）
        text = re.sub(r'\s*-\s*1\b', '⁻¹', text)
        text = re.sub(r'\s*-\s*2\b', '⁻²', text)
        text = re.sub(r'\s+([°℃%])', r'\1', text)  # 移除单位符号前的空格

        # 3. ✅ 修正摄氏度符号
        text = format_temperature_unit(text)

        # 4. 压缩多个空格为单个空格
        text = " ".join(text.split())

    return text.strip()


def format_coordinates(points: List[tuple]) -> str:
    """
    格式化坐标点为字符串

    格式要求：
    - 每行一个点
    - x y 用空格分隔
    - 保留 6 位小数

    Args:
        points: 坐标点列表 [(x1, y1), (x2, y2), ...]

    Returns:
        str: 格式化后的字符串

    示例:
        输入: [(0.001, 551.178), (0.002, 562.372)]
        输出: "0.001000 551.178000\n0.002000 562.372000"
    """
    if not points:
        return ""

    # ✅ 确保坐标点按 X 轴升序排列（比赛要求）
    sorted_points = sorted(points, key=lambda p: p[0])

    # 格式化为字符串（每行一个点，保留 6 位小数）
    lines = []
    for x, y in sorted_points:
        # 保留 6 位小数
        line = f"{x:.6f} {y:.6f}"
        lines.append(line)

    return "\n".join(lines)


def format_output_excel(
        results: List[Dict],
        output_path: str = "extractor.xlsx"
):
    """
    生成比赛要求的 Excel 输出文件

    表头格式（严格按照比赛要求）:
    | DOI | Figure | Sub-figure | Legend | X-label | Y-label | Values | Note |
    """
    if not results:
        print("⚠️  没有结果可以输出")
        return

    rows = []

    for result in results:
        # 提取公共字段
        doi = result.get("doi", "/")
        figure = result.get("figure", "/")
        sub_figure = result.get("sub_figure", "/")

        # ✅ 使用智能空格清理 + 摄氏度符号修正
        x_label = smart_remove_spaces(result.get("x_label", ""), text_type="title")
        y_label = smart_remove_spaces(result.get("y_label", ""), text_type="title")

        # 如果没有曲线数据，创建一个空行（保留基本信息）
        if not result.get("curves"):
            row = {
                "DOI": doi,
                "Figure": figure,
                "Sub-figure": sub_figure,
                "Legend": "",
                "X-label": x_label,
                "Y-label": y_label,
                "Values": "",
                "Note": ""  # ✅ 已有
            }
            rows.append(row)
            continue

        # 为每条曲线创建一行
        for curve in result["curves"]:
            # ✅ 使用智能空格清理（图例）
            legend = smart_remove_spaces(curve.get("sample", ""), text_type="legend")

            # ✅ 格式化坐标点为字符串（保留6位小数，X轴升序）
            points = curve.get("point_coordinates", [])
            values_str = format_coordinates(points)

            row = {
                "DOI": doi,
                "Figure": figure,
                "Sub-figure": sub_figure,
                "Legend": legend,
                "X-label": x_label,
                "Y-label": y_label,
                "Values": values_str,
                "Note": ""  # ✅ 需要添加这一行
            }
            rows.append(row)

    # ✅ 创建 DataFrame（严格按照表头顺序，添加 Note 列）
    df = pd.DataFrame(rows, columns=[
        "DOI", "Figure", "Sub-figure", "Legend", "X-label", "Y-label", "Values", "Note"  # ✅ 添加 Note
    ])

    # 保存为 Excel
    try:
        df.to_excel(output_path, index=False, engine="openpyxl")
        print(f"✅ Excel 结果已保存至: {output_path}")
        print(f"   共 {len(df)} 行数据")
        print(f"   共 {len(results)} 张图片")

        # 统计曲线数量
        total_curves = sum(len(r.get("curves", [])) for r in results)
        print(f"   共 {total_curves} 条曲线")

    except Exception as e:
        print(f"❌ Excel 保存失败: {e}")
        import traceback
        traceback.print_exc()