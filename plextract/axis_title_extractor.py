import json
import pandas as pd
import pytesseract
from PIL import Image
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class AxisTitleExtractor:
    """坐标轴标题提取器（集成到预测流程）"""

    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)

    def extract_titles_from_coords(self, label_coords_path, image_path):
        """
        从 ChartDete 检测结果中提取坐标轴标题

        Args:
            label_coords_path: label_coordinates.json 路径
            image_path: 原始图像路径

        Returns:
            dict: {"x_title": str, "y_title": str}
        """
        try:
            # 1. 读取检测结果
            with open(label_coords_path, 'r') as f:
                coords = json.load(f)

            # 2. 提取标题区域坐标
            x_title_coords = coords.get("x_title_0")

            # 合并多个 Y 轴标题框（如 y_title_0/1/2）
            y_title_keys = [k for k in coords.keys() if k.startswith("y_title_")]
            y_title_coords = None
            if y_title_keys:
                y_title_boxes = [coords[k] for k in y_title_keys]
                y_title_coords = [
                    min(box[0] for box in y_title_boxes),
                    min(box[1] for box in y_title_boxes),
                    max(box[2] for box in y_title_boxes),
                    max(box[3] for box in y_title_boxes)
                ]

            # 3. OCR 识别标题文本
            img = Image.open(image_path)

            x_title = self._ocr_title(img, x_title_coords, axis_type="x")
            y_title = self._ocr_title(img, y_title_coords, axis_type="y")

            self.logger.info(f"提取标题成功: x='{x_title}', y='{y_title}'")
            return {"x_title": x_title, "y_title": y_title}

        except Exception as e:
            self.logger.warning(f"标题提取失败: {e}")
            return {"x_title": "", "y_title": ""}

    def _ocr_title(self, img, coords, axis_type="x"):
        """对单个标题区域进行 OCR 识别"""
        if not coords:
            return ""

        try:
            x1, y1, x2, y2 = [int(c) for c in coords]
            title_img = img.crop((x1, y1, x2, y2))

            # Y 轴标题需旋转（垂直文本）
            if axis_type == "y":
                title_img = title_img.rotate(90, expand=True)

            # 预处理：灰度化 + 二值化
            title_img = title_img.convert("L")
            title_img = title_img.point(lambda x: 0 if x < 180 else 255, "1")

            # OCR 识别（字符白名单：字母、数字、括号、单位符号）
            custom_config = r'--oem 3 --psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789().,/-¹²³⁻ '
            title_text = pytesseract.image_to_string(title_img, config=custom_config).strip()

            # 后处理：清理常见错误
            title_text = self._clean_title(title_text)

            return title_text

        except Exception as e:
            self.logger.warning(f"OCR识别失败: {e}")
            return ""

    def _clean_title(self, text):
        """清理 OCR 识别结果中的常见错误"""
        # 去除多余空格
        text = text.replace(" ( ", "(").replace(" )", ")")
        text = " ".join(text.split())

        # 修正常见单位误识别
        replacements = {
            "Capacitv": "Capacity",
            "g-1": "g⁻¹",
            "g -1": "g⁻¹",
            "mAh g -1": "mAh g⁻¹",
            "MPa ": "MPa",
        }
        for old, new in replacements.items():
            text = text.replace(old, new)

        return text


def update_excel_with_titles(excel_path, x_title, y_title):
    """
    更新 Excel 文件的 x-label 和 y-label 列

    Args:
        excel_path: extractor.xlsx 文件路径
        x_title: X轴标题
        y_title: Y轴标题
    """
    try:
        # 读取现有 Excel（支持 .xlsx 格式）
        df = pd.read_excel(excel_path)

        # 确保列存在
        if "x-label" not in df.columns:
            df["x-label"] = ""
        if "y-label" not in df.columns:
            df["y-label"] = ""

        # 填充标题（对所有行）
        df["x-label"] = x_title
        df["y-label"] = y_title

        # 保存为 .xlsx 格式
        df.to_excel(excel_path, index=False, engine='openpyxl')

        logger.info(f"✅ Excel 标题已更新: {excel_path}")
        logger.info(f"   x-label = '{x_title}'")
        logger.info(f"   y-label = '{y_title}'")

    except Exception as e:
        logger.error(f"❌ 更新 Excel 失败: {e}")