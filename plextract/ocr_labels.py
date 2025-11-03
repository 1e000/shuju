import re
import cv2
import json
import os
import numpy as np
from paddleocr import PaddleOCR  # 导入 PaddleOCR
import tempfile

import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image


_paddle_ocr_model = None
_trocr_model = None

def get_paddle_ocr_model():
    """获取 PaddleOCR 模型（单例模式）"""
    global _paddle_ocr_model
    if _paddle_ocr_model is None:
        _paddle_ocr_model = PaddleOCRModel()
    return _paddle_ocr_model

def get_trocr_model():
    """获取 TrOCR 模型（单例模式）"""
    global _trocr_model
    if _trocr_model is None:
        _trocr_model = TrOCRModel()
    return _trocr_model

def get_ocr_model():
    """获取默认 OCR 模型（PaddleOCR）"""
    return get_paddle_ocr_model()

class TrOCRModel:
    """TrOCR 模型（用于数字识别）"""

    def __init__(self):
        print("  🔄 加载 TrOCR 模型...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        try:
            # ✅ 优先尝试从本地缓存加载
            self.processor = TrOCRProcessor.from_pretrained(
                "microsoft/trocr-base-printed",
                local_files_only=True  # 只使用本地文件
            )
            self.model = VisionEncoderDecoderModel.from_pretrained(
                "microsoft/trocr-base-printed",
                local_files_only=True  # 只使用本地文件
            ).to(self.device)
            print(f"  ✅ TrOCR 模型已加载（使用缓存，设备: {self.device}）")

        except Exception as e:
            # ✅ 如果本地不存在，才从网络下载
            print(f"  📥 本地缓存不存在，正在下载 TrOCR 模型...")
            self.processor = TrOCRProcessor.from_pretrained(
                "microsoft/trocr-base-printed"
            )
            self.model = VisionEncoderDecoderModel.from_pretrained(
                "microsoft/trocr-base-printed"
            ).to(self.device)
            print(f"  ✅ TrOCR 模型下载并加载完成（设备: {self.device}）")

    def inference(self, image_path: str) -> str:
        """
        对图像进行 OCR 识别

        Args:
            image_path: 图像路径
        Returns:
            识别出的文本
        """
        try:
            # 读取图像
            image = Image.open(image_path).convert("RGB")

            # 预处理
            pixel_values = self.processor(image, return_tensors="pt").pixel_values
            pixel_values = pixel_values.to(self.device)

            # 推理
            with torch.no_grad():
                generated_ids = self.model.generate(pixel_values)

            # 解码
            generated_text = self.processor.batch_decode(
                generated_ids, skip_special_tokens=True
            )[0]

            return generated_text.strip()

        except Exception as e:
            print(f"    ⚠️ TrOCR 推理失败: {e}")
            return ""

class PaddleOCRModel:
    """本地 PP-OCRv5 模型（替代 TrOCR）"""

    _instance = None  # 单例模式，避免重复加载

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return

        print("  🔄 正在加载 PP-OCRv5 模型...")

        # ✅ 初始化 PP-OCRv5（英文数字识别优化）
        self.ocr = PaddleOCR(
            use_angle_cls=True,  # 启用方向分类器
            lang='en',  # 语言：英文（数字识别优化）
            # ✅ 优化检测参数（针对小字体）
            det_db_thresh=0.2,  # 检测阈值（更容易检测小文字）
            det_db_box_thresh=0.3,  # 框选阈值
            det_db_unclip_ratio=2.0,  # 扩大检测框
            # ✅ 识别参数
            rec_batch_num=6 # 批处理大小
        )

        self._initialized = True
        print(f"  ✅ PP-OCRv5 模型加载完成）")

    def inference(self, image_path: str) -> str:
        """OCR 识别图像中的文本（适配 PaddleX 返回格式）"""
        try:
            img = cv2.imread(image_path)
            if img is None:
                return ""

            result = self.ocr.ocr(img)

            if not result:
                return ""

            # ✅ 判断返回格式：字典（PaddleX）还是列表（标准 PaddleOCR）
            if isinstance(result[0], dict):
                # PaddleX 格式：提取 rec_texts 和 rec_scores
                ocr_result = result[0]

                if 'rec_texts' not in ocr_result or not ocr_result['rec_texts']:
                    return ""

                texts = ocr_result['rec_texts']
                scores = ocr_result.get('rec_scores', [1.0] * len(texts))

                # 过滤低置信度结果
                valid_texts = [
                    (text, score)
                    for text, score in zip(texts, scores)
                    if score > 0.5 and text.strip()
                ]

                if not valid_texts:
                    return ""

                # 返回置信度最高的文本
                valid_texts.sort(key=lambda x: x[1], reverse=True)
                return valid_texts[0][0]

            else:
                # 标准 PaddleOCR 格式：[[bbox, (text, confidence)], ...]
                if not result[0]:
                    return ""

                texts = []
                for line in result[0]:
                    try:
                        if isinstance(line[1], tuple) and len(line[1]) == 2:
                            text, confidence = line[1]
                        elif isinstance(line[1], str):
                            text = line[1]
                            confidence = 1.0
                        else:
                            continue

                        if confidence > 0.5 and text.strip():
                            texts.append((text, confidence))
                    except (IndexError, ValueError, TypeError):
                        continue

                if not texts:
                    return ""

                texts.sort(key=lambda x: x[1], reverse=True)
                return texts[0][0]

        except Exception as e:
            print(f"    ⚠️ OCR 识别失败: {e}")
            return ""


def get_ocr_model():
    """获取 OCR 模型实例（单例模式，返回 TrOCR）"""
    return get_trocr_model()

def smart_remove_spaces(text: str, text_type: str = "auto") -> str:
    """智能清理 OCR 识别结果中的空格（保持不变）"""
    if not text:
        return ""

    # 自动判断文本类型
    if text_type == "auto":
        if re.search(r'^[\d\s.\-eE^×°]+$', text):
            text_type = "number"
        elif re.search(r'[\da-zA-Z]', text) and len(text) < 20:
            text_type = "legend"
        else:
            text_type = "title"

    # 根据类型处理
    if text_type == "number":
        text = text.replace(" ", "")  # 数字：移除所有空格
    elif text_type == "legend":
        text = text.replace(" ", "")  # 图例：移除所有空格
        text = text.replace("°C", "℃").replace("圈C", "℃").replace("°+C", "℃")
    elif text_type == "title":
        text = text.replace(" ( ", "(").replace(" )", ")")  # 标题：保留单词空格
        text = re.sub(r'\s*-\s*1\b', '⁻¹', text)
        text = re.sub(r'\s+([°℃%])', r'\1', text)
        text = " ".join(text.split())

    return text.strip()


def clean_ocr_text(text: str) -> str:
    """
    清洗 OCR 结果（增强版：支持科学计数法）

    ✅ 修复内容：
    1. 保留科学计数法中的 'E' 和负号
    2. 正确处理多个负号（仅在非科学计数法时）
    """
    if not text:
        return ""

    import re

    # 移除空格
    text = text.replace(" ", "")

    # 修复连续小数点
    while ".." in text:
        text = text.replace("..", ".")

    # ✅ 检查是否为科学计数法（如 1E-9, 2.5e-10）
    is_scientific = re.search(r'\d+\.?\d*[eE][+-]?\d+', text, re.IGNORECASE)

    if is_scientific:
        # ✅ 科学计数法：只保留数字、小数点、E/e、负号
        text = re.sub(r"[^0-9.\-+eE]", "", text)

        # ✅ 标准化格式：统一为大写 E
        text = text.upper()

        # ✅ 修复常见错误：E-9 变成 E--9
        text = re.sub(r'E-+', 'E-', text)
        text = re.sub(r'E\++', 'E+', text)

    else:
        # 普通数字：保留数字、小数点、负号
        text = re.sub(r"[^0-9.\-+]", "", text)

        # ✅ 处理多个负号（仅在普通数字时）
        text = re.sub(r"-+", "-", text)

    # 修复前导/尾随小数点
    if text.startswith("."):
        text = "0" + text
    text = text.rstrip(".")

    # 验证是否包含数字
    if not any(c.isdigit() for c in text):
        return ""

    return text

def clean_title_text(text: str) -> str:
    """清洗标题文本（保持不变）"""
    if not text:
        return ""
    text = text.replace(" ( ", "(").replace(" )", ")")
    text = " ".join(text.split())
    replacements = {
        "Capacitv": "Capacity", "Capacitу": "Capacity",
        "g-1": "g⁻¹", "mAh g-1": "mAh g⁻¹", "MPa ": "MPa"
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text.strip()


def preprocess_image(img):
    """预处理图像以提升 OCR 识别率"""
    # 转灰度
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 增强对比度（CLAHE）
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # 二值化
    _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    return binary


def post_process_ocr_text(text: str, label_type: str) -> str:
    """后处理 OCR 识别结果，修正常见错误"""
    if not text:
        return text

    text = text.strip()

    # 针对数值刻度的修正
    if label_type in ["xlabel", "ylabel"]:
        import re

        # ✅ 修正常见字母误识别为数字的情况
        corrections = {
            'O': '0',  # 大写字母O -> 0
            'o': '0',  # 小写字母o -> 0
            'C': '0',  # 字母C -> 0（新增）
            'c': '0',  # 小写c -> 0（新增）
            'l': '1',  # 小写L -> 1
            'I': '1',  # 大写i -> 1
            'S': '5',  # 字母S -> 5
            's': '5',  # 小写s -> 5
            'Z': '2',  # 字母Z -> 2
            'z': '2',  # 小写z -> 2
            'B': '8',  # 字母B -> 8
            'G': '6',  # 字母G -> 6
            'D': '0',  # 字母D -> 0（新增）
        }

        # ✅ 智能替换：仅当字符串看起来像数字时才替换
        # 判断是否为"数字+杂质字符"格式（如 "40C", "1O0", "2l5"）
        has_digit = any(c.isdigit() for c in text)
        has_letter = any(c.isalpha() for c in text)

        if has_digit and has_letter:
            # 对混合字符串应用修正
            for old, new in corrections.items():
                text = text.replace(old, new)

        # ✅ 尝试提取纯数字部分（移除单位符号）
        # 匹配格式：[-+]?[0-9.]+[A-Za-z]*
        # match = re.match(r'^([-+]?\d+\.?\d*)([A-Za-z]+)?$', text)
        # if match:
        #     text = match.group(1)  # 只保留数字部分
        #
        # # ✅ 再次清理：移除所有非数字字符（保留小数点和负号）
        # cleaned = re.sub(r'[^\d.\-+]', '', text)
        # if cleaned and (cleaned.replace('.', '').replace('-', '').replace('+', '').isdigit()):
        #     text = cleaned

    return text


def expand_bbox(coords, img_shape, expand_ratio=0.2):
    """
    扩大边界框，增加容错边距

    Args:
        coords: [x1, y1, x2, y2] 原始坐标
        img_shape: (h, w, c) 图像尺寸
        expand_ratio: 扩展比例（0.2 表示向外扩展 20%）

    Returns:
        [x1, y1, x2, y2] 扩展后的坐标
    """
    x1, y1, x2, y2 = coords
    h, w = img_shape[:2]

    # 计算当前框的宽高
    crop_w = x2 - x1
    crop_h = y2 - y1

    # 计算扩展量（向四周各扩展 expand_ratio）
    expand_w = int(crop_w * expand_ratio)
    expand_h = int(crop_h * expand_ratio)

    # 扩展边界框（确保不超出图像范围）
    x1_new = max(0, x1 - expand_w)
    y1_new = max(0, y1 - expand_h)
    x2_new = min(w, x2 + expand_w)
    y2_new = min(h, y2 + expand_h)

    return [x1_new, y1_new, x2_new, y2_new]


def crop_and_ocr(img_path: str, coords: list, ocr_model, is_vertical=False, expand_ratio=0.2, use_trocr=False) -> str:
    """
    裁剪图像区域并进行 OCR 识别（增强版 + 混合模型支持 + 调试功能）

    Args:
        img_path: 原始图像路径
        coords: 裁剪区域坐标 [x1, y1, x2, y2]
        ocr_model: TrOCR 模型实例
        is_vertical: 是否为垂直文本（如 Y 轴标题）
        expand_ratio: 边界框扩展比例（默认 0.2，即向外扩展 20%）
        use_trocr: 是否使用 TrOCR（True=数字识别, False=英文识别）

    Returns:
        识别的文本内容
    """
    try:
        img = cv2.imread(img_path)
        if img is None:
            return ""

        # ✅ 扩大检测框（增加边距，提高识别率）
        coords_expanded = expand_bbox(coords, img.shape, expand_ratio=expand_ratio)

        x1, y1, x2, y2 = [int(c) for c in coords_expanded]
        h, w = img.shape[:2]
        x1, x2 = max(0, x1), min(w, x2)
        y1, y2 = max(0, y1), min(h, y2)

        if x2 <= x1 or y2 <= y1:
            return ""

        cropped = img[y1:y2, x1:x2]
        if cropped.size == 0:
            return ""

        # 🔍 创建调试目录
        # debug_dir = "/root/autodl-tmp/extract-line-chart-data-main/debug_crops"
        # os.makedirs(debug_dir, exist_ok=True)
        #
        # # 生成唯一的调试文件名
        # crop_name = f"crop_{int(coords[0])}_{int(coords[1])}_{int(coords[2])}_{int(coords[3])}"
        #
        # # 保存原始裁剪图像
        # original_path = os.path.join(debug_dir, f"{crop_name}_0_original.png")
        # cv2.imwrite(original_path, cropped)

        # ✅ 图像增强：放大 + 去噪 + 增强对比度
        scale_factor = 2.0
        h_crop, w_crop = cropped.shape[:2]
        new_h, new_w = int(h_crop * scale_factor), int(w_crop * scale_factor)

        # 双线性插值放大
        cropped = cv2.resize(cropped, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        # 保存放大后的图像
        # scaled_path = os.path.join(debug_dir, f"{crop_name}_1_scaled.png")
        # cv2.imwrite(scaled_path, cropped)

        # 转灰度
        gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
        # gray_path = os.path.join(debug_dir, f"{crop_name}_2_gray.png")
        # cv2.imwrite(gray_path, gray)

        # 去噪
        denoised = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
        # denoised_path = os.path.join(debug_dir, f"{crop_name}_3_denoised.png")
        # cv2.imwrite(denoised_path, denoised)

        # CLAHE 增强对比度
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(denoised)
        # enhanced_path = os.path.join(debug_dir, f"{crop_name}_4_enhanced.png")
        # cv2.imwrite(enhanced_path, enhanced)

        # 💡 尝试自适应二值化（新增）
        binary = cv2.adaptiveThreshold(
            enhanced, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            11, 2
        )
        # binary_path = os.path.join(debug_dir, f"{crop_name}_5_binary.png")
        # cv2.imwrite(binary_path, binary)

        # 转回 BGR 格式（PaddleOCR 需要）
        cropped = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)

        if is_vertical:
            cropped = cv2.rotate(cropped, cv2.ROTATE_90_CLOCKWISE)

        # 保存最终送给 OCR 的图像
        # final_path = os.path.join(debug_dir, f"{crop_name}_6_final.png")
        # cv2.imwrite(final_path, cropped)

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_path = tmp.name
            cv2.imwrite(tmp_path, cropped)

        # ✅ 根据参数选择 OCR 模型
        if use_trocr:
            # 使用 TrOCR 识别数字（更准确）
            trocr_model = get_trocr_model()
            raw_text = trocr_model.inference(tmp_path)
            print(f"         🔤 TrOCR 识别结果: '{raw_text}'")
        else:
            # 使用 PaddleOCR 识别英文/标题
            raw_text = ocr_model.inference(tmp_path)
            print(f"         🔤 PaddleOCR 识别结果: '{raw_text}'")

            # 💡 如果 PaddleOCR 失败，尝试用二值化图像重试
            if not raw_text or len(raw_text.strip()) == 0:
                print(f"         ⚠️  PaddleOCR 失败，尝试使用二值化图像重试...")
                binary_bgr = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)
                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp2:
                    tmp2_path = tmp2.name
                    cv2.imwrite(tmp2_path, binary_bgr)

                raw_text = ocr_model.inference(tmp2_path)
                os.remove(tmp2_path)
                print(f"         🔄 二值化后识别结果: '{raw_text}'")

                # 💡 如果还是失败，尝试 TrOCR
                if not raw_text or len(raw_text.strip()) == 0:
                    print(f"         ⚠️  二值化也失败，切换到 TrOCR...")
                    trocr_model = get_trocr_model()
                    raw_text = trocr_model.inference(tmp_path)
                    print(f"         🔄 TrOCR 识别结果: '{raw_text}'")

        os.remove(tmp_path)

        # print(f"         💾 调试图像已保存至: {debug_dir}/{crop_name}_*.png")

        return raw_text

    except Exception as e:
        print(f"    ⚠️ crop_and_ocr 失败: {e}")
        import traceback
        traceback.print_exc()
        return ""

def extract_axis_titles(img_path: str, label_coordinates: dict, ocr_model):
    """提取坐标轴标题（使用 TrOCR）"""
    titles = {"x_title": "", "y_title": ""}
    try:
        print("  📌 提取坐标轴标题...")

        # X 轴标题（使用 TrOCR）
        if "x_title_0" in label_coordinates:
            x_title_coords = label_coordinates["x_title_0"]
            raw_x_title = crop_and_ocr(
                img_path, x_title_coords, ocr_model,
                is_vertical=False,
                expand_ratio=0.3,
                use_trocr=True  # ✅ 标题使用 TrOCR
            )
            titles["x_title"] = clean_title_text(raw_x_title)
            print(f"     [X轴标题] [TrOCR] {titles['x_title']}")

        # Y 轴标题（合并多个检测框 + 使用 TrOCR）
        y_title_keys = [k for k in label_coordinates.keys() if k.startswith("y_title_")]
        if y_title_keys:
            y_title_boxes = [label_coordinates[k] for k in y_title_keys]
            merged_coords = [
                min(box[0] for box in y_title_boxes),
                min(box[1] for box in y_title_boxes),
                max(box[2] for box in y_title_boxes),
                max(box[3] for box in y_title_boxes)
            ]
            raw_y_title = crop_and_ocr(
                img_path, merged_coords, ocr_model,
                is_vertical=True,
                expand_ratio=0.3,
                use_trocr=True  # ✅ 标题使用 TrOCR
            )
            titles["y_title"] = clean_title_text(raw_y_title)
            print(f"     [Y轴标题] [TrOCR] {titles['y_title']}")

    except Exception as e:
        print(f"    ⚠️ 标题提取失败: {e}")
    return titles


def ocr_axis_labels(img_path: str, label_coordinates: dict, output_dir: str, ocr_model=None):
    """对检测到的轴标签进行 OCR 识别（混合模型版）"""
    if ocr_model is None:
        ocr_model = get_paddle_ocr_model()

    img = cv2.imread(img_path)
    if img is None:
        raise ValueError(f"无法读取图像: {img_path}")

    axis_label_texts = {}
    success_count, fail_count = 0, 0

    print("  🔍 开始 OCR 识别（使用 TrOCR）...")

    # 提取坐标轴标题（使用 TrOCR）
    titles = extract_axis_titles(img_path, label_coordinates, ocr_model)
    axis_label_texts.update(titles)

    # 识别刻度标签
    for key, coords in label_coordinates.items():
        if not ("xlabel" in key or "ylabel" in key):
            continue

        try:
            # ✅ 坐标轴识别时不调整方向，保持原始方向
            # is_vertical = key.startswith("ylabel")  # 注释掉，不再旋转

            # ✅ 刻度标签使用 TrOCR（数字识别更准）
            raw_text = crop_and_ocr(
                img_path, coords, ocr_model,
                is_vertical=False,  # ✅ 不旋转，保持原始方向
                expand_ratio=0.2,
                use_trocr=True  # ✅ 数字刻度使用 TrOCR
            )

            if not raw_text:
                print(f"    ⚠️  {key} OCR 识别结果为空")
                fail_count += 1
                continue

            # 正确的处理顺序
            label_type = "xlabel" if "xlabel" in key else "ylabel"
            corrected_text = post_process_ocr_text(raw_text, label_type)
            final_text = clean_ocr_text(corrected_text)

            if not final_text:
                print(f"    ⚠️  {key} OCR 识别结果无效: '{raw_text}'")
                fail_count += 1
                continue

            axis_label_texts[key] = final_text

            # 显示修正过程（标注使用的模型）
            model_tag = "[TrOCR]"
            if raw_text.strip() != final_text:
                if corrected_text != final_text:
                    print(f"     ✅ {key} {model_tag}: {raw_text.strip()} → {corrected_text} → {final_text}")
                else:
                    print(f"     ✅ {key} {model_tag}: {raw_text.strip()} → {final_text}")
            else:
                print(f"     ✅ {key} {model_tag}: {final_text}")

            success_count += 1

        except Exception as e:
            print(f"    ⚠️  {key} OCR 识别失败: {e}")
            fail_count += 1

    # 保存结果
    ocr_path = os.path.join(output_dir, "axis_label_texts.json")
    with open(ocr_path, "w", encoding="utf-8") as f:
        json.dump(axis_label_texts, f, indent=4, ensure_ascii=False)

    total = success_count + fail_count
    print(f"  ✅ OCR 结果已保存至: {ocr_path}")
    print(f"  📊 刻度识别统计: 成功 {success_count}/{total}, 失败 {fail_count}/{total}")

    return axis_label_texts
