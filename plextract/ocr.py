"""
OCR - 文本识别模块（本地版）
功能：识别坐标轴标签、刻度值等文本
已迁移到 PaddleOCR v5
"""
import os
import cv2
from paddleocr import PaddleOCR

class OCRModel:
    def __init__(self):
        """初始化 OCR 模型（使用 PaddleOCR v5）"""
        print("🔄 正在加载 PaddleOCR v5 模型...")
        try:
            # 尝试导入 torch 检查 GPU
            import torch
            use_gpu = torch.cuda.is_available()
        except ImportError:
            use_gpu = False
        
        self.ocr = PaddleOCR(
            use_angle_cls=True,
            lang='en',
            use_gpu=use_gpu,
            show_log=False
        )
        print(f"✅ PaddleOCR v5 模型加载成功（设备: {'GPU' if use_gpu else 'CPU'}）")

    def recognize_text(self, img_path):
        """
        识别图片中的文本
        Args:
            img_path: 图片路径
        Returns:
            text: 识别的文本
        """
        try:
            img = cv2.imread(img_path)
            if img is None:
                return ""
            
            result = self.ocr.ocr(img, cls=True)
            
            if not result or not result[0]:
                return ""
            
            # 提取所有文本，按置信度排序
            texts = []
            for line in result[0]:
                text, confidence = line[1]
                if confidence > 0.5:
                    texts.append((text, confidence))
            
            if not texts:
                return ""
            
            # 返回置信度最高的文本，或多个文本合并
            texts.sort(key=lambda x: x[1], reverse=True)
            return texts[0][0]
        except Exception as e:
            print(f"⚠️ OCR 识别失败: {e}")
            return ""