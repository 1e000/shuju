"""
LineFormer - 曲线提取模块（本地版）
"""
import os
import cv2
import numpy as np
from pathlib import Path
from .local_config import LINEFORMER_MODEL_DIR

# LineFormer 的正确导入方式
import infer
import line_utils


class LineFormer:
    """LineFormer 曲线提取器"""

    def __init__(self):
        """初始化 LineFormer 模型"""
        self.config_path = os.path.join(
            LINEFORMER_MODEL_DIR,
            "lineformer_swin_t_config.py"
        )
        self.checkpoint_path = os.path.join(
            LINEFORMER_MODEL_DIR,
            "iter_3000.pth"
        )

        if not os.path.exists(self.config_path):
            raise FileNotFoundError(f"❌ 配置文件不存在: {self.config_path}")
        if not os.path.exists(self.checkpoint_path):
            raise FileNotFoundError(f"❌ 权重文件不存在: {self.checkpoint_path}")

        # 加载 LineFormer 模型
        infer.load_model(self.config_path, self.checkpoint_path, device="cuda:0")

        print(f"✅ LineFormer 模型加载成功")

    def extract_lines(self, image_path: str, to_clean: bool = False) -> dict:
        """
        提取曲线数据

        Args:
            image_path: 输入图像路径
            to_clean: 是否清理图表（移除网格线等）

        Returns:
            包含曲线数据的字典
        """
        # 读取图像（BGR 格式）
        img = cv2.imread(image_path)

        if img is None:
            raise ValueError(f"❌ 无法读取图像: {image_path}")

        # 提取曲线数据序列
        line_dataseries = infer.get_dataseries(img, to_clean=to_clean)

        # 转换为数组格式
        line_points_array = line_utils.points_to_array(line_dataseries)

        return {
            "dataseries": line_dataseries,
            "points_array": line_points_array,
            "image_path": image_path
        }

    def visualize(self, image_path: str, line_dataseries, output_path: str):
        """
        可视化提取的曲线

        Args:
            image_path: 原始图像路径
            line_dataseries: 曲线数据序列
            output_path: 输出图像路径
        """
        img = cv2.imread(image_path)

        img_with_lines = line_utils.draw_lines(
            img,
            line_utils.points_to_array(line_dataseries)
        )

        cv2.imwrite(output_path, img_with_lines)