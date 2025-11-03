"""
ChartDete 图表元素检测模块（本地版）
"""
import os
import json
import cv2
from pathlib import Path
from mmdet.apis import init_detector, inference_detector


class ChartDete:
    def __init__(self):
        """初始化 ChartDete 模型"""
        self.config_path = "/root/autodl-tmp/extract-line-chart-data-main/models/chartdete/cascade_rcnn_swin-t_fpn_LGF_VCE_PCE_coco_focalsmoothloss.py"
        self.checkpoint_path = "/root/autodl-tmp/extract-line-chart-data-main/models/chartdete/checkpoint.pth"

        print("  🔧 加载 ChartDete 模型...")
        self.model = init_detector(
            self.config_path,
            self.checkpoint_path,
            device='cuda:0'
        )
        print("  ✅ ChartDete 模型加载完成")

    def detect(self, img_path: str, output_dir: str = None):
        """
        检测图表元素

        Args:
            img_path: 输入图像路径
            output_dir: 输出目录（如果为 None，则不保存文件）

        Returns:
            检测结果字典
        """
        # 执行推理
        result = inference_detector(self.model, img_path)

        # 解析检测结果
        label_coordinates = self._parse_predictions(result, img_path)

        # 保存结果到文件
        if output_dir:
            chartdete_dir = os.path.join(output_dir, "chartdete")
            os.makedirs(chartdete_dir, exist_ok=True)

            # 保存 label_coordinates.json
            label_coords_path = os.path.join(chartdete_dir, "label_coordinates.json")
            with open(label_coords_path, "w") as f:
                json.dump(label_coordinates, f, indent=4)

            # 保存可视化结果
            vis_path = os.path.join(chartdete_dir, "predictions.jpg")
            self._visualize(img_path, result, vis_path)

            print(f"  ✅ ChartDete 结果已保存至: {chartdete_dir}")

        return label_coordinates

    def _parse_predictions(self, result, img_path):
        """
        解析检测结果为标签坐标字典

        Returns:
            {
                "plot_area": [x1, y1, x2, y2],  # 新增：独立键名
                "xlabel_0": [x1, y1, x2, y2],
                ...
            }
        """
        label_coordinates = {}
        class_names = self.model.CLASSES  # 类别名称列表（含 "plot_area"）

        for class_idx, class_name in enumerate(class_names):
            detections = result[class_idx]  # 当前类别的所有检测结果

            for det_idx, detection in enumerate(detections):
                if len(detection) < 5:  # 确保检测结果包含坐标和置信度
                    continue

                # 解析坐标和置信度（x1, y1, x2, y2, confidence）
                x1, y1, x2, y2, conf = detection[:5]

                # 1. 为 plot_area 设置独立键名，不添加序号
                if class_name == "plot_area":
                    # 保留置信度 ≥ 0.1 的 plot_area（降低阈值，确保不遗漏）
                    if conf < 0.1:
                        continue
                    # 直接使用 "plot_area" 作为键名，覆盖低置信度结果
                    label_coordinates["plot_area"] = [float(x1), float(y1), float(x2), float(y2)]
                    print(f"    ✅ 检测到 plot_area (置信度: {conf:.2f})")
                    continue  # 跳出循环，避免重复添加

                # 2. 其他类别（如 xlabel、ylabel）仍使用原格式（带序号）
                else:
                    # 保留置信度 ≥ 0.3 的其他元素
                    if conf < 0.3:
                        continue
                    key = f"{class_name}_{det_idx}"
                    label_coordinates[key] = [float(x1), float(y1), float(x2), float(y2)]

        return label_coordinates

    def _visualize(self, img_path, result, output_path):
        """保存可视化结果"""
        from mmdet.apis import show_result_pyplot

        img = cv2.imread(img_path)

        # 使用 MMDetection 的可视化工具
        self.model.show_result(
            img,
            result,
            out_file=output_path,
            score_thr=0.3
        )