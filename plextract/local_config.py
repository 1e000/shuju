# local_config.py - 本地路径配置
import os

# 项目根目录
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 输入输出目录
INPUT_DIR = os.path.join(BASE_DIR, "input_images复赛")
OUTPUT_DIR = os.path.join(BASE_DIR, "output_results")

# 模型存放目录
MODELS_DIR = os.path.join(BASE_DIR, "models")
CHARTDETE_MODEL_DIR = os.path.join(MODELS_DIR, "chartdete")
LINEFORMER_MODEL_DIR = os.path.join(MODELS_DIR, "lineformer")

# 自动创建目录
for directory in [INPUT_DIR, OUTPUT_DIR, MODELS_DIR, CHARTDETE_MODEL_DIR, LINEFORMER_MODEL_DIR]:
    os.makedirs(directory, exist_ok=True)

print(f"✅ 本地配置已加载:")
print(f"   输入目录: {INPUT_DIR}")
print(f"   输出目录: {OUTPUT_DIR}")
print(f"   模型目录: {MODELS_DIR}")