#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""测试 input_images4 目录"""
import os
import sys
from pathlib import Path

# 临时修改输入目录
sys.path.insert(0, os.path.dirname(__file__))
from plextract import local_config

# 覆盖输入目录
local_config.INPUT_DIR = os.path.join(local_config.BASE_DIR, "input_images4")
print(f"📂 使用测试目录: {local_config.INPUT_DIR}")

# 导入主函数
from plextract.app import main

if __name__ == "__main__":
    main()



