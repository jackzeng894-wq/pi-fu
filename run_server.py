#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
肤智通皮肤疾病识别系统启动脚本
"""

# 移除对absl的依赖，使用Python内置logging模块
import logging

import sys
import os

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from app import app
    print("成功导入应用模块")
    
    if __name__ == '__main__':
        # 设置host和port
        host = '0.0.0.0'
        port = 5000
        debug = True
        
        print(f"正在启动肤智通皮肤疾病识别系统...")
        print(f"访问地址: http://localhost:{port}/")
        print(f"调试模式: {'开启' if debug else '关闭'}")
        
        # 启动Flask应用
        app.run(host=host, port=port, debug=debug)
        
except ImportError as e:
    print(f"导入模块时出错: {e}")
    print("请检查依赖库是否正确安装")
    
except Exception as e:
    print(f"启动应用时出错: {e}")
    import traceback
    traceback.print_exc()