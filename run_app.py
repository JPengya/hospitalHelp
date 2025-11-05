#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
医院手术耗材统计分析工具启动脚本
确保正确的导入路径设置
"""

import os
import sys
import subprocess

def setup_environment():
    """设置环境变量和路径"""
    # 获取项目根目录
    project_root = os.path.dirname(os.path.abspath(__file__))
    
    # 添加src目录到Python路径
    src_path = os.path.join(project_root, 'src')
    if src_path not in sys.path:
        sys.path.insert(0, src_path)
    
    # 设置环境变量
    os.environ['PYTHONPATH'] = src_path + os.pathsep + os.environ.get('PYTHONPATH', '')
    
    return project_root

def check_dependencies():
    """检查依赖是否安装"""
    required_packages = [
        'streamlit', 'pandas', 'numpy', 'plotly', 
        'scipy', 'sklearn', 'openpyxl'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print(f"❌ 缺少以下依赖包: {', '.join(missing_packages)}")
        print("请运行: pip install -r requirements.txt")
        return False
    
    return True

def test_imports():
    """测试模块导入"""
    try:
        from data_processor import HospitalDataProcessor
        from analysis_engine import HospitalAnalysisEngine
        from visualization import ChartGenerator
        print("✅ 所有模块导入成功")
        return True
    except ImportError as e:
        print(f"❌ 模块导入失败: {e}")
        return False

def main():
    """主函数"""
    print("🚀 启动医院手术耗材统计分析工具...")
    
    # 设置环境
    project_root = setup_environment()
    
    # 检查依赖
    if not check_dependencies():
        sys.exit(1)
    
    # 测试导入
    if not test_imports():
        sys.exit(1)
    
    # 启动Streamlit应用
    print("🌐 启动Web界面...")
    streamlit_cmd = [
        sys.executable, '-m', 'streamlit', 'run', 
        os.path.join(project_root, 'streamlit_app.py'),
        '--server.headless', 'true',
        '--server.enableCORS', 'false',
        '--server.enableXsrfProtection', 'false'
    ]
    
    try:
        subprocess.run(streamlit_cmd, cwd=project_root)
    except KeyboardInterrupt:
        print("\n👋 应用已停止")
    except Exception as e:
        print(f"❌ 启动失败: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
