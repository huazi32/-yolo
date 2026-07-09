#!/usr/bin/env bash
# Setup script to initialize the project inside WSL (Ubuntu)
# Usage: run this from WSL after mounting the Windows drive (e.g. /mnt/d/Traffic)

set -euo pipefail

PROJECT_MNT_PATH="/mnt/d/Traffic"
VENV_NAME=".venv_wsl"

echo "项目路径: ${PROJECT_MNT_PATH}"
if [ ! -d "${PROJECT_MNT_PATH}" ]; then
  echo "错误：未找到项目目录 ${PROJECT_MNT_PATH}. 请确认 Windows 盘已被挂载到 /mnt/d 并且路径正确。"
  exit 1
fi

sudo apt update
sudo apt install -y python3 python3-venv python3-pip build-essential wget unzip libglib2.0-0 libsm6 libxrender1 libxext6 || true
if ! dpkg -s libgl1-mesa-glx >/dev/null 2>&1 && ! dpkg -s libgl1 >/dev/null 2>&1; then
  sudo apt install -y libgl1 || sudo apt install -y libgl1-mesa-dri || true
fi

cd "${PROJECT_MNT_PATH}"
echo "在 ${PROJECT_MNT_PATH} 创建并激活虚拟环境 ${VENV_NAME}"
python3 -m venv "${VENV_NAME}"
source "${VENV_NAME}/bin/activate"
python -m pip install --upgrade pip

echo "尝试安装项目依赖（来自 requirements.txt，如果存在）"
if [ -f requirements.txt ]; then
  pip install -r requirements.txt || true
fi

echo "建议手动安装以下包以获得最佳兼容性："
echo "  pip install 'paddlepaddle==3.3.1' -f https://www.paddlepaddle.org.cn/whl/linux/mkl/avx/stable.html"
echo "  pip install paddleocr -i https://pypi.tuna.tsinghua.edu.cn/simple"

echo "现在可选：自动尝试安装 paddlepaddle + paddleocr（需要网络且可能下载较大文件）。"
read -p "是否现在自动安装 paddlepaddle 和 paddleocr ? [y/N] " REPLY
if [[ "$REPLY" =~ ^[Yy]$ ]]; then
  pip install 'paddlepaddle==3.3.1' -f https://www.paddlepaddle.org.cn/whl/linux/mkl/avx/stable.html
  pip install paddleocr -i https://pypi.tuna.tsinghua.edu.cn/simple
fi

echo "运行仓库内 OCR 测试脚本：tools/test_ocr.py"
python tools/test_ocr.py || { echo "测试失败，请查看输出并将日志贴给我。"; exit 1; }

echo "WSL 初始化完成。"
