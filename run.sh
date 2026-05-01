#!/bin/bash
# 项目根目录启动脚本
cd "$(dirname "$0")"
export KMP_DUPLICATE_LIB_OK=TRUE
export PYTHONIOENCODING=utf-8

echo "========================================"
echo "  前端 RAG 助手"
echo "========================================"
echo ""
echo "1) 构建知识库索引"
echo "2) 命令行交互查询"
echo "3) 启动 Web UI"
echo "4) 下载模型"
echo "5) 生成训练数据"
echo "6) Agent 模式"
echo "7) 评估"
echo "q) 退出"
echo ""

read -p "选择: " choice
case $choice in
  1) python src/main.py --build-index ;;
  2) python src/main.py --query ;;
  3) python src/main.py --ui ;;
  4) python src/main.py --download ;;
  5) python src/main.py --generate-data ;;
  6) python src/main.py --agent ;;
  7) python src/main.py --eval ;;
  q|Q) exit 0 ;;
  *) echo "无效选择" ;;
esac
