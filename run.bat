@echo off
chcp 65001 >nul
set KMP_DUPLICATE_LIB_OK=TRUE
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1
set HF_ENDPOINT=https://hf-mirror.com

cd /d "%~dp0"

echo ========================================
echo   前端 RAG 助手 - 命令管理
echo ========================================
echo.
echo [1] 构建知识库索引（采集+分块+向量化）
echo [2] 命令行交互查询
echo [3] 启动 Web UI (Gradio)
echo [4] 下载模型
echo [5] 生成微调训练数据
echo [6] Agent 模式
echo [8] 启动微调操作界面
echo [9] 启动 FastAPI + Vue 前端
echo [Q] 退出
echo.

set /p choice="请选择 (1-9, Q): "

if "%choice%"=="1" python src/main.py --build-index
if "%choice%"=="2" python src/main.py --query
if "%choice%"=="3" python src/main.py --ui
if "%choice%"=="4" python src/main.py --download
if "%choice%"=="5" python src/main.py --generate-data
if "%choice%"=="6" python src/main.py --agent
if "%choice%"=="7" python src/main.py --eval
if "%choice%"=="8" python src/main.py --finetune-ui
if "%choice%"=="9" start cmd /k "cd /d %~dp0 && python -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000 && pause"
if "%choice%"=="9" start cmd /k "cd /d %~dp0\frontend && npm install && npm run dev"
if /i "%choice%"=="Q" exit /b

echo.
echo 命令执行完毕！
pause
