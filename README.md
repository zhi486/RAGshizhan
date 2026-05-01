# Frontend RAG System

专为前端开发者设计的本地 RAG 系统，运行于 RTX 4060 (8GB)。

## 安装

```bash
# 1. 安装核心依赖
pip install -r require_core.txt

# 2. 安装 llama-cpp-python (启用 CUDA)
CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python

# 3. 微调额外依赖（可选）
pip install -r require_finetune.txt
```

## 快速启动

```bash
# 构建知识库
python src/main.py --build-index

# 启动 Web UI
python src/main.py --ui

# 或直接启动 Gradio
python src/ui/gradio_app.py
```

## 项目结构

```
RAGshizhan/
├── data/               # 文档数据
│   ├── docs/           # 原始文档
│   └── chunks/         # 分块后的文档
├── src/                # 源代码
│   ├── collectors/     # 文档采集
│   ├── embedding/      # 嵌入模型
│   ├── llm/            # LLM 推理
│   ├── retrieval/      # 检索模块
│   ├── agent/          # Agent 模块
│   ├── finetune/       # 微调脚本
│   └── ui/             # Web 界面
├── models/             # 下载的模型
├── configs/            # 配置文件
└── notebooks/          # Jupyter notebooks
```

## 组件

- **Embedding**: BAAI/bge-small-zh-v1.5 (CPU 推理)
- **Vector DB**: ChromaDB
- **LLM**: Qwen2.5-7B-Instruct 4-bit GGUF
- **Hardware**: RTX 4060 8GB VRAM
