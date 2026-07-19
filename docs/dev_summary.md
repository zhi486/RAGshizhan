# RAGshizhan — 开发历程与技术总结

## 一、项目概述

RAGshizhan 是一个面向**前端开发者**的本地 RAG（Retrieval-Augmented Generation）问答系统。它能从 React、Vue、Next.js、Tailwind CSS 的官方文档中检索信息，并结合本地 LLM 生成精准回答。项目全部运行在 **RTX 4060 (8GB VRAM)** 上，无需任何云服务。

---

## 二、技术选型

### 硬件约束驱动技术决策

| 约束 | 决策 |
|------|------|
| 8GB VRAM | LLM 必须 4-bit 量化（NF4），Embedding 模型选轻量的 bge-small-zh（512维） |
| Windows 环境 | 避免依赖难以编译的库，优先 pip 预编译包 |
| 中文为主 | 嵌入模型选中文优化的 bge-small-zh-v1.5，检索用 jieba 分词 |

### 核心依赖

| 层级 | 技术 | 版本 | 选型原因 |
|------|------|------|----------|
| 框架 | Python 3.13 + PyTorch 2.x | 最新 | 生态成熟，CUDA 支持好 |
| 嵌入 | sentence-transformers | 2.2+ | 封装完善，支持 TripletLoss 微调 |
| 向量存储 | ChromaDB + NumPy NPZ | 0.4+ | ChromaDB 持久化，NPZ 作为快速备选 |
| 检索 | rank-bm25 + jieba | — | BM25 关键词检索 + 中文分词 |
| LLM | transformers + bitsandbytes 4-bit | 4.36+ | NF4 量化，~2.5GB 显存占用 |
| 微调 | PEFT + TRL | 0.7+ | QLoRA 支持，8GB 可行 |
| 后端 | FastAPI + Uvicorn | 0.109+ | 异步支持好，SSE 流式响应 |
| 前端 | Vue 3 + Vite 6 | 最新 | 轻量，HMR 开发体验好 |
| 备用 UI | Gradio | 4+ | 零前端开发的快速原型 |

---

## 三、架构演进

### 第一版：单文件原型

最初的版本是单个 Python 脚本，使用 `llama-cpp-python` 加载 GGUF 模型 + 简单的 `sentence-transformers` 检索。整体在一个脚本中完成，逻辑耦合度高，难以扩展。

### 第二版：模块化重构

按功能拆分为独立模块：

```
src/
├── collectors/    → 文档采集与分块
├── embedding/     → 嵌入模型与向量索引
├── retrieval/     → 混合检索（Dense + BM25）+ Reranker
├── llm/           → LLM 推理封装
├── agent/         → ReAct Agent
├── finetune/      → Embedding + LLM QLoRA 微调
├── api/           → FastAPI 后端
└── ui/            → Gradio 界面
```

这一阶段建立了**完整的 RAG 管线**：采集 → 分块 → 向量化 → 索引 → 检索 → 生成。

### 第三版：前后端分离

引入 **Vue 3 + Vite 前端**，通过 REST API + SSE 与后端通信：

```
Vue 3 (:5173) ──proxy──→ FastAPI (:8000) ──→ RAG Pipeline ──→ LLM + Vector DB
```

前端提供三个核心视图：
- **ChatView** — 流式对话，显示参考来源
- **KnowledgeView** — 知识库管理，构建状态监控
- **FinetuneView** — 训练控制面板，实时日志

这一版本还加入了 **QLoRA 微调管线**，支持在 8GB VRAM 上微调 Embedding 和 LLM。

---

## 四、优化历程

项目经历了三个阶段的系统优化：

### 第一阶段：核心修复与检索质量提升

| 问题 | 修复 | 效果 |
|------|------|------|
| BM25 中文按单字切分（"响应式"→"响""应""式"） | 引入 **jieba 分词**，替换字符级 tokenization | 中文关键词匹配准确率大幅提升 |
| `HF_HUB_OFFLINE=1` 在模型加载前设置 | 改为加载**成功后**设离线，保留首次联网拉取能力 | 首次启动不再崩溃 |
| `/api/kb/search` 每次请求都重新加载模型 | **全局检索器缓存**，双检锁懒加载 | 搜索从 ~3s → 毫秒级 |
| `LLM_MAX_TOKENS=128` 回答被截断 | 提升至 512 | 回答展开 4x |

### 第二阶段：检索增强

| 优化 | 实现 | 效果 |
|------|------|------|
| **查询改写** | LLM 将用户问题改写为搜索友好形式（"怎么用useState" → "React useState Hook 用法"） | 改写后的查询用于检索，原问题用于生成，检索命中率提升 |
| **Reranker GPU** | `device="cpu"` → `"cuda" if available` | RTX 4060 上 rerank 加速 ~10x |
| **上下文压缩** | 前 100 字符去重指纹 + 单块 2000 字截断 + 按分数排序 | 避免重复内容，稳定 token 预算 |

### 第三阶段：前端体验

| 组件 | 改进 |
|------|------|
| ChatView | 打字光标动画、重试按钮、发送时禁用输入、自动聚焦 |
| KnowledgeView | 骨架屏加载、错误提示与重试 |
| FinetuneView | 取消训练、出错重试、sessionStorage 持久化跨页面恢复轮询 |
| 后端 | `POST /api/llm/unload` 释放显存、`POST /api/finetune/cancel/{id}` 取消任务 |

### 开发中解决的关键坑

1. **Windows GBK 编码问题**：`trl` 库包含 UTF-8 特殊字符，中文 Windows 默认用 GBK 读取报错。解决方案：设置 `PYTHONUTF8=1` 环境变量。

2. **8GB 显存共享受限**：RAG 推理 + 微调同时运行超出 VRAM。方案：微调前自动释放 RAG 管线 LLM，训练完成后再懒加载。

3. **OpenMP 冲突**：`libiomp5md.dll` 多重加载。方案：设 `KMP_DUPLICATE_LIB_OK=TRUE`。

4. **组件卸载丢失轮询**：Vue Router 切换页面导致 FinetuneView 卸载，训练状态丢失。方案：`sessionStorage` 持久化 + 重新挂载时自动恢复。

---

## 五、最终 RAG 管线

```
用户问题
    │
    ▼
┌──────────────┐
│ 查询改写(LLM) │  ← 优化问题的检索形式
└──────┬───────┘
       │ 改写后查询
       ▼
┌──────────────────────┐
│  混合检索             │
│  ├─ Dense (bge-small)│  权重 0.7
│  └─ BM25 (jieba分词)  │  权重 0.3
└──────────┬───────────┘
           │ Top-K 结果
           ▼
┌──────────────┐
│ 重排序(Reranker)│  ← 可选，CrossEncoder on GPU
└──────┬───────┘
       │
       ▼
┌──────────────┐
│ 上下文压缩     │  去重 + 截断 + 排序
└──────┬───────┘
       │
       ▼
┌──────────────┐
│ LLM 生成     │  Qwen2.5-3B 4-bit NF4
└──────┬───────┘
       │ 流式回答 + 来源标注
       ▼
    前端展示
```

---

## 六、运行数据

| 指标 | 数据 |
|------|------|
| 文档源 | 4 个（React、Vue、Next.js、Tailwind） |
| 文档页面 | ~117 页 |
| 文档块数 | 3,014 个（分块大小 384，重叠 64） |
| 向量维度 | 512 (bge-small-zh-v1.5) |
| LLM 参数 | Qwen2.5-3B, 4-bit NF4, ~2.5GB |
| 首次响应时间 | ~5-7 秒（含模型加载） |
| 后续响应时间 | ~2-3 秒 |
| 微调数据 | 2,101 个三元组 + 202 条 RAG 数据 |
| 硬件 | RTX 4060 8GB |

---

## 七、经验与教训

1. **硬件约束决定架构**：8GB VRAM 是许多开发者的典型配置，这迫使我们在每项决策中考虑显存效率——从模型量化、批处理大小到并发控制。

2. **中文检索 ≠ 英文检索**：英文 BM25 按空格分词即可，中文必须用分词工具。从字符级到 jieba 的切换是检索质量提升最大的一步。

3. **QLoRA 在 8GB 上可行但有限**：Qwen2.5-3B + LoRA rank=8 可以运行，但不能与推理管线共存。需要设计显存释放/加载机制。

4. **Windows 生态的兼容成本**：GBK 编码、OpenMP 冲突、bitsandbytes 预编译包等问题消耗了大量调试时间。`PYTHONUTF8=1` 是每个 Windows Python 开发者应该尽早了解的救命稻草。

5. **前后端分离的价值**：对比 Gradio 原型到 Vue 3 前端的迁移，前后端分离虽然初始开发成本稍高，但带来的调试体验、状态管理和可扩展性的提升是值得的。

6. **增量优化的节奏**：每阶段产出可用的改进（而非一次性大重构），让验证和反馈循环更加高效。三个阶段、三个层级（基础设施→算法→体验）的递进比全面铺开更可控。
