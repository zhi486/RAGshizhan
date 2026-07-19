"""主入口：RAG 系统完整管线"""
import sys
import json
from pathlib import Path
from typing import List, Dict, Optional

# 确保项目根目录在 sys.path 中
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.config import BASE_DIR
from src.collectors.doc_collector import DocCollector, DocChunker, build_all_chunks
from src.embedding.embedder import EmbeddingModel, EmbeddingIndex
from src.embedding.vector_db import VectorDB
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.rag_pipeline import RAGPipeline
from src.agent.react_agent import ReActAgent


def cmd_build_index():
    """构建知识库索引（文档采集 → 分块 → 向量化 → 存储）"""
    print("=" * 50)
    print("  构建知识库索引")
    print("=" * 50)

    # Step 1: 采集文档
    print("\n[Step 1/4] 采集文档...")
    for name in ["react", "vue", "nextjs", "tailwind"]:
        col = DocCollector(name)
        col.crawl(max_pages=30)

    # Step 2: 分块
    print("\n[Step 2/4] 文档分块...")
    chunks = build_all_chunks()

    if not chunks:
        print("[错误] 没有文档块，请检查文档采集步骤")
        return

    # Step 3: 向量化
    print("\n[Step 3/4] 向量化嵌入...")
    embed_model = EmbeddingModel()
    embed_index = EmbeddingIndex(embed_model)
    embed_index.build(chunks)

    # 同时存入 ChromaDB
    vectors = embed_model.encode([c["text"] for c in chunks])
    db = VectorDB()
    collection = db.get_or_create_collection(
        "frontend_docs",
        embedding_dim=embed_index.model.dim,
    )
    db.add_chunks(chunks, vectors.tolist())

    # Step 4: 保存索引
    print("\n[Step 4/4] 保存索引...")
    embed_index.save()

    print(f"\n{'=' * 50}")
    print(f"  知识库构建完成!")
    print(f"  文档块数: {len(chunks)}")
    print(f"  向量维度: {embed_index.model.dim}")
    print(f"  数据库: ChromaDB ({BASE_DIR / 'data/embeddings/chroma_db'})")
    print(f"{'=' * 50}")


def cmd_query():
    """交互式查询（命令行模式）"""
    print("=" * 50)
    print("  加载知识库...")
    print("=" * 50)

    embed_model = EmbeddingModel()
    embed_index = EmbeddingIndex(embed_model)
    try:
        embed_index.load()
        print(f"已加载 {len(embed_index.chunks)} 个文档块")
    except FileNotFoundError:
        print("[错误] 未找到索引，请先运行: python src/main.py --build-index")
        return

    retriever = HybridRetriever(embed_index)
    retriever.build_bm25(embed_index.chunks)

    pipeline = RAGPipeline(retriever, use_reranker=False)

    print("\n输入问题开始查询（输入 'quit' 退出）")
    print("-" * 50)

    while True:
        try:
            query = input("\n> ").strip()
            if not query:
                continue
            if query.lower() in ("quit", "exit", "q"):
                break

            print("\n[检索中...]")
            result = pipeline.query(query)
            print(f"\n回答: {result['answer']}")

            if result.get("context"):
                print("\n---")
                print("参考来源:")
                for i, c in enumerate(result["context"][:3], 1):
                    source = c["chunk"].get("source", "unknown")
                    score = c.get("score", 0)
                    print(f"  [{i}] {source} (相关度: {score:.3f})")

        except KeyboardInterrupt:
            break


def cmd_agent():
    """启动 Agent 模式"""
    print("=" * 50)
    print("  Agent 模式")
    print("=" * 50)

    embed_model = EmbeddingModel()
    embed_index = EmbeddingIndex(embed_model)
    try:
        embed_index.load()
    except FileNotFoundError:
        print("[错误] 请先构建索引")
        return

    retriever = HybridRetriever(embed_index)
    retriever.build_bm25(embed_index.chunks)
    agent = ReActAgent(retriever)

    print("\n输入问题开始（输入 'quit' 退出）")
    while True:
        try:
            query = input("\n> ").strip()
            if not query:
                continue
            if query.lower() in ("quit", "exit", "q"):
                break
            answer = agent.run(query)
            print(f"\n回答: {answer}")
        except KeyboardInterrupt:
            break


def cmd_ui():
    """启动 FastAPI 后端服务"""
    import uvicorn
    from src.api.app import app
    print("=" * 50)
    print("  RAGshizhan API 后端")
    print("=" * 50)
    print()
    print("  后端地址: http://127.0.0.1:8000")
    print("  API 文档: http://127.0.0.1:8000/docs")
    print()
    print("  前端请另开终端: cd frontend && npm run dev")
    print("  前端地址: http://localhost:5173")
    print("=" * 50)
    uvicorn.run(app, host="127.0.0.1", port=8000)


def cmd_finetune_ui():
    """启动微调操作界面"""
    from src.ui.finetune_ui import main
    main()


def cmd_download():
    """下载所有模型到本地缓存（一次性，之后启动无需下载）"""
    print("=" * 50)
    print("  模型下载（一次性，之后启动秒开）")
    print("=" * 50)

    # 1. Embedding 模型 (~100MB)
    print("\n[1/2] 下载 Embedding 模型: BAAI/bge-small-zh-v1.5...")
    from sentence_transformers import SentenceTransformer
    SentenceTransformer("BAAI/bge-small-zh-v1.5")
    print("  Embedding 模型下载完成")

    # 2. LLM 模型 (~6GB, 4-bit 量化后显存约 2GB)
    print("\n[2/2] 下载 LLM 模型: Qwen/Qwen2.5-3B-Instruct (~6GB)...")
    from huggingface_hub import snapshot_download
    snapshot_download("Qwen/Qwen2.5-3B-Instruct")
    print("  LLM 模型下载完成")

    print("\n" + "=" * 50)
    print("  全部下载完成！现在启动 --ui 即可秒开")
    print("=" * 50)


def cmd_generate_data():
    """生成训练数据"""
    from src.collectors.doc_collector import build_all_chunks
    from src.finetune.generate_embedding_data import (
        build_triplet_dataset,
        build_rag_training_data,
    )

    print("=" * 50)
    print("  生成微调数据")
    print("=" * 50)

    # 确保有 chunks
    chunks_path = BASE_DIR / "data" / "chunks" / "all_chunks.json"
    if not chunks_path.exists():
        print("[Step 1/3] 构建文档分块...")
        build_all_chunks()

    print("[Step 1/3] 生成 Embedding 三元组...")
    build_triplet_dataset(num_samples=500)

    print("[Step 2/3] 生成 RAG 训练数据...")
    build_rag_training_data(num_samples=500)

    print("[Step 3/3] 完成！")
    print(f"  数据目录: {BASE_DIR / 'data/finetune_data'}")


def cmd_eval():
    """评估 RAG 系统"""
    embed_model = EmbeddingModel()
    embed_index = EmbeddingIndex(embed_model)
    try:
        embed_index.load()
    except FileNotFoundError:
        print("[错误] 请先构建索引")
        return

    retriever = HybridRetriever(embed_index)
    retriever.build_bm25(embed_index.chunks)

    # 测试查询
    test_queries = [
        "React useState 怎么用？",
        "Vue 组件间通信方式",
        "Next.js 路由如何配置",
        "Tailwind CSS 响应式设计",
    ]

    print("\n" + "=" * 50)
    print("  系统评估（检索质量）")
    print("=" * 50)

    for query in test_queries:
        print(f"\n查询: {query}")
        results = retriever.retrieve(query, top_k=3)
        for i, r in enumerate(results, 1):
            source = r["chunk"].get("source", "unknown")
            score = r.get("score", 0)
            text_preview = r["chunk"]["text"][:80].replace("\n", " ")
            print(f"  [{i}] [{source}] score={score:.3f}: {text_preview}...")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python src/main.py [命令]")
        print("")
        print("命令:")
        print("  python src/main.py --build-index     构建知识库索引（采集+分块+向量化）")
        print("  python src/main.py --query           命令行交互查询")
        print("  python src/main.py --agent           启动 Agent 模式")
        print("  python src/main.py --ui              启动 API 后端 (端口 8000)")
        print("  python src/main.py --finetune-ui     启动微调操作界面 (端口 7870)")
        print("  python src/main.py --download        下载模型（仅首次）")
        print("  python src/main.py --generate-data   生成微调训练数据")
        print("  python src/main.py --eval            评估检索质量")
        sys.exit(1)

    cmd = sys.argv[1]
    commands = {
        "--build-index": cmd_build_index,
        "--query": cmd_query,
        "--agent": cmd_agent,
        "--ui": cmd_ui,
        "--finetune-ui": cmd_finetune_ui,
        "--download": cmd_download,
        "--generate-data": cmd_generate_data,
        "--eval": cmd_eval,
    }

    if cmd in commands:
        commands[cmd]()
    else:
        print(f"未知命令: {cmd}")
        sys.exit(1)
