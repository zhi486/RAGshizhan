"""Gradio Web 界面 — 多轮对话 RAG 前端助手"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import gradio as gr

from src.retrieval.rag_pipeline import RAGPipeline
from src.retrieval.hybrid_retriever import HybridRetriever
from src.embedding.embedder import EmbeddingModel, EmbeddingIndex


def create_rag_pipeline() -> RAGPipeline:
    """初始化 RAG 管线"""
    print("[UI] 初始化 RAG 管线...")
    embed_model = EmbeddingModel()
    embed_index = EmbeddingIndex(embed_model)

    try:
        embed_index.load()
        print(f"[UI] 已加载索引，共 {len(embed_index.chunks)} 块")
    except FileNotFoundError:
        print("[UI] 未找到索引，请先运行 `python src/main.py --build-index`")
        return None

    retriever = HybridRetriever(embed_index)
    retriever.build_bm25(embed_index.chunks)

    pipeline = RAGPipeline(retriever, use_reranker=False)
    return pipeline


# 全局变量
pipeline = None


def respond(message: str, history: list):
    """处理用户消息并回复"""
    global pipeline
    if pipeline is None:
        return "RAG 系统尚未初始化。请先运行 `python src/main.py --build-index` 构建知识库。"

    result = pipeline.query(message, stream=False)
    answer = result["answer"]
    context = result.get("context", [])

    response = answer
    if context:
        response += "\n\n---\n**参考来源:**\n"
        for i, c in enumerate(context[:3], 1):
            source = c["chunk"].get("source", "unknown")
            score = c.get("score", 0)
            response += f"{i}. [{source}] 相关度: {score:.3f}\n"

    return response


def build_ui():
    """构建 Gradio 界面"""
    with gr.Blocks(title="前端 RAG 助手") as demo:
        gr.HTML(
            """
            <div style="text-align: center; margin-bottom: 1em;">
                <h1>前端 RAG 助手</h1>
                <p style="color: #666; font-size: 0.9em;">
                    基于本地知识库 + Qwen2.5-7B · 运行在 RTX 4060
                </p>
            </div>
            """
        )

        chatbot = gr.ChatInterface(
            fn=respond,
            title="",
            description="提问关于 React、Vue、Next.js、Tailwind CSS 等前端技术的问题",
            examples=[
                "React 中 useState 和 useReducer 有什么区别？",
                "Vue 3 的 Composition API 怎么用？",
                "Next.js App Router 和 Pages Router 的区别",
                "Tailwind CSS 如何自定义主题？",
            ],
        )

    return demo


def main():
    import asyncio
    # Windows 上 Gradio 6.x 需要此事件循环策略
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    global pipeline
    print("=" * 50)
    print("  前端 RAG 助手 — Gradio UI")
    print("=" * 50)

    pipeline = create_rag_pipeline()
    demo = build_ui()
    demo.queue(default_concurrency_limit=1)
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
    )


if __name__ == "__main__":
    main()
