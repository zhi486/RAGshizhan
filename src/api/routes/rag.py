"""RAG 查询路由"""
import sys
import threading
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from src.retrieval.rag_pipeline import RAGPipeline
from src.retrieval.hybrid_retriever import HybridRetriever
from src.embedding.embedder import EmbeddingModel, EmbeddingIndex

router = APIRouter()

# 全局缓存（带线程锁，防止并发竞态）
_pipeline: Optional[RAGPipeline] = None
_pipeline_lock = threading.Lock()


def get_pipeline() -> RAGPipeline:
    """线程安全的懒加载 RAG 管线"""
    global _pipeline
    if _pipeline is None:
        with _pipeline_lock:
            if _pipeline is None:  # double-check
                embed_model = EmbeddingModel()
                embed_index = EmbeddingIndex(embed_model)
                embed_index.load()
                retriever = HybridRetriever(embed_index)
                retriever.build_bm25(embed_index.chunks)
                _pipeline = RAGPipeline(retriever, use_reranker=False)
    return _pipeline


def preload_llm():
    """预加载 LLM 模型（启动时调用）"""
    p = get_pipeline()
    from src.llm.qwen_llm import QwenLLM
    if not p.llm.is_loaded:
        p.llm.load()


class QueryRequest(BaseModel):
    query: str
    top_k: int = 5
    use_reranker: bool = False


class QueryResponse(BaseModel):
    answer: str
    context: list
    query: str


@router.post("/query", response_model=QueryResponse)
async def rag_query(req: QueryRequest):
    """RAG 同步查询"""
    pipeline = get_pipeline()
    result = pipeline.query(req.query, top_k=req.top_k)
    return QueryResponse(
        answer=result["answer"],
        context=result.get("context", []),
        query=result["query"],
    )


@router.post("/stream")
async def rag_stream(req: QueryRequest):
    """RAG 流式查询（SSE）"""
    pipeline = get_pipeline()

    def generate():
        for chunk in pipeline.stream_query(req.query, top_k=req.top_k):
            if chunk["type"] == "context":
                # 发送检索结果
                import json
                yield f"data: {json.dumps({'type': 'context', 'data': chunk['data']}, ensure_ascii=False)}\n\n"
            elif chunk["type"] == "token":
                import json
                yield f"data: {json.dumps({'type': 'token', 'data': chunk['data']}, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(generate(), media_type="text/event-stream")
