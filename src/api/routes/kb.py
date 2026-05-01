"""知识库管理路由"""
import sys
from pathlib import Path
from typing import Optional
import threading

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from fastapi import APIRouter
from pydantic import BaseModel

from configs.config import DOC_SOURCES, BASE_DIR
from src.retrieval.hybrid_retriever import HybridRetriever

router = APIRouter()

# 构建任务状态
_build_status = {"running": False, "progress": "", "chunk_count": 0}


class BuildRequest(BaseModel):
    sources: Optional[list] = None
    max_pages: int = 30


@router.get("/sources")
async def get_sources():
    """获取文档源配置"""
    sources = {}
    for name, cfg in DOC_SOURCES.items():
        docs_dir = cfg["docs_dir"]
        file_count = len(list(docs_dir.glob("*.html"))) if docs_dir.exists() else 0
        sources[name] = {
            "url": cfg["url"],
            "domain": cfg.get("domain", ""),
            "doc_count": file_count,
        }
    return {"sources": sources}


@router.get("/stats")
async def get_stats():
    """获取知识库状态"""
    chunks_path = BASE_DIR / "data" / "chunks" / "all_chunks.json"
    index_path = BASE_DIR / "data" / "embeddings" / "index.npz"
    chroma_path = BASE_DIR / "data" / "embeddings" / "chroma_db"

    chunk_count = 0
    if chunks_path.exists():
        import json
        with open(chunks_path, encoding="utf-8") as f:
            chunk_count = len(json.load(f))

    return {
        "chunk_count": chunk_count,
        "index_exists": index_path.exists(),
        "chroma_exists": chroma_path.exists(),
        "build_status": _build_status,
    }


@router.post("/build")
async def build_kb(req: BuildRequest):
    """构建知识库（异步任务）"""
    if _build_status["running"]:
        return {"status": "already_running", "progress": _build_status["progress"]}

    def _build():
        _build_status["running"] = True
        _build_status["progress"] = "采集中..."
        try:
            from src.collectors.doc_collector import DocCollector, build_all_chunks
            from src.embedding.embedder import EmbeddingModel, EmbeddingIndex
            from src.embedding.vector_db import VectorDB

            sources = req.sources or list(DOC_SOURCES.keys())
            for name in sources:
                if name not in DOC_SOURCES:
                    continue
                _build_status["progress"] = f"采集 {name}..."
                col = DocCollector(name)
                col.crawl(max_pages=req.max_pages)

            _build_status["progress"] = "分块中..."
            chunks = build_all_chunks()

            _build_status["progress"] = "向量化中..."
            embed_model = EmbeddingModel()
            embed_index = EmbeddingIndex(embed_model)
            embed_index.build(chunks)
            embed_index.save()

            vectors = embed_model.encode([c["text"] for c in chunks])
            db = VectorDB()
            db.get_or_create_collection("frontend_docs", embedding_dim=embed_index.model.dim)
            db.add_chunks(chunks, vectors.tolist())

            _build_status["chunk_count"] = len(chunks)
            _build_status["progress"] = f"完成，共 {len(chunks)} 个文档块"
        except Exception as e:
            _build_status["progress"] = f"错误: {e}"
        finally:
            _build_status["running"] = False

    threading.Thread(target=_build, daemon=True).start()
    return {"status": "started"}


# 检索器缓存（避免每次请求都重新加载）
_search_retriever = None  # type: Optional[HybridRetriever]
_search_lock = threading.Lock()


def _get_search_retriever() -> HybridRetriever:
    """线程安全的检索器懒加载"""
    global _search_retriever
    if _search_retriever is None:
        with _search_lock:
            if _search_retriever is None:
                from src.embedding.embedder import EmbeddingModel, EmbeddingIndex
                embed_model = EmbeddingModel()
                embed_index = EmbeddingIndex(embed_model)
                embed_index.load()
                retriever = HybridRetriever(embed_index)
                retriever.build_bm25(embed_index.chunks)
                _search_retriever = retriever
    return _search_retriever


@router.get("/search")
async def search_kb(query: str, top_k: int = 5):
    """知识库搜索"""
    retriever = _get_search_retriever()
    results = retriever.retrieve(query, top_k=top_k)
    return {"results": results}
