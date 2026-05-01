"""RAG 管线：检索 + 生成完整流程"""
from typing import List, Dict, Optional, Generator

from configs.config import RETRIEVE_TOP_K
from src.llm.qwen_llm import QwenLLM, build_rag_prompt, build_agent_system_prompt
from src.retrieval.hybrid_retriever import HybridRetriever, Reranker
from src.embedding.embedder import EmbeddingModel


class RAGPipeline:
    """端到端 RAG 管线"""

    def __init__(self, retriever: HybridRetriever,
                 use_reranker: bool = False,
                 use_query_rewrite: bool = True):
        self.retriever = retriever
        self.llm = QwenLLM()
        self.reranker = Reranker() if use_reranker else None
        self.use_query_rewrite = use_query_rewrite
        self.chat_history: List[Dict] = []

    def _rewrite_query(self, query: str) -> str:
        """将用户问题改写成更利于检索的形式"""
        prompt = (
            "你是一个前端文档搜索专家。请将用户的问题改写成更有利于搜索的形式，"
            "保留关键术语和技术名词（如 React、Vue、useState、组件等），"
            "使改写后的查询能直接匹配文档内容。\n"
            "只输出改写结果，不要解释。\n\n"
            f"原问题：{query}\n"
            "改写："
        )
        rewritten = self.llm.chat(prompt=prompt)
        rewritten = rewritten.strip().strip('"').strip("'").strip("「").strip("」")
        print(f"[QueryRewrite] '{query}' → '{rewritten}'")
        return rewritten if rewritten else query

    @staticmethod
    def _compress_context(results: List[Dict], max_chars: int = 2000) -> List[Dict]:
        """压缩检索上下文：去重 + 按分数截断 + 单块长度限制"""
        seen = set()
        compressed = []
        for r in results:
            text = r["chunk"]["text"]
            # 内容去重（用前 100 字符的 hash 作为指纹）
            fingerprint = text[:100].strip()
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            # 截断超长块
            if len(text) > max_chars:
                r["chunk"]["text"] = text[:max_chars] + "...(截断)"
                r["truncated"] = True
            compressed.append(r)
        # 按分数降序排列
        compressed.sort(key=lambda x: x.get("score", 0), reverse=True)
        return compressed

    def retrieve(self, query: str, top_k: int = RETRIEVE_TOP_K,
                 compress: bool = True) -> List[Dict]:
        """检索相关文档（支持查询改写和上下文压缩）"""
        # 查询改写
        search_query = self._rewrite_query(query) if self.use_query_rewrite else query
        # 检索
        results = self.retriever.retrieve(search_query, top_k=top_k)
        # 重排序
        if self.reranker and len(results) > 1:
            results = self.reranker.rerank(search_query, results, top_k=min(3, top_k))
        # 上下文压缩
        if compress and results:
            results = self._compress_context(results)
        return results

    def query(self, query: str, stream: bool = False,
              top_k: int = RETRIEVE_TOP_K) -> Dict:
        """一次完整的 RAG 查询"""
        # 1. 检索（含改写 + 压缩）
        retrieved = self.retrieve(query, top_k)

        # 2. 构建 prompt
        if not retrieved:
            prompt = f"""你是前端开发专家，请回答以下问题。如果不知道，请如实说明。

问题：{query}

回答："""
            context_chunks = []
        else:
            prompt = build_rag_prompt(query, retrieved)
            context_chunks = retrieved

        # 3. 生成
        answer = self.llm.chat(
            prompt=prompt,
            system_prompt="你是一个专业的前端开发助手，基于文档回答。",
        )

        return {
            "answer": answer,
            "context": context_chunks,
            "query": query,
        }

    def stream_query(self, query: str, top_k: int = RETRIEVE_TOP_K) -> Generator:
        """流式 RAG 查询"""
        retrieved = self.retrieve(query, top_k)
        prompt = build_rag_prompt(query, retrieved) if retrieved else query

        yield {"type": "context", "data": retrieved}

        for token in self.llm.chat_stream(prompt=prompt):
            yield {"type": "token", "data": token}

    def reset_history(self):
        """清空对话历史"""
        self.chat_history = []
