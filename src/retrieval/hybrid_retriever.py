"""检索模块：混合检索（向量 + BM25）"""
import json
from typing import List, Dict, Optional

import numpy as np
from rank_bm25 import BM25Okapi

from configs.config import RETRIEVE_TOP_K, RETRIEVE_BM25_WEIGHT, RETRIEVE_DENSE_WEIGHT, BASE_DIR


class HybridRetriever:
    """混合检索：向量检索 + BM25 关键词检索"""

    def __init__(self, embedding_index=None):
        self.index = embedding_index
        self.bm25 = None
        self.tokenized_corpus = []

    def build_bm25(self, chunks: List[Dict]):
        """构建 BM25 索引"""
        self.tokenized_corpus = [
            self._tokenize(c["text"]) for c in chunks
        ]
        self.bm25 = BM25Okapi(self.tokenized_corpus)
        print(f"[BM25] 已构建索引，共 {len(self.tokenized_corpus)} 篇文档")

    def build(self, chunks: List[Dict]):
        """同时构建向量和 BM25 索引"""
        if self.index:
            self.index.build(chunks)
        self.build_bm25(chunks)

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        """简中英文混合分词：jieba 中文分词 + 英文/代码标识符"""
        import jieba
        import re
        tokens = []
        # 1) 英文/代码标识符（如 useState, useEffect, createRoot）
        for t in re.findall(r'[a-zA-Z_][a-zA-Z0-9_]*', text):
            tokens.append(t.lower())
        # 2) jieba 中文分词（过滤纯英文 token 避免重复）
        for word in jieba.lcut(text):
            word = word.strip()
            if not word:
                continue
            # 跳过纯英文词（已在第一步处理）
            if re.match(r'^[a-zA-Z_][a-zA-Z0-9_]*$', word):
                continue
            # 跳过纯标点符号
            if re.fullmatch(r'[\s\W]+', word):
                continue
            tokens.append(word.lower())
        return tokens

    def retrieve(self, query: str, top_k: int = RETRIEVE_TOP_K) -> List[Dict]:
        """混合检索"""
        # 1. 向量检索
        dense_results = self.index.search(query, top_k=top_k * 2)
        dense_scores = {r["index"]: r["score"] for r in dense_results}

        # 2. BM25 检索
        query_tokens = self._tokenize(query)
        bm25_scores = self.bm25.get_scores(query_tokens)
        bm25_top = np.argsort(bm25_scores)[-top_k * 2:][::-1]

        # 3. 融合分数
        # 归一化 BM25 分数
        bm25_max = bm25_scores.max() if bm25_scores.max() > 0 else 1.0
        bm25_norm = bm25_scores / bm25_max

        # 归一化 Dense 分数
        dense_all = list(dense_scores.values())
        dense_max = max(dense_all) if dense_all else 1.0

        combined = {}
        all_indices = set(dense_scores.keys()) | set(bm25_top)

        for idx in all_indices:
            ds = dense_scores.get(idx, 0) / dense_max
            bs = float(bm25_norm[idx]) if idx < len(bm25_norm) else 0
            combined[idx] = (
                RETRIEVE_DENSE_WEIGHT * ds + RETRIEVE_BM25_WEIGHT * bs
            )

        # 4. 排序取 top
        ranked = sorted(combined.items(), key=lambda x: x[1], reverse=True)
        results = []
        for idx, score in ranked[:top_k]:
            if self.index and self.index.chunks:
                results.append({
                    "chunk": self.index.chunks[idx],
                    "score": round(float(score), 4),
                    "dense_score": round(float(dense_scores.get(idx, 0)), 4),
                    "bm25_score": round(float(bm25_norm[idx]), 4) if idx < len(bm25_norm) else 0,
                })
        return results


class Reranker:
    """轻量级 reranker，使用 CrossEncoder 重排序"""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name
        self.model = None

    def _lazy_load(self):
        if self.model is None:
            from sentence_transformers import CrossEncoder
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
            print(f"[Reranker] 加载模型: {self.model_name} (device={device})")
            self.model = CrossEncoder(self.model_name, device=device)

    def rerank(self, query: str, results: List[Dict], top_k: int = 3) -> List[Dict]:
        """重排序检索结果"""
        if not results:
            return results
        self._lazy_load()

        pairs = [(query, r["chunk"]["text"]) for r in results]
        scores = self.model.predict(pairs)

        for r, s in zip(results, scores):
            r["rerank_score"] = float(s)

        results.sort(key=lambda x: x.get("rerank_score", 0), reverse=True)
        return results[:top_k]
