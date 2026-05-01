"""嵌入模型模块：封装 bge-small-zh-v1.5，支持 CPU 推理"""
import json
from typing import List, Dict, Optional

import numpy as np
from sentence_transformers import SentenceTransformer

from configs.config import EMBEDDING_MODEL, EMBEDDING_DEVICE, BASE_DIR


class EmbeddingModel:
    """嵌入模型封装"""

    def __init__(self, model_name: str = EMBEDDING_MODEL,
                 device: str = EMBEDDING_DEVICE):
        self.model_name = model_name
        self.device = device
        print(f"[Embedding] 加载模型: {model_name} (device={device})")
        self.model = SentenceTransformer(model_name, device=device)
        # 加载成功后设为离线模式，避免后续意外联网
        import os
        os.environ["HF_HUB_OFFLINE"] = "1"

    def encode(self, texts: List[str]) -> np.ndarray:
        """将文本列表转为向量"""
        return self.model.encode(
            texts,
            normalize_embeddings=True,  # 归一化以便余弦相似度
            show_progress_bar=len(texts) > 10,
        )

    def encode_query(self, query: str) -> np.ndarray:
        """编码查询（bge 需要加 prefix）"""
        # bge-small-zh 不需要特殊 prefix
        return self.encode([query])[0]

    @property
    def dim(self) -> int:
        """获取向量维度"""
        return self.model.get_sentence_embedding_dimension()


class EmbeddingIndex:
    """内存中的嵌入索引，用于快速检索对比"""

    def __init__(self, model: EmbeddingModel):
        self.model = model
        self.chunks: List[Dict] = []
        self.embeddings: Optional[np.ndarray] = None

    def build(self, chunks: List[Dict]):
        """从 chunks 构建索引"""
        self.chunks = chunks
        texts = [c["text"] for c in chunks]
        print(f"[EmbeddingIndex] 编码 {len(texts)} 个文本块...")
        self.embeddings = self.model.encode(texts)
        print(f"[EmbeddingIndex] 完成，维度: {self.embeddings.shape}")

    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """向量检索"""
        q_vec = self.model.encode_query(query)
        scores = np.dot(self.embeddings, q_vec)  # 已归一化，点积=余弦
        top_indices = np.argsort(scores)[-top_k:][::-1]

        results = []
        for idx in top_indices:
            results.append({
                "chunk": self.chunks[idx],
                "score": float(scores[idx]),
                "index": int(idx),
            })
        return results

    def save(self, path: str = None):
        """保存索引到磁盘"""
        if path is None:
            path = str(BASE_DIR / "data" / "embeddings" / "index.npz")
        np.savez_compressed(
            path,
            embeddings=self.embeddings,
            chunks=json.dumps(self.chunks, ensure_ascii=False),
        )
        print(f"[EmbeddingIndex] 已保存至 {path}")

    def load(self, path: str = None):
        """从磁盘加载索引"""
        if path is None:
            path = str(BASE_DIR / "data" / "embeddings" / "index.npz")
        data = np.load(path, allow_pickle=True)
        self.embeddings = data["embeddings"]
        raw = data["chunks"]
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        elif hasattr(raw, "item"):
            raw = raw.item()
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")
        self.chunks = json.loads(raw)
        print(f"[EmbeddingIndex] 已加载 {len(self.chunks)} 个块")
