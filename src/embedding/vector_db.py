"""向量数据库模块：ChromaDB 集成"""
from typing import List, Dict, Optional
import hashlib

import chromadb
from chromadb.config import Settings
from chromadb.errors import NotFoundError

from configs.config import CHROMA_PERSIST_DIR, CHROMA_COLLECTION


class VectorDB:
    """ChromaDB 向量数据库封装"""

    def __init__(self, persist_dir: str = CHROMA_PERSIST_DIR):
        self.persist_dir = persist_dir
        self.client = chromadb.PersistentClient(
            path=persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )

    def get_or_create_collection(self, name: str = CHROMA_COLLECTION,
                                  embedding_dim: int = 512):
        """获取或创建集合"""
        try:
            collection = self.client.get_collection(name)
            print(f"[VectorDB] 获取已有集合: {name}")
            return collection
        except NotFoundError:
            collection = self.client.create_collection(
                name=name,
                metadata={"hnsw:space": "cosine", "dimension": embedding_dim},
            )
            print(f"[VectorDB] 创建新集合: {name}")
            return collection

    def add_chunks(self, chunks: List[Dict], embeddings: List[list],
                   collection_name: str = CHROMA_COLLECTION,
                   overwrite: bool = True):
        """添加文档块到向量库，overwrite=True 时先删除已有集合"""
        if overwrite:
            try:
                self.client.delete_collection(collection_name)
                print(f"[VectorDB] 已删除旧集合: {collection_name}")
            except Exception:
                pass

        collection = self.get_or_create_collection(
            collection_name,
            embedding_dim=len(embeddings[0]) if embeddings else 512,
        )

        ids = []
        metadatas = []
        documents = []

        for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
            ids.append(f"chunk_{i:05d}_{hashlib.md5(chunk['text'].encode()).hexdigest()[:6]}")
            documents.append(chunk["text"])
            metadatas.append({
                "source": chunk.get("source", "unknown"),
                "file": chunk.get("file", ""),
                "index": chunk.get("index", i),
            })

        # 批量添加
        batch_size = 64
        for i in range(0, len(ids), batch_size):
            end = i + batch_size
            collection.add(
                ids=ids[i:end],
                documents=documents[i:end],
                embeddings=embeddings[i:end],
                metadatas=metadatas[i:end],
            )
        print(f"[VectorDB] 已添加 {len(ids)} 个文档块到 '{collection_name}'")

    def search(self, query_embedding: List[float], top_k: int = 5,
               collection_name: str = CHROMA_COLLECTION) -> List[Dict]:
        """向量检索"""
        collection = self.get_or_create_collection(collection_name)
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
        )

        formatted = []
        for i in range(len(results["ids"][0])):
            formatted.append({
                "chunk": {
                    "text": results["documents"][0][i],
                    "id": results["ids"][0][i],
                },
                "metadata": results["metadatas"][0][i],
                "score": 1.0 - (results["distances"][0][i] if results.get("distances") else 0),
            })
        return formatted

    def count(self, collection_name: str = CHROMA_COLLECTION) -> int:
        """获取集合中文档数量"""
        collection = self.get_or_create_collection(collection_name)
        return collection.count()
