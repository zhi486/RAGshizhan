"""生成 Embedding 微调数据：用 LLM 构造 (query, 正例, 难负例) 三元组"""
import json
import random
from pathlib import Path
from typing import List, Dict

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from configs.config import BASE_DIR, FINETUNE_DATA_DIR


def load_chunks() -> List[Dict]:
    """加载已有的文档 chunks"""
    chunks_path = BASE_DIR / "data" / "chunks" / "all_chunks.json"
    if not chunks_path.exists():
        print("[错误] 请先运行文档采集和分块")
        return []
    with open(chunks_path, "r", encoding="utf-8") as f:
        return json.load(f)


def generate_queries_for_chunk(chunk: Dict, num_queries: int = 3) -> List[str]:
    """为文档块生成可能的用户问法（模板方式，无需外部 LLM）"""
    text = chunk["text"]
    source = chunk.get("source", "unknown")
    queries = []

    # 提取关键词：代码中的函数名、标签
    import re
    keywords = re.findall(r'[a-zA-Z_][a-zA-Z0-9]*(?:\.[a-zA-Z_][a-zA-Z0-9]*)*', text)
    keywords = [k for k in keywords if len(k) > 2][:5]

    # 提取首句
    first_sentences = re.split(r'[。\n]', text)[:2]
    first_sentences = [s.strip() for s in first_sentences if len(s.strip()) > 5]

    # 模板生成
    if keywords:
        queries.append(f"什么是{keywords[0]}？")
        queries.append(f"如何使用{keywords[0]}？")

    if first_sentences:
        s = first_sentences[0][:50]
        queries.append(f"解释{s}")

    # 随机生成
    templates = [
        f"请解释{source}中的相关概念",
        f"{' '.join(keywords[:3])} 怎么用？",
        f"如何在{source}中实现类似功能？",
    ]
    queries.extend(templates)

    return list(set(queries))[:num_queries]


def generate_hard_negative(chunk: Dict, all_chunks: List[Dict],
                            n_negatives: int = 1) -> List[Dict]:
    """生成难负例：同源但不同主题的块"""
    source = chunk.get("source", "unknown")
    same_source = [
        c for c in all_chunks
        if c.get("source") == source and c.get("id") != chunk.get("id")
    ]
    # 随机选
    if same_source:
        return random.sample(same_source, min(n_negatives, len(same_source)))
    return random.sample(all_chunks, min(n_negatives, len(all_chunks)))


def build_triplet_dataset(num_samples: int = 1000,
                           output_path: str = None) -> List[Dict]:
    """构建三元组数据集"""
    chunks = load_chunks()
    if not chunks:
        return []

    if output_path is None:
        output_path = str(Path(FINETUNE_DATA_DIR) / "embedding_triplets.json")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    triplets = []
    sampled = random.sample(chunks, min(num_samples, len(chunks)))

    for chunk in sampled:
        queries = generate_queries_for_chunk(chunk)
        hard_negatives = generate_hard_negative(chunk, chunks)

        for query in queries:
            triplets.append({
                "query": query,
                "positive": chunk["text"],
                "positive_source": chunk.get("source", "unknown"),
                "negative": hard_negatives[0]["text"] if hard_negatives else "",
                "negative_source": hard_negatives[0].get("source", "unknown") if hard_negatives else "",
            })

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(triplets, f, ensure_ascii=False, indent=2)

    print(f"[生成] 共 {len(triplets)} 个三元组")
    print(f"[生成] 已保存至 {output_path}")
    return triplets


def build_rag_training_data(num_samples: int = 1000,
                             output_path: str = None):
    """构建 RAG LLM 微调数据（用于 QLoRA）"""
    chunks = load_chunks()
    if not chunks:
        return []

    if output_path is None:
        output_path = str(Path(FINETUNE_DATA_DIR) / "rag_train_data.jsonl")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    sampled = random.sample(chunks, min(num_samples, len(chunks)))
    records = []

    system_prompt = "你是一个前端专家，请根据提供的文档回答问题，并注明参考文献编号。"

    for i, chunk in enumerate(sampled):
        # 构造不同形式的 query
        queries = generate_queries_for_chunk(chunk, num_queries=2)

        for query in queries:
            doc_id = i + 1
            context = f"[{doc_id}] (来源: {chunk.get('source', 'unknown')})\n{chunk['text'][:600]}"

            user_msg = f"文档：{context}\n\n问题：{query}"
            # 模拟回答
            import re as _re
            answer_text = chunk["text"][:200]
            keywords = _re.findall(r'[a-zA-Z_][a-zA-Z0-9]*', chunk["text"])
            keywords_str = "、".join(keywords[:5]) if keywords else "相关概念"

            assistant_msg = f"根据文档[{doc_id}]，{answer_text[:100]}... 主要涉及{keywords_str}。更多细节请参考文档[{doc_id}]。"

            records.append({
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": assistant_msg},
                ]
            })

    # 写入 JSONL
    with open(output_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # 也添加一些边缘情况
    edge_cases = [
        {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "文档：没有相关文档。\n\n问题：什么是闭包？"},
                {"role": "assistant", "content": "抱歉，提供的文档中没有关于闭包的信息。据我所知，闭包是 JavaScript 中一个函数能够访问其外部作用域变量的能力。但如果您需要更权威的答案，建议参考 MDN 文档。当前知识库中无法找到相关文档。"},
            ]
        },
        {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "文档：[1] React 是一个用于构建用户界面的 JavaScript 库。\n\n问题：React 和 Vue 哪个好？"},
                {"role": "assistant", "content": "根据文档[1]，React 被定义为用于构建用户界面的 JavaScript 库。提供的文档中没有关于 Vue 的对比信息，因此我无法给出全面的比较。建议同时查阅知识库中 Vue 相关文档以获取更完整的对比。"},
            ]
        },
    ]
    with open(output_path, "a", encoding="utf-8") as f:
        for rec in edge_cases:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"[生成] RAG 训练数据: {len(records) + len(edge_cases)} 条")
    print(f"[生成] 已保存至 {output_path}")
    return records


if __name__ == "__main__":
    print("生成 Embedding 微调数据...")
    build_triplet_dataset(num_samples=500)

    print("\n生成 RAG LLM 训练数据...")
    build_rag_training_data(num_samples=500)

    print("\n完成!")
