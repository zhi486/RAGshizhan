"""Embedding 模型微调脚本：使用 SentenceTransformers 训练"""
import json
import sys
from pathlib import Path
from typing import List, Dict, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import torch
from datasets import Dataset
from sentence_transformers import (
    SentenceTransformer,
    InputExample,
    losses,
)
from sentence_transformers.sentence_transformer.evaluation import TripletEvaluator
from torch.utils.data import DataLoader

from configs.config import BASE_DIR, EMBEDDING_MODEL, FINETUNE_OUTPUT_DIR


def load_triplet_data(path: str = None) -> List[Dict]:
    """加载三元组数据"""
    if path is None:
        path = str(BASE_DIR / "data" / "finetune_data" / "embedding_triplets.json")
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"训练数据不存在: {path}\n"
            "请先在「数据准备」页签点击「生成数据」，然后再启动 Embedding 微调。"
        )
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def prepare_triplet_examples(data: List[Dict]) -> List[InputExample]:
    """转换为 InputExample"""
    examples = []
    for item in data:
        if item["positive"] and item["negative"]:
            examples.append(InputExample(
                texts=[item["query"], item["positive"], item["negative"]],
            ))
    return examples


def train_embedding(
    model_name: str = EMBEDDING_MODEL,
    output_dir: str = None,
    num_epochs: int = 3,
    batch_size: int = 16,
    learning_rate: float = 2e-5,
):
    """训练/微调 Embedding 模型"""
    if output_dir is None:
        output_dir = str(Path(FINETUNE_OUTPUT_DIR) / "bge-small-zh-finetuned")

    print("[训练] 加载基础模型...")
    model = SentenceTransformer(model_name)

    print("[训练] 准备数据...")
    data = load_triplet_data()
    print(f"[训练] 加载了 {len(data)} 个三元组")

    examples = prepare_triplet_examples(data)
    print(f"[训练] 准备了 {len(examples)} 个训练样本")

    # 分割训练/评估
    split_idx = int(len(examples) * 0.9)
    train_examples = examples[:split_idx]
    eval_examples = examples[split_idx:]

    train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=batch_size)
    train_loss = losses.TripletLoss(model)

    # 评估器
    evaluator = TripletEvaluator.from_input_examples(eval_examples)

    print(f"[训练] 开始训练 (epochs={num_epochs}, batch={batch_size}, lr={learning_rate})")
    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        evaluator=evaluator,
        epochs=num_epochs,
        evaluation_steps=100,
        warmup_steps=int(len(train_dataloader) * 0.1),
        output_path=output_dir,
        save_best_model=True,
        optimizer_params={"lr": learning_rate},
        show_progress_bar=True,
    )

    print(f"[训练] 完成！模型已保存至 {output_dir}")
    return model


def evaluate_model(model_path: str, test_data: List[Dict] = None):
    """评估微调后的模型"""
    model = SentenceTransformer(model_path)

    if test_data is None:
        data = load_triplet_data()
        test_data = data[:100]

    correct = 0
    for item in test_data:
        query_emb = model.encode(item["query"], normalize_embeddings=True)
        pos_emb = model.encode(item["positive"], normalize_embeddings=True)
        neg_emb = model.encode(item["negative"], normalize_embeddings=True)

        pos_score = torch.dot(
            torch.tensor(query_emb), torch.tensor(pos_emb)
        ).item()
        neg_score = torch.dot(
            torch.tensor(query_emb), torch.tensor(neg_emb)
        ).item()

        if pos_score > neg_score:
            correct += 1

    accuracy = correct / len(test_data) * 100
    print(f"[评估] 准确率: {accuracy:.2f}% ({correct}/{len(test_data)})")
    return accuracy


if __name__ == "__main__":
    print("=" * 50)
    print("  Embedding 模型微调")
    print("=" * 50)

    if "--evaluate" in sys.argv:
        model_path = sys.argv[sys.argv.index("--evaluate") + 1]
        evaluate_model(model_path)
    else:
        train_embedding()
