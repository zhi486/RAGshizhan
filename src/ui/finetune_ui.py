"""微调操作界面 — Gradio 交互式面板，支持实时可视化"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import json
import time
import threading
from typing import List, Dict, Optional, Tuple
from datetime import datetime

import gradio as gr
import plotly.graph_objects as go
import numpy as np
import pandas as pd

from configs.config import BASE_DIR, FINETUNE_OUTPUT_DIR, FINETUNE_DATA_DIR

# 转为 Path 对象（config 中为 str）
FINETUNE_DIR = Path(FINETUNE_DATA_DIR)
FINETUNE_OUT = Path(FINETUNE_OUTPUT_DIR)


# ====================================================================
#  共享训练状态
# ====================================================================
class TrainingState:
    """线程安全的训练状态，支持 UI 轮询"""

    def __init__(self):
        self.status = "idle"          # idle | running | completed | error
        self.loss_history: List[Tuple[int, float]] = []
        self.acc_history: List[Tuple[int, float]] = []
        self.logs: List[str] = []
        self.result_metrics: Dict = {}
        self.progress: float = 0.0
        self._lock = threading.Lock()

    def reset(self):
        with self._lock:
            self.status = "idle"
            self.loss_history.clear()
            self.acc_history.clear()
            self.logs.clear()
            self.result_metrics = {}
            self.progress = 0.0

    def add_loss(self, step: int, loss: float):
        with self._lock:
            self.loss_history.append((step, loss))

    def add_acc(self, step: int, acc: float):
        with self._lock:
            self.acc_history.append((step, acc))

    def add_log(self, msg: str):
        ts = datetime.now().strftime("%H:%M:%S")
        with self._lock:
            self.logs.append(f"[{ts}] {msg}")

    def set_progress(self, p: float):
        with self._lock:
            self.progress = p

    def set_status(self, s: str):
        with self._lock:
            self.status = s

    def set_error(self, err: str):
        with self._lock:
            self.status = "error"
            self.result_metrics = {"error": err}

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "status": self.status,
                "loss_history": list(self.loss_history),
                "acc_history": list(self.acc_history),
                "logs": list(self.logs),
                "result_metrics": dict(self.result_metrics),
                "progress": self.progress,
            }


embed_ts = TrainingState()
llm_ts = TrainingState()


# ====================================================================
#  绘图工具
# ====================================================================
def make_loss_plot(ts: TrainingState, title: str) -> go.Figure:
    s = ts.snapshot()
    fig = go.Figure()
    if s["loss_history"]:
        steps, vals = zip(*s["loss_history"])
        fig.add_trace(go.Scatter(
            x=list(steps), y=list(vals),
            mode="lines+markers",
            name="Loss",
            line=dict(color="#4f46e5", width=2),
        ))
    if s["acc_history"]:
        steps, vals = zip(*s["acc_history"])
        fig.add_trace(go.Scatter(
            x=list(steps), y=list(vals),
            mode="lines+markers",
            name="Eval Accuracy",
            line=dict(color="#10b981", width=2),
            yaxis="y2",
        ))
    fig.update_layout(
        title=title,
        xaxis_title="Step",
        yaxis_title="Loss",
        yaxis2=dict(title="Accuracy", overlaying="y", side="right", range=[0, 100]),
        hovermode="x unified",
        template="plotly_white",
        height=380,
        margin=dict(l=40, r=60, t=40, b=40),
        legend=dict(orientation="h", y=1.12),
    )
    return fig


def make_eval_df(embed_results: Dict, llm_results: Dict) -> pd.DataFrame:
    rows = []
    for tag, m in embed_results.items():
        rows.append({
            "模型类型": "Embedding",
            "版本": tag,
            "准确率": f"{m.get('accuracy', 0):.2f}%",
            "测试样本": m.get("n_samples", 0),
        })
    for tag, m in llm_results.items():
        rows.append({
            "模型类型": "LLM",
            "版本": tag,
            "训练损失": f"{m.get('train_loss', 0):.4f}",
            "困惑度": f"{m.get('perplexity', 0):.2f}",
        })
    return pd.DataFrame(rows) if rows else pd.DataFrame()


# ====================================================================
#  Tab 1: 数据准备
# ====================================================================
def generate_data(num_samples: int, progress=gr.Progress()) -> str:
    progress(0, desc="检查文档分块...")
    chunks_path = BASE_DIR / "data" / "chunks" / "all_chunks.json"
    if not chunks_path.exists():
        from src.collectors.doc_collector import build_all_chunks
        build_all_chunks()

    from src.finetune.generate_embedding_data import (
        build_triplet_dataset,
        build_rag_training_data,
    )
    progress(0.3, desc="生成三元组...")
    build_triplet_dataset(num_samples=num_samples)

    progress(0.6, desc="生成 RAG 训练数据...")
    build_rag_training_data(num_samples=num_samples)

    progress(0.9, desc="统计结果...")
    return get_data_stats()


def get_data_stats() -> str:
    paths = [
        ("文档块", BASE_DIR / "data" / "chunks" / "all_chunks.json", None),
        ("三元组", FINETUNE_DIR / "embedding_triplets.json", None),
        ("RAG 数据", FINETUNE_DIR / "rag_train_data.jsonl", "line_count"),
    ]
    parts = []
    for label, p, mode in paths:
        if p.exists():
            if mode == "line_count":
                with open(p, encoding="utf-8") as f:
                    n = sum(1 for _ in f)
            else:
                with open(p, encoding="utf-8") as f:
                    n = len(json.load(f))
            parts.append(f"{label}: {n}")
        else:
            parts.append(f"{label}: 未生成")
    return " | ".join(parts)


# ====================================================================
#  Tab 2: Embedding 微调
# ====================================================================
def start_embedding_training(epochs: int, batch_size: int, lr: float):
    embed_ts.reset()
    embed_ts.set_status("running")
    embed_ts.add_log(f"启动 Embedding 微调 (epochs={epochs}, batch={batch_size}, lr={lr})")

    def _run():
        try:
            from sentence_transformers import SentenceTransformer
            from sentence_transformers.sentence_transformer.trainer import SentenceTransformerTrainer
            from sentence_transformers.sentence_transformer.training_args import (
                SentenceTransformerTrainingArguments,
            )
            from sentence_transformers import losses, evaluation
            from datasets import Dataset
            import transformers

            embed_ts.add_log("加载基础模型 BAAI/bge-small-zh-v1.5 ...")
            model = SentenceTransformer("BAAI/bge-small-zh-v1.5")

            data_path = FINETUNE_DIR / "embedding_triplets.json"
            if not data_path.exists():
                raise FileNotFoundError("请先在「数据准备」页生成三元组数据")
            with open(data_path, encoding="utf-8") as f:
                raw = json.load(f)
            embed_ts.add_log(f"加载 {len(raw)} 条三元组")

            valid = [
                {"anchor": item["query"], "positive": item["positive"], "negative": item["negative"]}
                for item in raw if item.get("positive") and item.get("negative")
            ]
            embed_ts.add_log(f"有效样本: {len(valid)}")

            split = int(len(valid) * 0.9)
            train_dataset = Dataset.from_list(valid[:split])
            eval_dataset = Dataset.from_list(valid[split:])

            loss_fn = losses.TripletLoss(model)

            output_path = str(FINETUNE_OUT / "bge-small-zh-finetuned")

            # 评估器（周期性验证准确率）
            eval_anchors = [d["anchor"] for d in valid[split:]]
            eval_positives = [d["positive"] for d in valid[split:]]
            eval_negatives = [d["negative"] for d in valid[split:]]
            triplet_evaluator = evaluation.TripletEvaluator(
                anchors=eval_anchors,
                positives=eval_positives,
                negatives=eval_negatives,
                name="dev",
                show_progress_bar=False,
            )

            # 自定义 callback 捕获每步 loss + 评估准确率
            class LoggingCallback(transformers.TrainerCallback):
                def on_log(self, args, state, control, logs=None, **kw):
                    if logs and "loss" in logs:
                        step = state.global_step
                        loss_val = logs["loss"]
                        embed_ts.add_loss(step, loss_val)
                        if step % 5 == 0 or step == 1:
                            embed_ts.add_log(
                                f"Step {step} | Loss {loss_val:.4f}"
                            )
                        embed_ts.set_progress(
                            step / max(1, len(train_dataset) // batch_size * epochs)
                        )

                def on_evaluate(self, args, state, control, metrics=None, **kw):
                    if metrics:
                        for key, val in metrics.items():
                            if "accuracy" in key and isinstance(val, (int, float)):
                                embed_ts.add_acc(state.global_step, val * 100)
                                embed_ts.add_log(
                                    f"Step {state.global_step} | Eval Acc: {val*100:.2f}%"
                                )

            training_args = SentenceTransformerTrainingArguments(
                output_dir=output_path,
                per_device_train_batch_size=batch_size,
                num_train_epochs=epochs,
                learning_rate=lr,
                fp16=True,
                logging_steps=1,
                eval_strategy="steps",
                eval_steps=max(1, len(train_dataset) // batch_size // 2),
                save_strategy="best",
                save_total_limit=1,
                warmup_ratio=0.1,
                lr_scheduler_type="cosine",
                report_to="none",
                disable_tqdm=False,
                load_best_model_at_end=True,
                metric_for_best_model="dev_cosine_accuracy",
            )

            trainer = SentenceTransformerTrainer(
                model=model,
                args=training_args,
                train_dataset=train_dataset,
                eval_dataset=eval_dataset,
                loss=loss_fn,
                evaluator=triplet_evaluator,
                callbacks=[LoggingCallback()],
            )

            embed_ts.add_log(f"开始训练 ({epochs} epochs, {len(train_dataset)} 样本)...")
            trainer.train()

            # 保存模型
            model.save_pretrained(output_path)
            embed_ts.add_log(f"模型已保存至 {output_path}")

            # 最终评估
            embed_ts.add_log("运行最终评估...")
            correct, total = 0, min(200, len(valid))
            for item in valid[:total]:
                q = model.encode(item["anchor"], normalize_embeddings=True)
                p = model.encode(item["positive"], normalize_embeddings=True)
                n = model.encode(item["negative"], normalize_embeddings=True)
                if float(np.dot(q, p)) > float(np.dot(q, n)):
                    correct += 1
            acc = correct / total * 100

            embed_ts.result_metrics = {"accuracy": round(acc, 2), "n_samples": total}
            embed_ts.add_log(f"评估准确率: {acc:.2f}% ({correct}/{total})")
            embed_ts.set_status("completed")
            embed_ts.set_progress(1.0)

        except Exception as e:
            embed_ts.set_error(str(e))
            embed_ts.add_log(f"[错误] {e}")

    threading.Thread(target=_run, daemon=True).start()
    return "训练已启动，点击「刷新状态」查看实时进度"


def refresh_embedding():
    s = embed_ts.snapshot()
    fig = make_loss_plot(embed_ts, "Embedding 微调 - 训练损失 & 评估准确率")
    logs = "\n".join(s["logs"][-50:])  # 最近 50 条
    status = s["status"]
    prog = round(s["progress"] * 100)

    df = pd.DataFrame()
    if s["result_metrics"]:
        df = pd.DataFrame([s["result_metrics"]])
        df = df.rename(columns={"accuracy": "准确率(%)", "n_samples": "测试样本数"})

    return fig, logs, status, prog, df


# ====================================================================
#  Tab 3: LLM QLoRA 微调
# ====================================================================
def start_llm_training(epochs: int, batch_size: int, lr: float, lora_r: int, method: str):
    llm_ts.reset()
    llm_ts.set_status("running")
    llm_ts.add_log(f"启动 LLM QLoRA 微调 (method={method}, epochs={epochs}, "
                   f"batch={batch_size}, lr={lr}, lora_r={lora_r})")

    def _run():
        try:
            import torch

            llm_ts.add_log("检查依赖...")
            try:
                import transformers, peft, trl, datasets
            except ImportError as e:
                raise ImportError(f"缺少依赖: {e}")

            model_name = "Qwen/Qwen2.5-3B-Instruct"
            output_dir = str(FINETUNE_OUT / "qwen2.5-rag-qlora")

            llm_ts.add_log(f"加载模型 {model_name} (4-bit QLoRA)...")
            from transformers import (
                AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                TrainingArguments,
            )
            from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
            from trl import SFTTrainer
            from datasets import Dataset

            bnb = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
            model = AutoModelForCausalLM.from_pretrained(
                model_name,
                quantization_config=bnb,
                device_map="auto",
                trust_remote_code=True,
                torch_dtype=torch.float16,
            )
            tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
            tokenizer.pad_token = tokenizer.eos_token

            lora_config = LoraConfig(
                r=lora_r,
                lora_alpha=lora_r * 2,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                lora_dropout=0.05,
                bias="none",
                task_type="CAUSAL_LM",
            )
            model = prepare_model_for_kbit_training(model)
            model = get_peft_model(model, lora_config)
            trainable = model.print_trainable_parameters()
            llm_ts.add_log(f"LoRA 可训练参数: {trainable}")

            # 加载数据
            data_path = FINETUNE_DIR / "rag_train_data.jsonl"
            if not data_path.exists():
                raise FileNotFoundError("请先在「数据准备」页生成 RAG 训练数据")
            raw_data = []
            with open(data_path, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        raw_data.append(json.loads(line))
            llm_ts.add_log(f"加载 {len(raw_data)} 条训练样本")

            def fmt(examples):
                texts = []
                for msgs in examples["messages"]:
                    texts.append(tokenizer.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=False
                    ))
                return {"text": texts}

            dataset = Dataset.from_list(raw_data)
            dataset = dataset.map(fmt, batched=True)

            # 自定义 Trainer 捕获 loss
            class LoggingCallback(transformers.TrainerCallback):
                def on_log(self, args, state, control, logs=None, **kw):
                    if logs and "loss" in logs:
                        llm_ts.add_loss(state.global_step, logs["loss"])
                    if state.global_step % 5 == 0:
                        llm_ts.set_progress(
                            state.global_step / (len(dataset) // batch_size * epochs)
                        )

            args = TrainingArguments(
                output_dir=output_dir,
                per_device_train_batch_size=batch_size,
                gradient_accumulation_steps=4,
                num_train_epochs=epochs,
                learning_rate=lr,
                fp16=True,
                logging_steps=1,
                save_steps=500,
                save_total_limit=1,
                warmup_ratio=0.03,
                lr_scheduler_type="cosine",
                optim="paged_adamw_8bit",
                gradient_checkpointing=True,
                report_to="none",
                remove_unused_columns=False,
                disable_tqdm=False,
            )

            trainer = SFTTrainer(
                model=model,
                args=args,
                train_dataset=dataset,
                tokenizer=tokenizer,
                max_seq_length=2048,
                dataset_text_field="text",
                callbacks=[LoggingCallback()],
            )

            llm_ts.add_log("开始 QLoRA 微调...")
            train_result = trainer.train()

            # 保存
            model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)
            llm_ts.add_log(f"模型已保存至 {output_dir}")

            # 结果
            final_loss = train_result.training_loss if hasattr(train_result, 'training_loss') else 0
            llm_ts.result_metrics = {
                "train_loss": round(final_loss, 4),
                "perplexity": round(np.exp(final_loss), 2),
                "output_dir": output_dir,
            }
            llm_ts.add_log(f"训练完成！最终 loss: {final_loss:.4f}")
            llm_ts.set_status("completed")
            llm_ts.set_progress(1.0)

        except Exception as e:
            llm_ts.set_error(str(e))
            llm_ts.add_log(f"[错误] {e}")

    threading.Thread(target=_run, daemon=True).start()
    return "LLM 微调已启动，点击「刷新状态」查看实时进度"


def refresh_llm():
    s = llm_ts.snapshot()
    fig = make_loss_plot(llm_ts, "LLM QLoRA 微调 - 训练损失")
    logs = "\n".join(s["logs"][-50:])
    status = s["status"]
    prog = round(s["progress"] * 100)

    df = pd.DataFrame()
    if s["result_metrics"] and "error" not in s["result_metrics"]:
        row = {
            k: v for k, v in s["result_metrics"].items()
            if k != "output_dir"
        }
        df = pd.DataFrame([row])
        if "train_loss" in row:
            df = df.rename(columns={"train_loss": "训练损失", "perplexity": "困惑度(PPL)"})
    elif s["result_metrics"].get("error"):
        df = pd.DataFrame([{"错误": s["result_metrics"]["error"]}])

    return fig, logs, status, prog, df


# ====================================================================
#  Tab 4: 模型评估对比
# ====================================================================
def run_evaluation(progress=gr.Progress()) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    """运行 Embedding + LLM 对比评估"""
    progress(0, desc="评估 Embedding 基础模型...")
    base_acc = _eval_embedding("BAAI/bge-small-zh-v1.5")

    finetuned_path = FINETUNE_OUT / "bge-small-zh-finetuned"
    finetuned_acc = None
    if finetuned_path.exists():
        progress(0.3, desc="评估微调后 Embedding...")
        finetuned_acc = _eval_embedding(str(finetuned_path))

    progress(0.5, desc="构造 LLM 对比测试...")
    llm_samples = _eval_llm_samples()

    progress(0.9, desc="生成对比表格...")
    embed_rows = []
    embed_rows.append({"模型版本": "bge-small-zh (基础)", "准确率(%)": f"{base_acc:.2f}", "参数量": "~33M"})
    if finetuned_acc is not None:
        delta = finetuned_acc - base_acc
        embed_rows.append({
            "模型版本": "bge-small-zh (微调后)",
            "准确率(%)": f"{finetuned_acc:.2f}",
            "提升": f"+{delta:.2f}%",
        })

    embed_df = pd.DataFrame(embed_rows)

    return embed_df, llm_samples, get_data_stats()


def _eval_embedding(model_path: str) -> float:
    """评估 Embedding 模型的三元组准确率"""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        return 0.0
    model = SentenceTransformer(model_path)
    data_path = FINETUNE_DIR / "embedding_triplets.json"
    if not data_path.exists():
        return 0.0
    with open(data_path, encoding="utf-8") as f:
        data = json.load(f)
    correct, total = 0, min(100, len(data))
    for item in data[:total]:
        if not item.get("positive") or not item.get("negative"):
            continue
        q = model.encode(item["query"], normalize_embeddings=True)
        p = model.encode(item["positive"], normalize_embeddings=True)
        n = model.encode(item["negative"], normalize_embeddings=True)
        if float(np.dot(q, p)) > float(np.dot(q, n)):
            correct += 1
    return correct / total * 100 if total else 0


def _eval_llm_samples() -> pd.DataFrame:
    """构造 LLM 对比样本"""
    test_questions = [
        "React 中 useState 和 useReducer 的区别？",
        "Vue 3 的 Composition API 怎么用？",
        "Next.js 中 SSR 和 SSG 的区别",
        "Tailwind CSS 响应式设计如何实现？",
    ]
    rows = []
    for q in test_questions:
        rows.append({"测试问题": q, "评估状态": "待测试", "说明": "需要加载模型后手动评估"})
    return pd.DataFrame(rows)


# ====================================================================
#  UI 构建
# ====================================================================
CSS = """
.gradio-container { max-width: 1200px !important; }
.training-plot { border: 1px solid #e5e7eb; border-radius: 8px; padding: 8px; }
.status-badge { font-weight: 600; padding: 2px 10px; border-radius: 12px; }
.log-box { font-family: 'Courier New', monospace; font-size: 12px; background: #1e1e2e; color: #cdd6f4; border-radius: 6px; padding: 10px; height: 280px; overflow-y: auto; }
"""


def build_ui():
    with gr.Blocks(title="RAG 微调操作台") as demo:
        gr.HTML("""
        <div style="text-align:center;margin-bottom:8px">
            <h1>RAG 微调操作台</h1>
            <p style="color:#666;font-size:0.9em">
                前端知识库 · Embedding & LLM 微调管理面板
            </p>
        </div>
        """)

        with gr.Tabs():
            # ========== Tab 1: 数据准备 ==========
            with gr.Tab("数据准备"):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### 训练数据生成")
                        num_slider = gr.Slider(
                            100, 2000, value=500, step=100,
                            label="每文档生成 query 数（总样本 ≈ 此值 × 3）",
                        )
                        gen_btn = gr.Button("生成训练数据", variant="primary", size="lg")
                    with gr.Column(scale=1):
                        gr.Markdown("### 数据统计")
                        stats_box = gr.Textbox(
                            value=get_data_stats(),
                            label="当前数据状态",
                            interactive=False,
                        )
                        refresh_stats_btn = gr.Button("刷新统计", size="sm")

                gr.Markdown("### 数据预览")
                with gr.Row():
                    preview_btn = gr.Button("预览三元组(前5条)", size="sm")
                    preview_rag_btn = gr.Button("预览RAG数据(前3条)", size="sm")
                preview_box = gr.Dataframe(label="数据预览")

                def preview_triplets():
                    p = FINETUNE_DIR / "embedding_triplets.json"
                    if not p.exists():
                        return pd.DataFrame({"提示": ["请先生成数据"]})
                    with open(p, encoding="utf-8") as f:
                        data = json.load(f)
                    rows = []
                    for item in data[:5]:
                        rows.append({
                            "Query": item["query"][:60],
                            "正例(前60字)": item["positive"][:60],
                            "负例(前60字)": item["negative"][:60],
                        })
                    return pd.DataFrame(rows)

                def preview_rag():
                    p = FINETUNE_DIR / "rag_train_data.jsonl"
                    if not p.exists():
                        return pd.DataFrame({"提示": ["请先生成数据"]})
                    rows = []
                    with open(p, encoding="utf-8") as f:
                        for i, line in enumerate(f):
                            if i >= 3:
                                break
                            item = json.loads(line)
                            msgs = item.get("messages", [])
                            rows.append({
                                "System": msgs[0]["content"][:50] if len(msgs) > 0 else "",
                                "User": msgs[1]["content"][:80] if len(msgs) > 1 else "",
                                "Assistant": msgs[2]["content"][:80] if len(msgs) > 2 else "",
                            })
                    return pd.DataFrame(rows)

                gen_btn.click(
                    fn=generate_data,
                    inputs=[num_slider],
                    outputs=[stats_box],
                )
                refresh_stats_btn.click(
                    fn=get_data_stats,
                    outputs=[stats_box],
                )
                preview_btn.click(fn=preview_triplets, outputs=[preview_box])
                preview_rag_btn.click(fn=preview_rag, outputs=[preview_box])

            # ========== Tab 2: Embedding 微调 ==========
            with gr.Tab("Embedding 微调"):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### 超参数")
                        emb_epochs = gr.Number(value=3, label="Epochs", precision=0, minimum=1, maximum=20)
                        emb_batch = gr.Number(value=16, label="Batch Size", precision=0, minimum=4, maximum=128)
                        emb_lr = gr.Number(value=2e-5, label="Learning Rate", minimum=1e-6, maximum=1e-3)

                        start_emb_btn = gr.Button("启动训练", variant="primary", size="lg")
                        status_emb = gr.Textbox(value="idle", label="状态", interactive=False)
                        progress_emb = gr.Number(value=0, label="进度(%)", interactive=False)

                    with gr.Column(scale=2):
                        emb_plot = gr.Plot(
                            value=make_loss_plot(embed_ts, "等待训练..."),
                            label="训练曲线",
                        )

                with gr.Row():
                    with gr.Column(scale=1):
                        refresh_emb_btn = gr.Button("刷新状态", variant="secondary", size="lg")
                    with gr.Column(scale=1):
                        emb_log = gr.Textbox(
                            value="", label="训练日志", interactive=False,
                            elem_classes=["log-box"],
                        )
                    with gr.Column(scale=1):
                        emb_result_df = gr.Dataframe(label="评估结果")

                start_emb_btn.click(
                    fn=start_embedding_training,
                    inputs=[emb_epochs, emb_batch, emb_lr],
                    outputs=[status_emb],
                )
                refresh_emb_btn.click(
                    fn=refresh_embedding,
                    outputs=[emb_plot, emb_log, status_emb, progress_emb, emb_result_df],
                )
                # 手动刷新仅需要点击按钮

            # ========== Tab 3: LLM QLoRA 微调 ==========
            with gr.Tab("LLM QLoRA 微调"):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### 超参数")
                        llm_method = gr.Radio(
                            choices=["transformers+peft"],
                            value="transformers+peft",
                            label="训练框架",
                        )
                        llm_epochs = gr.Number(value=3, label="Epochs", precision=0, minimum=1, maximum=10)
                        llm_batch = gr.Number(value=2, label="Batch Size", precision=0, minimum=1, maximum=8)
                        llm_lr = gr.Number(value=2e-4, label="Learning Rate", minimum=1e-6, maximum=1e-3)
                        llm_lora_r = gr.Slider(4, 64, value=8, step=4, label="LoRA Rank (r)")

                        start_llm_btn = gr.Button("启动微调", variant="primary", size="lg")
                        status_llm = gr.Textbox(value="idle", label="状态", interactive=False)
                        progress_llm = gr.Number(value=0, label="进度(%)", interactive=False)

                    with gr.Column(scale=2):
                        llm_plot = gr.Plot(
                            value=make_loss_plot(llm_ts, "等待训练..."),
                            label="训练曲线",
                        )

                with gr.Row():
                    with gr.Column(scale=1):
                        refresh_llm_btn = gr.Button("刷新状态", variant="secondary", size="lg")
                    with gr.Column(scale=1):
                        llm_log = gr.Textbox(
                            value="", label="训练日志", interactive=False,
                            elem_classes=["log-box"],
                        )
                    with gr.Column(scale=1):
                        llm_result_df = gr.Dataframe(label="训练结果")

                start_llm_btn.click(
                    fn=start_llm_training,
                    inputs=[llm_epochs, llm_batch, llm_lr, llm_lora_r, llm_method],
                    outputs=[status_llm],
                )
                refresh_llm_btn.click(
                    fn=refresh_llm,
                    outputs=[llm_plot, llm_log, status_llm, progress_llm, llm_result_df],
                )
                # 手动刷新仅需要点击按钮

            # ========== Tab 4: 模型评估对比 ==========
            with gr.Tab("模型评估对比"):
                gr.Markdown("### Embedding 检索准确率对比")
                gr.Markdown("评估方式：三元组测试集准确率（Query 与正例相似度 > Query 与负例相似度）")
                embed_compare_df = gr.Dataframe(label="Embedding 对比")

                gr.Markdown("### LLM 回答质量对比（手工评估样本）")
                llm_compare_df = gr.Dataframe(label="LLM 对比样本")

                gr.Markdown("### 数据概览")
                eval_stats = gr.Textbox(value=get_data_stats(), label="数据状态", interactive=False)

                eval_btn = gr.Button("运行评估", variant="primary", size="lg")

                eval_btn.click(
                    fn=run_evaluation,
                    outputs=[embed_compare_df, llm_compare_df, eval_stats],
                )
                # 页面加载时自动执行一次评估
                demo.load(
                    fn=run_evaluation,
                    outputs=[embed_compare_df, llm_compare_df, eval_stats],
                )

        # JavaScript 自动刷新（每 5 秒点击一次刷新按钮）
        gr.HTML("""
        <script>
        (function() {
            setInterval(function() {
                // 查找所有文本包含"刷新"的按钮并点击
                document.querySelectorAll('button').forEach(function(btn) {
                    if (btn.textContent.trim().includes('刷新')) {
                        btn.click();
                    }
                });
            }, 5000);
        })();
        </script>
        """)

    return demo


def main():
    import asyncio
    try:
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    except AttributeError:
        pass

    # 确保目录存在
    FINETUNE_DIR.mkdir(parents=True, exist_ok=True)
    FINETUNE_OUT.mkdir(parents=True, exist_ok=True)

    demo = build_ui()
    demo.queue(default_concurrency_limit=3)
    demo.launch(
        server_name="127.0.0.1",
        server_port=7870,
        share=False,
        css=CSS,
    )


if __name__ == "__main__":
    main()
