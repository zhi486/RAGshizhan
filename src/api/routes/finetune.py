"""微调管理路由"""
import sys
from pathlib import Path
from typing import Optional
import threading
import json
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from fastapi import APIRouter
from pydantic import BaseModel
from transformers import TrainerCallback

from configs.config import BASE_DIR, FINETUNE_DATA_DIR, FINETUNE_OUTPUT_DIR

router = APIRouter()

# 训练状态
_training_tasks = {}
_task_counter = 0


class _ProgressCallback(TrainerCallback):
    """将训练进度写入 _training_tasks，供前端轮询"""
    def __init__(self, task_id: str):
        self.task_id = task_id

    def on_log(self, args, state, control, logs=None, **kwargs):
        logs = logs or {}
        # 检查是否被取消
        if _training_tasks.get(self.task_id, {}).get("cancel"):
            print(f"[任务 {self.task_id}] 收到取消信号，正在停止...")
            _training_tasks[self.task_id]["status"] = "cancelled"
            _training_tasks[self.task_id]["logs"].append("训练已取消")
            control.should_training_stop = True
            control.should_epoch_stop = True
            control.should_save = False
            return
        if "loss" in logs:
            _training_tasks[self.task_id]["logs"].append(
                f"Epoch {state.epoch:.1f} | Step {state.global_step} | Loss {logs['loss']:.4f}"
            )
            if state.max_steps and state.max_steps > 0:
                _training_tasks[self.task_id]["progress"] = state.global_step / state.max_steps
            else:
                _training_tasks[self.task_id]["progress"] = min(state.epoch / args.num_train_epochs, 1.0)

    def on_epoch_end(self, args, state, control, **kwargs):
        if _training_tasks.get(self.task_id, {}).get("cancel"):
            control.should_training_stop = True
            return
        _training_tasks[self.task_id]["logs"].append(
            f"完成 Epoch {state.epoch:.0f} / {args.num_train_epochs}"
        )


class DataGenerateRequest(BaseModel):
    num_samples: int = 500


class TrainRequest(BaseModel):
    epochs: int = 3
    batch_size: int = 16
    lr: float = 2e-5
    lora_r: int = 8


@router.get("/data/stats")
async def get_data_stats():
    """获取训练数据统计"""
    paths = {
        "chunks": BASE_DIR / "data" / "chunks" / "all_chunks.json",
        "triplets": Path(FINETUNE_DATA_DIR) / "embedding_triplets.json",
        "rag_data": Path(FINETUNE_DATA_DIR) / "rag_train_data.jsonl",
    }

    stats = {}
    for key, p in paths.items():
        if p.exists():
            if key == "rag_data":
                with open(p, encoding="utf-8") as f:
                    stats[key] = sum(1 for _ in f)
            else:
                with open(p, encoding="utf-8") as f:
                    stats[key] = len(json.load(f))
        else:
            stats[key] = 0

    return stats


@router.post("/data/generate")
async def generate_data(req: DataGenerateRequest):
    """生成训练数据"""
    from src.finetune.generate_embedding_data import (
        build_triplet_dataset,
        build_rag_training_data,
    )

    # 确保目录存在
    Path(FINETUNE_DATA_DIR).mkdir(parents=True, exist_ok=True)

    triplets = build_triplet_dataset(num_samples=req.num_samples)
    rag_data = build_rag_training_data(num_samples=req.num_samples)

    return {
        "triplet_count": len(triplets),
        "rag_count": len(rag_data),
    }


@router.post("/train/embedding")
async def train_embedding(req: TrainRequest):
    """启动 Embedding 微调"""
    global _task_counter
    _task_counter += 1
    task_id = f"embed_{_task_counter}"

    _training_tasks[task_id] = {
        "type": "embedding",
        "status": "running",
        "progress": 0,
        "logs": [],
        "result": None,
        "start_time": datetime.now().isoformat(),
    }

    def _run():
        try:
            from src.finetune.train_embedding import train_embedding as do_train
            _training_tasks[task_id]["logs"].append("加载模型...")
            model = do_train(
                num_epochs=req.epochs,
                batch_size=req.batch_size,
                learning_rate=req.lr,
            )
            _training_tasks[task_id]["status"] = "completed"
            _training_tasks[task_id]["progress"] = 1.0
            _training_tasks[task_id]["logs"].append("训练完成")
        except Exception as e:
            _training_tasks[task_id]["status"] = "error"
            _training_tasks[task_id]["logs"].append(f"错误: {e}")

    threading.Thread(target=_run, daemon=True).start()
    return {"task_id": task_id, "status": "started"}


def _unload_rag_llm():
    """释放 RAG 管线占用的 LLM 显存"""
    try:
        from src.api.routes.rag import _pipeline
        if _pipeline is not None and _pipeline.llm is not None:
            _pipeline.llm.unload()
            import gc, torch
            gc.collect()
            torch.cuda.empty_cache()
            print("[显存] RAG LLM 已释放")
    except Exception as e:
        print(f"[显存] 释放 RAG LLM 时出错: {e}")


@router.post("/llm/unload")
async def unload_llm():
    """手动卸载 LLM 释放显存"""
    _unload_rag_llm()
    return {"status": "unloaded"}


@router.post("/llm/reload")
async def reload_llm():
    """手动重新加载 LLM（微调后恢复 RAG 问答）"""
    try:
        from src.api.routes.rag import _pipeline, preload_llm
        if _pipeline is not None:
            _pipeline.llm.load()
        else:
            preload_llm()
        return {"status": "reloaded"}
    except Exception as e:
        return {"status": "error", "message": str(e)}


@router.post("/train/llm")
async def train_llm(req: TrainRequest):
    """启动 LLM QLoRA 微调"""
    global _task_counter
    _task_counter += 1
    task_id = f"llm_{_task_counter}"

    _training_tasks[task_id] = {
        "type": "llm",
        "status": "running",
        "progress": 0,
        "logs": [],
        "result": None,
        "start_time": datetime.now().isoformat(),
    }

    def _run():
        try:
            from src.finetune.train_llm_qlora import train_with_transformers

            # 释放 RAG 管线的 LLM 显存，为训练腾空间
            _training_tasks[task_id]["logs"].append("释放 RAG 模型显存...")
            _unload_rag_llm()

            _training_tasks[task_id]["logs"].append("加载模型 (4-bit QLoRA)...")
            train_with_transformers(callbacks=[_ProgressCallback(task_id)])

            _training_tasks[task_id]["status"] = "completed"
            _training_tasks[task_id]["progress"] = 1.0
            _training_tasks[task_id]["logs"].append("训练完成")
        except Exception as e:
            _training_tasks[task_id]["status"] = "error"
            _training_tasks[task_id]["logs"].append(f"错误: {e}")

    threading.Thread(target=_run, daemon=True).start()
    return {"task_id": task_id, "status": "started"}


@router.get("/status/{task_id}")
async def get_train_status(task_id: str):
    """查询训练任务状态"""
    if task_id not in _training_tasks:
        return {"error": "任务不存在"}
    return _training_tasks[task_id]


@router.get("/tasks")
async def list_tasks():
    """列出所有训练任务"""
    return {"tasks": _training_tasks}


@router.post("/cancel/{task_id}")
async def cancel_task(task_id: str):
    """取消训练任务"""
    if task_id not in _training_tasks:
        return {"error": "任务不存在"}
    task = _training_tasks[task_id]
    if task["status"] not in ("running",):
        return {"error": f"任务状态为 '{task['status']}'，无法取消"}
    task["cancel"] = True
    task["logs"].append("正在取消...")
    return {"status": "cancelling", "task_id": task_id}
