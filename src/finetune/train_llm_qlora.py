"""LLM QLoRA 微调脚本：使用 Unsloth 或 transformers + peft"""
import json
import sys
from pathlib import Path
from typing import List, Dict

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from configs.config import BASE_DIR, FINETUNE_DATA_DIR, FINETUNE_OUTPUT_DIR


def check_dependencies():
    """检查微调依赖"""
    try:
        import torch
        import transformers
        import peft
        import trl
        import datasets
        print(f"[检查] PyTorch: {torch.__version__}, CUDA: {torch.cuda.is_available()}")
        print(f"[检查] Transformers: {transformers.__version__}")
        print(f"[检查] PEFT: {peft.__version__}")
        print(f"[检查] TRL: {trl.__version__}")
        return True
    except ImportError as e:
        print(f"[错误] 缺少依赖: {e}")
        print("[修复] pip install -r require_finetune.txt")
        return False


def load_training_data(path: str = None) -> List[Dict]:
    """加载 RAG 训练数据"""
    if path is None:
        path = str(Path(FINETUNE_DATA_DIR) / "rag_train_data.jsonl")
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    print(f"[数据] 加载了 {len(data)} 条训练样本")
    return data


def train_with_transformers(callbacks=None):
    """使用 transformers + PEFT + TRL 进行 QLoRA 训练"""
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
    )
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from trl import SFTTrainer, SFTConfig
    from datasets import Dataset

    model_name = "Qwen/Qwen2.5-3B-Instruct"

    # ===== 量化配置 =====
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    print(f"[训练] 加载模型: {model_name} (4-bit QLoRA)...")

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.float16,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    # ===== LoRA 配置 =====
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # ===== 准备数据集 =====
    data = load_training_data()

    def format_chat(examples):
        """将 messages 格式化为模型输入"""
        texts = []
        for msgs in examples["messages"]:
            text = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False
            )
            texts.append(text)
        return {"text": texts}

    dataset = Dataset.from_list(data)
    dataset = dataset.map(format_chat, batched=True)

    # ===== 训练参数 =====
    output_dir = str(Path(FINETUNE_OUTPUT_DIR) / "qwen2.5-rag-qlora")
    training_args = SFTConfig(
        output_dir=output_dir,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=2,
        num_train_epochs=3,
        learning_rate=2e-4,
        fp16=False,
        bf16=False,
        logging_steps=10,
        save_steps=100,
        save_total_limit=2,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        report_to="tensorboard",
        remove_unused_columns=False,
        max_grad_norm=0.3,
        dataset_text_field="text",
        max_length=1024,
    )

    # ===== 启动训练 =====
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        processing_class=tokenizer,
        callbacks=callbacks,
    )

    print("[训练] 开始 QLoRA 微调...")
    trainer.train()

    # ===== 保存模型 =====
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"[训练] 完成！模型已保存至 {output_dir}")

    return model, tokenizer


def train_with_unsloth():
    """使用 unsloth 进行加速微调（推荐）"""
    try:
        from unsloth import FastLanguageModel
        import torch
    except ImportError:
        print("[错误] unsloth 未安装")
        print("[修复] pip install unsloth")
        return None

    model_name = "unsloth/Qwen2.5-7B-Instruct-bnb-4bit"

    print(f"[训练] 使用 Unsloth 加载: {model_name}")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=2048,
        dtype=torch.float16,
        load_in_4bit=True,
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=8,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=16,
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    print(f"[训练] 可训练参数: {model.print_trainable_parameters()}")

    # 加载数据
    data = load_training_data()

    from trl import SFTTrainer
    from transformers import TrainingArguments
    from datasets import Dataset

    def format_func(examples):
        texts = []
        for msgs in examples["messages"]:
            text = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False
            )
            texts.append(text)
        return {"text": texts}

    dataset = Dataset.from_list(data)
    dataset = dataset.map(format_func, batched=True)

    output_dir = str(Path(FINETUNE_OUTPUT_DIR) / "qwen2.5-rag-unsloth")
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=2048,
        args=TrainingArguments(
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            warmup_steps=10,
            num_train_epochs=3,
            learning_rate=2e-4,
            fp16=not torch.cuda.is_bf16_supported(),
            bf16=torch.cuda.is_bf16_supported(),
            logging_steps=10,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="cosine",
            seed=42,
            output_dir=output_dir,
            report_to="tensorboard",
            save_steps=100,
            save_total_limit=2,
        ),
    )

    print("[训练] 开始 Unsloth QLoRA 微调...")
    trainer.train()

    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"[训练] 完成！模型已保存至 {output_dir}")

    return model, tokenizer


if __name__ == "__main__":
    print("=" * 50)
    print("  QLoRA 微调 — RAG 专用生成器")
    print("=" * 50)

    if not check_dependencies():
        sys.exit(1)

    # 默认使用 unsloth（更快）
    if "--transformers" in sys.argv:
        train_with_transformers()
    else:
        train_with_unsloth()
