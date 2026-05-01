"""LLM 模块：使用 transformers + AWQ/4-bit 加载 Qwen2.5-7B"""
from typing import List, Dict, Optional, Generator
from pathlib import Path

import torch

from configs.config import LLM_MODEL_NAME, LLM_MAX_TOKENS, LLM_TEMPERATURE, BASE_DIR


class QwenLLM:
    """Qwen2.5-7B-Instruct 推理封装（支持 AWQ / bitsandbytes 4-bit）"""

    def __init__(self, model_name: str = None):
        self.model_name = model_name or LLM_MODEL_NAME
        self.model = None
        self.tokenizer = None

    def load(self):
        """延迟加载模型（bitsandbytes 4-bit 量化）"""
        if self.model is not None:
            return

        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
        )

        print(f"[LLM] 加载模型: {self.model_name} (4-bit)...")

        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            quantization_config=quant_config,
            device_map="auto",
            trust_remote_code=True,
            torch_dtype=torch.float16,
            attn_implementation="sdpa",
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, trust_remote_code=True,
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        print(f"[LLM] 模型加载完成！设备: {self.model.device}")

    def generate(self, messages: List[Dict], max_tokens: int = LLM_MAX_TOKENS,
                 temperature: float = LLM_TEMPERATURE) -> str:
        """生成回答（非流式，直接返回完整文本）"""
        self.load()

        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature,
                do_sample=temperature > 0,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        return self.tokenizer.decode(
            outputs[0][inputs.input_ids.shape[1]:],
            skip_special_tokens=True,
        ).strip()

    def generate_stream(self, messages: List[Dict], max_tokens: int = LLM_MAX_TOKENS,
                        temperature: float = LLM_TEMPERATURE):
        """生成回答（流式，逐个 token 产出）"""
        self.load()

        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)

        from threading import Thread
        from transformers import TextIteratorStreamer

        streamer = TextIteratorStreamer(
            self.tokenizer, skip_prompt=True, skip_special_tokens=True
        )
        generation_kwargs = dict(
            input_ids=inputs.input_ids,
            attention_mask=inputs.attention_mask,
            max_new_tokens=max_tokens,
            temperature=temperature,
            do_sample=temperature > 0,
            pad_token_id=self.tokenizer.pad_token_id,
            streamer=streamer,
        )
        thread = Thread(target=self.model.generate, kwargs=generation_kwargs)
        thread.start()

        for token in streamer:
            yield token

    def chat(self, prompt: str, system_prompt: str = None) -> str:
        """简化聊天接口（非流式）"""
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        return self.generate(messages)

    def chat_stream(self, prompt: str, system_prompt: str = None):
        """简化聊天接口（流式）"""
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        yield from self.generate_stream(messages)

    def unload(self):
        """释放 GPU 显存"""
        if self.model is not None:
            import gc
            import torch
            del self.model
            del self.tokenizer
            self.model = None
            self.tokenizer = None
            gc.collect()
            torch.cuda.empty_cache()
            print("[LLM] 模型已卸载，显存已释放")

    @property
    def is_loaded(self) -> bool:
        return self.model is not None


def build_rag_prompt(query: str, context_chunks: List[Dict]) -> str:
    """构建 RAG 生成提示词"""
    context_parts = []
    for i, c in enumerate(context_chunks):
        context_parts.append(
            f"[{i+1}] (来源: {c['chunk'].get('source', 'unknown')})\n"
            f"{c['chunk']['text'][:400]}"
        )
    context_str = "\n\n---\n\n".join(context_parts)

    prompt = f"""你是一个前端开发专家，请根据文档片段简洁回答问题。

文档片段：
{context_str}

问题：{query}

要求：简洁回答（2-3句话），末尾标注来源 [1][2]，用中文。"""
    return prompt


def build_agent_system_prompt() -> str:
    """Agent 系统提示词"""
    return """你是一个前端开发智能助手，拥有以下能力：
1. 知识库搜索 — 查询本地前端知识库
2. 联网搜索 — 获取最新信息

工作流程：
- 如果需要查资料，先查询知识库
- 如果知识库信息不足，进行联网搜索
- 根据收集的信息给出完整回答
- 始终标注信息来源

你可以使用的工具：
- search_knowledge_base(query): 查询本地前端知识库
- web_search(query): 搜索最新的前端信息

请用中文回答。"""
