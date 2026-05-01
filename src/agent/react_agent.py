"""Agent 模块：ReAct 模式，集成知识库搜索 + 联网搜索"""
import json
import re
from typing import List, Dict, Optional

from src.llm.qwen_llm import QwenLLM, build_agent_system_prompt
from src.retrieval.hybrid_retriever import HybridRetriever
from configs.config import AGENT_MAX_STEPS


class ToolResult:
    def __init__(self, content: str, tool_name: str):
        self.content = content
        self.tool_name = tool_name


class ReActAgent:
    """ReAct 模式 Agent"""

    def __init__(self, retriever: HybridRetriever):
        self.llm = QwenLLM()
        self.retriever = retriever
        self.tools = {
            "search_knowledge_base": self._search_kb,
            "web_search": self._web_search,
        }
        self.tool_descriptions = [
            {
                "name": "search_knowledge_base",
                "description": "查询本地前端知识库",
                "parameters": {"query": "搜索关键词（字符串）"},
            },
            {
                "name": "web_search",
                "description": "联网搜索最新前端信息",
                "parameters": {"query": "搜索关键词（字符串）"},
            },
        ]

    def _search_kb(self, query: str) -> str:
        """知识库搜索"""
        results = self.retriever.retrieve(query, top_k=3)
        if not results:
            return "知识库中未找到相关信息。"
        lines = []
        for i, r in enumerate(results, 1):
            source = r["chunk"].get("source", "unknown")
            text = r["chunk"]["text"][:500]
            lines.append(f"[{i}] 来源: {source}\n{text}")
        return "\n\n".join(lines)

    def _web_search(self, query: str) -> str:
        """联网搜索（简化实现）"""
        try:
            import requests
            resp = requests.get(
                "https://api.duckduckgo.com",
                params={"q": query, "format": "json"},
                timeout=10,
            )
            data = resp.json()
            if "AbstractText" in data and data["AbstractText"]:
                return data["AbstractText"][:1000]
            return f"未找到 '{query}' 的在线结果。"
        except Exception as e:
            return f"联网搜索失败: {e}"

    def run(self, user_query: str) -> str:
        """执行 Agent 循环"""
        self.llm.load()

        messages = [
            {"role": "system", "content": build_agent_system_prompt()},
            {"role": "user", "content": user_query},
        ]

        max_steps = AGENT_MAX_STEPS
        step = 0
        final_answer = ""

        while step < max_steps:
            step += 1
            response = self.llm.generate(messages)

            # 检查是否调用了工具
            tool_call = self._parse_tool_call(response)
            if not tool_call:
                final_answer = response
                break

            tool_name, tool_args = tool_call
            messages.append({"role": "assistant", "content": response})

            if tool_name in self.tools:
                try:
                    args = json.loads(tool_args) if isinstance(tool_args, str) else tool_args
                    query = args.get("query", str(tool_args))
                    result = self.tools[tool_name](query)
                except Exception as e:
                    result = f"工具执行错误: {e}"

                messages.append({
                    "role": "tool",
                    "content": f"工具 [{tool_name}] 返回:\n{result}",
                })
            else:
                messages.append({
                    "role": "tool",
                    "content": f"未知工具: {tool_name}",
                })

            # 最后一步强制输出
            if step >= max_steps:
                final_response = self.llm.generate(
                    messages + [{"role": "user",
                                 "content": "请基于已有信息给出最终回答。"}]
                )
                final_answer = final_response

        return final_answer

    @staticmethod
    def _parse_tool_call(text: str) -> Optional[tuple]:
        """从 LLM 输出中解析工具调用"""
        patterns = [
            r'search_knowledge_base\(["\']?(.*?)["\']?\)',
            r'web_search\(["\']?(.*?)["\']?\)',
            r'使用工具[：:]\s*(\w+)\s*[，,]\s*参数[：:]\s*["\']?(.*?)["\']?',
        ]
        for pat in patterns:
            m = re.search(pat, text, re.DOTALL)
            if m:
                if "knowledge_base" in pat:
                    return ("search_knowledge_base", m.group(1))
                elif "web_search" in pat:
                    return ("web_search", m.group(1))
                else:
                    return (m.group(1), m.group(2))
        return None
