"""FastAPI 后端应用"""
import sys
from pathlib import Path

# 确保项目根目录在 sys.path 中
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routes import rag, kb, finetune

app = FastAPI(
    title="RAGshizhan API",
    description="前端 RAG 系统后端 API",
    version="1.0.0",
)

@app.on_event("startup")
async def preload_models():
    """启动时预加载模型（同步等待，加载完才接受请求）"""
    import asyncio
    import threading
    done = threading.Event()
    def _load():
        from src.api.routes.rag import preload_llm
        print("[启动] 预加载 LLM 模型...")
        preload_llm()
        print("[启动] LLM 模型加载完成")
        done.set()
    threading.Thread(target=_load, daemon=True).start()
    await asyncio.get_event_loop().run_in_executor(None, done.wait)

# CORS 配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 注册路由
app.include_router(rag.router, prefix="/api/rag", tags=["RAG"])
app.include_router(kb.router, prefix="/api/kb", tags=["知识库"])
app.include_router(finetune.router, prefix="/api/finetune", tags=["微调"])


@app.get("/api/health")
async def health_check():
    """健康检查"""
    return {"status": "ok", "service": "RAGshizhan"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
