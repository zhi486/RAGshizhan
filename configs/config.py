"""全局配置文件"""
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent

# ===== 文档源 =====
DOC_SOURCES = {
    "react": {
        "url": "https://react.dev/reference/react",
        "type": "react",
        "domain": "https://react.dev",
        "docs_dir": BASE_DIR / "data/docs/react",
        "seed_urls": [
            "https://react.dev/reference/react",
            "https://react.dev/reference/react/useState",
            "https://react.dev/reference/react/useEffect",
            "https://react.dev/reference/react/useContext",
            "https://react.dev/reference/react/useReducer",
            "https://react.dev/reference/react/useRef",
            "https://react.dev/reference/react/useMemo",
            "https://react.dev/reference/react/useCallback",
            "https://react.dev/reference/react/useTransition",
            "https://react.dev/reference/react/useDeferredValue",
            "https://react.dev/reference/react/useId",
            "https://react.dev/reference/react/useSyncExternalStore",
            "https://react.dev/reference/react/useInsertionEffect",
            "https://react.dev/reference/react/useLayoutEffect",
            "https://react.dev/reference/react/useImperativeHandle",
            "https://react.dev/reference/react/useDebugValue",
            "https://react.dev/reference/react/createContext",
            "https://react.dev/reference/react/createRef",
            "https://react.dev/reference/react/forwardRef",
            "https://react.dev/reference/react/lazy",
            "https://react.dev/reference/react/memo",
            "https://react.dev/reference/react/Fragment",
            "https://react.dev/reference/react/StrictMode",
            "https://react.dev/reference/react/Suspense",
            "https://react.dev/reference/react/startTransition",
            "https://react.dev/reference/react/act",
            "https://react.dev/reference/react-dom",
            "https://react.dev/reference/react-dom/client/createRoot",
            "https://react.dev/reference/react-dom/client/hydrateRoot",
            "https://react.dev/reference/react-dom/server/renderToString",
            "https://react.dev/reference/react-dom/server/renderToStaticMarkup",
            "https://react.dev/reference/react-dom/components",
            "https://react.dev/reference/react-dom/hooks/useFormStatus",
        ],
    },
    "vue": {
        "url": "https://vuejs.org/guide/introduction.html",
        "type": "vue",
        "domain": "https://vuejs.org",
        "docs_dir": BASE_DIR / "data/docs/vue",
        "seed_urls": [],
    },
    "nextjs": {
        "url": "https://nextjs.org/docs",
        "type": "nextjs",
        "domain": "https://nextjs.org",
        "docs_dir": BASE_DIR / "data/docs/nextjs",
        "seed_urls": [],
    },
    "tailwind": {
        "url": "https://tailwindcss.com/docs/installation",
        "type": "tailwind",
        "domain": "https://tailwindcss.com",
        "docs_dir": BASE_DIR / "data/docs/tailwind",
        "seed_urls": [],
    },
}

# ===== Embedding =====
EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"
EMBEDDING_DIM = 512  # bge-small-zh 实际为 512 维
EMBEDDING_DEVICE = "cuda"

# ===== ChromaDB =====
CHROMA_PERSIST_DIR = str(BASE_DIR / "data/embeddings" / "chroma_db")
CHROMA_COLLECTION = "frontend_docs"

# ===== LLM =====
LLM_MODEL_NAME = "Qwen/Qwen2.5-3B-Instruct"  # 3B 模型，4-bit 仅需 ~2GB 显存
LLM_MAX_TOKENS = 512
LLM_TEMPERATURE = 0.1

# ===== 检索 =====
RETRIEVE_TOP_K = 3
RETRIEVE_BM25_WEIGHT = 0.3
RETRIEVE_DENSE_WEIGHT = 0.7

# ===== 分块 =====
CHUNK_SIZE = 384
CHUNK_OVERLAP = 64

# ===== Agent =====
AGENT_MAX_STEPS = 4

# ===== 微调 =====
FINETUNE_OUTPUT_DIR = str(BASE_DIR / "models" / "finetuned")
FINETUNE_DATA_DIR = str(BASE_DIR / "data" / "finetune_data")
