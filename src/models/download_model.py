"""模型下载脚本：自动下载 Qwen2.5-7B GGUF 和 bge-small-zh"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from configs.config import EMBEDDING_MODEL, LLM_MODEL_REPO, LLM_MODEL_FILE, BASE_DIR


def download_embedding_model():
    """下载 bge-small-zh-v1.5"""
    print(f"[下载] 嵌入模型: {EMBEDDING_MODEL}")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(EMBEDDING_MODEL)
    save_path = str(BASE_DIR / "models" / "embedding" / EMBEDDING_MODEL.split("/")[-1])
    model.save(save_path)
    print(f"[下载] 嵌入模型已保存至 {save_path}")
    return model


def download_llm():
    """从 HuggingFace 下载 Qwen2.5-7B GGUF"""
    model_dir = BASE_DIR / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    target_path = model_dir / LLM_MODEL_FILE

    if target_path.exists():
        print(f"[下载] LLM 模型已存在: {target_path}")
        return

    print(f"[下载] 正在下载 {LLM_MODEL_REPO}/{LLM_MODEL_FILE}")
    print(f"[下载] 保存到 {target_path}")
    print("[下载] 文件约 4.5GB，请耐心等待...")

    try:
        from huggingface_hub import hf_hub_download
        hf_hub_download(
            repo_id=LLM_MODEL_REPO,
            filename=LLM_MODEL_FILE,
            local_dir=str(model_dir),
            local_dir_use_symlinks=False,
            resume_download=True,
        )
        print(f"[下载] LLM 模型下载完成!")
    except ImportError:
        print("[下载] 需要安装 huggingface-hub: pip install huggingface-hub")
        print(f"[下载] 也可手动从 https://huggingface.co/{LLM_MODEL_REPO} 下载")
        print(f"[下载] 文件: {LLM_MODEL_FILE}")
    except Exception as e:
        print(f"[下载] 下载失败: {e}")
        print("[下载] 请手动下载后放入 models/ 目录")


if __name__ == "__main__":
    print("=" * 50)
    print("  模型下载工具")
    print("=" * 50)

    if "--llm" in sys.argv:
        download_llm()
    elif "--embedding" in sys.argv:
        download_embedding_model()
    else:
        download_llm()
        download_embedding_model()

    print("\n[下载] 完成!")
