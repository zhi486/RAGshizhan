"""文档采集器：从前端官方文档源采集和解析内容"""
import re
import json
import hashlib
from urllib.parse import urlparse
from pathlib import Path
from typing import List, Dict, Optional

import requests
from bs4 import BeautifulSoup
from configs.config import DOC_SOURCES, CHUNK_SIZE, CHUNK_OVERLAP, BASE_DIR


class DocCollector:
    """前端文档采集器，支持多种文档源"""

    def __init__(self, source_name: str):
        self.source_name = source_name
        self.source_cfg = DOC_SOURCES[source_name]
        self.docs_dir: Path = self.source_cfg["docs_dir"]
        self.docs_dir.mkdir(parents=True, exist_ok=True)

        # 提取域名前缀（如 https://react.dev）
        self.domain = self.source_cfg.get("domain") or self._extract_domain(
            self.source_cfg["url"]
        )
        # 文档路径前缀（如 /reference/react）
        self.doc_prefix = self._extract_path_prefix(self.source_cfg["url"])

    @staticmethod
    def _extract_domain(url: str) -> str:
        parsed = urlparse(url)
        return f"{parsed.scheme}://{parsed.netloc}"

    @staticmethod
    def _extract_path_prefix(url: str) -> str:
        """提取文档路径前缀，过滤掉文件名"""
        parsed = urlparse(url)
        path = parsed.path
        # 去掉结尾的文件名（如 introduction.html）
        if path.endswith(".html") or path.endswith("/"):
            parts = path.rstrip("/").rsplit("/", 1)
            if len(parts) > 1 and "." in parts[-1]:
                path = parts[0]
        return path if path != "/" else ""

    def fetch_page(self, url: str) -> Optional[str]:
        """抓取单个页面内容"""
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                          "AppleWebKit/537.36 (KHTML, like Gecko) "
                          "Chrome/120.0.0.0 Safari/537.36"
        }
        try:
            resp = requests.get(url, headers=headers, timeout=30)
            resp.raise_for_status()
            return resp.text
        except Exception as e:
            print(f"  [ERROR] 抓取失败 {url}: {e}")
            return None

    def extract_links(self, html: str) -> List[str]:
        """从页面提取同域下文档路径内的链接"""
        soup = BeautifulSoup(html, "lxml")
        links = set()
        for a in soup.find_all("a", href=True):
            href = a["href"]
            # 跳过锚点、空链接等
            if not href or href.startswith("#") or href.startswith("javascript:"):
                continue

            # 相对链接
            if href.startswith("/"):
                href = self.domain + href

            # 只保留同域且路径含文档前缀的链接
            if self.domain.rstrip("/").split("//")[1] in href:
                # 过滤掉非文档页面
                clean = href.split("#")[0]
                if self.doc_prefix and self.doc_prefix not in clean:
                    continue
                # 过滤媒体文件和下载链接
                if any(clean.endswith(ext) for ext in
                       ['.pdf', '.zip', '.png', '.jpg', '.svg', '.ico']):
                    continue
                # 过滤翻译版本（如 zh-hk.vuejs.org, fr.vuejs.org等）
                hostname = urlparse(clean).hostname or ""
                # 对 vuejs 只保留主域名
                if "vuejs.org" in hostname and hostname != "vuejs.org" and \
                   not hostname.startswith("vuejs.org") and \
                   hostname.startswith("vue"):
                    continue
                links.add(clean)

        return list(links)

    def save_raw(self, url: str, html: str):
        """保存原始 HTML"""
        url_hash = hashlib.md5(url.encode()).hexdigest()[:12]
        path = self.docs_dir / f"{url_hash}.html"
        path.write_text(html, encoding="utf-8")
        return path

    def crawl(self, max_pages: int = 50):
        """爬取文档站点"""
        # 使用配置中的种子 URL，或默认起始 URL
        seed_urls = self.source_cfg.get("seed_urls") or [self.source_cfg["url"]]
        visited = set()
        to_visit = list(seed_urls)
        count = 0

        while to_visit and count < max_pages:
            url = to_visit.pop(0)
            if url in visited:
                continue
            visited.add(url)

            print(f"[{self.source_name}] 正在抓取 ({count+1}/{max_pages}): {url}")
            html = self.fetch_page(url)
            if not html:
                continue

            self.save_raw(url, html)
            count += 1

            new_links = self.extract_links(html)
            for link in new_links:
                if link not in visited:
                    to_visit.append(link)

        print(f"[{self.source_name}] 完成，共抓取 {count} 页")
        return count


class DocChunker:
    """文档分块器：将 HTML 转为结构化的文本块"""

    @staticmethod
    def html_to_text(html: str) -> str:
        """HTML 转纯文本，保留代码块"""
        soup = BeautifulSoup(html, "lxml")

        # 移除脚本和样式
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()

        # 提取代码块
        for code in soup.find_all("code"):
            code_str = code.get_text()
            # 如果是多行代码，用 ``` 包裹
            if "\n" in code_str:
                code.replace_with(f"\n```\n{code_str}\n```\n")

        text = soup.get_text(separator="\n")
        # 清理多余空行
        lines = [l.strip() for l in text.split("\n") if l.strip()]
        return "\n".join(lines)

    @staticmethod
    def split_into_chunks(text: str, chunk_size: int = CHUNK_SIZE,
                          overlap: int = CHUNK_OVERLAP) -> List[Dict]:
        """智能分块：优先保持代码块完整"""
        chunks = []
        # 按 ``` 分割，保留代码块标识
        parts = re.split(r"(```)", text)

        current_chunk = ""
        in_code = False
        code_buffer = ""

        for part in parts:
            if part == "```":
                if in_code:
                    # 代码块结束
                    code_block = f"```\n{code_buffer.strip()}\n```"
                    if len(current_chunk) + len(code_block) < chunk_size * 2:
                        current_chunk += code_block + "\n"
                    else:
                        if current_chunk.strip():
                            chunks.append({"text": current_chunk.strip()})
                        current_chunk = code_block + "\n"
                    code_buffer = ""
                    in_code = False
                else:
                    in_code = True
                continue

            if in_code:
                code_buffer += part
            else:
                current_chunk += part

        # 处理剩余文本
        if current_chunk.strip():
            chunks.append({"text": current_chunk.strip()})

        # 如果块太大，按段落切分
        final_chunks = []
        for chunk in chunks:
            if len(chunk["text"]) > chunk_size * 2:
                sub_chunks = DocChunker._split_paragraphs(
                    chunk["text"], chunk_size, overlap
                )
                final_chunks.extend(sub_chunks)
            else:
                final_chunks.append(chunk)

        # 为每个块生成 id
        for i, chunk in enumerate(final_chunks):
            chunk["id"] = hashlib.md5(chunk["text"].encode()).hexdigest()[:16]
            chunk["index"] = i

        return final_chunks

    @staticmethod
    def _split_paragraphs(text: str, chunk_size: int,
                          overlap: int) -> List[Dict]:
        """按段落切分大文本"""
        paragraphs = text.split("\n")
        chunks = []
        current = ""
        for para in paragraphs:
            if len(current) + len(para) > chunk_size and current:
                chunks.append({"text": current.strip()})
                # overlap: 保留最后 overlap 字符
                overlap_text = current[-overlap:] if len(current) > overlap else ""
                current = overlap_text + "\n" + para
            else:
                current += "\n" + para if current else para

        if current.strip():
            chunks.append({"text": current.strip()})
        return chunks


def build_all_chunks() -> List[Dict]:
    """构建所有文档源的 chunks"""
    all_chunks = []
    chunker = DocChunker()
    chunks_dir = BASE_DIR / "data" / "chunks"

    for src_name in DOC_SOURCES:
        docs_dir = DOC_SOURCES[src_name]["docs_dir"]
        if not docs_dir.exists():
            print(f"[{src_name}] 目录不存在，跳过")
            continue

        for html_file in sorted(docs_dir.glob("*.html")):
            html = html_file.read_text(encoding="utf-8")
            text = chunker.html_to_text(html)
            chunks = chunker.split_into_chunks(text)
            for c in chunks:
                c["source"] = src_name
                c["file"] = html_file.name
            all_chunks.extend(chunks)
            print(f"  [{src_name}] {html_file.name} -> {len(chunks)} chunks")

    # 保存汇总
    chunks_path = chunks_dir / "all_chunks.json"
    chunks_path.parent.mkdir(parents=True, exist_ok=True)
    chunks_path.write_text(
        json.dumps(all_chunks, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    print(f"\n总计 {len(all_chunks)} 个 chunks，已保存至 {chunks_path}")
    return all_chunks


if __name__ == "__main__":
    # 测试采集
    for name in DOC_SOURCES:
        col = DocCollector(name)
        col.crawl(max_pages=5)

    # 测试分块
    build_all_chunks()
