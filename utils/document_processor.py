from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import requests
from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter

try:
    import pdfplumber
except Exception:  # pragma: no cover
    pdfplumber = None

try:
    import docx
except Exception:  # pragma: no cover
    docx = None

logger = logging.getLogger(__name__)


@dataclass
class DocumentChunk:
    text: str
    metadata: Dict[str, str]


class DocumentProcessor:
    """Extracts and chunks documents from files or URLs."""
    def __init__(self, chunk_size: int, chunk_overlap: int, separators: List[str]) -> None:
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap, separators=separators
        )

    def process_file(self, file_path: str, source_type: str) -> Tuple[List[DocumentChunk], Dict[str, str]]:
        ext = os.path.splitext(file_path)[1].lower()
        if ext == ".pdf":
            chunks, meta = self._extract_pdf_chunks(file_path)
            meta["source_type"] = source_type
            return chunks, meta
        text, meta = self._extract_text_from_file(file_path)
        meta["source_type"] = source_type
        chunks = self._chunk_text(text, meta)
        return chunks, meta

    def process_url(self, url: str, use_js: bool = True) -> Tuple[List[DocumentChunk], Dict[str, str]]:
        text, meta = self._extract_text_from_url(url, use_js)
        meta["source_type"] = "url"
        chunks = self._chunk_text(text, meta)
        return chunks, meta

    def _chunk_text(self, text: str, base_meta: Dict[str, str]) -> List[DocumentChunk]:
        if not text.strip():
            return []
        chunks = []
        for idx, chunk in enumerate(self.splitter.split_text(text)):
            metadata = dict(base_meta)
            metadata["chunk_index"] = str(idx)
            chunks.append(DocumentChunk(text=chunk, metadata=metadata))
        return chunks

    def _extract_text_from_file(self, file_path: str) -> Tuple[str, Dict[str, str]]:
        ext = os.path.splitext(file_path)[1].lower()
        meta = {"source": os.path.basename(file_path)}
        if ext in {".txt", ".md"}:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                return f.read(), meta
        if ext == ".pdf":
            if pdfplumber is None:
                raise ImportError("pdfplumber is required for PDF parsing")
            text_chunks = []
            with pdfplumber.open(file_path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text() or ""
                    if page_text:
                        text_chunks.append(page_text)
            return "\n\n".join(text_chunks), meta
        if ext == ".docx":
            if docx is None:
                raise ImportError("python-docx is required for DOCX parsing")
            doc = docx.Document(file_path)
            text = "\n".join([p.text for p in doc.paragraphs])
            return text, meta
        raise ValueError(f"Unsupported file type: {ext}")

    def _extract_pdf_chunks(self, file_path: str) -> Tuple[List[DocumentChunk], Dict[str, str]]:
        if pdfplumber is None:
            raise ImportError("pdfplumber is required for PDF parsing")
        meta = {"source": os.path.basename(file_path)}
        chunks: List[DocumentChunk] = []
        with pdfplumber.open(file_path) as pdf:
            for index, page in enumerate(pdf.pages, start=1):
                page_text = page.extract_text() or ""
                if not page_text:
                    continue
                for chunk_index, chunk in enumerate(self.splitter.split_text(page_text)):
                    metadata = dict(meta)
                    metadata["page"] = str(index)
                    metadata["chunk_index"] = str(chunk_index)
                    chunks.append(DocumentChunk(text=chunk, metadata=metadata))
        return chunks, meta

    def _extract_text_from_url(self, url: str, use_js: bool) -> Tuple[str, Dict[str, str]]:
        meta = {"source": url}
        html = None
        title = None

        if use_js:
            html, title = self._fetch_with_playwright(url)

        if html is None:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            html = response.text

        soup = BeautifulSoup(html, "html.parser")
        if not title:
            title_tag = soup.find("title")
            title = title_tag.text.strip() if title_tag else url

        for script in soup(["script", "style", "noscript"]):
            script.decompose()
        text = " ".join(soup.get_text(separator=" ").split())
        meta["title"] = title
        return text, meta

    def _fetch_with_playwright(self, url: str) -> Tuple[Optional[str], Optional[str]]:
        try:
            from playwright.sync_api import sync_playwright
        except Exception:
            return None, None

        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True)
                page = browser.new_page()
                page.goto(url, wait_until="networkidle", timeout=30000)
                title = page.title()
                html = page.content()
                browser.close()
                return html, title
        except Exception as exc:
            logger.warning("Playwright fetch failed for %s: %s", url, exc)
            return None, None
