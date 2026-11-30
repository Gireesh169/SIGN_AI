"""
SIGNBRIDGE — Complete AI-Powered Document Translation Service
Extracts, translates, reconstructs, and validates full classroom documents across:
PDF (native + scanned OCR), DOCX, PPTX, DOC/PPT (LibreOffice or PDF fallback), TXT, and PNG/JPG/JPEG.
"""

import hashlib
import io
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import fitz  # PyMuPDF
from charset_normalizer import from_bytes as detect_charset
from docx import Document as DocxDocument
from fpdf import FPDF
from PIL import Image, ImageOps
from pptx import Presentation
import pytesseract

try:
    from src.config import BASE_DIR, FONTS_DIR, LANGUAGE_CATALOG, TRANSLATED_DOCS_DIR
    from src.translation_engine import (
        SUPPORTED_LANGUAGES,
        is_document_translation_supported,
        is_supported_language,
        normalize_lang,
        translate as engine_translate,
    )
except ImportError:
    from config import BASE_DIR, FONTS_DIR, LANGUAGE_CATALOG, TRANSLATED_DOCS_DIR
    from translation_engine import (
        SUPPORTED_LANGUAGES,
        is_document_translation_supported,
        is_supported_language,
        normalize_lang,
        translate as engine_translate,
    )

logger = logging.getLogger("sign_ai.document_translation")

ALLOWED_DOCUMENT_EXTENSIONS = {"pdf", "ppt", "pptx", "doc", "docx", "txt", "png", "jpg", "jpeg"}

SCRIPT_RANGES = {
    "te": (0x0C00, 0x0C7F),
    "ta": (0x0B80, 0x0BFF),
    "kn": (0x0C80, 0x0CFF),
    "ml": (0x0D00, 0x0D7F),
    "bn": (0x0980, 0x09FF),
    "sat": (0x1C50, 0x1C7F),
    "hi": (0x0900, 0x097F),  # Devanagari (also shared by Marathi 'mr')
}

_URL_ONLY_RE = re.compile(r"^(https?://\S+|www\.\S+)$", re.IGNORECASE)
_NON_TRANSLATABLE_RE = re.compile(r"^[\d\s\W_•●◦▪▫–—\-+=/*%.,:;!?()\[\]{}<>|\\'\"`~@#$^&]+$")


class DocumentProcessingError(Exception):
    """Raised when extraction, reconstruction, or validation fails."""


class TranslationProviderError(Exception):
    """Raised when translation providers fail or return invalid output."""


@dataclass
class TextSegment:
    """Ordered segment extracted from a document."""
    seg_id: int
    text: str
    needs_translation: bool = True
    translated_text: str = ""


@dataclass
class ExtractionResult:
    source_language: str
    segments: List[TextSegment] = field(default_factory=list)
    limitations: List[str] = field(default_factory=list)
    metadata: Dict = field(default_factory=dict)


def _load_local_env():
    env_path = Path(BASE_DIR) / ".env"
    if not env_path.is_file():
        return
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip("'").strip('"')
            if key and key not in os.environ:
                os.environ[key] = value
    except OSError as exc:
        logger.warning("Unable to read .env file: %s", exc)


def get_translated_docs_dir() -> str:
    path = os.path.abspath(os.environ.get("TRANSLATED_DOCS_DIR") or TRANSLATED_DOCS_DIR)
    os.makedirs(path, exist_ok=True)
    return path


def resolve_translated_file_path(relative_path: str) -> Optional[str]:
    """Safely resolves a stored relative translated path inside TRANSLATED_DOCS_DIR."""
    if not relative_path:
        return None
    root = os.path.realpath(get_translated_docs_dir())
    candidate = os.path.realpath(os.path.join(root, relative_path))
    if candidate == root or not candidate.startswith(root + os.sep):
        return None
    return candidate


def compute_file_sha256(file_path: str) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_filename_stem(filename: str) -> str:
    stem = Path(filename or "document").stem
    stem = re.sub(r"^\d+_", "", stem)  # Strip upload timestamp prefix if present
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-")
    return cleaned or "document"


def validate_uploaded_file_content(file_path: str, file_ext: str) -> Tuple[bool, str]:
    """Validates non-empty size and basic file signature matching file_ext."""
    ext = (file_ext or "").lower().lstrip(".")
    if ext not in ALLOWED_DOCUMENT_EXTENSIONS:
        return False, f"Unsupported file extension: .{ext}"
    if not os.path.isfile(file_path):
        return False, "Uploaded file missing on disk"
    size = os.path.getsize(file_path)
    if size <= 0:
        return False, "Uploaded file is empty"

    with open(file_path, "rb") as f:
        header = f.read(32)

    if ext == "pdf" and not header.startswith(b"%PDF"):
        return False, "File does not appear to be a valid PDF document"
    if ext in ("docx", "pptx") and not header.startswith(b"PK"):
        return False, f"File does not appear to be a valid .{ext} archive"
    if ext == "png" and not header.startswith(b"\x89PNG\r\n\x1a\n"):
        return False, "File does not appear to be a valid PNG image"
    if ext in ("jpg", "jpeg") and not header.startswith(b"\xff\xd8\xff"):
        return False, "File does not appear to be a valid JPEG image"
    if ext == "txt":
        # Reject binary null-byte files disguised as .txt
        with open(file_path, "rb") as f:
            sample = f.read(4096)
        if b"\x00" in sample:
            return False, "Text file contains invalid binary bytes"
    return True, "ok"


def detect_document_language(text_sample: str, hint: str = "auto") -> str:
    """Detects primary language from extracted text Unicode script ratios."""
    norm_hint = normalize_lang(hint, default="auto")
    if norm_hint != "auto" and is_supported_language(norm_hint):
        return norm_hint

    text = (text_sample or "").strip()
    if not text:
        return "en"

    counts = {code: 0 for code in SCRIPT_RANGES}
    latin_count = 0
    for ch in text:
        cp = ord(ch)
        if ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
            latin_count += 1
            continue
        for code, (lo, hi) in SCRIPT_RANGES.items():
            if lo <= cp <= hi:
                counts[code] += 1
                break

    best_indic = max(counts.items(), key=lambda kv: kv[1])
    if best_indic[1] > max(10, latin_count * 0.25):
        return best_indic[0]
    if latin_count > 0:
        return "en"
    return "en"


def is_translatable_segment(text: str) -> bool:
    """Returns True if text contains natural-language words worth translating."""
    s = (text or "").strip()
    if not s:
        return False
    if _URL_ONLY_RE.match(s):
        return False
    if _NON_TRANSLATABLE_RE.match(s):
        return False
    # Must contain at least 2 letters (ASCII or Unicode letter)
    letters = [ch for ch in s if ch.isalpha()]
    return len(letters) >= 2


def _looks_untranslated(source: str, translated: str, src_lang: str, tgt_lang: str) -> bool:
    """Rejects silent source passthrough when a multi-word natural-language sentence wasn't translated."""
    if src_lang == tgt_lang:
        return False
    s_clean = re.sub(r"\s+", " ", (source or "").strip())
    t_clean = re.sub(r"\s+", " ", (translated or "").strip())
    if not t_clean:
        return True
    if s_clean.lower() != t_clean.lower():
        return False
    # Identical text: allow short labels, technical stacks, acronyms, emails, names, and code snippets
    if "@" in s_clean or "http" in s_clean.lower():
        return False
    words = [w for w in re.findall(r"[A-Za-z]+", s_clean) if len(w) >= 3]
    if len(words) >= 6 or len(s_clean) >= 45:
        return True
    return False


# =============================================================================
# Configurable Translation Provider Interface
# =============================================================================

class DocumentTranslator:
    """
    Configurable multi-provider translator with chunking, retries, rate-limit backoff,
    validation, and SQLite chunk-cache integration.
    """

    def __init__(self, db=None):
        _load_local_env()
        self.db = db
        self.provider_mode = os.environ.get("DOC_TRANSLATION_PROVIDER", "auto").strip().lower() or "auto"
        self.timeout = max(5.0, float(os.environ.get("DOC_TRANSLATION_TIMEOUT", "12")))
        self.max_retries = max(1, int(os.environ.get("DOC_TRANSLATION_MAX_RETRIES", "3")))
        self.chunk_chars = max(500, int(os.environ.get("DOC_TRANSLATION_CHUNK_CHARS", "3600")))
        self.llm_url = os.environ.get("LLM_API_URL", "").strip()
        self.llm_key = os.environ.get("LLM_API_KEY", "").strip()
        self.llm_model = os.environ.get("LLM_MODEL", "").strip() or "gemini-3.1-flash-lite"

    def get_provider_summary(self) -> Dict:
        llm_ready = bool(self.llm_url and self.llm_key)
        return {
            "mode": self.provider_mode,
            "llm_configured": llm_ready,
            "llm_model": self.llm_model if llm_ready else None,
            "fallbacks": ["google_gtx", "mymemory"] if self.provider_mode == "auto" else [],
        }

    def _is_gemini(self) -> bool:
        return "generativelanguage.googleapis.com" in urlparse(self.llm_url).netloc

    def _gemini_endpoint(self) -> str:
        return re.sub(
            r"(/models/)[^/:]+(:generateContent)$",
            rf"\g<1>{self.llm_model}\g<2>",
            self.llm_url,
        )

    def _request_with_retry(self, req: urllib.request.Request, provider_name: str) -> bytes:
        last_err = None
        for attempt in range(self.max_retries):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    if getattr(resp, "status", 200) >= 400:
                        raise TranslationProviderError(f"{provider_name} returned HTTP {resp.status}")
                    return resp.read()
            except urllib.error.HTTPError as exc:
                last_err = exc
                if exc.code in (429, 500, 502, 503, 504) and attempt < self.max_retries - 1:
                    wait_s = min(8.0, (1.5 ** attempt) + 0.5)
                    logger.warning("%s HTTP %s, retrying in %.1fs (%d/%d)", provider_name, exc.code, wait_s, attempt + 1, self.max_retries)
                    time.sleep(wait_s)
                    continue
                raise TranslationProviderError(f"{provider_name} failed with HTTP {exc.code}") from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_err = exc
                max_attempts = 1 if (self.provider_mode == "auto" and provider_name.startswith(("gemini", "openai"))) else self.max_retries
                if attempt < max_attempts - 1:
                    wait_s = min(6.0, (1.5 ** attempt) + 0.4)
                    logger.warning("%s network error (%s), retrying in %.1fs (%d/%d)", provider_name, type(exc).__name__, wait_s, attempt + 1, max_attempts)
                    time.sleep(wait_s)
                    continue
                raise TranslationProviderError(f"{provider_name} unreachable: {type(exc).__name__}") from exc
        raise TranslationProviderError(f"{provider_name} failed: {last_err}")

    def _translate_batch_llm(self, items: List[Tuple[int, str]], src_lang: str, tgt_lang: str) -> Tuple[Dict[int, str], str]:
        if not self.llm_url or not self.llm_key:
            raise TranslationProviderError("LLM provider is not configured (missing LLM_API_URL or LLM_API_KEY)")

        src_name = SUPPORTED_LANGUAGES.get(src_lang, {}).get("name", src_lang)
        tgt_meta = SUPPORTED_LANGUAGES.get(tgt_lang, {})
        tgt_name = f"{tgt_meta.get('name', tgt_lang)} ({tgt_meta.get('native', tgt_lang)})"

        prompt = (
            f"You are an expert educational document translator. Translate every item in the JSON array below "
            f"from {src_name} ({src_lang}) into {tgt_name} ({tgt_lang}).\n"
            "Rules:\n"
            "1. Translate ALL text accurately; do NOT summarize, skip, or leave sentences untranslated.\n"
            "2. Preserve technical/scientific terms cleanly (you may keep standard symbols/formulas like H2O, CO2, equations, numbers, units, and URLs accurate).\n"
            "3. Preserve leading bullet markers or numbering if present.\n"
            "4. Return ONLY a valid JSON array of objects with exact matching 'id' and translated 'text', e.g. [{\"id\": 0, \"text\": \"...\"}].\n\n"
            f"Input JSON:\n{json.dumps([{'id': i, 'text': t} for i, t in items], ensure_ascii=False)}"
        )

        if self._is_gemini():
            endpoint = self._gemini_endpoint()
            payload = json.dumps({
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
            }).encode("utf-8")
            headers = {"Content-Type": "application/json", "x-goog-api-key": self.llm_key}
            provider_label = f"gemini:{self.llm_model}"
        else:
            endpoint = self.llm_url
            payload = json.dumps({
                "model": self.llm_model,
                "temperature": 0.1,
                "messages": [
                    {"role": "system", "content": "Return only valid JSON array matching input IDs."},
                    {"role": "user", "content": prompt},
                ],
            }).encode("utf-8")
            headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.llm_key}"}
            provider_label = f"openai:{self.llm_model}"

        req = urllib.request.Request(endpoint, data=payload, headers=headers, method="POST")
        raw_bytes = self._request_with_retry(req, provider_label)
        body = json.loads(raw_bytes.decode("utf-8"))

        if self._is_gemini():
            raw_text = "".join(
                part.get("text", "") for part in body["candidates"][0]["content"]["parts"]
            ).strip()
        else:
            raw_text = body["choices"][0]["message"]["content"].strip()

        # Strip optional markdown fences
        raw_text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text, flags=re.DOTALL).strip()
        parsed = json.loads(raw_text)
        if not isinstance(parsed, list):
            raise TranslationProviderError(f"{provider_label} returned non-list JSON")

        out: Dict[int, str] = {}
        for entry in parsed:
            if isinstance(entry, dict) and "id" in entry and "text" in entry:
                out[int(entry["id"])] = str(entry["text"]).strip()

        missing = [idx for idx, _ in items if idx not in out or not out[idx]]
        if missing:
            raise TranslationProviderError(f"{provider_label} omitted translated segments: {missing}")

        if not missing:
            pass
        # Validate batch didn't silently pass through long prose sentences untranslated
        untranslated_ids = [idx for idx, orig in items if _looks_untranslated(orig, out[idx], src_lang, tgt_lang)]
        if untranslated_ids and len(untranslated_ids) > max(1, len(items) // 2):
            raise TranslationProviderError(f"{provider_label} returned untranslated output for segments {untranslated_ids}")
        # Retry individually for any single long prose segment that remained identical
        for idx, orig in items:
            if idx in untranslated_ids:
                tr_one, _used = self._translate_single_via_providers(orig, src_lang, tgt_lang)
                out[idx] = tr_one

        return out, provider_label

    def _translate_single_gtx(self, text: str, src_lang: str, tgt_lang: str) -> str:
        # Split overly long single segment cleanly on sentence boundaries
        if len(text) > 1600:
            parts = _split_long_text(text, max_chars=1400)
            translated_parts = [self._translate_single_gtx(p, src_lang, tgt_lang) for p in parts]
            return " ".join(translated_parts).strip()

        url = (
            "https://translate.googleapis.com/translate_a/single"
            f"?client=gtx&sl={urllib.parse.quote(src_lang)}&tl={urllib.parse.quote(tgt_lang)}"
            f"&dt=t&q={urllib.parse.quote(text)}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        raw = self._request_with_retry(req, "google_gtx")
        data = json.loads(raw.decode("utf-8"))
        if not (data and isinstance(data, list) and data[0]):
            raise TranslationProviderError("google_gtx returned empty payload")
        res = "".join(item[0] for item in data[0] if item and item[0]).strip()
        if not res or _looks_untranslated(text, res, src_lang, tgt_lang):
            raise TranslationProviderError("google_gtx returned empty or untranslated text")
        return res

    def _translate_single_mymemory(self, text: str, src_lang: str, tgt_lang: str) -> str:
        if len(text) > 450:
            parts = _split_long_text(text, max_chars=420)
            return " ".join(self._translate_single_mymemory(p, src_lang, tgt_lang) for p in parts).strip()

        url = (
            "https://api.mymemory.translated.net/get"
            f"?q={urllib.parse.quote(text)}&langpair={urllib.parse.quote(src_lang)}|{urllib.parse.quote(tgt_lang)}"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        raw = self._request_with_retry(req, "mymemory")
        data = json.loads(raw.decode("utf-8"))
        res = (data.get("responseData") or {}).get("translatedText", "").strip()
        if not res or "MYMEMORY WARNING" in res.upper() or _looks_untranslated(text, res, src_lang, tgt_lang):
            raise TranslationProviderError("mymemory returned invalid or untranslated text")
        return res

    def _translate_single_via_providers(self, text: str, src_lang: str, tgt_lang: str) -> Tuple[str, str]:
        # Reuse existing translation_engine canonical dictionary for short exact phrases
        if len(text) <= 80:
            eng_res = engine_translate(text, src_lang, tgt_lang)
            if eng_res.get("backend_used") == "offline_canonical_dictionary":
                val = (eng_res.get("translated_text") or "").strip()
                if val and not _looks_untranslated(text, val, src_lang, tgt_lang):
                    return val, "offline_canonical_dictionary"

        providers_to_try = self._ordered_providers()
        errors = []
        for pname in providers_to_try:
            try:
                if pname in ("gemini", "openai"):
                    res_map, used = self._translate_batch_llm([(0, text)], src_lang, tgt_lang)
                    return res_map[0], used
                if pname == "google_gtx":
                    return self._translate_single_gtx(text, src_lang, tgt_lang), "google_gtx"
                if pname == "mymemory":
                    return self._translate_single_mymemory(text, src_lang, tgt_lang), "mymemory"
            except Exception as exc:
                errors.append(f"{pname}: {exc}")
                continue
        raise TranslationProviderError("; ".join(errors) or "No translation provider available")

    def _ordered_providers(self) -> List[str]:
        mode = self.provider_mode
        if mode == "gemini":
            return ["gemini"]
        if mode == "openai":
            return ["openai"]
        if mode == "google_gtx":
            return ["google_gtx"]
        if mode == "mymemory":
            return ["mymemory"]
        # auto mode
        order = []
        if self.llm_url and self.llm_key:
            order.append("gemini" if self._is_gemini() else "openai")
        order.extend(["google_gtx", "mymemory"])
        return order

    def translate_segments(
        self,
        segments: List[TextSegment],
        src_lang: str,
        tgt_lang: str,
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> str:
        """
        Translates all segments in-place preserving document order, using SQLite chunk cache,
        deduplication, batching, retries, and strict validation.
        Returns primary provider_used string.
        """
        src_lang = normalize_lang(src_lang, default="en")
        tgt_lang = normalize_lang(tgt_lang, default="")
        if not is_document_translation_supported(tgt_lang):
            raise TranslationProviderError(f"Target language '{tgt_lang}' is not supported for full document translation")

        # Identity case
        if src_lang == tgt_lang:
            for seg in segments:
                seg.translated_text = seg.text
            if progress_cb:
                progress_cb(len(segments), len(segments))
            return "identity"

        # Deduplicate translatable texts while preserving exact segment mapping
        unique_texts: Dict[str, List[TextSegment]] = {}
        for seg in segments:
            if not seg.needs_translation or not is_translatable_segment(seg.text):
                seg.translated_text = seg.text
            else:
                unique_texts.setdefault(seg.text, []).append(seg)

        total_unique = len(unique_texts)
        if total_unique == 0:
            if progress_cb:
                progress_cb(1, 1)
            return "identity"

        providers_used: List[str] = []
        pending_items: List[Tuple[int, str]] = []
        unique_keys = list(unique_texts.keys())
        completed_count = 0

        # 1. Check persistent SQLite chunk cache first
        for idx, text in enumerate(unique_keys):
            text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
            cached = self.db.get_cached_chunk(text_hash, src_lang, tgt_lang) if self.db else None
            if cached and cached.get("translated_text") and not _looks_untranslated(text, cached["translated_text"], src_lang, tgt_lang):
                for seg in unique_texts[text]:
                    seg.translated_text = cached["translated_text"]
                providers_used.append(cached.get("provider_used") or "cache")
                completed_count += 1
            else:
                pending_items.append((idx, text))

        if progress_cb:
            progress_cb(completed_count, total_unique)

        if not pending_items:
            return providers_used[0] if providers_used else "cache"

        # 2. Split remaining items into manageable batches by character budget
        batches: List[List[Tuple[int, str]]] = []
        current_batch: List[Tuple[int, str]] = []
        current_chars = 0
        for idx, text in pending_items:
            # Handle ultra-long single paragraphs independently
            if len(text) > self.chunk_chars:
                if current_batch:
                    batches.append(current_batch)
                    current_batch = []
                    current_chars = 0
                batches.append([(idx, text)])
                continue
            if current_batch and (current_chars + len(text) > self.chunk_chars or len(current_batch) >= 25):
                batches.append(current_batch)
                current_batch = []
                current_chars = 0
            current_batch.append((idx, text))
            current_chars += len(text)
        if current_batch:
            batches.append(current_batch)

        ordered_providers = self._ordered_providers()
        primary_llm = next((p for p in ordered_providers if p in ("gemini", "openai")), None)

        for batch in batches:
            batch_results: Optional[Dict[int, str]] = None
            batch_provider = ""

            # Oversized single segment -> split cleanly on sentences and reassemble
            if len(batch) == 1 and len(batch[0][1]) > self.chunk_chars:
                idx, long_text = batch[0]
                sub_parts = _split_long_text(long_text, max_chars=self.chunk_chars)
                translated_parts = []
                for sub in sub_parts:
                    if primary_llm:
                        try:
                            res_map, used = self._translate_batch_llm([(0, sub)], src_lang, tgt_lang)
                            translated_parts.append(res_map[0])
                            batch_provider = used
                            continue
                        except Exception as exc:
                            if self.provider_mode in ("gemini", "openai"):
                                raise
                            logger.warning("LLM oversized chunk failed, falling back: %s", exc)
                    tr_sub, used = self._translate_single_via_providers(sub, src_lang, tgt_lang)
                    translated_parts.append(tr_sub)
                    batch_provider = used
                batch_results = {idx: "\n".join(translated_parts).strip()}
            else:
                if primary_llm:
                    try:
                        batch_results, batch_provider = self._translate_batch_llm(batch, src_lang, tgt_lang)
                    except Exception as exc:
                        if self.provider_mode in ("gemini", "openai"):
                            raise
                        logger.warning("LLM batch failed (%s); falling back to per-segment provider", exc)

                if batch_results is None:
                    batch_results = {}
                    for idx, text in batch:
                        tr_text, used = self._translate_single_via_providers(text, src_lang, tgt_lang)
                        batch_results[idx] = tr_text
                        batch_provider = used

            # Persist to cache and assign to segments
            for idx, text in batch:
                tr_val = batch_results[idx]
                for seg in unique_texts[text]:
                    seg.translated_text = tr_val
                if self.db:
                    text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
                    self.db.save_cached_chunk(text_hash, src_lang, tgt_lang, tr_val, batch_provider)
                completed_count += 1

            providers_used.append(batch_provider)
            if progress_cb:
                progress_cb(completed_count, total_unique)

        # Final sanity check: every segment must have translated_text populated
        for seg in segments:
            if seg.needs_translation and is_translatable_segment(seg.text) and not (seg.translated_text or "").strip():
                raise TranslationProviderError(f"Segment {seg.seg_id} remained untranslated")

        # Return most prominent non-cache provider used
        for p in providers_used:
            if p and p != "cache":
                return p
        return providers_used[0] if providers_used else "unknown"


def _split_long_text(text: str, max_chars: int = 1600) -> List[str]:
    """Splits long text at paragraph/sentence boundaries without losing content."""
    if len(text) <= max_chars:
        return [text]
    chunks: List[str] = []
    # Prefer newline split, then sentence split
    paragraphs = text.split("\n")
    buf = ""
    for para in paragraphs:
        candidate = f"{buf}\n{para}".strip() if buf else para
        if len(candidate) <= max_chars:
            buf = candidate
            continue
        if buf:
            chunks.append(buf)
            buf = ""
        if len(para) <= max_chars:
            buf = para
        else:
            sentences = re.split(r"(?<=[.!?।॥])\s+", para)
            sbuf = ""
            for sent in sentences:
                cand2 = f"{sbuf} {sent}".strip() if sbuf else sent
                if len(cand2) <= max_chars:
                    sbuf = cand2
                else:
                    if sbuf:
                        chunks.append(sbuf)
                    if len(sent) <= max_chars:
                        sbuf = sent
                    else:
                        # Hard word-wrap split for extreme runs without punctuation
                        words = sent.split()
                        wbuf = ""
                        for w in words:
                            cand3 = f"{wbuf} {w}".strip() if wbuf else w
                            if len(cand3) <= max_chars:
                                wbuf = cand3
                            else:
                                if wbuf:
                                    chunks.append(wbuf)
                                wbuf = w
                        sbuf = wbuf
            if sbuf:
                buf = sbuf
    if buf:
        chunks.append(buf)
    return [c for c in chunks if c]


# =============================================================================
# OCR Helper
# =============================================================================

def _configure_tesseract():
    cmd = os.environ.get("TESSERACT_CMD", "").strip()
    if cmd:
        pytesseract.pytesseract.tesseract_cmd = cmd


def _tesseract_available() -> bool:
    _configure_tesseract()
    try:
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def _available_tesseract_langs() -> set:
    try:
        return set(pytesseract.get_languages(config=""))
    except Exception:
        return {"eng"}


def _run_ocr_on_image(img: Image.Image, lang_hint: str = "en") -> Tuple[str, Optional[str]]:
    """
    Runs Tesseract OCR on a PIL Image. Returns (extracted_text, limitation_or_none).
    """
    if not _tesseract_available():
        return "", "Tesseract OCR binary is not installed; image/scanned text could not be extracted."

    avail = _available_tesseract_langs()
    ocr_code = LANGUAGE_CATALOG.get(lang_hint, {}).get("ocr_code", "eng")
    if ocr_code != "eng" and ocr_code in avail and "eng" in avail:
        tess_lang = f"{ocr_code}+eng"
    elif ocr_code in avail:
        tess_lang = ocr_code
    elif "eng" in avail:
        tess_lang = "eng"
    else:
        tess_lang = next(iter(avail), "eng")

    work_img = img.convert("RGB")
    if work_img.width < 900:
        scale = min(2.0, 900.0 / max(1, work_img.width))
        work_img = work_img.resize((int(work_img.width * scale), int(work_img.height * scale)), Image.Resampling.LANCZOS)

    try:
        text = pytesseract.image_to_string(work_img, lang=tess_lang) or ""
        if len(text.strip()) < 10:
            gray = ImageOps.autocontrast(work_img.convert("L"))
            text2 = pytesseract.image_to_string(gray, lang=tess_lang) or ""
            if len(text2.strip()) > len(text.strip()):
                text = text2
        cleaned = "\n".join(line.strip() for line in text.splitlines() if line.strip())
        if ocr_code != "eng" and ocr_code not in avail:
            return cleaned, f"Tesseract language pack '{ocr_code}' not installed; OCR ran using '{tess_lang}'."
        return cleaned, None
    except Exception as exc:
        return "", f"OCR failed: {exc}"


# =============================================================================
# Font Discovery & PDF Unicode Builder (fpdf2 + uharfbuzz + Noto Sans)
# =============================================================================

class UnicodePDFBuilder:
    """Renders structured multilingual PDFs with OpenType Indic shaping and page preservation."""

    def __init__(self, target_lang: str):
        self.target_lang = target_lang
        self.pdf = FPDF(orientation="P", unit="mm", format="A4")
        self.pdf.set_auto_page_break(auto=True, margin=16)
        self.pdf.set_margins(15, 16, 15)
        self.pdf.set_text_shaping(True)
        self._registered_families: List[str] = []
        self._load_fonts()

    def _load_fonts(self):
        base_reg = os.path.join(FONTS_DIR, "NotoSans-Regular.ttf")
        base_bold = os.path.join(FONTS_DIR, "NotoSans-Bold.ttf")
        if os.path.isfile(base_reg):
            self.pdf.add_font("Base", "", base_reg)
            self.pdf.add_font("Base", "B", base_bold if os.path.isfile(base_bold) else base_reg)
        else:
            raise DocumentProcessingError(f"Required base Unicode font missing: {base_reg}")

        fallback_names: List[str] = []
        font_map = {
            "Deva": "NotoSansDevanagari-Regular.ttf",
            "Tel": "NotoSansTelugu-Regular.ttf",
            "Tam": "NotoSansTamil-Regular.ttf",
            "Kan": "NotoSansKannada-Regular.ttf",
            "Mal": "NotoSansMalayalam-Regular.ttf",
            "Ben": "NotoSansBengali-Regular.ttf",
            "OlC": "NotoSansOlChiki-Regular.ttf",
        }
        # Put target language font first in fallback chain for optimal priority
        target_font_file = LANGUAGE_CATALOG.get(self.target_lang, {}).get("font_file")
        ordered = sorted(font_map.items(), key=lambda kv: 0 if kv[1] == target_font_file else 1)

        for fam, fname in ordered:
            fpath = os.path.join(FONTS_DIR, fname)
            if os.path.isfile(fpath):
                self.pdf.add_font(fam, "", fpath)
                self.pdf.add_font(fam, "B", fpath)
                fallback_names.append(fam)
        if fallback_names:
            self.pdf.set_fallback_fonts(fallback_names)
        self._registered_families = ["Base"] + fallback_names

    def start_page(self, landscape: bool = False, header_label: str = "", footer_label: str = ""):
        self.pdf.add_page(orientation="L" if landscape else "P")
        if header_label:
            self.pdf.set_font("Base", "", 8)
            self.pdf.set_text_color(100, 116, 139)
            self.pdf.cell(self.pdf.epw, 5, header_label, new_x="LMARGIN", new_y="NEXT")
            self.pdf.set_draw_color(226, 232, 240)
            y = self.pdf.get_y()
            self.pdf.line(self.pdf.l_margin, y, self.pdf.w - self.pdf.r_margin, y)
            self.pdf.ln(3)
        self.pdf.set_text_color(15, 23, 42)

    def add_heading(self, text: str, level: int = 1):
        size = 15 if level == 1 else 12.5
        self.pdf.set_font("Base", "B", size)
        self.pdf.set_text_color(30, 58, 138)
        self.pdf.multi_cell(self.pdf.epw, 7.5 if level == 1 else 6.5, text, new_x="LMARGIN", new_y="NEXT")
        self.pdf.set_text_color(15, 23, 42)
        self.pdf.ln(2)

    def add_paragraph(self, text: str, is_bullet: bool = False):
        self.pdf.set_font("Base", "", 10.5)
        self.pdf.set_text_color(15, 23, 42)
        if is_bullet:
            self.pdf.set_x(self.pdf.l_margin + 4)
            self.pdf.multi_cell(self.pdf.epw - 4, 6, text, new_x="LMARGIN", new_y="NEXT")
        else:
            self.pdf.multi_cell(self.pdf.epw, 6, text, new_x="LMARGIN", new_y="NEXT")
        self.pdf.ln(2)

    def add_caption(self, text: str):
        self.pdf.set_font("Base", "", 9)
        self.pdf.set_text_color(71, 85, 105)
        self.pdf.multi_cell(self.pdf.epw, 5, text, new_x="LMARGIN", new_y="NEXT")
        self.pdf.set_text_color(15, 23, 42)
        self.pdf.ln(2)

    def add_table(self, rows: List[List[str]]):
        if not rows:
            return
        max_cols = max(len(r) for r in rows)
        if max_cols == 0:
            return
        norm_rows = [r + [""] * (max_cols - len(r)) for r in rows]
        self.pdf.set_font("Base", "", 9.5)
        self.pdf.set_text_color(15, 23, 42)
        self.pdf.set_draw_color(203, 213, 225)
        with self.pdf.table(
            borders_layout="ALL",
            cell_fill_color=(248, 250, 252),
            cell_fill_mode="ROWS",
            line_height=5.5,
            padding=2,
            first_row_as_headings=True,
        ) as table:
            for row in norm_rows:
                trow = table.row()
                for cell_val in row:
                    trow.cell(cell_val or " ")
        self.pdf.ln(3)

    def add_image_bytes(self, img_bytes: bytes, caption: str = "", max_height_mm: float = 120.0):
        try:
            with Image.open(io.BytesIO(img_bytes)) as im:
                if im.mode not in ("RGB", "RGBA"):
                    im = im.convert("RGB")
                buf = io.BytesIO()
                im.save(buf, format="PNG")
                buf.seek(0)
                w_px, h_px = im.size
        except Exception:
            return

        if w_px <= 0 or h_px <= 0:
            return
        max_w = self.pdf.epw
        aspect = h_px / float(w_px)
        render_w = min(max_w, max(35.0, w_px * 0.22))
        render_h = render_w * aspect
        if render_h > max_height_mm:
            render_h = max_height_mm
            render_w = render_h / aspect

        if self.pdf.get_y() + render_h + 10 > self.pdf.h - self.pdf.b_margin:
            self.pdf.add_page(orientation="L" if self.pdf.w > self.pdf.h else "P")

        self.pdf.image(buf, x=self.pdf.l_margin, w=render_w, h=render_h)
        self.pdf.ln(2)
        if caption:
            self.add_caption(caption)

    def save(self, out_path: str):
        self.pdf.output(out_path)


# =============================================================================
# Format-Specific Extraction & Reconstruction Pipelines
# =============================================================================

def _translate_txt(
    src_path: str,
    out_path: str,
    source_language: str,
    target_language: str,
    translator: DocumentTranslator,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> Dict:
    raw = Path(src_path).read_bytes()
    best = detect_charset(raw).best()
    text_content = str(best) if best is not None else raw.decode("utf-8", errors="replace")
    if not text_content.strip():
        raise DocumentProcessingError("TXT file contains no readable text")

    detected_src = detect_document_language(text_content[:4000], hint=source_language)
    lines = text_content.splitlines(keepends=True)

    # Group contiguous non-empty lines into paragraphs preserving blank lines & indentation
    blocks: List[Tuple[str, Optional[TextSegment]]] = []
    segments: List[TextSegment] = []
    seg_idx = 0
    para_buf: List[str] = []

    def _flush_para():
        nonlocal seg_idx
        if not para_buf:
            return
        joined = "".join(para_buf)
        stripped = joined.strip()
        if stripped:
            seg = TextSegment(seg_id=seg_idx, text=stripped, needs_translation=is_translatable_segment(stripped))
            seg_idx += 1
            segments.append(seg)
            leading = joined[: len(joined) - len(joined.lstrip())]
            trailing = joined[len(joined.rstrip()):]
            blocks.append(("seg", (leading, seg, trailing)))
        else:
            blocks.append(("raw", joined))
        para_buf.clear()

    for line in lines:
        if line.strip() == "":
            _flush_para()
            blocks.append(("raw", line))
        else:
            para_buf.append(line)
    _flush_para()

    provider_used = translator.translate_segments(segments, detected_src, target_language, progress_cb=progress_cb)

    out_parts: List[str] = []
    for kind, payload in blocks:
        if kind == "raw":
            out_parts.append(payload)
        else:
            leading, seg, trailing = payload
            out_parts.append(f"{leading}{seg.translated_text}{trailing}")

    final_text = "".join(out_parts)
    if not final_text.strip():
        raise DocumentProcessingError("Generated TXT translation is empty")

    _atomic_write_bytes(out_path, final_text.encode("utf-8"))

    # Validation
    reopened = Path(out_path).read_text(encoding="utf-8")
    if not reopened.strip():
        raise DocumentProcessingError("Translated TXT validation failed: empty file")

    return {
        "source_language": detected_src,
        "provider_used": provider_used,
        "file_type": "txt",
        "total_chunks": len(segments),
        "completed_chunks": len(segments),
        "limitations": [],
        "preview_text": reopened[:1500],
    }


def _docx_paragraph_has_drawing(paragraph) -> bool:
    for run in paragraph.runs:
        if run._element.xpath(".//*[local-name()='drawing' or local-name()='pict' or local-name()='object']"):
            return True
    return False


def _replace_docx_paragraph_text(paragraph, new_text: str):
    """Replaces paragraph text while preserving first text run style AND all embedded image/drawing runs."""
    text_runs = [
        r for r in paragraph.runs
        if not r._element.xpath(".//*[local-name()='drawing' or local-name()='pict' or local-name()='object']")
    ]
    if text_runs:
        text_runs[0].text = new_text
        for r in text_runs[1:]:
            r.text = ""
    else:
        paragraph.add_run(new_text)


def _collect_docx_tables_recursive(tables, visited_tc=None) -> List:
    if visited_tc is None:
        visited_tc = set()
    paragraphs = []
    for table in tables:
        for row in table.rows:
            for cell in row.cells:
                tc_id = id(cell._tc)
                if tc_id in visited_tc:
                    continue
                visited_tc.add(tc_id)
                for p in cell.paragraphs:
                    paragraphs.append(p)
                if cell.tables:
                    paragraphs.extend(_collect_docx_tables_recursive(cell.tables, visited_tc))
    return paragraphs


def _translate_docx(
    src_path: str,
    out_path: str,
    source_language: str,
    target_language: str,
    translator: DocumentTranslator,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> Dict:
    doc = DocxDocument(src_path)
    target_paragraphs = []
    seen_p = set()

    def _add_p(p):
        pid = id(p._p)
        if pid not in seen_p and p.text and p.text.strip():
            seen_p.add(pid)
            target_paragraphs.append(p)

    for p in doc.paragraphs:
        _add_p(p)
    for p in _collect_docx_tables_recursive(doc.tables):
        _add_p(p)
    for section in doc.sections:
        for container in (
            section.header, section.footer,
            section.first_page_header, section.first_page_footer,
            section.even_page_header, section.even_page_footer,
        ):
            if container is None:
                continue
            for p in container.paragraphs:
                _add_p(p)
            for p in _collect_docx_tables_recursive(container.tables):
                _add_p(p)

    limitations: List[str] = []
    embedded_image_count = sum(
        1 for rel in doc.part.rels.values()
        if "image" in getattr(rel, "reltype", "")
    )
    if embedded_image_count > 0:
        limitations.append(
            f"Preserved {embedded_image_count} embedded image(s)/diagram(s) in place without modifying visual graphics."
        )

    # Handle image-only DOCX via OCR appendix
    ocr_extra_texts: List[str] = []
    if not target_paragraphs and embedded_image_count > 0:
        for rel in doc.part.rels.values():
            if "image" in getattr(rel, "reltype", ""):
                try:
                    img_bytes = rel.target_part.blob
                    with Image.open(io.BytesIO(img_bytes)) as im:
                        ocr_txt, ocr_lim = _run_ocr_on_image(im, source_language)
                        if ocr_lim:
                            limitations.append(ocr_lim)
                        if ocr_txt:
                            ocr_extra_texts.append(ocr_txt)
                except Exception as exc:
                    limitations.append(f"Image OCR skipped: {exc}")

    if not target_paragraphs and not ocr_extra_texts:
        raise DocumentProcessingError("DOCX contains no extractable text or OCR-readable images")

    sample_text = "\n".join([p.text for p in target_paragraphs[:40]] + ocr_extra_texts[:10])
    detected_src = detect_document_language(sample_text, hint=source_language)

    segments: List[TextSegment] = []
    for idx, p in enumerate(target_paragraphs):
        txt = p.text.strip()
        segments.append(TextSegment(seg_id=idx, text=txt, needs_translation=is_translatable_segment(txt)))

    ocr_offset = len(segments)
    for j, otxt in enumerate(ocr_extra_texts):
        segments.append(TextSegment(seg_id=ocr_offset + j, text=otxt, needs_translation=is_translatable_segment(otxt)))

    provider_used = translator.translate_segments(segments, detected_src, target_language, progress_cb=progress_cb)

    for idx, p in enumerate(target_paragraphs):
        _replace_docx_paragraph_text(p, segments[idx].translated_text)

    if ocr_extra_texts:
        doc.add_heading("OCR Translated Image Text", level=2)
        for j in range(len(ocr_extra_texts)):
            doc.add_paragraph(segments[ocr_offset + j].translated_text)

    _atomic_save_via_temp(out_path, lambda tmp: doc.save(tmp))

    # Validation
    check_doc = DocxDocument(out_path)
    extracted_check = "\n".join(p.text for p in check_doc.paragraphs if p.text.strip())
    if not extracted_check:
        for t in check_doc.tables:
            for row in t.rows:
                for cell in row.cells:
                    if cell.text.strip():
                        extracted_check += cell.text + "\n"
    if not extracted_check.strip():
        raise DocumentProcessingError("Translated DOCX validation failed: output document has no readable text")

    return {
        "source_language": detected_src,
        "provider_used": provider_used,
        "file_type": "docx",
        "total_chunks": len(segments),
        "completed_chunks": len(segments),
        "limitations": list(dict.fromkeys(limitations)),
        "preview_text": extracted_check[:1500],
    }


def _iter_pptx_shapes(shapes):
    for shape in shapes:
        yield shape
        if hasattr(shape, "shapes"):
            yield from _iter_pptx_shapes(shape.shapes)


def _translate_pptx(
    src_path: str,
    out_path: str,
    source_language: str,
    target_language: str,
    translator: DocumentTranslator,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> Dict:
    prs = Presentation(src_path)
    if len(prs.slides) == 0:
        raise DocumentProcessingError("PPTX contains zero slides")

    para_targets = []
    text_frames_to_wrap = []
    image_count = 0

    for slide in prs.slides:
        for shape in _iter_pptx_shapes(slide.shapes):
            if getattr(shape, "shape_type", None) == 13:  # PICTURE
                image_count += 1
            if shape.has_text_frame:
                text_frames_to_wrap.append(shape.text_frame)
                for p in shape.text_frame.paragraphs:
                    if p.text and p.text.strip():
                        para_targets.append(p)
            if shape.has_table:
                for row in shape.table.rows:
                    for cell in row.cells:
                        text_frames_to_wrap.append(cell.text_frame)
                        for p in cell.text_frame.paragraphs:
                            if p.text and p.text.strip():
                                para_targets.append(p)
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            tf = slide.notes_slide.notes_text_frame
            for p in tf.paragraphs:
                if p.text and p.text.strip():
                    para_targets.append(p)

    if not para_targets:
        raise DocumentProcessingError("PPTX contains no extractable text in slides or notes")

    sample_text = "\n".join(p.text for p in para_targets[:40])
    detected_src = detect_document_language(sample_text, hint=source_language)

    segments = [
        TextSegment(seg_id=i, text=p.text.strip(), needs_translation=is_translatable_segment(p.text.strip()))
        for i, p in enumerate(para_targets)
    ]
    provider_used = translator.translate_segments(segments, detected_src, target_language, progress_cb=progress_cb)

    for tf in text_frames_to_wrap:
        try:
            tf.word_wrap = True
        except Exception:
            pass

    for idx, p in enumerate(para_targets):
        new_text = segments[idx].translated_text
        if p.runs:
            p.runs[0].text = new_text
            for r in p.runs[1:]:
                r.text = ""
        else:
            p.text = new_text

    _atomic_save_via_temp(out_path, lambda tmp: prs.save(tmp))

    # Validation
    check_prs = Presentation(out_path)
    if len(check_prs.slides) != len(prs.slides):
        raise DocumentProcessingError("Translated PPTX slide count mismatch")

    preview_lines = []
    for s_idx, slide in enumerate(check_prs.slides, start=1):
        s_texts = []
        for shape in _iter_pptx_shapes(slide.shapes):
            if shape.has_text_frame and shape.text_frame.text.strip():
                s_texts.append(shape.text_frame.text.strip())
            if shape.has_table:
                for row in shape.table.rows:
                    for cell in row.cells:
                        if cell.text.strip():
                            s_texts.append(cell.text.strip())
        if s_texts:
            preview_lines.append(f"[Slide {s_idx}] " + " | ".join(s_texts))

    if not preview_lines:
        raise DocumentProcessingError("Translated PPTX validation failed: slides contain no readable text")

    limitations = []
    if image_count > 0:
        limitations.append(f"Preserved {image_count} embedded slide image(s) without modifying raster graphics.")

    return {
        "source_language": detected_src,
        "provider_used": provider_used,
        "file_type": "pptx",
        "total_chunks": len(segments),
        "completed_chunks": len(segments),
        "limitations": limitations,
        "preview_text": "\n".join(preview_lines)[:1500],
    }


def _rect_overlaps_any(rect: fitz.Rect, boxes: List[fitz.Rect], threshold: float = 0.4) -> bool:
    area = max(1.0, rect.get_area())
    for box in boxes:
        inter = rect & box
        if not inter.is_empty and (inter.get_area() / area) >= threshold:
            return True
    return False


def _translate_pdf(
    src_path: str,
    out_path: str,
    source_language: str,
    target_language: str,
    translator: DocumentTranslator,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> Dict:
    src_doc = fitz.open(src_path)
    if len(src_doc) == 0:
        raise DocumentProcessingError("PDF contains zero pages")

    limitations: List[str] = []
    pages_plan: List[Dict] = []
    segments: List[TextSegment] = []
    seg_idx = 0
    all_sample_texts: List[str] = []
    image_ocr_cache: Dict[str, Tuple[str, Optional[str]]] = {}
    unique_diagram_ocr_runs = 0

    def _add_segment(txt: str) -> TextSegment:
        nonlocal seg_idx
        clean = re.sub(r"\s+", " ", txt).strip()
        seg = TextSegment(seg_id=seg_idx, text=clean, needs_translation=is_translatable_segment(clean))
        seg_idx += 1
        segments.append(seg)
        if len(all_sample_texts) < 60 and clean:
            all_sample_texts.append(clean)
        return seg

    for p_num, page in enumerate(src_doc, start=1):
        p_rect = page.rect
        is_landscape = p_rect.width > p_rect.height
        elements: List[Dict] = []
        table_boxes: List[fitz.Rect] = []

        # 1. Extract tables
        try:
            tables = page.find_tables()
            for tab in tables.tables:
                raw_rows = tab.extract() or []
                clean_rows = [
                    [re.sub(r"\s+", " ", str(c or "")).strip() for c in row]
                    for row in raw_rows
                    if any(str(c or "").strip() for c in row)
                ]
                if not clean_rows:
                    continue
                tbox = fitz.Rect(tab.bbox)
                table_boxes.append(tbox)
                seg_rows = [
                    [_add_segment(cell) if cell else None for cell in row]
                    for row in clean_rows
                ]
                elements.append({"y": tbox.y0, "kind": "table", "rows": seg_rows})
        except Exception as exc:
            logger.debug("PDF table detection skipped on page %d: %s", p_num, exc)

        # 2. Extract text blocks outside tables
        text_dict = page.get_text("dict") or {}
        font_sizes = []
        raw_text_blocks = []
        for blk in text_dict.get("blocks", []):
            if blk.get("type") != 0:
                continue
            brect = fitz.Rect(blk["bbox"])
            if _rect_overlaps_any(brect, table_boxes):
                continue
            lines_text = []
            blk_sizes = []
            blk_bold = False
            for line in blk.get("lines", []):
                spans_text = []
                for span in line.get("spans", []):
                    stxt = span.get("text", "")
                    if stxt.strip():
                        spans_text.append(stxt)
                        sz = float(span.get("size", 11.0))
                        blk_sizes.append(sz)
                        font_sizes.append(sz)
                        if (span.get("flags", 0) & 16) or "bold" in (span.get("font", "").lower()):
                            blk_bold = True
                if spans_text:
                    lines_text.append(" ".join(spans_text).strip())
            joined = " ".join(lines_text).strip()
            if joined:
                avg_sz = sum(blk_sizes) / len(blk_sizes) if blk_sizes else 11.0
                raw_text_blocks.append((brect.y0, brect.x0, joined, avg_sz, blk_bold))

        median_sz = sorted(font_sizes)[len(font_sizes) // 2] if font_sizes else 11.0
        native_char_count = sum(len(b[2]) for b in raw_text_blocks)

        for y0, _x0, btext, avg_sz, is_bold in raw_text_blocks:
            seg = _add_segment(btext)
            if avg_sz >= median_sz * 1.32:
                kind, level = "heading", 1
            elif (avg_sz >= median_sz * 1.12 or is_bold) and len(btext) <= 140:
                kind, level = "heading", 2
            elif btext.lstrip().startswith(("•", "-", "*", "▪", "◦")) or re.match(r"^\d+[\.)]\s+", btext):
                kind, level = "bullet", 0
            else:
                kind, level = "paragraph", 0
            elements.append({"y": y0, "kind": kind, "level": level, "seg": seg})

        # 3. Extract embedded images
        seen_xrefs = set()
        for img_info in page.get_images(full=True):
            xref = img_info[0]
            if xref in seen_xrefs:
                continue
            seen_xrefs.add(xref)
            try:
                img_dict = src_doc.extract_image(xref)
                img_bytes = img_dict.get("image")
                if not img_bytes:
                    continue
                rects = page.get_image_rects(xref)
                y_pos = rects[0].y0 if rects else 9999.0
                with Image.open(io.BytesIO(img_bytes)) as pil_im:
                    if pil_im.width < 32 or pil_im.height < 32:
                        continue
                    caption_seg = None
                    if native_char_count >= 20:
                        img_hash = hashlib.sha256(img_bytes).hexdigest()
                        if img_hash in image_ocr_cache:
                            ocr_txt, ocr_lim = image_ocr_cache[img_hash]
                        elif pil_im.width < 100 or pil_im.height < 100 or unique_diagram_ocr_runs >= 10:
                            ocr_txt, ocr_lim = "", None
                        else:
                            unique_diagram_ocr_runs += 1
                            ocr_txt, ocr_lim = _run_ocr_on_image(pil_im, source_language)
                            image_ocr_cache[img_hash] = (ocr_txt, ocr_lim)
                        if ocr_lim:
                            limitations.append(f"Page {p_num}: {ocr_lim}")
                        if ocr_txt and is_translatable_segment(ocr_txt):
                            caption_seg = _add_segment(ocr_txt)
                        else:
                            limitations.append(
                                f"Page {p_num}: embedded image/diagram preserved in original form without altering visual labels."
                            )
                elements.append({"y": y_pos, "kind": "image", "bytes": img_bytes, "caption_seg": caption_seg})
            except Exception:
                continue

        # 4. Scanned PDF page fallback via OCR when native text is absent/minimal
        if native_char_count < 20 and not table_boxes:
            pix = page.get_pixmap(dpi=200)
            png_bytes = pix.tobytes("png")
            with Image.open(io.BytesIO(png_bytes)) as page_im:
                ocr_txt, ocr_lim = _run_ocr_on_image(page_im, source_language)
                if ocr_lim:
                    limitations.append(f"Page {p_num}: {ocr_lim}")
            if ocr_txt and is_translatable_segment(ocr_txt):
                for para in [p.strip() for p in ocr_txt.split("\n") if p.strip()]:
                    seg = _add_segment(para)
                    elements.append({"y": 10.0, "kind": "paragraph", "level": 0, "seg": seg})
                limitations.append(f"Page {p_num}: scanned page processed using OCR.")
            else:
                # Preserve scanned page image intact if no OCR text found
                if not any(e["kind"] == "image" for e in elements):
                    elements.append({"y": 10.0, "kind": "image", "bytes": png_bytes, "caption_seg": None})
                limitations.append(
                    f"Page {p_num}: no readable text extracted by OCR; original page preserved as image."
                )

        elements.sort(key=lambda e: e["y"])
        pages_plan.append({
            "page_num": p_num,
            "landscape": is_landscape,
            "elements": elements,
        })

    if not segments and not any(e["kind"] == "image" for pp in pages_plan for e in pp["elements"]):
        raise DocumentProcessingError("PDF contains no extractable text or images")

    detected_src = detect_document_language("\n".join(all_sample_texts), hint=source_language)
    provider_used = translator.translate_segments(segments, detected_src, target_language, progress_cb=progress_cb)

    # Reconstruct PDF with Unicode Indic fonts
    builder = UnicodePDFBuilder(target_language)
    total_src_pages = len(pages_plan)
    tgt_lang_name = SUPPORTED_LANGUAGES.get(target_language, {}).get("name", target_language)

    for pp in pages_plan:
        p_num = pp["page_num"]
        builder.start_page(
            landscape=pp["landscape"],
            header_label=f"SIGNBRIDGE Translated Document ({tgt_lang_name}) | Original Page {p_num} of {total_src_pages}",
        )
        if not pp["elements"]:
            builder.add_caption(f"[Original Page {p_num} had no translatable text content.]")
            continue

        for el in pp["elements"]:
            kind = el["kind"]
            if kind == "heading":
                builder.add_heading(el["seg"].translated_text, level=el["level"])
            elif kind == "bullet":
                builder.add_paragraph(el["seg"].translated_text, is_bullet=True)
            elif kind == "paragraph":
                builder.add_paragraph(el["seg"].translated_text, is_bullet=False)
            elif kind == "table":
                tr_rows = [
                    [cell_seg.translated_text if cell_seg is not None else "" for cell_seg in row]
                    for row in el["rows"]
                ]
                builder.add_table(tr_rows)
            elif kind == "image":
                cap = ""
                if el.get("caption_seg") is not None:
                    cap = f"[Diagram / Image Text Translation]: {el['caption_seg'].translated_text}"
                else:
                    cap = "[Original image / diagram preserved]"
                builder.add_image_bytes(el["bytes"], caption=cap)

    unique_limitations = list(dict.fromkeys(limitations))
    if unique_limitations:
        builder.start_page(header_label=f"SIGNBRIDGE Translation Notes & Limitations ({tgt_lang_name})")
        builder.add_heading("Translation & OCR Notes", level=2)
        for note in unique_limitations:
            builder.add_paragraph(f"• {note}", is_bullet=True)

    _atomic_save_via_temp(out_path, builder.save)

    # Validation
    check_doc = fitz.open(out_path)
    if len(check_doc) < 1:
        raise DocumentProcessingError("Translated PDF validation failed: zero pages in generated file")
    extracted_check = "\n".join(pg.get_text().strip() for pg in check_doc if pg.get_text().strip())
    if not extracted_check.strip():
        raise DocumentProcessingError("Translated PDF validation failed: generated PDF contains no readable text")

    return {
        "source_language": detected_src,
        "provider_used": provider_used,
        "file_type": "pdf",
        "total_chunks": len(segments),
        "completed_chunks": len(segments),
        "limitations": unique_limitations,
        "preview_text": extracted_check[:1500],
    }


def _translate_image(
    src_path: str,
    out_path: str,
    source_language: str,
    target_language: str,
    translator: DocumentTranslator,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> Dict:
    with Image.open(src_path) as im:
        ocr_text, ocr_lim = _run_ocr_on_image(im, source_language)
        buf = io.BytesIO()
        rgb = im.convert("RGB")
        rgb.save(buf, format="PNG")
        img_bytes = buf.getvalue()

    limitations: List[str] = [
        "Original image preserved unmodified; extracted text is translated into a companion PDF document."
    ]
    if ocr_lim:
        limitations.append(ocr_lim)

    lines = [ln.strip() for ln in (ocr_text or "").splitlines() if ln.strip()]
    segments = [
        TextSegment(seg_id=i, text=ln, needs_translation=is_translatable_segment(ln))
        for i, ln in enumerate(lines)
    ]

    detected_src = detect_document_language(ocr_text, hint=source_language)
    if segments:
        provider_used = translator.translate_segments(segments, detected_src, target_language, progress_cb=progress_cb)
    else:
        provider_used = "ocr_only"
        limitations.append("No translatable text was detected by OCR inside this image; original image preserved.")
        if progress_cb:
            progress_cb(1, 1)

    tgt_lang_name = SUPPORTED_LANGUAGES.get(target_language, {}).get("name", target_language)
    builder = UnicodePDFBuilder(target_language)
    builder.start_page(header_label=f"SIGNBRIDGE Image Translation Companion ({tgt_lang_name})")
    builder.add_heading(f"Original Image & Translated Text ({tgt_lang_name})", level=1)
    builder.add_image_bytes(img_bytes, caption="[Original image preserved without modification]", max_height_mm=130.0)

    if segments:
        builder.add_heading("Translated Extracted Text", level=2)
        for seg in segments:
            builder.add_paragraph(seg.translated_text)
    else:
        builder.add_caption("No translatable text was detected by OCR in this image.")

    unique_limitations = list(dict.fromkeys(limitations))
    builder.add_heading("Translation & OCR Notes", level=2)
    for note in unique_limitations:
        builder.add_paragraph(f"• {note}", is_bullet=True)

    _atomic_save_via_temp(out_path, builder.save)

    check_doc = fitz.open(out_path)
    extracted_check = "\n".join(pg.get_text().strip() for pg in check_doc)
    if len(check_doc) < 1 or not extracted_check.strip():
        raise DocumentProcessingError("Generated image companion PDF validation failed")

    return {
        "source_language": detected_src,
        "provider_used": provider_used,
        "file_type": "pdf",
        "total_chunks": max(1, len(segments)),
        "completed_chunks": max(1, len(segments)),
        "limitations": unique_limitations,
        "preview_text": extracted_check[:1500],
    }


def _find_libreoffice_binary() -> Optional[str]:
    for cand in ("soffice", "libreoffice", "/Applications/LibreOffice.app/Contents/MacOS/soffice"):
        resolved = shutil.which(cand) if not cand.startswith("/") else (cand if os.path.isfile(cand) else None)
        if resolved:
            return resolved
    return None


def _extract_legacy_text_fallback(src_path: str) -> str:
    """Safely extracts readable UTF-8 or UTF-16LE text runs if file is text/RTF/OLE2 without LibreOffice."""
    raw = Path(src_path).read_bytes()
    # Check if someone uploaded a DOCX/PPTX zip with .doc/.ppt extension
    if raw.startswith(b"PK"):
        return ""
    # Plain text saved with .doc extension
    if b"\x00" not in raw[:512] and not raw.startswith(b"\xd0\xcf\x11\xe0"):
        best = detect_charset(raw).best()
        txt = str(best) if best is not None else raw.decode("utf-8", errors="ignore")
        if len(re.findall(r"[A-Za-z]{3,}", txt)) >= 3:
            return txt
    # Extract clean ASCII/UTF-16LE prose runs from OLE2 binary if present
    ascii_runs = re.findall(rb"[A-Za-z0-9 ,.;:!?()\-/'\"\n]{20,}", raw)
    utf16_runs = re.findall(rb"(?:[A-Za-z0-9 ,.;:!?()\-/'\"]\x00){12,}", raw)
    decoded = []
    for r in utf16_runs:
        try:
            s = r.decode("utf-16-le").strip()
            if len(re.findall(r"[A-Za-z]{2,}", s)) >= 3:
                decoded.append(s)
        except Exception:
            pass
    if not decoded:
        for r in ascii_runs:
            s = r.decode("latin-1", errors="ignore").strip()
            if len(re.findall(r"[A-Za-z]{3,}", s)) >= 4 and "Microsoft" not in s and "Root Entry" not in s:
                decoded.append(s)
    return "\n".join(dict.fromkeys(decoded))


def _translate_legacy_office(
    src_path: str,
    out_path: str,
    src_ext: str,
    source_language: str,
    target_language: str,
    translator: DocumentTranslator,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> Dict:
    target_modern_ext = "docx" if src_ext == "doc" else "pptx"
    soffice = _find_libreoffice_binary()
    if soffice:
        with tempfile.TemporaryDirectory() as tmpdir:
            proc = subprocess.run(
                [soffice, "--headless", "--convert-to", target_modern_ext, "--outdir", tmpdir, src_path],
                capture_output=True,
                text=True,
                timeout=90,
            )
            converted_files = list(Path(tmpdir).glob(f"*.{target_modern_ext}"))
            if proc.returncode == 0 and converted_files:
                converted_path = str(converted_files[0])
                modern_out = str(Path(out_path).with_suffix(f".{target_modern_ext}"))
                if target_modern_ext == "docx":
                    res = _translate_docx(converted_path, modern_out, source_language, target_language, translator, progress_cb)
                else:
                    res = _translate_pptx(converted_path, modern_out, source_language, target_language, translator, progress_cb)
                res["output_path"] = modern_out
                res["limitations"].append(f"Converted legacy .{src_ext} via LibreOffice to .{target_modern_ext}.")
                return res

    # Fallback when LibreOffice is unavailable: check if ZIP disguised or extract text to PDF fallback
    raw_head = Path(src_path).read_bytes()[:4]
    if raw_head.startswith(b"PK"):
        modern_out = str(Path(out_path).with_suffix(f".{target_modern_ext}"))
        if target_modern_ext == "docx":
            res = _translate_docx(src_path, modern_out, source_language, target_language, translator, progress_cb)
        else:
            res = _translate_pptx(src_path, modern_out, source_language, target_language, translator, progress_cb)
        res["output_path"] = modern_out
        return res

    extracted = _extract_legacy_text_fallback(src_path)
    if not extracted.strip():
        raise DocumentProcessingError(
            f"Legacy .{src_ext} conversion requires LibreOffice (soffice), which is not installed in this environment. "
            f"Please upload .{target_modern_ext} or .pdf."
        )

    detected_src = detect_document_language(extracted[:4000], hint=source_language)
    paras = [p.strip() for p in extracted.splitlines() if p.strip()]
    segments = [TextSegment(seg_id=i, text=p, needs_translation=is_translatable_segment(p)) for i, p in enumerate(paras)]
    provider_used = translator.translate_segments(segments, detected_src, target_language, progress_cb=progress_cb)

    pdf_out = str(Path(out_path).with_suffix(".pdf"))
    tgt_lang_name = SUPPORTED_LANGUAGES.get(target_language, {}).get("name", target_language)
    builder = UnicodePDFBuilder(target_language)
    builder.start_page(header_label=f"SIGNBRIDGE Translated Document ({tgt_lang_name}) [PDF Fallback for .{src_ext.upper()}]")
    for seg in segments:
        builder.add_paragraph(seg.translated_text)
    lim_msg = f"LibreOffice is not installed; legacy .{src_ext} content was extracted and rendered as a complete translated PDF fallback."
    builder.add_heading("Conversion Limitation", level=2)
    builder.add_paragraph(f"• {lim_msg}", is_bullet=True)
    _atomic_save_via_temp(pdf_out, builder.save)

    check_doc = fitz.open(pdf_out)
    extracted_check = "\n".join(pg.get_text().strip() for pg in check_doc)
    if not extracted_check.strip():
        raise DocumentProcessingError(f"Translated PDF fallback for .{src_ext} is empty")

    return {
        "source_language": detected_src,
        "provider_used": provider_used,
        "file_type": "pdf",
        "output_path": pdf_out,
        "total_chunks": len(segments),
        "completed_chunks": len(segments),
        "limitations": [lim_msg],
        "preview_text": extracted_check[:1500],
    }


# =============================================================================
# Atomic File Write & Service Orchestration
# =============================================================================

def _atomic_write_bytes(dest_path: str, data: bytes):
    parent = os.path.dirname(dest_path)
    os.makedirs(parent, exist_ok=True)
    tmp_path = os.path.join(parent, f".tmp_{uuid.uuid4().hex}_{os.path.basename(dest_path)}")
    try:
        with open(tmp_path, "wb") as f:
            f.write(data)
        os.replace(tmp_path, dest_path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def _atomic_save_via_temp(dest_path: str, save_fn: Callable[[str], None]):
    parent = os.path.dirname(dest_path)
    os.makedirs(parent, exist_ok=True)
    tmp_path = os.path.join(parent, f".tmp_{uuid.uuid4().hex}_{os.path.basename(dest_path)}")
    try:
        save_fn(tmp_path)
        if not os.path.isfile(tmp_path) or os.path.getsize(tmp_path) == 0:
            raise DocumentProcessingError("Generated output file is missing or empty")
        os.replace(tmp_path, dest_path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


FORMAT_OUTPUT_EXT = {
    "pdf": "pdf",
    "docx": "docx",
    "pptx": "pptx",
    "txt": "txt",
    "doc": "docx",
    "ppt": "pptx",
    "png": "pdf",
    "jpg": "pdf",
    "jpeg": "pdf",
}


class DocumentTranslationService:
    """
    Coordinates end-to-end document translation jobs, SQLite state persistence,
    Socket.IO room broadcasts, translation caching/reuse, and restart recovery.
    """

    def __init__(self, db, upload_folder: str, socketio=None):
        self.db = db
        self.upload_folder = os.path.abspath(upload_folder)
        self.socketio = socketio
        self.translator = DocumentTranslator(db=db)
        self._active_lock = threading.Lock()
        self._active_jobs: set = set()

    def set_socketio(self, socketio):
        self.socketio = socketio

    def resolve_source_file_path(self, content_row: Dict) -> Optional[str]:
        web_path = content_row.get("file_path", "")
        fname = os.path.basename(web_path)
        if not fname:
            return None
        root = os.path.realpath(self.upload_folder)
        candidate = os.path.realpath(os.path.join(root, fname))
        if not candidate.startswith(root + os.sep):
            return None
        return candidate

    def detect_source_language_quick(self, file_path: str, file_type: str, hint: str = "auto") -> str:
        norm_hint = normalize_lang(hint, default="auto")
        if norm_hint != "auto" and is_supported_language(norm_hint):
            return norm_hint
        ext = (file_type or "").lower()
        sample = ""
        try:
            if ext == "txt":
                raw = Path(file_path).read_bytes()[:8192]
                best = detect_charset(raw).best()
                sample = str(best) if best is not None else raw.decode("utf-8", errors="ignore")
            elif ext == "pdf":
                doc = fitz.open(file_path)
                sample = "\n".join(doc[i].get_text() for i in range(min(3, len(doc))))
            elif ext == "docx":
                d = DocxDocument(file_path)
                sample = "\n".join(p.text for p in d.paragraphs[:30] if p.text.strip())
            elif ext == "pptx":
                prs = Presentation(file_path)
                texts = []
                for slide in list(prs.slides)[:5]:
                    for sh in _iter_pptx_shapes(slide.shapes):
                        if sh.has_text_frame and sh.text_frame.text.strip():
                            texts.append(sh.text_frame.text.strip())
                sample = "\n".join(texts)
        except Exception:
            pass
        return detect_document_language(sample, hint="auto") if sample.strip() else "auto"

    def build_target_output_paths(self, content_id: int, original_filename: str, source_ext: str, target_language: str, out_ext: Optional[str] = None) -> Tuple[str, str, str]:
        """Returns (translated_file_name, relative_path_from_root, absolute_path)."""
        lang_name = SUPPORTED_LANGUAGES.get(target_language, {}).get("name", target_language)
        safe_lang = re.sub(r"[^A-Za-z0-9_-]", "", lang_name) or target_language
        stem = safe_filename_stem(original_filename)
        ext = out_ext or FORMAT_OUTPUT_EXT.get(source_ext.lower(), "pdf")
        out_name = f"{stem}_{safe_lang}.{ext}"
        rel_path = os.path.join(str(content_id), target_language, out_name)
        abs_path = os.path.join(get_translated_docs_dir(), rel_path)
        return out_name, rel_path, abs_path

    def queue_translations_for_upload(
        self,
        content_item: Dict,
        target_languages: Optional[List[str]] = None,
        auto_from_students: bool = True,
        async_run: bool = True,
    ) -> List[Dict]:
        """
        Determines distinct required target languages (from room members or explicit selection),
        skips source language, reuses existing translations, and schedules missing jobs.
        """
        room_code = content_item["room_code"]
        content_id = content_item["id"]
        src_lang = normalize_lang(content_item.get("source_language", "auto"), default="auto")
        checksum = content_item.get("source_checksum", "")

        requested: List[str] = []
        if target_languages:
            for code in target_languages:
                norm = normalize_lang(code, default="")
                if norm and is_document_translation_supported(norm) and norm not in requested:
                    requested.append(norm)
        elif auto_from_students:
            members = self.db.get_room_members(room_code)
            for m in members:
                norm = normalize_lang(m.get("preferred_language", "en"), default="")
                if norm and is_document_translation_supported(norm) and norm not in requested:
                    requested.append(norm)

        # Exclude source language when known
        if src_lang != "auto":
            requested = [lang for lang in requested if lang != src_lang]

        jobs: List[Dict] = []
        for lang in requested:
            job = self.request_translation(content_id, lang, async_run=async_run, source_checksum=checksum)
            if job:
                jobs.append(job)
        return jobs

    def request_translation(
        self,
        content_id: int,
        target_language: str,
        async_run: bool = True,
        source_checksum: str = "",
    ) -> Optional[Dict]:
        content = self.db.get_content_by_id(content_id)
        if not content:
            return None

        tgt_lang = normalize_lang(target_language, default="")
        if not is_document_translation_supported(tgt_lang):
            raise TranslationProviderError(f"Language '{target_language}' is not supported for document translation.")

        src_lang = normalize_lang(content.get("source_language", "auto"), default="auto")
        if src_lang != "auto" and src_lang == tgt_lang:
            return None

        checksum = source_checksum or content.get("source_checksum", "")
        job, created = self.db.create_or_get_translation_job(
            content_id=content_id,
            room_code=content["room_code"],
            target_language=tgt_lang,
            source_language=src_lang,
            source_checksum=checksum,
        )

        # Reuse completed translation on disk if still present
        if job["status"] == "completed":
            abs_p = resolve_translated_file_path(job.get("translated_file_path", ""))
            if abs_p and os.path.isfile(abs_p) and os.path.getsize(abs_p) > 0:
                return job
            # Missing on disk -> reset to queued and regenerate
            job = self.db.reset_translation_for_retry(job["id"])

        # Cross-content checksum cache reuse (identical file uploaded previously)
        if job["status"] == "queued" and checksum:
            reusable = self.db.find_reusable_translation(checksum, tgt_lang, exclude_content_id=content_id)
            if reusable:
                reusable_abs = resolve_translated_file_path(reusable.get("translated_file_path", ""))
                if reusable_abs and os.path.isfile(reusable_abs) and os.path.getsize(reusable_abs) > 0:
                    out_ext = reusable.get("file_type") or FORMAT_OUTPUT_EXT.get(content["file_type"].lower(), "pdf")
                    out_name, rel_path, abs_path = self.build_target_output_paths(
                        content_id, content["file_name"], content["file_type"], tgt_lang, out_ext=out_ext
                    )
                    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
                    _atomic_write_bytes(abs_path, Path(reusable_abs).read_bytes())
                    completed_job = self.db.mark_translation_completed(
                        translation_id=job["id"],
                        translated_file_name=out_name,
                        translated_file_path=rel_path,
                        file_type=out_ext,
                        provider_used=f"cache_reuse:{reusable.get('provider_used') or 'cached'}",
                        source_language=reusable.get("source_language") or src_lang,
                        total_chunks=reusable.get("total_chunks") or 1,
                        completed_chunks=reusable.get("completed_chunks") or 1,
                        limitations=reusable.get("limitations") or [],
                        source_checksum=checksum,
                    )
                    self._emit_event("document_translation_completed", completed_job)
                    return completed_job

        if job["status"] == "queued":
            if async_run:
                self._launch_background_job(job["id"])
            else:
                self.process_translation_job(job["id"])
                job = self.db.get_translation_by_id(job["id"])
        return job

    def retry_translation(self, content_id: int, target_language: str, async_run: bool = True) -> Optional[Dict]:
        tgt_lang = normalize_lang(target_language, default="")
        existing = self.db.get_translation(content_id, tgt_lang)
        if not existing:
            return self.request_translation(content_id, tgt_lang, async_run=async_run)
        if existing["status"] == "completed":
            abs_p = resolve_translated_file_path(existing.get("translated_file_path", ""))
            if abs_p and os.path.isfile(abs_p):
                return existing
        job = self.db.reset_translation_for_retry(existing["id"])
        if async_run:
            self._launch_background_job(job["id"])
        else:
            self.process_translation_job(job["id"])
            job = self.db.get_translation_by_id(job["id"])
        return job

    def recover_pending_jobs(self, async_run: bool = True) -> List[Dict]:
        """Resumes any queued/interrupted translation jobs on startup."""
        pending = self.db.recover_interrupted_translations()
        for job in pending:
            if async_run:
                self._launch_background_job(job["id"])
            else:
                self.process_translation_job(job["id"])
        return pending

    def _launch_background_job(self, translation_id: int):
        with self._active_lock:
            if translation_id in self._active_jobs:
                return
            self._active_jobs.add(translation_id)

        if self.socketio is not None:
            self.socketio.start_background_task(self.process_translation_job, translation_id)
        else:
            t = threading.Thread(target=self.process_translation_job, args=(translation_id,), daemon=True)
            t.start()

    def _emit_event(self, event_name: str, job: Dict):
        if not self.socketio or not job:
            return
        payload = serialize_translation_for_api(job)
        try:
            self.socketio.emit(event_name, payload, to=job["room_code"])
        except Exception as exc:
            logger.debug("Socket.IO emit failed for %s: %s", event_name, exc)

    def process_translation_job(self, translation_id: int) -> Optional[Dict]:
        try:
            job = self.db.get_translation_by_id(translation_id)
            if not job:
                return None
            if job["status"] == "completed":
                abs_p = resolve_translated_file_path(job.get("translated_file_path", ""))
                if abs_p and os.path.isfile(abs_p) and os.path.getsize(abs_p) > 0:
                    return job

            content = self.db.get_content_by_id(job["content_id"])
            if not content:
                return self.db.mark_translation_failed(translation_id, "Original classroom content record not found")

            src_path = self.resolve_source_file_path(content)
            if not src_path or not os.path.isfile(src_path):
                failed = self.db.mark_translation_failed(translation_id, "Original source file is missing on server")
                self._emit_event("document_translation_failed", failed)
                return failed

            ext = (content.get("file_type") or "").lower()
            valid, val_msg = validate_uploaded_file_content(src_path, ext)
            if not valid:
                failed = self.db.mark_translation_failed(translation_id, val_msg)
                self._emit_event("document_translation_failed", failed)
                return failed

            checksum = content.get("source_checksum") or compute_file_sha256(src_path)
            tgt_lang = job["target_language"]
            src_hint = content.get("source_language") or job.get("source_language") or "auto"

            self.db.update_translation_progress(translation_id, "processing", 5)
            started_job = self.db.get_translation_by_id(translation_id)
            self._emit_event("document_translation_started", started_job)

            out_name, rel_path, abs_path = self.build_target_output_paths(
                content["id"], content["file_name"], ext, tgt_lang
            )

            last_reported_pct = -1

            def on_progress(done: int, total: int):
                nonlocal last_reported_pct
                pct = 10 + int((done / max(1, total)) * 80)
                if pct != last_reported_pct and (pct - last_reported_pct >= 10 or done == total):
                    last_reported_pct = pct
                    self.db.update_translation_progress(
                        translation_id, "processing", pct, total_chunks=total, completed_chunks=done
                    )
                    prog_job = self.db.get_translation_by_id(translation_id)
                    self._emit_event("document_translation_progress", prog_job)

            if ext == "txt":
                result = _translate_txt(src_path, abs_path, src_hint, tgt_lang, self.translator, progress_cb=on_progress)
            elif ext == "docx":
                result = _translate_docx(src_path, abs_path, src_hint, tgt_lang, self.translator, progress_cb=on_progress)
            elif ext == "pptx":
                result = _translate_pptx(src_path, abs_path, src_hint, tgt_lang, self.translator, progress_cb=on_progress)
            elif ext == "pdf":
                result = _translate_pdf(src_path, abs_path, src_hint, tgt_lang, self.translator, progress_cb=on_progress)
            elif ext in ("doc", "ppt"):
                result = _translate_legacy_office(src_path, abs_path, ext, src_hint, tgt_lang, self.translator, progress_cb=on_progress)
                if result.get("output_path") and result["output_path"] != abs_path:
                    abs_path = result["output_path"]
                    out_name = os.path.basename(abs_path)
                    rel_path = os.path.join(str(content["id"]), tgt_lang, out_name)
            elif ext in ("png", "jpg", "jpeg"):
                result = _translate_image(src_path, abs_path, src_hint, tgt_lang, self.translator, progress_cb=on_progress)
            else:
                raise DocumentProcessingError(f"Unsupported file format: .{ext}")

            if not os.path.isfile(abs_path) or os.path.getsize(abs_path) == 0:
                raise DocumentProcessingError("Translated output file failed existence/size check")

            detected_src = result.get("source_language") or src_hint
            if (content.get("source_language") in (None, "", "auto")) and detected_src != "auto":
                self.db.update_content_source_language(content["id"], detected_src, source_checksum=checksum)

            completed = self.db.mark_translation_completed(
                translation_id=translation_id,
                translated_file_name=out_name,
                translated_file_path=rel_path,
                file_type=result["file_type"],
                provider_used=result["provider_used"],
                source_language=detected_src,
                total_chunks=result["total_chunks"],
                completed_chunks=result["completed_chunks"],
                limitations=result.get("limitations", []),
                source_checksum=checksum,
            )

            lang_label = SUPPORTED_LANGUAGES.get(tgt_lang, {}).get("name", tgt_lang.upper())
            notif = self.db.create_notification(
                content["room_code"],
                "teacher",
                "document_translation",
                f"✅ Translated '{content['lesson_title']}' to {lang_label} ({out_name})",
            )
            self._emit_event("document_translation_completed", completed)
            if self.socketio:
                try:
                    self.socketio.emit("notification_broadcast", notif, to=content["room_code"])
                except Exception:
                    pass
            return completed

        except Exception as exc:
            logger.error("Document translation job %s failed: %s", translation_id, exc, exc_info=True)
            failed = self.db.mark_translation_failed(translation_id, str(exc))
            if failed:
                self.db.create_notification(
                    failed["room_code"],
                    "teacher",
                    "document_translation_error",
                    f"⚠️ Translation failed for document #{failed['content_id']} ({failed['target_language'].upper()}): {str(exc)[:140]}",
                )
                self._emit_event("document_translation_failed", failed)
            return failed
        finally:
            with self._active_lock:
                self._active_jobs.discard(translation_id)


def serialize_translation_for_api(job: Dict) -> Dict:
    """Strips internal server filesystem paths and returns safe API metadata."""
    tgt = job["target_language"]
    meta = SUPPORTED_LANGUAGES.get(tgt, {})
    content_id = job["content_id"]
    status = job["status"]
    return {
        "id": job["id"],
        "content_id": content_id,
        "room_code": job["room_code"],
        "source_language": job["source_language"],
        "target_language": tgt,
        "target_language_name": meta.get("name", tgt.upper()),
        "target_language_native": meta.get("native", tgt.upper()),
        "translated_file_name": job.get("translated_file_name"),
        "file_type": job.get("file_type"),
        "status": status,
        "progress": job.get("progress", 0),
        "total_chunks": job.get("total_chunks", 0),
        "completed_chunks": job.get("completed_chunks", 0),
        "limitations": job.get("limitations") or [],
        "error_message": job.get("error_message"),
        "provider_used": job.get("provider_used"),
        "created_at": job.get("created_at"),
        "updated_at": job.get("updated_at"),
        "completed_at": job.get("completed_at"),
        "download_url": f"/api/documents/download/{content_id}/{tgt}" if status == "completed" else None,
        "preview_url": f"/api/documents/preview/{content_id}/{tgt}" if status == "completed" else None,
    }


def extract_preview_text(file_path: str, file_type: str, max_chars: int = 3500) -> str:
    """Extracts safe preview text from a completed translated file."""
    ext = (file_type or "").lower()
    if ext == "txt":
        return Path(file_path).read_text(encoding="utf-8", errors="replace")[:max_chars]
    if ext == "pdf":
        doc = fitz.open(file_path)
        parts = [pg.get_text().strip() for pg in list(doc)[:5] if pg.get_text().strip()]
        return "\n\n".join(parts)[:max_chars]
    if ext == "docx":
        d = DocxDocument(file_path)
        parts = [p.text.strip() for p in d.paragraphs if p.text.strip()]
        for t in d.tables:
            for row in t.rows:
                row_txt = " | ".join(c.text.strip() for c in row.cells if c.text.strip())
                if row_txt:
                    parts.append(row_txt)
        return "\n".join(parts)[:max_chars]
    if ext == "pptx":
        prs = Presentation(file_path)
        parts = []
        for idx, slide in enumerate(prs.slides, start=1):
            slide_lines = []
            for sh in _iter_pptx_shapes(slide.shapes):
                if sh.has_text_frame and sh.text_frame.text.strip():
                    slide_lines.append(sh.text_frame.text.strip())
                if sh.has_table:
                    for row in sh.table.rows:
                        rtxt = " | ".join(c.text.strip() for c in row.cells if c.text.strip())
                        if rtxt:
                            slide_lines.append(rtxt)
            if slide_lines:
                parts.append(f"--- Slide {idx} ---\n" + "\n".join(slide_lines))
        return "\n\n".join(parts)[:max_chars]
    return ""
