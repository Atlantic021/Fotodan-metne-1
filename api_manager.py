from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from typing import Any

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None  # type: ignore[assignment]
    np = None  # type: ignore[assignment]

try:
    from google import genai
except Exception:
    genai = None  # type: ignore[assignment]

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


DEFAULT_CACHE_TTL_SECONDS = 86400 * 30
_GEMINI_CLIENTS: dict[str, Any] = {}
_GEMINI_CLIENT_LOCK = threading.Lock()

# 1M token başına tahmini USD fiyatları (Aralık 2026 itibarıyla)
_MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.8-flash": (0.75, 3.75),
    "gemini-3.6-flash": (0.75, 3.75),
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "ollama": (0.0, 0.0),
    "groq": (0.0, 0.0),
}


def resolve_default_api_mode() -> str:
    mode = (os.getenv("API_MODE") or "eco").strip().lower()
    return mode if mode in {"offline", "eco", "quality"} else "eco"


def resolve_default_cache_enabled() -> bool:
    raw = (os.getenv("API_CACHE_ENABLED") or "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def resolve_default_max_calls(api_mode: str) -> int:
    mode = (api_mode or "eco").strip().lower()
    if mode == "offline":
        return 0
    if mode == "eco":
        return 1
    env_val = (os.getenv("MAX_API_CALLS_PER_RUN") or "").strip()
    if env_val.isdigit() and int(env_val) > 0:
        return int(env_val)
    return 6


class APICache:
    """SQLite tabanlı, deterministik SHA-256 disk önbelleği."""

    def __init__(self, db_path: str | None = None):
        resolved_path = db_path or os.getenv("API_CACHE_PATH", ".cache/api_cache.sqlite")
        self.db_path = resolved_path
        parent = os.path.dirname(self.db_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, timeout=10.0)

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cache (
                    key TEXT PRIMARY KEY,
                    namespace TEXT,
                    value_json TEXT,
                    created_at REAL
                )
                """
            )
            conn.commit()

    @staticmethod
    def make_hash(namespace: str, payload: dict | list | bytes | str) -> str:
        hasher = hashlib.sha256()
        hasher.update(namespace.encode("utf-8"))
        hasher.update(b"\x00")
        if isinstance(payload, bytes):
            hasher.update(payload)
        elif isinstance(payload, str):
            hasher.update(payload.encode("utf-8"))
        else:
            canonical = json.dumps(
                payload,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            hasher.update(canonical.encode("utf-8"))
        return hasher.hexdigest()

    def get(self, key: str, ttl_seconds: int = DEFAULT_CACHE_TTL_SECONDS) -> dict | None:
        now = time.time()
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT value_json, created_at FROM cache WHERE key = ?",
                (key,),
            ).fetchone()
            if row is None:
                return None
            value_json, created_at = row
            if ttl_seconds > 0 and (now - float(created_at)) > ttl_seconds:
                conn.execute("DELETE FROM cache WHERE key = ?", (key,))
                conn.commit()
                return None
        try:
            data = json.loads(value_json)
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    def set(self, key: str, namespace: str, value: dict) -> None:
        serialized = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO cache (key, namespace, value_json, created_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    namespace = excluded.namespace,
                    value_json = excluded.value_json,
                    created_at = excluded.created_at
                """,
                (key, namespace, serialized, time.time()),
            )
            conn.commit()

    def clear(self) -> int:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM cache")
            conn.commit()
            return int(cur.rowcount or 0)


@dataclass
class RunUsageTracker:
    """Çalıştırma bazlı API bütçesi, circuit breaker ve token/maliyet telemetrisi."""

    api_mode: str = "eco"
    max_api_calls: int | None = None
    use_cache: bool = True
    api_calls: int = 0
    cache_hits: int = 0
    blocked_by_budget: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0
    providers_used: list[str] = field(default_factory=list)
    circuit_open_providers: set[str] = field(default_factory=set)
    _total_cost_usd: float = field(default=0.0, init=False, repr=False)

    def __post_init__(self) -> None:
        self.api_mode = (self.api_mode or "eco").strip().lower()
        if self.api_mode not in {"offline", "eco", "quality"}:
            self.api_mode = "eco"
        if self.max_api_calls is None:
            self.max_api_calls = resolve_default_max_calls(self.api_mode)
        else:
            self.max_api_calls = max(0, int(self.max_api_calls))

    def can_call(self, provider: str = "gemini") -> bool:
        prov = (provider or "gemini").strip().lower()
        if self.api_mode == "offline":
            self.blocked_by_budget += 1
            return False
        if prov in self.circuit_open_providers:
            return False
        if self.api_calls >= int(self.max_api_calls):
            self.blocked_by_budget += 1
            return False
        return True

    def record_call(
        self,
        provider: str,
        model: str = "",
        input_tokens: int = 0,
        output_tokens: int = 0,
        thought_tokens: int = 0,
        *,
        count_toward_budget: bool = True,
    ) -> None:
        prov = (provider or "unknown").strip().lower()
        in_tok = max(0, int(input_tokens or 0))
        out_tok = max(0, int(output_tokens or 0))
        th_tok = max(0, int(thought_tokens or 0))

        if count_toward_budget:
            self.api_calls += 1
        self.input_tokens += in_tok
        self.output_tokens += out_tok
        self.thought_tokens += th_tok
        label = f"{prov}:{model}" if model else prov
        if label not in self.providers_used:
            self.providers_used.append(label)

        in_rate, out_rate = self._lookup_rates(prov, model)
        self._total_cost_usd += (in_tok * in_rate + (out_tok + th_tok) * out_rate) / 1_000_000.0

    def record_cache_hit(self) -> None:
        self.cache_hits += 1

    def trip_circuit(self, provider: str) -> None:
        prov = (provider or "").strip().lower()
        if prov:
            self.circuit_open_providers.add(prov)

    @staticmethod
    def _lookup_rates(provider: str, model: str) -> tuple[float, float]:
        prov = (provider or "").strip().lower()
        if prov in {"ollama", "local", "groq"}:
            return (0.0, 0.0)
        mdl = (model or "").strip().lower()
        for prefix, rates in _MODEL_PRICING_PER_1M.items():
            if prefix in mdl:
                return rates
        return _MODEL_PRICING_PER_1M["gemini-3.5-flash-lite"]

    def estimate_cost_usd(self) -> float:
        return round(self._total_cost_usd, 6)

    def summary_markdown(self) -> str:
        prov_text = ", ".join(self.providers_used) if self.providers_used else "yok"
        parts = [
            f"**API Modu:** `{self.api_mode}`",
            f"**API Çağrısı:** `{self.api_calls}/{self.max_api_calls}`",
            f"**Önbellek:** `{self.cache_hits}`",
            f"**Token:** `{self.input_tokens}/{self.output_tokens}`",
        ]
        if self.thought_tokens:
            parts.append(f"**Düşünme Token:** `{self.thought_tokens}`")
        if self.blocked_by_budget:
            parts.append(f"**Bütçe Engeli:** `{self.blocked_by_budget}`")
        if self.circuit_open_providers:
            open_str = ", ".join(sorted(self.circuit_open_providers))
            parts.append(f"**Devre Kesici:** `{open_str}`")
        parts.append(f"**Sağlayıcı:** `{prov_text}`")
        parts.append(f"**Tahmini Maliyet:** `${self.estimate_cost_usd():.5f}`")
        return " | ".join(parts)


def get_gemini_client(api_key: str) -> Any:
    """Aynı API anahtarı için Gemini istemcisini singleton olarak döndürür."""
    cleaned_key = (api_key or "").strip()
    if not cleaned_key or genai is None:
        return None
    with _GEMINI_CLIENT_LOCK:
        client = _GEMINI_CLIENTS.get(cleaned_key)
        if client is None:
            client = genai.Client(api_key=cleaned_key)
            _GEMINI_CLIENTS[cleaned_key] = client
        return client


def is_quota_or_auth_error(exc: Exception) -> bool:
    """Kota (429/RESOURCE_EXHAUSTED) veya kimlik doğrulama (401/403) hatası mı?"""
    msg = str(exc).upper()
    return any(
        token in msg
        for token in (
            "429",
            "RESOURCE_EXHAUSTED",
            "QUOTA",
            "401",
            "403",
            "API_KEY_INVALID",
            "PERMISSION_DENIED",
            "UNAUTHENTICATED",
        )
    )


def is_transient_server_error(exc: Exception) -> bool:
    """Yalnızca geçici sunucu hatası (503/500/502/timeout) mı?"""
    if is_quota_or_auth_error(exc):
        return False
    msg = str(exc).upper()
    return any(
        token in msg
        for token in (
            "503",
            "UNAVAILABLE",
            "HIGH DEMAND",
            "DEADLINE",
            "TIMEOUT",
            "500",
            "502",
        )
    )


def extract_gemini_usage_tokens(response: Any) -> tuple[int, int, int]:
    """google-genai yanıtından (input_tokens, output_tokens, thought_tokens) döndürür."""
    meta = getattr(response, "usage_metadata", None)
    if meta is None:
        return (0, 0, 0)
    in_tok = int(getattr(meta, "prompt_token_count", 0) or 0)
    out_tok = int(getattr(meta, "candidates_token_count", 0) or 0)
    th_tok = int(getattr(meta, "thoughts_token_count", 0) or 0)
    return (in_tok, out_tok, th_tok)


def build_gemini_config(
    types_module: Any,
    model_name: str,
    *,
    json_mode: bool = False,
    max_output_tokens: int | None = None,
    system_instruction: str | None = None,
) -> Any:
    """
    Gemini 3.5+/3.8 uyumlu GenerateContentConfig üretir:
    - Deprecated temperature parametresini göndermez.
    - thinking_budget=0 (400 hatası) yerine modele uygun thinking_level kullanır:
      gemini-3.5-flash-lite / 3.1-flash-lite / 3.6-flash -> MINIMAL
      gemini-3.8-flash -> LOW (MINIMAL desteklemez)
    """
    kwargs: dict[str, Any] = {}
    if json_mode:
        kwargs["response_mime_type"] = "application/json"
    if max_output_tokens is not None and max_output_tokens > 0:
        kwargs["max_output_tokens"] = int(max_output_tokens)
    if system_instruction:
        kwargs["system_instruction"] = system_instruction

    mdl = (model_name or "").strip().lower()
    thinking_cls = getattr(types_module, "ThinkingConfig", None)
    if thinking_cls is not None:
        level: str | None = None
        if "3.8-flash" in mdl:
            level = "LOW"
        elif any(tag in mdl for tag in ("3.5-flash-lite", "3.1-flash-lite", "3.6-flash")):
            level = "MINIMAL"
        if level is not None:
            try:
                kwargs["thinking_config"] = thinking_cls(thinking_level=level)
            except Exception:
                # Eski SDK sürümü thinking_level alanını desteklemiyorsa zarifçe atla
                pass

    return types_module.GenerateContentConfig(**kwargs)


def compress_crop_for_vision(
    crop_bgr: Any,
    max_side: int = 512,
    grayscale: bool = True,
    jpeg_quality: int = 82,
    pad_px: int = 8,
) -> tuple[bytes, str]:
    """
    Vision API token ve bant genişliği maliyetini azaltmak için kırpmayı:
    1. Beyaz kenar boşluklarından sıkıca kırpar (small padding ile),
    2. En uzun kenarını max_side piksele küçültür,
    3. İsteğe bağlı gri tonlamaya çevirip JPEG olarak kodlar.
    """
    if cv2 is None or np is None or crop_bgr is None or getattr(crop_bgr, "size", 0) == 0:
        return (b"", "image/jpeg")

    img = crop_bgr
    if img.ndim == 3 and img.shape[2] == 4:
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        img = (img[:, :, :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)

    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()

    coords = cv2.findNonZero((gray < 245).astype(np.uint8))
    if coords is not None:
        x, y, cw, ch = cv2.boundingRect(coords)
        h_full, w_full = gray.shape[:2]
        x1 = max(0, x - pad_px)
        y1 = max(0, y - pad_px)
        x2 = min(w_full, x + cw + pad_px)
        y2 = min(h_full, y + ch + pad_px)
        if x2 > x1 and y2 > y1:
            img = img[y1:y2, x1:x2]
            gray = gray[y1:y2, x1:x2]

    work = gray if grayscale else img
    if not grayscale and work.ndim == 2:
        work = cv2.cvtColor(work, cv2.COLOR_GRAY2BGR)

    h, w = work.shape[:2]
    longest = max(h, w)
    if longest > max_side and max_side > 0:
        scale = max_side / float(longest)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        work = cv2.resize(work, (new_w, new_h), interpolation=cv2.INTER_AREA)

    quality = max(30, min(95, int(jpeg_quality)))
    ok, buf = cv2.imencode(".jpg", work, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return (b"", "image/jpeg")
    return (buf.tobytes(), "image/jpeg")
