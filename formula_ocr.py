from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass

import cv2
import numpy as np
from PIL import Image

from api_manager import (
    APICache,
    RunUsageTracker,
    build_gemini_config,
    compress_crop_for_vision,
    extract_gemini_usage_tokens,
    get_gemini_client,
    is_quota_or_auth_error,
)

try:
    from pix2tex.cli import LatexOCR
    _PIX2TEX_MODEL = None
except Exception:
    LatexOCR = None
    _PIX2TEX_MODEL = None

try:
    from google import genai
    from google.genai import types
except Exception:
    genai = None
    types = None


_ALLOWED_MATH_WORDS = {"sqrt", "sin", "cos", "tan", "cot", "sec", "csc", "log", "ln", "lim", "exp", "abs"}
_SIMPLE_MATH_HINT_RE = re.compile(
    r"(=|\+|-|\*|/|\^|_|<=|>=|!=|\bsqrt\b|\b(?:sin|cos|tan|cot|log|ln)\b)"
)
_WORD_4PLUS_RE = re.compile(r"\b[a-zA-ZçğıöşüÇĞİÖŞÜ]{4,}\b")
_MATH_FUNC_RE = re.compile(r"(?<!\\)\b(sin|cos|tan|cot|sec|csc|log|ln|lim)\b")


def _get_pix2tex():
    global _PIX2TEX_MODEL
    if LatexOCR is None:
        return None
    if _PIX2TEX_MODEL is None:
        try:
            _PIX2TEX_MODEL = LatexOCR()
        except Exception:
            return None
    return _PIX2TEX_MODEL


def _score_latex(latex: str, base: float) -> float:
    cleaned = (latex or "").strip()
    if not cleaned:
        return 0.0

    score = base
    if re.search(r"(\\frac|\\int|\\sum|\\lim|\\sqrt|=|\^|_)", cleaned):
        score += 0.12
    if "```" in cleaned or len(cleaned) > 240:
        score -= 0.25
    return round(max(0.0, min(0.99, score)), 3)


def ocr_text_to_simple_latex(ocr_text: str, ocr_conf: float) -> tuple[str, float]:
    """
    Tier 0 — Yerel OCR-to-LaTeX dönüştürücü (0 API).
    Yalnızca yüksek güvenli (ocr_conf >= 0.85), tek satırlı ve temiz cebirsel ifadeleri çevirir.
    """
    if float(ocr_conf or 0.0) < 0.85:
        return ("", 0.0)

    raw = (ocr_text or "").strip()
    if not raw or "\n" in raw or len(raw) < 3 or len(raw) > 80:
        return ("", 0.0)

    if any(bad in raw for bad in ("```", "??", "§", "|")):
        return ("", 0.0)

    if not _SIMPLE_MATH_HINT_RE.search(raw):
        return ("", 0.0)

    prose_words = [
        w for w in _WORD_4PLUS_RE.findall(raw) if w.lower() not in _ALLOWED_MATH_WORDS
    ]
    if len(prose_words) > 2:
        return ("", 0.0)

    latex = raw
    latex = latex.replace("<=", r"\leq ").replace(">=", r"\geq ").replace("!=", r"\neq ")
    latex = re.sub(r"\bsqrt\s*\(([^()]+)\)", r"\\sqrt{\1}", latex)
    latex = _MATH_FUNC_RE.sub(r"\\\1", latex)
    latex = re.sub(r"\s*\*\s*", r" \\cdot ", latex)
    latex = re.sub(r"\s{2,}", " ", latex).strip()

    if not latex:
        return ("", 0.0)

    return (latex, round(min(0.92, float(ocr_conf)), 3))


@dataclass
class FormulaCandidate:
    latex: str
    confidence: float
    source: str  # "ocr-local" | "pix2tex" | "gemini-fallback"


def _to_bgr_array(img: np.ndarray | Image.Image) -> np.ndarray:
    if isinstance(img, Image.Image):
        rgb = np.array(img.convert("RGB"))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return _ensure_bgr_3ch(img)


def _ensure_bgr_3ch(img: np.ndarray) -> np.ndarray:
    """2D gri veya 4-kanallı BGRA girdiyi beyaz zemin üzerinde 3-kanallı BGR'ye dönüştürür."""
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.ndim == 3 and img.shape[2] == 4:
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        return (img[:, :, :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
    return img


def _call_gemini_formula(
    img_input: np.ndarray | Image.Image,
    api_key: str | None = None,
    usage: RunUsageTracker | None = None,
    cache: APICache | None = None,
) -> tuple[str, bool]:
    """
    Sıkıştırılmış formül görselini önbellek ve bütçe korumalı olarak Gemini'ye gönderir.
    Dönüş: (latex_metni, cache_hit_mi)
    """
    bgr = _to_bgr_array(img_input)
    img_bytes, mime_type = compress_crop_for_vision(
        bgr, max_side=512, grayscale=True, jpeg_quality=82
    )
    if not img_bytes:
        return ("", False)

    model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    cache_key = APICache.make_hash("formula_ocr", model_name.encode("utf-8") + b"|" + img_bytes)

    if cache is not None:
        cached = cache.get(cache_key)
        if cached and (cached.get("latex") or "").strip():
            if usage is not None:
                usage.record_cache_hit()
            return (str(cached["latex"]).strip(), True)

    resolved_key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
    if not (resolved_key and genai is not None and types is not None):
        return ("", False)

    if usage is not None and not usage.can_call("gemini"):
        return ("", False)

    client = get_gemini_client(resolved_key)
    if client is None:
        return ("", False)

    try:
        config = build_gemini_config(types, model_name, max_output_tokens=256)
        resp = client.models.generate_content(
            model=model_name,
            contents=[
                types.Part.from_bytes(data=img_bytes, mime_type=mime_type),
                "Bu matematik/fizik formülünü yalnızca saf LaTeX olarak döndür. Açıklama veya ``` yazma.",
            ],
            config=config,
        )
        in_tok, out_tok, th_tok = extract_gemini_usage_tokens(resp)
        if usage is not None:
            usage.record_call(
                "gemini",
                model=model_name,
                input_tokens=in_tok,
                output_tokens=out_tok,
                thought_tokens=th_tok,
            )

        cleaned = (getattr(resp, "text", None) or "").strip()
        cleaned = re.sub(r"```(?:latex|tex)?", "", cleaned, flags=re.IGNORECASE).replace("```", "")
        cleaned = cleaned.strip().strip("$").strip()
        if cleaned and cache is not None:
            cache.set(cache_key, "formula_ocr", {"latex": cleaned})
        return (cleaned, False)
    except Exception as exc:
        if usage is not None and is_quota_or_auth_error(exc):
            usage.trip_circuit("gemini")
        return ("", False)


def _format_result(
    candidates: list[FormulaCandidate],
    review_threshold: float,
    *,
    needs_api_batch: bool = False,
    cached: bool = False,
) -> dict:
    if not candidates:
        return {
            "latex": "",
            "confidence": 0.0,
            "engine": "none",
            "needs_review": True,
            "needs_api_batch": needs_api_batch,
            "cached": cached,
            "candidates": [],
        }

    best = max(candidates, key=lambda c: c.confidence)
    return {
        "latex": best.latex,
        "confidence": best.confidence,
        "engine": best.source,
        "needs_review": best.confidence < review_threshold,
        "needs_api_batch": needs_api_batch,
        "cached": cached,
        "candidates": [asdict(c) for c in candidates],
    }


def extract_formula_with_candidates(
    crop_bgr: np.ndarray,
    api_key: str | None = None,
    review_threshold: float = 0.75,
    allow_api: bool = True,
    ocr_hint_text: str = "",
    ocr_hint_conf: float = 0.0,
    usage: RunUsageTracker | None = None,
    cache: APICache | None = None,
) -> dict:
    """
    3 katmanlı yerel-öncelikli formül OCR:
      Tier 0: Yüksek güvenli basit ifadelerde yerel OCR-to-LaTeX (0 API)
      Tier 1: Yerel pix2tex modeli (0 API)
      Tier 2: Yerel katmanlar yetersizse ve allow_api=True ise önbellekli + bütçeli Gemini fallback
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return _format_result([], review_threshold, needs_api_batch=False, cached=False)

    crop_bgr = _ensure_bgr_3ch(crop_bgr)
    candidates: list[FormulaCandidate] = []

    # Tier 0: Yerel OCR-to-LaTeX
    simple_tex, simple_conf = ocr_text_to_simple_latex(ocr_hint_text, ocr_hint_conf)
    if simple_tex:
        candidates.append(
            FormulaCandidate(
                latex=simple_tex,
                confidence=simple_conf,
                source="ocr-local",
            )
        )
        if simple_conf >= review_threshold:
            return _format_result(candidates, review_threshold, needs_api_batch=False, cached=False)

    # Tier 1: Yerel sinirsel model (pix2tex)
    pil_img = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
    model = _get_pix2tex()
    if model is not None:
        try:
            raw_tex = str(model(pil_img) or "").strip()
            if raw_tex:
                pix_conf = _score_latex(raw_tex, 0.72)
                candidates.append(
                    FormulaCandidate(
                        latex=raw_tex,
                        confidence=pix_conf,
                        source="pix2tex",
                    )
                )
        except Exception:
            pass

    if candidates and max(c.confidence for c in candidates) >= review_threshold:
        return _format_result(candidates, review_threshold, needs_api_batch=False, cached=False)

    # Yerel sonuçlar yetersiz; allow_api=False ise API çağırmadan batch adayı olarak işaretle
    if not allow_api:
        return _format_result(candidates, review_threshold, needs_api_batch=True, cached=False)

    # Tier 2: Koşullu, önbellekli, bütçe korumalı Gemini fallback
    gem_tex, was_cached = _call_gemini_formula(
        crop_bgr,
        api_key=api_key,
        usage=usage,
        cache=cache,
    )
    if gem_tex:
        candidates.append(
            FormulaCandidate(
                latex=gem_tex,
                confidence=_score_latex(gem_tex, 0.78),
                source="gemini-fallback",
            )
        )

    best_conf = max((c.confidence for c in candidates), default=0.0)
    return _format_result(
        candidates,
        review_threshold,
        needs_api_batch=best_conf < review_threshold,
        cached=was_cached,
    )


def formula_to_latex(
    crop_bgr: np.ndarray,
    api_key: str | None = None,
    allow_api: bool = True,
    ocr_hint_text: str = "",
    ocr_hint_conf: float = 0.0,
    usage: RunUsageTracker | None = None,
    cache: APICache | None = None,
) -> dict:
    """Kırpılmış formül görselini yerel-öncelikli (OCR-local -> pix2tex -> Gemini) LaTeX'e çevirir."""
    res = extract_formula_with_candidates(
        crop_bgr,
        api_key=api_key,
        allow_api=allow_api,
        ocr_hint_text=ocr_hint_text,
        ocr_hint_conf=ocr_hint_conf,
        usage=usage,
        cache=cache,
    )
    return {"latex": res["latex"], "engine": res["engine"]}