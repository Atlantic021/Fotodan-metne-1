from __future__ import annotations

import io
import os
import re
from dataclasses import asdict, dataclass

import cv2
import numpy as np
from PIL import Image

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


@dataclass
class FormulaCandidate:
    latex: str
    confidence: float
    source: str  # "pix2tex" | "gemini-fallback"


def _call_gemini_formula(pil_img: Image.Image, api_key: str | None = None) -> str:
    resolved_key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
    if not (resolved_key and genai is not None and types is not None):
        return ""

    try:
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        client = genai.Client(api_key=resolved_key)
        model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()

        resp = client.models.generate_content(
            model=model_name,
            contents=[
                types.Part.from_bytes(data=buf.getvalue(), mime_type="image/png"),
                "Bu matematik/fizik formülünü yalnızca saf LaTeX olarak döndür. Açıklama veya ``` yazma.",
            ],
            config=types.GenerateContentConfig(temperature=0.0),
        )
        return (resp.text or "").strip().strip("$")
    except Exception:
        return ""


def formula_to_latex(crop_bgr: np.ndarray, api_key: str | None = None) -> dict:
    """Kırpılmış formül görselini önce Pix2Tex, yoksa Gemini ile LaTeX'e çevirir."""
    pil_img = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))

    model = _get_pix2tex()
    if model is not None:
        try:
            latex_str = str(model(pil_img)).strip()
            if latex_str:
                return {"latex": latex_str, "engine": "pix2tex"}
        except Exception:
            pass

    text = _call_gemini_formula(pil_img, api_key=api_key)
    if text:
        return {"latex": text, "engine": "gemini-fallback"}

    return {"latex": "", "engine": "none"}


def extract_formula_with_candidates(
    crop_bgr: np.ndarray,
    api_key: str | None = None,
    review_threshold: float = 0.75,
) -> dict:
    """pix2tex ve Gemini çıktılarını puanlayıp güven skoru + aday listesi döndürür."""
    if crop_bgr is None or crop_bgr.size == 0:
        return {
            "latex": "",
            "confidence": 0.0,
            "engine": "none",
            "needs_review": True,
            "candidates": [],
        }

    pil_img = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
    candidates: list[FormulaCandidate] = []

    model = _get_pix2tex()
    if model is not None:
        try:
            raw_tex = str(model(pil_img) or "").strip()
            if raw_tex:
                candidates.append(
                    FormulaCandidate(
                        latex=raw_tex,
                        confidence=_score_latex(raw_tex, 0.72),
                        source="pix2tex",
                    )
                )
        except Exception:
            pass

    gem_tex = _call_gemini_formula(pil_img, api_key=api_key)
    if gem_tex:
        candidates.append(
            FormulaCandidate(
                latex=gem_tex,
                confidence=_score_latex(gem_tex, 0.78),
                source="gemini-fallback",
            )
        )

    if not candidates:
        return {
            "latex": "",
            "confidence": 0.0,
            "engine": "none",
            "needs_review": True,
            "candidates": [],
        }

    best = max(candidates, key=lambda c: c.confidence)
    return {
        "latex": best.latex,
        "confidence": best.confidence,
        "engine": best.source,
        "needs_review": best.confidence < review_threshold,
        "candidates": [asdict(c) for c in candidates],
    }