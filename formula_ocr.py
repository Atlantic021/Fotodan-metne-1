from __future__ import annotations

import io
import os
import cv2
import numpy as np
from PIL import Image

try:
    from pix2tex.cli import LatexOCR
    _PIX2TEX_MODEL: LatexOCR | None = None
except Exception:
    LatexOCR = None
    _PIX2TEX_MODEL = None

try:
    from google import genai
    from google.genai import types
except Exception:
    genai = None
    types = None


def _get_pix2tex() -> LatexOCR | None:
    global _PIX2TEX_MODEL
    if LatexOCR is None:
        return None
    if _PIX2TEX_MODEL is None:
        try:
            _PIX2TEX_MODEL = LatexOCR()
        except Exception:
            return None
    return _PIX2TEX_MODEL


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

    resolved_key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
    if resolved_key and genai is not None and types is not None:
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        client = genai.Client(api_key=resolved_key)
        resp = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[
                types.Part.from_bytes(data=buf.getvalue(), mime_type="image/png"),
                "Bu matematik/fizik formülünü yalnızca saf LaTeX olarak döndür. Açıklama veya ``` yazma.",
            ],
            config=types.GenerateContentConfig(temperature=0.0),
        )
        text = (resp.text or "").strip().strip("$")
        return {"latex": text, "engine": "gemini-fallback"}

    return {"latex": "", "engine": "none"}