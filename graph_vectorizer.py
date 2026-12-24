from __future__ import annotations

import os
import re

import cv2
import numpy as np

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
    from google import genai
    from google.genai import types
except Exception:
    genai = None
    types = None


def _sanitize_svg(raw_text: str) -> str:
    """LLM çıktısından saf, güvenli ve geçerli bir <svg>...</svg> bloğu ayıklar."""
    if not raw_text:
        return ""

    cleaned = re.sub(r"```(?:svg|xml|html)?", "", raw_text, flags=re.IGNORECASE).replace("```", "")
    match = re.search(r"<svg\b[\s\S]*?</svg>", cleaned, flags=re.IGNORECASE)
    if not match:
        return ""

    svg = match.group(0).strip()

    # Güvenlik temizliği (WeasyPrint / tarayıcı uyumluluğu)
    svg = re.sub(r"<script\b[\s\S]*?</script>", "", svg, flags=re.IGNORECASE)
    svg = re.sub(r"<foreignObject\b[\s\S]*?</foreignObject>", "", svg, flags=re.IGNORECASE)
    svg = re.sub(r"\son\w+\s*=\s*(['\"]).*?\1", "", svg, flags=re.IGNORECASE)
    svg = re.sub(r"javascript:", "", svg, flags=re.IGNORECASE)

    open_tag_match = re.match(r"<svg\b[^>]*>", svg, flags=re.IGNORECASE)
    if not open_tag_match:
        return ""

    open_tag = open_tag_match.group(0)
    new_open_tag = open_tag

    if "xmlns=" not in new_open_tag.lower():
        new_open_tag = new_open_tag[:-1] + ' xmlns="http://www.w3.org/2000/svg">'

    if "viewbox=" not in new_open_tag.lower():
        w_m = re.search(r'\bwidth=["\'](\d+(?:\.\d+)?)', new_open_tag, flags=re.IGNORECASE)
        h_m = re.search(r'\bheight=["\'](\d+(?:\.\d+)?)', new_open_tag, flags=re.IGNORECASE)
        vb_w = int(float(w_m.group(1))) if w_m else 600
        vb_h = int(float(h_m.group(1))) if h_m else 400
        new_open_tag = new_open_tag[:-1] + f' viewBox="0 0 {vb_w} {vb_h}">'

    return new_open_tag + svg[len(open_tag):]


def _prepare_clean_crop(crop_bgr: np.ndarray) -> np.ndarray:
    """Gönderilecek kırpmada arka planı beyazlatır ve soluk çizgileri belirginleştirir."""
    if crop_bgr.ndim == 2:
        bgr = cv2.cvtColor(crop_bgr, cv2.COLOR_GRAY2BGR)
    elif crop_bgr.shape[2] == 4:
        alpha = crop_bgr[:, :, 3:4].astype(np.float32) / 255.0
        bgr = (crop_bgr[:, :, :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
    else:
        bgr = crop_bgr.copy()

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    bgr[gray >= 235] = (255, 255, 255)
    return bgr


def _call_gemini_svg(
    crop_bgr: np.ndarray,
    api_key: str | None = None,
    usage: RunUsageTracker | None = None,
    cache: APICache | None = None,
) -> tuple[str, bool]:
    """El çizimi grafiği/diyagramı önbellekli ve bütçe korumalı Gemini Vision ile SVG'ye çizer."""
    img_bytes, mime_type = compress_crop_for_vision(
        crop_bgr, max_side=768, grayscale=False, jpeg_quality=82
    )
    if not img_bytes:
        return ("", False)

    model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    cache_key = APICache.make_hash("svg_vectorize", model_name.encode("utf-8") + b"|" + img_bytes)

    if cache is not None:
        cached = cache.get(cache_key)
        if cached and (cached.get("svg") or "").strip():
            if usage is not None:
                usage.record_cache_hit()
            return (str(cached["svg"]), True)

    resolved_key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
    if not (resolved_key and genai is not None and types is not None):
        return ("", False)

    if usage is not None and not usage.can_call("gemini"):
        return ("", False)

    client = get_gemini_client(resolved_key)
    if client is None:
        return ("", False)

    prompt = """
Bu görselde el çizimi bir ders notu grafiği, koordinat sistemi veya şema bulunuyor.
Görevin: Bu çizimi ders kitabı kalitesinde, sıfırdan temiz ve minimal bir vektörel SVG olarak yeniden çizmek.

Kurallar:
1. Yalnızca geçerli <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 400">...</svg> kodu döndür; açıklama veya ``` yazma.
2. Arka planı saf beyaz (#FFFFFF) tut; ana çizgiler için koyu lacivert/siyah (#0F172A), vurgu eğrileri veya oklar için mavi (#2563EB) veya kırmızı (#DC2626) kullan.
3. Eksenlerde ok uçları (<defs><marker>), yumuşak eğriler (<path>) ve okunaklı etiketler (font-family="DejaVu Sans, sans-serif", font-size="14") kullan.
4. Görseldeki tüm metin/eksen etiketlerini, ok yönlerini ve eğri şekillerini (artan, azalan, parabol, asimptot, kuvvet vektörü vb.) aslına sadık kalarak koru; görselde olmayan veri uydurma.
5. Tüm şekil ve etiketlerin viewBox sınırları içinde kalmasını sağla (taşma olmasın).
"""

    try:
        config = build_gemini_config(types, model_name, max_output_tokens=2048)
        resp = client.models.generate_content(
            model=model_name,
            contents=[
                types.Part.from_bytes(data=img_bytes, mime_type=mime_type),
                prompt,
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

        sanitized = _sanitize_svg(getattr(resp, "text", None) or "")
        if sanitized and cache is not None:
            cache.set(cache_key, "svg_vectorize", {"svg": sanitized})
        return (sanitized, False)
    except Exception as exc:
        if usage is not None and is_quota_or_auth_error(exc):
            usage.trip_circuit("gemini")
        return ("", False)


def _trace_drawing_to_svg_opencv(crop_bgr: np.ndarray) -> str:
    """
    Çizimi tamamen çevrimdışı (0 API) olarak temiz vektörel SVG'ye dönüştürür.
    Küçük toz gürültülerini temizler, sıkı viewBox kırpması yapar ve fill-rule="evenodd"
    ile iç içe konturların (çember, eksen kutuları vb.) içi dolu blok olmasını önler.
    """
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    binary = (gray < 205).astype(np.uint8) * 255

    # Küçük gürültü noktalarını temizle
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    clean_bin = binary.copy()
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] < 6:
            clean_bin[labels == i] = 0

    coords = cv2.findNonZero(clean_bin)
    if coords is None:
        return ""

    x, y, cw, ch = cv2.boundingRect(coords)
    roi = clean_bin[y : y + ch, x : x + cw]
    contours, _ = cv2.findContours(roi, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    pad = 12
    subpaths: list[str] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        arc_len = cv2.arcLength(cnt, False)
        if area < 4 and arc_len < 10:
            continue
        epsilon = max(0.8, 0.0035 * cv2.arcLength(cnt, True))
        approx = cv2.approxPolyDP(cnt, epsilon, True).reshape(-1, 2)
        if len(approx) < 2:
            continue
        px0, py0 = int(approx[0][0]) + pad, int(approx[0][1]) + pad
        rest = " ".join(f"L {int(px) + pad},{int(py) + pad}" for px, py in approx[1:])
        subpaths.append(f"M {px0},{py0} {rest} Z")

    if not subpaths:
        return ""

    vb_w = cw + 2 * pad
    vb_h = ch + 2 * pad
    d_attr = " ".join(subpaths)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {vb_w} {vb_h}">\n'
        f'  <rect x="0" y="0" width="{vb_w}" height="{vb_h}" fill="#FFFFFF"/>\n'
        f'  <path d="{d_attr}" fill="#0F172A" fill-rule="evenodd" stroke="none"/>\n'
        "</svg>"
    )


def vectorize_drawing_to_svg(
    crop_bgr: np.ndarray,
    api_key: str | None = None,
    allow_api: bool = False,
    prefer_local: bool = True,
    usage: RunUsageTracker | None = None,
    cache: APICache | None = None,
) -> dict:
    """
    El çizimi grafiği varsayılan olarak çevrimdışı OpenCV vektör izleme ile SVG'ye çevirir (0 API).
    Yalnızca allow_api=True ve prefer_local=False ise Gemini Vision'a başvurur;
    hata veya bütçe aşımında yine OpenCV çıktısına düşer.
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return {"svg": "", "engine": "none", "cached": False}

    clean_crop = _prepare_clean_crop(crop_bgr)

    if prefer_local or not allow_api:
        traced_svg = _trace_drawing_to_svg_opencv(clean_crop)
        if traced_svg:
            return {"svg": traced_svg, "engine": "opencv-trace", "cached": False}
        return {"svg": "", "engine": "none", "cached": False}

    svg, was_cached = _call_gemini_svg(
        clean_crop,
        api_key=api_key,
        usage=usage,
        cache=cache,
    )
    if svg:
        return {"svg": svg, "engine": "gemini-svg", "cached": was_cached}

    traced_svg = _trace_drawing_to_svg_opencv(clean_crop)
    if traced_svg:
        return {"svg": traced_svg, "engine": "opencv-trace", "cached": False}

    return {"svg": "", "engine": "none", "cached": False}
