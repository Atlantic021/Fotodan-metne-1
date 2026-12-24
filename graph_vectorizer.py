from __future__ import annotations

import os
import re
import cv2
import numpy as np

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

    # Markdown kod bloklarını temizle ve <svg>...</svg> arasını al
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

    # xmlns ve viewBox zorunluluğunu garanti altına al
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


def _call_gemini_svg(crop_bgr: np.ndarray, api_key: str | None = None) -> str:
    """El çizimi grafiği/diyagramı Gemini Vision ile sıfırdan temiz vektörel SVG'ye çizer."""
    resolved_key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
    if not (resolved_key and genai is not None and types is not None):
        return ""

    ok, png_buf = cv2.imencode(".png", crop_bgr)
    if not ok:
        return ""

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
        client = genai.Client(api_key=resolved_key)
        model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
        resp = client.models.generate_content(
            model=model_name,
            contents=[
                types.Part.from_bytes(data=png_buf.tobytes(), mime_type="image/png"),
                prompt,
            ],
            config=types.GenerateContentConfig(temperature=0.1),
        )
        return _sanitize_svg(resp.text or "")
    except Exception:
        return ""


def _trace_drawing_to_svg_opencv(crop_bgr: np.ndarray) -> str:
    """API yoksa veya hata verirse çizimi çevrimdışı OpenCV konturlarıyla vektörel SVG'ye dönüştürür."""
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]

    binary = (gray < 205).astype(np.uint8) * 255
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    paths: list[str] = []
    for cnt in contours:
        if cv2.contourArea(cnt) < 8 and cv2.arcLength(cnt, False) < 12:
            continue
        epsilon = max(1.0, 0.004 * cv2.arcLength(cnt, True))
        approx = cv2.approxPolyDP(cnt, epsilon, True).reshape(-1, 2)
        if len(approx) < 2:
            continue
        coords = " ".join(f"L {int(x)},{int(y)}" for x, y in approx[1:])
        d = f"M {int(approx[0][0])},{int(approx[0][1])} {coords} Z"
        paths.append(f'  <path d="{d}" fill="#0F172A" stroke="#0F172A" stroke-width="0.6" />')

    if not paths:
        return ""

    pad = 16
    vb = f"{-pad} {-pad} {w + 2 * pad} {h + 2 * pad}"
    return (
        f'<svg xmlns="[http://www.w3.org/2000/svg](http://www.w3.org/2000/svg)" viewBox="{vb}">\n'
        f'  <rect x="{-pad}" y="{-pad}" width="{w + 2 * pad}" height="{h + 2 * pad}" fill="#FFFFFF"/>\n'
        + "\n".join(paths)
        + "\n</svg>"
    )


def vectorize_drawing_to_svg(
    crop_bgr: np.ndarray,
    api_key: str | None = None,
) -> dict:
    """
    El çizimi grafiği önce Gemini Vision ile sıfırdan SVG'ye çizer;
    başarısız olursa otomatik olarak çevrimdışı OpenCV vektör izlemeye düşer.
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return {"svg": "", "engine": "none"}

    clean_crop = _prepare_clean_crop(crop_bgr)

    svg = _call_gemini_svg(clean_crop, api_key=api_key)
    if svg:
        return {"svg": svg, "engine": "gemini-svg"}

    traced_svg = _trace_drawing_to_svg_opencv(clean_crop)
    if traced_svg:
        return {"svg": traced_svg, "engine": "opencv-trace"}

    return {"svg": "", "engine": "none"}
