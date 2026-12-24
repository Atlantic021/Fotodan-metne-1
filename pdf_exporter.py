from __future__ import annotations

import base64
from datetime import datetime
import html
import io
import os
import re

import cv2
import numpy as np

from image_enhancer import compute_ink_gray, despeckle_binary_preserve_diacritics, imread_unicode

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    matplotlib = None  # type: ignore[assignment]
    plt = None  # type: ignore[assignment]

try:
    from weasyprint import HTML
except ImportError:
    HTML = None  # type: ignore[assignment]


def enhance_drawing_for_pdf(image_path: str) -> str:
    """
    Kırpılmış çizim/grafik görselini PDF için temizler:
    1. Şeffaf BGRA kanalı saf beyaz zeminle birleştirir.
    2. Renkli mürekkep korumalı gri tonlama (compute_ink_gray) ve nokta/eksen korumalı
       gürültü temizliği uygular.
    3. Soluk çizgi ve eksenleri gama + unsharp mask ile netleştirir.
    4. İçeriğe göre sıkı kırpma yapıp dengeli beyaz kenar boşluğu ekler.
    """
    if not image_path or not os.path.exists(image_path):
        return ""

    img = imread_unicode(image_path, cv2.IMREAD_UNCHANGED)
    if img is None or img.size == 0:
        return ""

    # 1) Saf beyaz zemin üzerine birleştir
    if img.ndim == 3 and img.shape[2] == 4:
        bgr = img[:, :, :3].astype(np.float32)
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        white_bgr = (bgr * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
    elif img.ndim == 2:
        white_bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    else:
        white_bgr = img.copy()

    # 2) Renkli mürekkep (kırmızı/mavi/yeşil eksenler ve etiketler) korumalı temizlik
    ink_gray = compute_ink_gray(white_bgr)
    ink_bin_255 = np.where(ink_gray < 235, 0, 255).astype(np.uint8)
    cleaned_bin = despeckle_binary_preserve_diacritics(
        ink_bin_255, max_noise_area=6, protect_radius=12
    )
    cleaned = white_bgr.copy()
    cleaned[cleaned_bin == 255] = (255, 255, 255)

    # 3) Mürekkep kontrastını artır ve çizgileri keskinleştir
    gamma = 1.55
    lut = np.array([min(255, int(((i / 255.0) ** gamma) * 255.0)) for i in range(256)], dtype=np.uint8)
    darkened = cv2.LUT(cleaned, lut)

    blurred = cv2.GaussianBlur(darkened, (0, 0), 1.0)
    sharp = cv2.addWeighted(darkened, 1.35, blurred, -0.35, 0)

    final_gray = compute_ink_gray(sharp)
    sharp[final_gray >= 242] = (255, 255, 255)

    # 4) Sıkı kırpma + düzenli beyaz kenar boşluğu
    coords = cv2.findNonZero((final_gray < 240).astype(np.uint8))
    if coords is not None:
        x, y, cw, ch = cv2.boundingRect(coords)
        sharp = sharp[y : y + ch, x : x + cw]

    padded = cv2.copyMakeBorder(
        sharp,
        top=18,
        bottom=18,
        left=18,
        right=18,
        borderType=cv2.BORDER_CONSTANT,
        value=(255, 255, 255),
    )

    ok, buf = cv2.imencode(".png", padded)
    if not ok:
        return ""
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _sanitize_latex_for_mathtext(latex: str) -> str | None:
    """Matplotlib mathtext ile uyumlu olmayan blokları ayıklar ve yaygın komutları sadeleştirir."""
    cleaned = (latex or "").strip().strip("$").strip()
    if not cleaned:
        return None

    # Çok satırlı ortamlar (cases, align, matrix vb.) mathtext'te desteklenmez
    if "\\begin{" in cleaned or "\\\\" in cleaned:
        return None

    replacements = [
        (r"\dfrac", r"\frac"),
        (r"\tfrac", r"\frac"),
        (r"\implies", r"\Rightarrow"),
        (r"\iff", r"\Leftrightarrow"),
        (r"\to", r"\rightarrow"),
        (r"\le ", r"\leq "),
        (r"\ge ", r"\geq "),
    ]
    for old, new in replacements:
        cleaned = cleaned.replace(old, new)

    cleaned = re.sub(r"\\text\{([^}]*)\}", r"\\mathrm{\1}", cleaned)
    cleaned = re.sub(r"\\textbf\{([^}]*)\}", r"\\mathbf{\1}", cleaned)
    return cleaned


def render_latex_to_data_uri(latex: str) -> str | None:
    """LaTeX ifadesini 240 DPI şeffaf PNG veri URI'sine çevirir; başarısızsa None döndürür."""
    if plt is None:
        return None
    sanitized = _sanitize_latex_for_mathtext(latex)
    if not sanitized:
        return None

    fig = plt.figure(figsize=(0.1, 0.1), dpi=240)
    try:
        fig.patch.set_alpha(0.0)
        fig.text(0.0, 0.0, f"${sanitized}$", fontsize=14, color="#0F172A")
        buf = io.BytesIO()
        fig.savefig(
            buf,
            format="png",
            dpi=240,
            bbox_inches="tight",
            pad_inches=0.08,
            transparent=True,
        )
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/png;base64,{b64}"
    except Exception:
        return None
    finally:
        plt.close(fig)


def _format_body_html(text: str) -> str:
    """Düzeltilmiş not metnini paragraflara ve sayfa ayırıcılarına dönüştürür."""
    if not (text or "").strip():
        return '<p class="muted">Metin içeriği bulunamadı.</p>'

    blocks: list[str] = []
    paragraph_lines: list[str] = []

    def flush_paragraph() -> None:
        if paragraph_lines:
            joined = "<br>".join(html.escape(line) for line in paragraph_lines)
            blocks.append(f"<p>{joined}</p>")
            paragraph_lines.clear()

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            flush_paragraph()
            continue
        if re.match(r"^---\s*Sayfa\s+\d+\s*---$", line):
            flush_paragraph()
            blocks.append(f'<div class="page-divider">{html.escape(line.strip("- ").strip())}</div>')
            continue
        paragraph_lines.append(line)

    flush_paragraph()
    return "\n".join(blocks)


def export_note_to_pdf(
    output_path: str,
    corrected_text: str = "",
    summary: list[str] | None = None,
    flashcards: list[dict] | None = None,
    formulas: list[dict] | None = None,
    drawing_paths: list[str] | None = None,
    meta: dict | None = None,
    drawing_items: list[dict] | None = None,
    title: str = "Ders Notu Raporu",
) -> str:
    """Yalnızca dijitalleştirilmiş çıktıları (metin, özet, formül, temiz grafik, kart) estetik PDF'e çevirir."""
    meta = meta or {}
    summary = summary or []
    flashcards = flashcards or []
    formulas = formulas or []
    drawing_paths = drawing_paths or []

    created_at = datetime.now().strftime("%d.%m.%Y %H:%M")
    page_count = meta.get("page_count", 1)
    lang = meta.get("detected_lang", "unknown")
    ocr_conf = meta.get("avg_confidence", 0.0)

    # 1. Özet bölümü
    summary_html = ""
    if summary:
        items = "".join(f"<li>{html.escape(str(m))}</li>" for m in summary)
        summary_html = f"""
        <section class="card summary-box">
            <h2>Öne Çıkan Özet</h2>
            <ul>{items}</ul>
        </section>
        """

    # 2. Formüller bölümü
    formulas_html = ""
    valid_formulas = [f for f in formulas if (f.get("latex") or "").strip()]
    if valid_formulas:
        formula_cards = []
        for idx, item in enumerate(valid_formulas, 1):
            latex = (item.get("latex") or "").strip()
            page = item.get("page", 1)
            conf = float(item.get("confidence", 0.0))
            needs_review = bool(item.get("needs_review", conf < 0.75))
            warn_badge = '<span class="badge warn">Kontrol Et</span>' if needs_review else ""

            img_uri = render_latex_to_data_uri(latex)
            if img_uri:
                body = f'<div class="formula-img-wrap"><img src="{img_uri}" alt="Formül {idx}"></div>'
            else:
                body = f'<pre class="formula-code">{html.escape(latex)}</pre>'

            formula_cards.append(
                f"""
                <div class="formula-card">
                    <div class="formula-meta">
                        <span>Sayfa {page} • Formül {idx}</span>
                        <span>Güven: {conf:.2f} {warn_badge}</span>
                    </div>
                    {body}
                    <div class="latex-raw">{html.escape(latex)}</div>
                </div>
                """
            )
        formulas_html = f"""
        <section>
            <h2>Matematiksel Formüller</h2>
            {"".join(formula_cards)}
        </section>
        """

# 3. Temizlenmiş Grafikler / Vektörel SVG Diyagramlar bölümü
    drawings_html = ""
    enhanced_figures = []

    items_to_render = drawing_items or [
        {"png_path": p, "svg_content": "", "engine": "raster"} for p in drawing_paths
    ]

    for idx, item in enumerate(items_to_render, 1):
        svg_content = (item.get("svg_content") or "").strip()
        engine = item.get("engine", "raster")

        if svg_content:
            svg_b64 = base64.b64encode(svg_content.encode("utf-8")).decode("ascii")
            uri = f"data:image/svg+xml;base64,{svg_b64}"
            caption = f"Şekil {idx} — Vektörel SVG Grafik ({html.escape(engine)})"
        else:
            uri = enhance_drawing_for_pdf(item.get("png_path", ""))
            caption = f"Şekil {idx} — Temizlenmiş Grafik / Diyagram"

        if uri:
            enhanced_figures.append(
                f"""
                <figure class="drawing-card">
                    <img src="{uri}" alt="Grafik / Çizim {idx}">
                    <figcaption>{caption}</figcaption>
                </figure>
                """
            )

    if enhanced_figures:
        drawings_html = f"""
        <section>
            <h2>Grafikler ve Diyagramlar</h2>
            <div class="drawing-grid">
                {"".join(enhanced_figures)}
            </div>
        </section>
        """

    # 4. 5 Çalışma Kartı bölümü
    cards_html = ""
    if flashcards:
        card_items = []
        for idx, card in enumerate(flashcards, 1):
            q = html.escape(str(card.get("soru", "")))
            a = html.escape(str(card.get("cevap", "")))
            card_items.append(
                f"""
                <div class="flashcard">
                    <div class="fc-num">Kart {idx}</div>
                    <div class="fc-q"><strong>Soru:</strong> {q}</div>
                    <div class="fc-a"><strong>Cevap:</strong> {a}</div>
                </div>
                """
            )
        cards_html = f"""
        <section>
            <h2>Çalışma Kartları</h2>
            {"".join(card_items)}
        </section>
        """

    html_doc = f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8">
<style>
    @page {{
        size: A4;
        margin: 18mm 16mm 20mm 16mm;
        @top-right {{
            content: "{html.escape(title)}";
            font-family: "DejaVu Sans", Arial, sans-serif;
            font-size: 8.5pt;
            color: #64748B;
        }}
        @bottom-center {{
            content: "Sayfa " counter(page) " / " counter(pages);
            font-family: "DejaVu Sans", Arial, sans-serif;
            font-size: 8.5pt;
            color: #64748B;
        }}
    }}
    @page :first {{
        @top-right {{ content: none; }}
    }}

    * {{ box-sizing: border-box; }}
    body {{
        font-family: "DejaVu Sans", "Liberation Sans", Arial, sans-serif;
        color: #1E293B;
        font-size: 10pt;
        line-height: 1.6;
        margin: 0;
    }}

    .hero {{
        border-bottom: 2.5px solid #2563EB;
        padding-bottom: 10px;
        margin-bottom: 18px;
    }}
    .hero h1 {{
        margin: 0 0 6px 0;
        font-size: 19pt;
        color: #0F172A;
        letter-spacing: -0.3px;
    }}
    .meta-bar {{
        font-size: 8.5pt;
        color: #475569;
    }}
    .meta-pill {{
        display: inline-block;
        background: #F1F5F9;
        border: 1px solid #E2E8F0;
        border-radius: 4px;
        padding: 2px 7px;
        margin-right: 6px;
    }}

    h2 {{
        font-size: 12.5pt;
        color: #1D4ED8;
        border-left: 3.5px solid #2563EB;
        padding-left: 8px;
        margin: 20px 0 10px 0;
        page-break-after: avoid;
    }}

    .summary-box {{
        background: #EFF6FF;
        border: 1px solid #BFDBFE;
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 18px;
        break-inside: avoid;
    }}
    .summary-box h2 {{
        margin-top: 0;
        border-left: none;
        padding-left: 0;
        color: #1E40AF;
    }}
    .summary-box ul {{
        margin: 6px 0 0 0;
        padding-left: 18px;
    }}
    .summary-box li {{
        margin-bottom: 4px;
    }}

    .notes-body p {{
        margin: 0 0 9px 0;
        text-align: justify;
    }}
    .page-divider {{
        font-size: 8.5pt;
        font-weight: bold;
        color: #64748B;
        text-transform: uppercase;
        border-bottom: 1px dashed #CBD5E1;
        margin: 14px 0 8px 0;
        padding-bottom: 2px;
    }}
    .muted {{ color: #64748B; font-style: italic; }}

    .formula-card {{
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 6px;
        padding: 10px 12px;
        margin-bottom: 10px;
        break-inside: avoid;
    }}
    .formula-meta {{
        display: flex;
        justify-content: space-between;
        font-size: 8pt;
        color: #64748B;
        margin-bottom: 6px;
    }}
    .formula-img-wrap {{
        text-align: center;
        padding: 6px 0;
    }}
    .formula-img-wrap img {{
        max-width: 95%;
        max-height: 75px;
    }}
    .formula-code {{
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        padding: 8px;
        font-family: "DejaVu Sans Mono", monospace;
        font-size: 9pt;
        white-space: pre-wrap;
        margin: 4px 0;
    }}
    .latex-raw {{
        font-family: "DejaVu Sans Mono", monospace;
        font-size: 7.5pt;
        color: #64748B;
        border-top: 1px solid #E2E8F0;
        padding-top: 4px;
        margin-top: 6px;
        word-break: break-all;
    }}
    .badge.warn {{
        background: #FEF3C7;
        color: #92400E;
        padding: 1px 5px;
        border-radius: 3px;
        font-weight: bold;
    }}

    .drawing-grid {{
        display: block;
    }}
    .drawing-card {{
        border: 1px solid #CBD5E1;
        border-radius: 8px;
        background: #FFFFFF;
        padding: 10px;
        margin: 0 0 12px 0;
        text-align: center;
        break-inside: avoid;
    }}
    .drawing-card img {{
        max-width: 100%;
        max-height: 110mm;
        object-fit: contain;
    }}
    .drawing-card figcaption {{
        font-size: 8.5pt;
        color: #475569;
        margin-top: 6px;
    }}

    .flashcard {{
        border: 1px solid #CBD5E1;
        border-left: 4px solid #0EA5E9;
        border-radius: 6px;
        background: #F8FAFC;
        padding: 9px 12px;
        margin-bottom: 9px;
        break-inside: avoid;
    }}
    .fc-num {{
        font-size: 8pt;
        font-weight: bold;
        color: #0284C7;
        text-transform: uppercase;
        margin-bottom: 3px;
    }}
    .fc-q {{ margin-bottom: 4px; }}
    .fc-a {{ color: #334155; }}
</style>
</head>
<body>
    <header class="hero">
        <h1>{html.escape(title)}</h1>
        <div class="meta-bar">
            <span class="meta-pill">Tarih: {created_at}</span>
            <span class="meta-pill">Sayfa: {page_count}</span>
            <span class="meta-pill">Dil: {html.escape(str(lang))}</span>
            <span class="meta-pill">OCR Güveni: {ocr_conf}</span>
        </div>
    </header>

    {summary_html}

    <section class="notes-body">
        <h2>Dijitalleştirilmiş Ders Notu</h2>
        {_format_body_html(corrected_text)}
    </section>

    {formulas_html}
    {drawings_html}
    {cards_html}
</body>
</html>
"""

    if HTML is None:
        raise RuntimeError(
            "weasyprint kurulu değil; PDF üretmek için `pip install weasyprint` çalıştırın."
        )
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    HTML(string=html_doc).write_pdf(output_path)
    return output_path
