from __future__ import annotations

import argparse
import html
import json
import os
import tempfile

import cv2
import gradio as gr
import numpy as np

from api_manager import (
    APICache,
    RunUsageTracker,
    compress_crop_for_vision,
    resolve_default_api_mode,
    resolve_default_cache_enabled,
)
from formula_ocr import extract_formula_with_candidates
from graph_vectorizer import vectorize_drawing_to_svg
from image_enhancer import imread_unicode
from layout_analyzer import analyze_layout
from llm_processor import (
    clean_ocr_text_locally,
    has_any_llm_backend,
    is_ollama_configured,
    postprocess_unified,
)
from pdf_exporter import export_note_to_pdf
from vision_ocr import NotebookVisionPipeline

_PIPELINE_CACHE: dict[str, NotebookVisionPipeline] = {}


def get_pipeline(
    lang: str,
    remove_vertical_lines: bool,
    bg_threshold: int,
    binarization_method: str = "hybrid",
    binarization_k: float = 0.20,
    polarity_mode: str = "auto",
) -> NotebookVisionPipeline:
    if lang not in _PIPELINE_CACHE:
        _PIPELINE_CACHE[lang] = NotebookVisionPipeline(
            lang=lang,
            remove_horizontal_lines=True,
            remove_vertical_lines=remove_vertical_lines,
            bg_threshold=bg_threshold,
            binarization_method=binarization_method,
            binarization_k=binarization_k,
            polarity_mode=polarity_mode,
        )
    pipeline = _PIPELINE_CACHE[lang]
    pipeline.remove_vertical_lines = remove_vertical_lines
    pipeline.bg_threshold = int(bg_threshold)
    pipeline.binarization_method = str(binarization_method or "hybrid")
    pipeline.binarization_k = float(binarization_k)
    pipeline.polarity_mode = str(polarity_mode or "auto")
    return pipeline


def _to_bgr(image_np: np.ndarray) -> np.ndarray:
    if image_np.ndim == 2:
        return cv2.cvtColor(image_np, cv2.COLOR_GRAY2BGR)
    if image_np.shape[2] == 4:
        return cv2.cvtColor(image_np, cv2.COLOR_RGBA2BGR)
    return cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)


def _format_summary_and_cards(llm_out: dict, drawing_paths: list[str]) -> tuple[str, str]:
    ozet_maddeleri = llm_out.get("ozet", [])
    ozet_md = (
        "\n".join(f"- {madde}" for madde in ozet_maddeleri)
        if ozet_maddeleri
        else "_Özet üretilmedi veya kapalı._"
    )

    kartlar = llm_out.get("kartlar", [])
    kart_bloklari = []
    for i, kart in enumerate(kartlar, 1):
        kart_bloklari.append(
            f"**Kart {i} — Soru:** {kart.get('soru', '')}\n\n> **Cevap:** {kart.get('cevap', '')}"
        )
    kartlar_md = (
        "\n\n---\n\n".join(kart_bloklari)
        if kart_bloklari
        else "_Çalışma kartı üretilmedi (kapalı veya çevrimdışı mod)._"
    )

    if drawing_paths:
        embeds = "\n".join(
            f"![Çizim {i}](file={p})" for i, p in enumerate(drawing_paths, 1)
        )
        kartlar_md += f"\n\n### Gömülen Temiz Çizimler\n{embeds}"

    return ozet_md, kartlar_md


def _format_formula_blocks(formulas: list[dict]) -> tuple[str, str]:
    valid_formulas = [f for f in formulas if (f.get("latex") or "").strip()]
    if not valid_formulas:
        return "", "_Formül bölgesi tespit edilmedi._"

    latex_lines: list[str] = []
    preview_blocks: list[str] = []

    for i, item in enumerate(valid_formulas, 1):
        page = item.get("page", 1)
        latex = (item.get("latex") or "").strip()
        engine = item.get("engine", "none")
        conf = float(item.get("confidence", 0.0))
        needs_review = bool(item.get("needs_review", conf < 0.75))

        warn_tag = " [DÜŞÜK GÜVEN - KONTROL ET]" if needs_review else ""
        latex_lines.append(
            f"% Sayfa {page} Formül {i} ({engine}, güven: {conf:.2f}){warn_tag}\n{latex}"
        )

        header = f"**Sayfa {page} — Formül {i}** (`{engine}`, güven: `{conf:.2f}`)"
        if needs_review:
            header += " `[DÜŞÜK GÜVEN - KONTROL ET]`"
        preview_blocks.append(f"{header}\n$$\n{latex}\n$$")

    latex_text = "\n\n".join(latex_lines)
    latex_preview = (
        "\n\n---\n\n".join(preview_blocks)
        if preview_blocks
        else "_Formül bölgesi tespit edilmedi._"
    )
    return latex_text, latex_preview


def _build_svg_preview_html(drawing_items: list[dict]) -> str:
    svg_cards = [
        (
            "<div style='border:1px solid #cbd5e1;border-radius:8px;padding:12px;"
            "margin:10px 0;background:#ffffff;'>"
            f"<div style='font-size:12px;color:#475569;margin-bottom:6px;'>"
            f"Sayfa {d['page']} — {html.escape(str(d.get('engine', 'svg')))}"
            "</div>"
            f"{d['svg_content']}"
            "</div>"
        )
        for d in drawing_items
        if (d.get("svg_content") or "").strip()
    ]
    if not svg_cards:
        return "<em>Vektörel SVG modu kapalı veya grafik bölgesi tespit edilmedi.</em>"
    return "".join(svg_cards)


def _clear_api_cache() -> str:
    try:
        removed = APICache().clear()
        return f"Önbellek temizlendi (`{removed}` kayıt silindi)."
    except Exception as exc:
        return f"Önbellek temizlenemedi: `{exc}`"


def process_note(
    uploaded_files: list | None,
    ocr_lang: str,
    is_grid_notebook: bool,
    bg_threshold: int,
    use_llm: bool,
    vectorize_graphs: bool,
    api_key_input: str,
    api_mode: str = "eco",
    llm_provider: str = "auto",
    use_cache: bool = True,
    do_correct: bool = True,
    do_summary: bool = True,
    do_cards: bool = True,
    ai_svg_redraw: bool = False,
    bw_method: str = "hybrid",
    bw_k: float = 0.20,
    polarity_mode: str = "auto",
):
    if not uploaded_files:
        raise gr.Error("Lütfen en az bir ders notu fotoğrafı yükleyin.")

    if not isinstance(uploaded_files, list):
        uploaded_files = [uploaded_files]

    pipeline = get_pipeline(
        ocr_lang,
        is_grid_notebook,
        bg_threshold,
        binarization_method=bw_method,
        binarization_k=bw_k,
        polarity_mode=polarity_mode,
    )
    resolved_key = (api_key_input or "").strip() or os.getenv("GEMINI_API_KEY")

    tracker = RunUsageTracker(api_mode=api_mode, use_cache=bool(use_cache))
    cache = APICache() if use_cache else None
    allow_cloud_api = tracker.api_mode != "offline"
    allow_svg_api = bool(ai_svg_redraw and tracker.api_mode == "quality")

    drawings_dir = os.path.join("outputs", "drawings")
    os.makedirs(drawings_dir, exist_ok=True)

    all_raw_texts: list[str] = []
    all_formulas: list[dict] = []
    pending_formula_crops: list[dict] = []
    pending_formula_index_map: dict[str, int] = {}
    all_regions: list[dict] = []
    drawing_paths: list[str] = []
    drawing_items: list[dict] = []
    meta_lines: list[str] = []

    white_bgs_rgb: list[tuple] = []
    scanner_imgs: list[tuple] = []
    annotated_rgbs: list[tuple] = []
    layout_vis_rgbs: list[tuple] = []
    tmp_png = os.path.join(tempfile.gettempdir(), "ders_notu_seffaf.png")

    total_drawings = 0
    total_formulas = 0
    total_lines = 0
    avg_confs: list[float] = []
    last_lang = "unknown"
    last_lang_conf = 0.0

    for page_idx, file_obj in enumerate(uploaded_files, start=1):
        file_path = file_obj.name if hasattr(file_obj, "name") else str(file_obj)
        image_bgr = imread_unicode(file_path)
        if image_bgr is None:
            continue

        vision_out = pipeline.process_image(image_bgr)
        white_bg = vision_out["white_bg"]
        transparent_bgra = vision_out["transparent_bgra"]

        label = f"Sayfa {page_idx}"
        white_bgs_rgb.append((cv2.cvtColor(white_bg, cv2.COLOR_BGR2RGB), label))
        scanner_imgs.append((vision_out["scanner_image"], label))
        annotated_rgbs.append((cv2.cvtColor(vision_out["annotated_image"], cv2.COLOR_BGR2RGB), label))
        if len(white_bgs_rgb) == 1:
            cv2.imwrite(tmp_png, transparent_bgra)

        regions, layout_vis_bgr = analyze_layout(white_bg, ocr_blocks=vision_out["blocks"])
        layout_vis_rgbs.append((cv2.cvtColor(layout_vis_bgr, cv2.COLOR_BGR2RGB), label))

        h_img, w_img = transparent_bgra.shape[:2]
        page_drawing_idx = 0

        for r in regions:
            r_copy = dict(r)
            r_copy["page"] = page_idx
            all_regions.append(r_copy)

            x1, y1, x2, y2 = r["bbox"]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w_img, x2), min(h_img, y2)
            if x2 <= x1 or y2 <= y1:
                continue

            if r["type"] == "formula":
                total_formulas += 1
                crop_bgr = white_bg[y1:y2, x1:x2]
                # Her zaman önce yerel katmanları (Tier-0 OCR + Tier-1 pix2tex) dene (0 API)
                res = extract_formula_with_candidates(
                    crop_bgr,
                    api_key=resolved_key,
                    allow_api=False,
                    ocr_hint_text=str(r.get("ocr_text") or ""),
                    ocr_hint_conf=float(r.get("ocr_conf") or 0.0),
                    usage=tracker,
                    cache=cache,
                )
                res["page"] = page_idx
                formula_idx = len(all_formulas)
                all_formulas.append(res)

                if allow_cloud_api and res.get("needs_api_batch"):
                    jpeg_bytes, mime_type = compress_crop_for_vision(
                        crop_bgr, max_side=512, grayscale=True, jpeg_quality=82
                    )
                    if jpeg_bytes:
                        fid = f"F{len(pending_formula_crops) + 1}"
                        pending_formula_crops.append(
                            {
                                "id": fid,
                                "jpeg_bytes": jpeg_bytes,
                                "mime_type": mime_type,
                                "ocr_hint": str(r.get("ocr_text") or ""),
                            }
                        )
                        pending_formula_index_map[fid] = formula_idx

            elif r["type"] == "drawing":
                page_drawing_idx += 1
                total_drawings += 1
                crop_bgra = transparent_bgra[y1:y2, x1:x2]
                out_path = os.path.join(
                    drawings_dir, f"page{page_idx}_drawing_{page_drawing_idx}.png"
                )
                cv2.imwrite(out_path, crop_bgra)
                drawing_paths.append(out_path)

                svg_content = ""
                vec_engine = "raster"
                if vectorize_graphs:
                    crop_white_bgr = white_bg[y1:y2, x1:x2]
                    vec_res = vectorize_drawing_to_svg(
                        crop_white_bgr,
                        api_key=resolved_key,
                        allow_api=allow_svg_api,
                        prefer_local=not allow_svg_api,
                        usage=tracker,
                        cache=cache,
                    )
                    svg_content = vec_res.get("svg", "")
                    vec_engine = vec_res.get("engine", "raster")
                    if svg_content:
                        svg_path = os.path.join(
                            drawings_dir,
                            f"page{page_idx}_drawing_{page_drawing_idx}.svg",
                        )
                        with open(svg_path, "w", encoding="utf-8") as sf:
                            sf.write(svg_content)

                drawing_items.append(
                    {
                        "png_path": out_path,
                        "svg_content": svg_content,
                        "engine": vec_engine,
                        "page": page_idx,
                    }
                )

        page_text = (vision_out["full_text"] or "").strip()
        if page_text:
            prefix = f"--- Sayfa {page_idx} ---\n" if len(uploaded_files) > 1 else ""
            all_raw_texts.append(f"{prefix}{page_text}")

        meta = vision_out["meta"]
        last_lang = meta.get("detected_lang", last_lang)
        last_lang_conf = meta.get("lang_confidence", last_lang_conf)
        total_lines += meta.get("line_count", 0)
        avg_confs.append(meta.get("avg_confidence", 0.0))
        skew_deg = meta.get("skew_deg", 0.0)
        bw_used = meta.get("binarization_method", bw_method)
        q_warnings = meta.get("quality_warnings") or []
        page_meta = f"Sayfa {page_idx}: eğim `{skew_deg}°`, S/B `{bw_used}`"
        if q_warnings:
            page_meta += " (⚠ " + "; ".join(q_warnings) + ")"
        meta_lines.append(page_meta)

    if not white_bgs_rgb:
        raise gr.Error("Yüklenen görseller okunamadı.")

    raw_text = "\n\n".join(all_raw_texts)
    overall_conf = round(float(np.mean(avg_confs)), 3) if avg_confs else 0.0

    llm_out: dict | None = None
    corrected_text = clean_ocr_text_locally(raw_text)
    summary_md = "_LLM aşaması kapalı._"
    cards_md = "_LLM aşaması kapalı._"

    backend_ready = has_any_llm_backend(resolved_key, llm_provider)
    ollama_active = is_ollama_configured(llm_provider)

    if use_llm:
        if not allow_cloud_api and not ollama_active:
            try:
                llm_out = postprocess_unified(
                    raw_text=raw_text,
                    detected_lang=last_lang,
                    avg_ocr_confidence=overall_conf,
                    api_key=resolved_key,
                    provider_preference=llm_provider,
                    do_correct=do_correct,
                    do_summary=do_summary,
                    do_cards=False,
                    formula_crops=[],
                    usage=tracker,
                    cache=cache,
                    allow_api=False,
                )
                corrected_text = llm_out.get("duzeltilmis_metin", corrected_text)
                summary_md, cards_md = _format_summary_and_cards(llm_out, drawing_paths)
            except Exception as exc:
                summary_md = f"❌ **Çevrimdışı İşleme Hatası:** `{exc}`"
                cards_md = summary_md
        elif not backend_ready:
            summary_md = (
                "⚠ **Uygun LLM arka ucu bulunamadı.** "
                "`GEMINI_API_KEY`, `GROQ_API_KEY` veya yerel `OLLAMA_BASE_URL` ayarlayın "
                "ya da **Çevrimdışı (0 API)** modunu seçin."
            )
            cards_md = summary_md
        elif not raw_text.strip() and not pending_formula_crops:
            summary_md = "⚠ OCR metin veya formül okuyamadığı için LLM çağrısı yapılmadı."
            cards_md = summary_md
        else:
            try:
                llm_out = postprocess_unified(
                    raw_text=raw_text,
                    detected_lang=last_lang,
                    avg_ocr_confidence=overall_conf,
                    api_key=resolved_key,
                    provider_preference=llm_provider,
                    do_correct=do_correct,
                    do_summary=do_summary,
                    do_cards=do_cards,
                    formula_crops=pending_formula_crops,
                    usage=tracker,
                    cache=cache,
                    allow_api=allow_cloud_api,
                )
                corrected_text = llm_out.get("duzeltilmis_metin", corrected_text)
                summary_md, cards_md = _format_summary_and_cards(llm_out, drawing_paths)
            except Exception as exc:
                summary_md = f"❌ **LLM Hatası:** `{exc}`"
                cards_md = summary_md
    elif pending_formula_crops and allow_cloud_api and backend_ready:
        # LLM kapalı olsa bile yalnızca çözülmemiş formülleri tek toplu çağrıda gönder
        try:
            llm_out = postprocess_unified(
                raw_text="",
                detected_lang=last_lang,
                avg_ocr_confidence=overall_conf,
                api_key=resolved_key,
                provider_preference=llm_provider,
                do_correct=False,
                do_summary=False,
                do_cards=False,
                formula_crops=pending_formula_crops,
                usage=tracker,
                cache=cache,
                allow_api=allow_cloud_api,
            )
        except Exception as exc:
            summary_md = f"_LLM kapalı (formül toplu çağrı hatası: `{exc}`)._"

    # Birleştirilmiş çağrıdan dönen formülleri ilgili kayıtlara yaz
    if llm_out:
        prov_base = str(llm_out.get("provider") or "llm").split(":")[0]
        batch_engine = f"{prov_base}-batch-cache" if llm_out.get("cached") else f"{prov_base}-batch"
        for f_item in llm_out.get("formuller", []):
            fid = str(f_item.get("id") or "")
            tex = str(f_item.get("latex") or "").strip()
            if fid in pending_formula_index_map and tex:
                idx = pending_formula_index_map[fid]
                all_formulas[idx]["latex"] = tex
                all_formulas[idx]["engine"] = batch_engine
                all_formulas[idx]["confidence"] = 0.84
                all_formulas[idx]["needs_review"] = False
                all_formulas[idx]["needs_api_batch"] = False

    all_valid_formulas = [f for f in all_formulas if (f.get("latex") or "").strip()]
    latex_text, latex_preview = _format_formula_blocks(all_valid_formulas)

    meta_md = (
        f"**Sayfa:** `{len(white_bgs_rgb)}` | "
        f"**Dil:** `{last_lang}` (`{last_lang_conf}`) | "
        f"**Satır:** `{total_lines}` | "
        f"**OCR Güveni:** `{overall_conf}` | "
        f"**Bölge:** `{len(all_regions)}` (`{total_drawings}` çizim, `{total_formulas}` formül) | "
        + " • ".join(meta_lines)
        + "\n\n"
        + tracker.summary_markdown()
    )

    regions_json = json.dumps(all_regions, ensure_ascii=False, indent=2)

    pdf_path: str | None = None
    try:
        pdf_path = export_note_to_pdf(
            output_path=os.path.join("outputs", "ders_notu_raporu.pdf"),
            corrected_text=corrected_text,
            summary=(llm_out or {}).get("ozet", []),
            flashcards=(llm_out or {}).get("kartlar", []),
            formulas=all_valid_formulas,
            drawing_items=drawing_items,
            meta={
                "page_count": len(white_bgs_rgb),
                "detected_lang": last_lang,
                "avg_confidence": overall_conf,
            },
        )
    except Exception as exc:
        meta_md += f"\n\n⚠ **PDF Üretim Hatası:** `{exc}`"

    svg_preview_html = _build_svg_preview_html(drawing_items)

    return (
        white_bgs_rgb,
        scanner_imgs,
        annotated_rgbs,
        tmp_png,
        layout_vis_rgbs,
        regions_json,
        latex_text,
        latex_preview,
        meta_md,
        raw_text,
        corrected_text,
        summary_md,
        cards_md,
        drawing_paths,
        pdf_path,
        svg_preview_html,
    )


def _render_latex_edit(latex_raw: str) -> str:
    cleaned = "\n".join(
        line for line in (latex_raw or "").splitlines() if not line.strip().startswith("%")
    ).strip()
    if not cleaned:
        return "_Formül boş._"
    return f"$$\n{cleaned}\n$$"


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="Ders Notu Tarayıcı — Minimum API Modu") as demo:
        gr.Markdown(
            "# Ders Notu Tarayıcı\n"
            "OpenCV temizleme + Deskew + PaddleOCR 3.x + Yerel-öncelikli Formül/SVG + "
            "Önbellekli & Tek Çağrılı LLM (Ollama / Gemini / Groq) + WeasyPrint PDF Raporu."
        )

        with gr.Row():
            with gr.Column(scale=1):
                input_files = gr.File(
                    file_count="multiple",
                    file_types=["image"],
                    label="Defter Fotoğraf(lar)ı Yükle (Çoklu Seçim Destekli)",
                )
                ocr_lang = gr.Dropdown(choices=["tr", "en"], value="tr", label="OCR Dil Modeli")
                is_grid = gr.Checkbox(value=False, label="Kareli Defter")
                bg_thresh = gr.Slider(170, 240, value=210, step=5, label="bg_threshold")
                with gr.Accordion("Görüntü İşleme & Siyah-Beyaz Ayarları", open=False):
                    bw_method = gr.Dropdown(
                        choices=[
                            ("Hibrit Çok Ölçekli Sauvola (Önerilen)", "hybrid"),
                            ("Sauvola (Dengeli)", "sauvola"),
                            ("Wolf-Jolion (Soluk Kurşun Kalem)", "wolf"),
                            ("Yerel Otsu (Yüksek Kontrast)", "otsu_local"),
                        ],
                        value="hybrid",
                        label="Siyah-Beyaz Yöntemi",
                    )
                    bw_k = gr.Slider(
                        0.08,
                        0.40,
                        value=0.20,
                        step=0.02,
                        label="S/B Mürekkep Hassasiyeti (k — düşük: daha koyu/soluk kalem)",
                    )
                    polarity_mode = gr.Dropdown(
                        choices=[
                            ("Otomatik", "auto"),
                            ("Açık Kağıt", "light"),
                            ("Koyu Zemin / Tahta", "dark"),
                        ],
                        value="auto",
                        label="Sayfa Polaritesi",
                    )
                api_mode = gr.Radio(
                    choices=[
                        ("Ekonomik — En fazla 1 API çağrısı (Önerilen)", "eco"),
                        ("Çevrimdışı — 0 API çağrısı (Tamamen Yerel)", "offline"),
                        ("Yüksek Kalite — Kontrollü Çoklu API", "quality"),
                    ],
                    value=resolve_default_api_mode(),
                    label="API Kullanım Modu",
                )
                llm_provider = gr.Dropdown(
                    choices=[
                        ("Otomatik (Yerel Ollama → Gemini → Groq)", "auto"),
                        ("Yalnızca Yerel Ollama (0 API)", "ollama"),
                        ("Gemini", "gemini"),
                        ("Groq", "groq"),
                    ],
                    value="auto",
                    label="LLM Sağlayıcı Tercihi",
                )
                use_cache = gr.Checkbox(
                    value=resolve_default_cache_enabled(),
                    label="Önbellek Kullan (Aynı notta 0 API)",
                )
                use_llm = gr.Checkbox(value=True, label="LLM Düzeltme + Özet + 5 Kart")
                vectorize_graphs = gr.Checkbox(
                    value=False,
                    label="Grafikleri Vektörel SVG Olarak Çiz (Varsayılan: Yerel OpenCV, 0 API)",
                )

                with gr.Accordion("İsteğe Bağlı Token Tasarrufu Ayarları", open=False):
                    do_correct = gr.Checkbox(value=True, label="Metin Düzelt (Patch modu)")
                    do_summary = gr.Checkbox(value=True, label="Özet Üret")
                    do_cards = gr.Checkbox(value=True, label="5 Çalışma Kartı Üret")
                    ai_svg_redraw = gr.Checkbox(
                        value=False,
                        label="Grafikleri AI (Gemini) ile Yeniden Çiz (Ekstra API, yalnızca Yüksek Kalite)",
                    )
                    clear_cache_btn = gr.Button("API Önbelleğini Temizle")
                    cache_status = gr.Markdown("")

                api_key_box = gr.Textbox(label="Gemini API Anahtarı (opsiyonel)", type="password")
                run_btn = gr.Button("Not(lar)ı Tara ve İşle", variant="primary")

            with gr.Column(scale=2):
                meta_output = gr.Markdown()

                with gr.Tabs():
                    with gr.Tab("PDF ve SVG Çıktı"):
                        out_pdf_file = gr.File(label="Derli Toplu PDF Raporunu İndir")
                        gr.Markdown("### Vektörel SVG Grafikler")
                        out_svg_preview = gr.HTML()

                    with gr.Tab("Özet ve 5 Kart"):
                        out_summary = gr.Markdown()
                        out_cards = gr.Markdown()
                        out_gallery = gr.Gallery(label="Temiz Çizimler (Tüm Sayfalar)", columns=3)

                    with gr.Tab("Metin Karşılaştırma"):
                        with gr.Row():
                            out_raw_text = gr.Textbox(label="Ham OCR (Birleşik)", lines=14)
                            out_corrected_text = gr.Textbox(label="Düzeltilmiş Metin", lines=14)

                    with gr.Tab("Formüller (LaTeX)"):
                        out_latex_box = gr.Textbox(label="Düzenlenebilir LaTeX", lines=10)
                        out_latex_preview = gr.Markdown()
                        out_latex_box.change(
                            fn=_render_latex_edit,
                            inputs=out_latex_box,
                            outputs=out_latex_preview,
                        )

                    with gr.Tab("Bölge Ayrıştırma"):
                        out_layout_img = gr.Gallery(
                            label="Tespit Edilen Bölgeler (Tüm Sayfalar)", columns=2
                        )
                        out_regions_json = gr.Code(
                            label="Bölge Listesi (JSON - Tüm Sayfalar)", language="json"
                        )

                    with gr.Tab("Temizlenmiş Görseller"):
                        with gr.Row():
                            out_white = gr.Gallery(
                                label="1. Temiz Beyaz (Tüm Sayfalar)", columns=2
                            )
                            out_scanner = gr.Gallery(
                                label="2. Tarayıcı S/B (Tüm Sayfalar)", columns=2
                            )
                        with gr.Row():
                            out_annotated = gr.Gallery(
                                label="3. OCR Kutuları (Tüm Sayfalar)", columns=2
                            )
                            out_transparent_file = gr.File(label="Şeffaf PNG (İlk Sayfa)")

        clear_cache_btn.click(fn=_clear_api_cache, inputs=[], outputs=[cache_status])

        run_btn.click(
            fn=process_note,
            inputs=[
                input_files,
                ocr_lang,
                is_grid,
                bg_thresh,
                use_llm,
                vectorize_graphs,
                api_key_box,
                api_mode,
                llm_provider,
                use_cache,
                do_correct,
                do_summary,
                do_cards,
                ai_svg_redraw,
                bw_method,
                bw_k,
                polarity_mode,
            ],
            outputs=[
                out_white,
                out_scanner,
                out_annotated,
                out_transparent_file,
                out_layout_img,
                out_regions_json,
                out_latex_box,
                out_latex_preview,
                meta_output,
                out_raw_text,
                out_corrected_text,
                out_summary,
                out_cards,
                out_gallery,
                out_pdf_file,
                out_svg_preview,
            ],
        )

    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    demo = build_demo()
    demo.launch(
        server_name="0.0.0.0",
        server_port=args.port,
        share=args.share or os.getenv("GRADIO_SHARE", "0") == "1",
        allowed_paths=["outputs"],
    )
