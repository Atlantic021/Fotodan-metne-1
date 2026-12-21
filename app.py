from __future__ import annotations

import argparse
import json
import os
import tempfile
import cv2
import gradio as gr
import numpy as np

from vision_ocr import NotebookVisionPipeline
from llm_processor import postprocess_with_llm
from layout_analyzer import analyze_layout
from formula_ocr import formula_to_latex

_PIPELINE_CACHE: dict[str, NotebookVisionPipeline] = {}


def get_pipeline(lang: str, remove_vertical_lines: bool, bg_threshold: int) -> NotebookVisionPipeline:
    if lang not in _PIPELINE_CACHE:
        _PIPELINE_CACHE[lang] = NotebookVisionPipeline(
            lang=lang,
            remove_horizontal_lines=True,
            remove_vertical_lines=remove_vertical_lines,
            bg_threshold=bg_threshold,
        )
    pipeline = _PIPELINE_CACHE[lang]
    pipeline.remove_vertical_lines = remove_vertical_lines
    pipeline.bg_threshold = int(bg_threshold)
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
        else "_Özet üretilemedi._"
    )

    kartlar = llm_out.get("kartlar", [])
    kart_bloklari = []
    for i, kart in enumerate(kartlar, 1):
        kart_bloklari.append(
            f"**Kart {i} — Soru:** {kart.get('soru', '')}\n\n> **Cevap:** {kart.get('cevap', '')}"
        )
    kartlar_md = "\n\n---\n\n".join(kart_bloklari) if kart_bloklari else "_Çalışma kartı üretilemedi._"

    if drawing_paths:
        embeds = "\n".join(
            f"![Çizim {i}](file={p})" for i, p in enumerate(drawing_paths, 1)
        )
        kartlar_md += f"\n\n### Gömülen Temiz Çizimler\n{embeds}"

    return ozet_md, kartlar_md


def process_note(
    image_rgb: np.ndarray | None,
    ocr_lang: str,
    is_grid_notebook: bool,
    bg_threshold: int,
    use_llm: bool,
    api_key_input: str,
):
    if image_rgb is None:
        raise gr.Error("Lütfen önce bir ders notu fotoğrafı yükleyin.")

    image_bgr = _to_bgr(image_rgb)
    pipeline = get_pipeline(ocr_lang, is_grid_notebook, bg_threshold)
    vision_out = pipeline.process_image(image_bgr)

    white_bg = vision_out["white_bg"]
    transparent_bgra = vision_out["transparent_bgra"]
    white_bg_rgb = cv2.cvtColor(white_bg, cv2.COLOR_BGR2RGB)
    scanner_img = vision_out["scanner_image"]
    annotated_rgb = cv2.cvtColor(vision_out["annotated_image"], cv2.COLOR_BGR2RGB)

    tmp_png = os.path.join(tempfile.gettempdir(), "ders_notu_seffaf.png")
    cv2.imwrite(tmp_png, transparent_bgra)

    # Bonus 1: Bölge ayrıştırma
    regions, layout_vis_bgr = analyze_layout(white_bg, ocr_blocks=vision_out["blocks"])
    layout_vis_rgb = cv2.cvtColor(layout_vis_bgr, cv2.COLOR_BGR2RGB)

    resolved_key = (api_key_input or "").strip() or os.getenv("GEMINI_API_KEY")

    # Bonus 2: Formül -> LaTeX
    latex_lines: list[str] = []
    # Bonus 3: Çizimleri şeffaf PNG olarak kaydet
    drawings_dir = os.path.join("outputs", "drawings")
    os.makedirs(drawings_dir, exist_ok=True)
    drawing_paths: list[str] = []

    h_img, w_img = transparent_bgra.shape[:2]
    formula_idx = 0
    drawing_idx = 0

    for r in regions:
        x1, y1, x2, y2 = r["bbox"]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w_img, x2), min(h_img, y2)
        if x2 <= x1 or y2 <= y1:
            continue

        if r["type"] == "formula":
            formula_idx += 1
            crop_bgr = white_bg[y1:y2, x1:x2]
            res = formula_to_latex(crop_bgr, api_key=resolved_key)
            if res["latex"]:
                latex_lines.append(f"% Formül {formula_idx} ({res['engine']})\n{res['latex']}")
        elif r["type"] == "drawing":
            drawing_idx += 1
            crop_bgra = transparent_bgra[y1:y2, x1:x2]
            out_path = os.path.join(drawings_dir, f"drawing_{drawing_idx}.png")
            cv2.imwrite(out_path, crop_bgra)
            drawing_paths.append(out_path)

    latex_text = "\n\n".join(latex_lines) if latex_lines else ""
    latex_preview = (
        "\n\n".join(
            f"**Bölüm {i}:**\n$$\n{blk.splitlines()[-1]}\n$$"
            for i, blk in enumerate(latex_lines, 1)
        )
        if latex_lines
        else "_Formül bölgesi tespit edilmedi._"
    )

    raw_text = vision_out["full_text"]
    meta = vision_out["meta"]
    meta_md = (
        f"**Dil:** `{meta.get('detected_lang', 'unknown')}` "
        f"(`{meta.get('lang_confidence', 0.0)}`) | "
        f"**Satır:** `{meta.get('line_count', 0)}` | "
        f"**OCR Güveni:** `{meta.get('avg_confidence', 0.0)}` | "
        f"**Bölge:** `{len(regions)}` (`{drawing_idx}` çizim, `{formula_idx}` formül)"
    )

    corrected_text = raw_text
    summary_md = "_LLM aşaması kapalı._"
    cards_md = "_LLM aşaması kapalı._"

    if use_llm:
        if not resolved_key:
            summary_md = "⚠ **GEMINI_API_KEY bulunamadı.** `.env` veya kutuya anahtar girin."
            cards_md = summary_md
        elif not raw_text.strip():
            summary_md = "⚠ OCR metin okuyamadığı için LLM çağrısı yapılmadı."
            cards_md = summary_md
        else:
            try:
                llm_out = postprocess_with_llm(
                    raw_text=raw_text,
                    detected_lang=meta.get("detected_lang", "unknown"),
                    api_key=resolved_key,
                )
                corrected_text = llm_out.get("duzeltilmis_metin", raw_text)
                summary_md, cards_md = _format_summary_and_cards(llm_out, drawing_paths)
            except Exception as exc:
                summary_md = f"❌ **LLM Hatası:** `{exc}`"
                cards_md = summary_md

    regions_json = json.dumps(regions, ensure_ascii=False, indent=2)

    return (
        white_bg_rgb,
        scanner_img,
        annotated_rgb,
        tmp_png,
        layout_vis_rgb,
        regions_json,
        latex_text,
        latex_preview,
        meta_md,
        raw_text,
        corrected_text,
        summary_md,
        cards_md,
        drawing_paths,
    )


def _render_latex_edit(latex_raw: str) -> str:
    cleaned = "\n".join(
        line for line in (latex_raw or "").splitlines() if not line.strip().startswith("%")
    ).strip()
    if not cleaned:
        return "_Formül boş._"
    return f"$$\n{cleaned}\n$$"


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="Ders Notu Tarayıcı — Bonuslu") as demo:
        gr.Markdown(
            "# Ders Notu Tarayıcı\n"
            "OpenCV temizleme + PaddleOCR 3.x + Bölge Ayrıştırma + Formül-LaTeX + Çizim Gömme + Gemini LLM."
        )

        with gr.Row():
            with gr.Column(scale=1):
                input_img = gr.Image(type="numpy", label="Defter Fotoğrafı Yükle")
                ocr_lang = gr.Dropdown(choices=["tr", "en"], value="tr", label="OCR Dil Modeli")
                is_grid = gr.Checkbox(value=False, label="Kareli Defter")
                bg_thresh = gr.Slider(170, 240, value=210, step=5, label="bg_threshold")
                use_llm = gr.Checkbox(value=True, label="LLM Düzeltme + Özet + 5 Kart")
                api_key_box = gr.Textbox(label="Gemini API Anahtarı", type="password")
                run_btn = gr.Button("Notu Tara ve İşle", variant="primary")

            with gr.Column(scale=2):
                meta_output = gr.Markdown()

                with gr.Tabs():
                    with gr.Tab("Temizlenmiş Görseller"):
                        with gr.Row():
                            out_white = gr.Image(label="1. Temiz Beyaz")
                            out_scanner = gr.Image(label="2. Tarayıcı S/B")
                        with gr.Row():
                            out_annotated = gr.Image(label="3. OCR Kutuları")
                            out_transparent_file = gr.File(label="Şeffaf PNG")

                    with gr.Tab("Bölge Ayrıştırma"):
                        out_layout_img = gr.Image(label="Tespit Edilen Bölgeler")
                        out_regions_json = gr.Code(label="Bölge Listesi (JSON)", language="json")

                    with gr.Tab("Formüller (LaTeX)"):
                        out_latex_box = gr.Textbox(label="Düzenlenebilir LaTeX", lines=10)
                        out_latex_preview = gr.Markdown()
                        out_latex_box.change(fn=_render_latex_edit, inputs=out_latex_box, outputs=out_latex_preview)

                    with gr.Tab("Metin Karşılaştırma"):
                        with gr.Row():
                            out_raw_text = gr.Textbox(label="Ham OCR", lines=14)
                            out_corrected_text = gr.Textbox(label="Düzeltilmiş Metin", lines=14)

                    with gr.Tab("Özet ve 5 Kart"):
                        out_summary = gr.Markdown()
                        out_cards = gr.Markdown()
                        out_gallery = gr.Gallery(label="Temiz Çizimler", columns=3)

        run_btn.click(
            fn=process_note,
            inputs=[input_img, ocr_lang, is_grid, bg_thresh, use_llm, api_key_box],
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