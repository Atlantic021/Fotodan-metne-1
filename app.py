from __future__ import annotations

import argparse
import os
import tempfile
import cv2
import gradio as gr
import numpy as np

from vision_ocr import NotebookVisionPipeline
from llm_processor import postprocess_with_llm

# PaddleOCR modellerini her istekte tekrar yüklememek için dil bazlı önbellek
_PIPELINE_CACHE: dict[str, NotebookVisionPipeline] = {}


def get_pipeline(
    lang: str,
    remove_vertical_lines: bool,
    bg_threshold: int,
) -> NotebookVisionPipeline:
    """Seçilen dil için NotebookVisionPipeline örneğini önbellekten döndürür."""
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
    """Gradio'dan gelen RGB/RGBA/Gri NumPy görüntüsünü OpenCV BGR formatına çevirir."""
    if image_np.ndim == 2:
        return cv2.cvtColor(image_np, cv2.COLOR_GRAY2BGR)
    if image_np.shape[2] == 4:
        return cv2.cvtColor(image_np, cv2.COLOR_RGBA2BGR)
    return cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)


def _format_summary_and_cards(llm_out: dict) -> tuple[str, str]:
    """LLM JSON çıktısını arayüz için okunaklı Markdown bloklarına dönüştürür."""
    ozet_maddeleri = llm_out.get("ozet", [])
    ozet_md = (
        "\n".join(f"- {madde}" for madde in ozet_maddeleri)
        if ozet_maddeleri
        else "_Özet üretilemedi._"
    )

    kartlar = llm_out.get("kartlar", [])
    kart_bloklari = []
    for i, kart in enumerate(kartlar, 1):
        soru = kart.get("soru", "")
        cevap = kart.get("cevap", "")
        kart_bloklari.append(f"**Kart {i} — Soru:** {soru}\n\n> **Cevap:** {cevap}")
    kartlar_md = "\n\n---\n\n".join(kart_bloklari) if kart_bloklari else "_Çalışma kartı üretilemedi._"

    return ozet_md, kartlar_md


def process_note(
    image_rgb: np.ndarray | None,
    ocr_lang: str,
    is_grid_notebook: bool,
    bg_threshold: int,
    use_llm: bool,
    api_key_input: str,
):
    """Gradio arayüzünden gelen fotoğrafı uçtan uca işler."""
    if image_rgb is None:
        raise gr.Error("Lütfen önce bir ders notu fotoğrafı yükleyin.")

    image_bgr = _to_bgr(image_rgb)
    pipeline = get_pipeline(
        lang=ocr_lang,
        remove_vertical_lines=is_grid_notebook,
        bg_threshold=bg_threshold,
    )
    vision_out = pipeline.process_image(image_bgr)

    white_bg_rgb = cv2.cvtColor(vision_out["white_bg"], cv2.COLOR_BGR2RGB)
    scanner_img = vision_out["scanner_image"]
    annotated_rgb = cv2.cvtColor(vision_out["annotated_image"], cv2.COLOR_BGR2RGB)

    tmp_png = os.path.join(tempfile.gettempdir(), "ders_notu_seffaf.png")
    cv2.imwrite(tmp_png, vision_out["transparent_bgra"])

    raw_text = vision_out["full_text"]
    meta = vision_out["meta"]
    meta_md = (
        f"**Tespit Edilen Dil:** `{meta.get('detected_lang', 'unknown')}` "
        f"(güven: `{meta.get('lang_confidence', 0.0)}`) | "
        f"**Satır Sayısı:** `{meta.get('line_count', 0)}` | "
        f"**Ortalama OCR Güveni:** `{meta.get('avg_confidence', 0.0)}` | "
        f"**Perspektif:** `{meta.get('perspective_applied', False)}` | "
        f"**Auto-Crop:** `{meta.get('auto_cropped', False)}`"
    )

    corrected_text = ""
    summary_md = "_LLM aşaması kapalı._"
    cards_md = "_LLM aşaması kapalı._"

    if use_llm:
        resolved_key = (api_key_input or "").strip() or os.getenv("GEMINI_API_KEY")
        if not resolved_key:
            corrected_text = raw_text
            summary_md = (
                "⚠ **GEMINI_API_KEY bulunamadı.** `.env` dosyasına ekleyin "
                "veya sol paneldeki API Anahtarı kutusuna girin."
            )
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
                summary_md, cards_md = _format_summary_and_cards(llm_out)
            except Exception as exc:
                corrected_text = raw_text
                summary_md = f"❌ **LLM Hatası:** `{exc}`"
                cards_md = summary_md

    return (
        white_bg_rgb,
        scanner_img,
        annotated_rgb,
        tmp_png,
        meta_md,
        raw_text,
        corrected_text,
        summary_md,
        cards_md,
    )


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="Ders Notu Tarayıcı — Ekip 2") as demo:
        gr.Markdown(
            "# Ders Notu Tarayıcı\n"
            "El yazısı defter fotoğraflarını **OpenCV** ile temizler, **PaddleOCR 3.x** ile okur "
            "ve **Gemini API** ile düzeltilmiş metin, özet ve 5 çalışma kartı üretir."
        )

        with gr.Row():
            with gr.Column(scale=1):
                input_img = gr.Image(type="numpy", label="Defter Fotoğrafı Yükle")
                ocr_lang = gr.Dropdown(
                    choices=["tr", "en"],
                    value="tr",
                    label="OCR Dil Modeli",
                    info="tr (Latin) Türkçe ve İngilizce karışık notları tek seferde okur.",
                )
                is_grid = gr.Checkbox(
                    value=False,
                    label="Kareli Defter (Dikey çizgileri de temizle)",
                )
                bg_thresh = gr.Slider(
                    minimum=170,
                    maximum=240,
                    value=210,
                    step=5,
                    label="Arka Plan Temizleme Eşiği (bg_threshold)",
                )
                use_llm = gr.Checkbox(
                    value=True,
                    label="LLM ile OCR Düzeltme + Özet + 5 Çalışma Kartı",
                )
                api_key_box = gr.Textbox(
                    label="Gemini API Anahtarı (İsteğe Bağlı)",
                    type="password",
                    placeholder="Boş bırakırsanız .env / GEMINI_API_KEY kullanılır",
                )
                run_btn = gr.Button("Notu Tara ve İşle", variant="primary")

            with gr.Column(scale=2):
                meta_output = gr.Markdown("_Sonuç meta bilgileri burada görünecek._")

                with gr.Tabs():
                    with gr.Tab("Temizlenmiş Görseller"):
                        with gr.Row():
                            out_white = gr.Image(label="1. Temiz Beyaz (OCR Girdisi)")
                            out_scanner = gr.Image(label="2. Tarayıcı Çıktısı (S/B)")
                        with gr.Row():
                            out_annotated = gr.Image(label="3. PaddleOCR Kutuları")
                            out_transparent_file = gr.File(
                                label="Şeffaf Arka Planlı PNG İndir (Bonus Diyagram Hazırlığı)"
                            )

                    with gr.Tab("Metin Karşılaştırma"):
                        with gr.Row():
                            out_raw_text = gr.Textbox(
                                label="Ham OCR Metni (PaddleOCR)",
                                lines=16,
                            )
                            out_corrected_text = gr.Textbox(
                                label="Düzeltilmiş Metin (LLM)",
                                lines=16,
                            )

                    with gr.Tab("Özet ve 5 Çalışma Kartı"):
                        gr.Markdown("### Not Özeti")
                        out_summary = gr.Markdown()
                        gr.Markdown("### 5 Çalışma Kartı (Flashcards)")
                        out_cards = gr.Markdown()

        run_btn.click(
            fn=process_note,
            inputs=[input_img, ocr_lang, is_grid, bg_thresh, use_llm, api_key_box],
            outputs=[
                out_white,
                out_scanner,
                out_annotated,
                out_transparent_file,
                meta_output,
                out_raw_text,
                out_corrected_text,
                out_summary,
                out_cards,
            ],
        )

    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ders Notu Tarayıcı — Gradio Arayüzü")
    parser.add_argument(
        "--share",
        action="store_true",
        help="Colab/sunum için herkese açık geçici gradio.live linki oluşturur",
    )
    parser.add_argument("--port", type=int, default=7860, help="Sunucu portu (varsayılan: 7860)")
    args = parser.parse_args()

    demo = build_demo()
    demo.launch(
        server_name="0.0.0.0",
        server_port=args.port,
        share=args.share or os.getenv("GRADIO_SHARE", "0") == "1",
    )
