from __future__ import annotations

import argparse
import os
import cv2

from vision_ocr import NotebookVisionPipeline
from llm_processor import postprocess_with_llm


def run_pipeline(
    image_path: str,
    lang: str = "tr",
    api_key: str | None = None,
    remove_vertical_lines: bool = False,
    use_llm: bool = True,
) -> dict:
    """Görüntü temizleme, OCR, dil algılama ve LLM aşamalarını uçtan uca çalıştırır."""
    pipeline = NotebookVisionPipeline(
        lang=lang,
        remove_horizontal_lines=True,
        remove_vertical_lines=remove_vertical_lines,
    )
    vision_out = pipeline.process(image_path)

    llm_out = None
    if use_llm:
        llm_out = postprocess_with_llm(
            raw_text=vision_out["full_text"],
            detected_lang=vision_out["meta"].get("detected_lang", "unknown"),
            api_key=api_key or os.getenv("GEMINI_API_KEY"),
        )

    return {"vision": vision_out, "llm": llm_out}


def main() -> None:
    parser = argparse.ArgumentParser(description="Ders Notu Tarayıcı — MVP Çalıştırıcı")
    parser.add_argument("image_path", nargs="?", default="test_not.jpg", help="Defter fotoğrafı yolu")
    parser.add_argument("--lang", default="tr", help="PaddleOCR dil kodu (varsayılan: tr)")
    parser.add_argument(
        "--kareli",
        action="store_true",
        help="Kareli defter için dikey çizgi temizlemeyi de açar",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Yalnızca OpenCV + PaddleOCR çalıştırır (API anahtarı gerekmez)",
    )
    args = parser.parse_args()

    res = run_pipeline(
        image_path=args.image_path,
        lang=args.lang,
        remove_vertical_lines=args.kareli,
        use_llm=not args.no_llm,
    )

    vision = res["vision"]
    cv2.imwrite("1_temiz_beyaz.jpg", vision["white_bg"])
    cv2.imwrite("2_tarayici_sb.jpg", vision["scanner_image"])
    cv2.imwrite("3_seffaf.png", vision["transparent_bgra"])
    cv2.imwrite("4_ocr_kutular.jpg", vision["annotated_image"])

    print("=== META BİLGİLER ===")
    print(vision["meta"])
    print("\n=== HAM OCR METNİ ===")
    print(vision["full_text"])

    if res["llm"]:
        llm = res["llm"]
        print("\n=== DÜZELTİLMİŞ METİN ===")
        print(llm["duzeltilmis_metin"])

        print("\n=== ÖZET ===")
        for madde in llm["ozet"]:
            print("-", madde)

        print("\n=== 5 ÇALIŞMA KARTI ===")
        for i, kart in enumerate(llm["kartlar"], 1):
            print(f"{i}. Soru: {kart['soru']}")
            print(f"   Cevap: {kart['cevap']}")


if __name__ == "__main__":
    main()
