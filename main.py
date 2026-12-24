from __future__ import annotations

import argparse
import os
import cv2

from api_manager import (
    APICache,
    RunUsageTracker,
    resolve_default_api_mode,
    resolve_default_cache_enabled,
)
from llm_processor import is_ollama_configured, postprocess_unified
from vision_ocr import NotebookVisionPipeline


def run_pipeline(
    image_path: str,
    lang: str = "tr",
    api_key: str | None = None,
    remove_vertical_lines: bool = False,
    use_llm: bool = True,
    api_mode: str = "eco",
    use_cache: bool = True,
    provider: str = "auto",
    do_correct: bool = True,
    do_summary: bool = True,
    do_cards: bool = True,
    binarization_method: str = "hybrid",
    binarization_k: float = 0.20,
    polarity_mode: str = "auto",
) -> dict:
    """Görüntü temizleme, OCR, dil algılama ve bütçe kontrollü LLM aşamalarını çalıştırır."""
    pipeline = NotebookVisionPipeline(
        lang=lang,
        remove_horizontal_lines=True,
        remove_vertical_lines=remove_vertical_lines,
        binarization_method=binarization_method,
        binarization_k=binarization_k,
        polarity_mode=polarity_mode,
    )
    vision_out = pipeline.process(image_path)

    tracker = RunUsageTracker(api_mode=api_mode, use_cache=use_cache)
    cache = APICache() if use_cache else None

    llm_out = None
    if use_llm:
        allow_api = tracker.api_mode != "offline"
        ollama_active = is_ollama_configured(provider)
        llm_out = postprocess_unified(
            raw_text=vision_out["full_text"],
            detected_lang=vision_out["meta"].get("detected_lang", "unknown"),
            avg_ocr_confidence=float(vision_out["meta"].get("avg_confidence", 0.0)),
            api_key=api_key or os.getenv("GEMINI_API_KEY"),
            provider_preference=provider,
            do_correct=do_correct,
            do_summary=do_summary,
            do_cards=do_cards and (allow_api or ollama_active),
            usage=tracker,
            cache=cache,
            allow_api=allow_api,
        )

    return {"vision": vision_out, "llm": llm_out, "usage": tracker}


def main() -> None:
    parser = argparse.ArgumentParser(description="Ders Notu Tarayıcı — Minimum API Çalıştırıcı")
    parser.add_argument("image_path", nargs="?", default="test_not.jpg", help="Defter fotoğrafı yolu")
    parser.add_argument("--lang", default="tr", help="PaddleOCR dil kodu (varsayılan: tr)")
    parser.add_argument(
        "--kareli",
        action="store_true",
        help="Kareli defter için dikey çizgi temizlemeyi de açar",
    )
    parser.add_argument(
        "--bw-method",
        choices=["hybrid", "sauvola", "wolf", "otsu_local"],
        default="hybrid",
        help="Siyah-beyaz eşikleme yöntemi (varsayılan: hybrid)",
    )
    parser.add_argument(
        "--bw-k",
        type=float,
        default=0.20,
        help="S/B mürekkep hassasiyet katsayısı k (düşük: soluk kalemleri daha çok tutar)",
    )
    parser.add_argument(
        "--polarity",
        choices=["auto", "light", "dark"],
        default="auto",
        help="Sayfa polaritesi: auto (akıllı algılama), light, dark (tahta/koyu tema)",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Yalnızca OpenCV + PaddleOCR çalıştırır (API anahtarı gerekmez)",
    )
    parser.add_argument(
        "--api-mode",
        choices=["offline", "eco", "quality"],
        default=resolve_default_api_mode(),
        help="API kullanım modu: offline (0 API), eco (en fazla 1 API), quality (çoklu API)",
    )
    parser.add_argument(
        "--provider",
        choices=["auto", "ollama", "gemini", "groq"],
        default="auto",
        help="LLM sağlayıcı tercihi (varsayılan: auto)",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="SQLite disk önbelleğini devre dışı bırakır",
    )
    parser.add_argument(
        "--no-summary",
        action="store_true",
        help="Özet üretimini kapatarak çıkış tokenından tasarruf eder",
    )
    parser.add_argument(
        "--no-cards",
        action="store_true",
        help="5 çalışma kartı üretimini kapatarak çıkış tokenından tasarruf eder",
    )
    args = parser.parse_args()

    res = run_pipeline(
        image_path=args.image_path,
        lang=args.lang,
        remove_vertical_lines=args.kareli,
        use_llm=not args.no_llm,
        api_mode=args.api_mode,
        use_cache=resolve_default_cache_enabled() and not args.no_cache,
        provider=args.provider,
        do_summary=not args.no_summary,
        do_cards=not args.no_cards,
        binarization_method=args.bw_method,
        binarization_k=args.bw_k,
        polarity_mode=args.polarity,
    )

    vision = res["vision"]
    cv2.imwrite("1_temiz_beyaz.jpg", vision["white_bg"])
    cv2.imwrite("2_tarayici_sb.jpg", vision["scanner_image"])
    cv2.imwrite("3_seffaf.png", vision["transparent_bgra"])
    cv2.imwrite("4_ocr_kutular.jpg", vision["annotated_image"])

    print("=== META BİLGİLER ===")
    print(vision["meta"])
    print("\n=== API KULLANIM RAPORU ===")
    print(res["usage"].summary_markdown())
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
            print(f"{i}. Soru: {kart.get('soru', '')}")
            print(f"   Cevap: {kart.get('cevap', '')}")


if __name__ == "__main__":
    main()
