from __future__ import annotations

import json
import os
from google import genai
from google.genai import types

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


def postprocess_with_llm(
    raw_text: str,
    detected_lang: str = "unknown",
    api_key: str | None = None,
    model_name: str = "gemini-3.5-flash-lite",
) -> dict:
    """
    Ham OCR metnindeki karakter hatalarını bağlama göre düzeltir,
    tek çağrıda özet ve 5 çalışma kartını (flashcard) JSON olarak döndürür.
    """
    resolved_key = api_key or os.getenv("GEMINI_API_KEY")
    if not resolved_key:
        raise ValueError(
            "GEMINI_API_KEY bulunamadı. Parametre, .env dosyası veya ortam değişkeni olarak tanımlayın."
        )

    client = genai.Client(api_key=resolved_key)
    prompt = f"""
Aşağıda bir ders notundan OpenCV + PaddleOCR ile çıkarılmış ham el yazısı metni var.
Tespit edilen dil: {detected_lang}

Görevlerin:
1. "duzeltilmis_metin": Yalnızca açık OCR harf hatalarını bağlama göre düzelt. Yeni bilgi ekleme, cümle silme veya yorum katma.
2. "ozet": Notun ana fikirlerini 3-5 kısa maddede özetle (notun kendi dilinde).
3. "kartlar": Nottan çalışmaya uygun tam 5 adet soru-cevap (flashcard) üret (notun kendi dilinde).

Yalnızca şu JSON şemasında yanıt ver:
{{
  "dil": "{detected_lang}",
  "duzeltilmis_metin": "...",
  "ozet": ["..."],
  "kartlar": [{{"soru": "...", "cevap": "..."}}]
}}

HAM OCR METNİ:
---
{raw_text}
---
"""

    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.1,
            response_mime_type="application/json",
        ),
    )
    return json.loads(response.text)
