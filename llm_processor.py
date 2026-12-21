from __future__ import annotations

import json
import os
import time
from google import genai
from google.genai import types

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None


GEMINI_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
]


def _is_transient_error(exc: Exception) -> bool:
    msg = str(exc).upper()
    return any(
        token in msg
        for token in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED", "HIGH DEMAND", "DEADLINE")
    )


def _call_groq_fallback(prompt: str) -> dict | None:
    groq_key = (os.getenv("GROQ_API_KEY") or "").strip()
    if not groq_key or OpenAI is None:
        return None

    client = OpenAI(
        api_key=groq_key,
        base_url="https://api.groq.com/openai/v1",
    )
    resp = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "system",
                "content": "Yalnızca geçerli JSON döndür. Markdown veya ``` ekleme.",
            },
            {"role": "user", "content": prompt},
        ],
        temperature=0.1,
        response_format={"type": "json_object"},
    )
    return json.loads(resp.choices[0].message.content)


def postprocess_with_llm(
    raw_text: str,
    detected_lang: str = "unknown",
    api_key: str | None = None,
    model_name: str = "gemini-3.5-flash-lite",
    max_retries_per_model: int = 2,
) -> dict:
    """
    Önce Gemini modellerini dener.
    503 / yoğunluk hatasında otomatik olarak Groq (Llama 3.3 70B) yedeğine geçer.
    """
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

    last_error: Exception | None = None
    resolved_gemini_key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()

    # 1. Aşama: Gemini dene
    if resolved_gemini_key:
        client = genai.Client(api_key=resolved_gemini_key)
        env_model = (os.getenv("GEMINI_MODEL") or "").strip()
        model_queue = list(dict.fromkeys([m for m in [env_model, model_name, *GEMINI_MODELS] if m]))

        for current_model in model_queue:
            for attempt in range(1, max_retries_per_model + 1):
                try:
                    response = client.models.generate_content(
                        model=current_model,
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            temperature=0.1,
                            response_mime_type="application/json",
                        ),
                    )
                    return json.loads(response.text)
                except Exception as exc:
                    last_error = exc
                    if not _is_transient_error(exc):
                        break
                    if attempt < max_retries_per_model:
                        time.sleep(1.5 * attempt)

    # 2. Aşama: Gemini 503/yoğunluk verirse otomatik Groq yedeğine geç
    try:
        groq_out = _call_groq_fallback(prompt)
        if groq_out is not None:
            return groq_out
    except Exception as exc:
        last_error = exc

    raise RuntimeError(
        "Gemini geçici olarak yoğun (503) ve Groq yedeği tanımlı değil veya erişilemedi. "
        f".env dosyasına GROQ_API_KEY ekleyin. Son hata: {last_error}"
    )