from __future__ import annotations

import hashlib
import json
import os
import re
import time
from typing import Any

from api_manager import (
    APICache,
    RunUsageTracker,
    build_gemini_config,
    extract_gemini_usage_tokens,
    get_gemini_client,
    is_quota_or_auth_error,
    is_transient_server_error,
)

try:
    from google import genai
    from google.genai import types
except Exception:
    genai = None  # type: ignore[assignment]
    types = None  # type: ignore[assignment]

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

_SYSTEM_JSON_INSTRUCTION = (
    "Yalnızca geçerli JSON döndür. Markdown kod çiti (```) veya ekstra açıklama ekleme."
)
_IMPORTANCE_WORDS = {
    "tanım", "tanim", "kural", "önemli", "onemli", "sonuç", "sonuc",
    "formül", "formul", "yasa", "ilke", "teorem", "örnek", "ornek",
    "definition", "rule", "important", "result", "formula", "theorem", "law",
}


def clean_ocr_text_locally(raw_text: str) -> str:
    """Ham OCR metnini API kullanmadan temel kurallarla temizler."""
    if not raw_text:
        return ""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    # Satır sonundaki kelime bölme tirelerini birleştir (sayfa ayırıcıları hariç)
    text = re.sub(r"([a-zA-ZçğıöşüÇĞİÖŞÜ])-\n([a-zA-ZçğıöşüÇĞİÖŞÜ])", r"\1\2", text)
    cleaned_lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    joined = "\n".join(cleaned_lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def extractive_summary_locally(text: str, max_items: int = 4) -> list[str]:
    """Çevrimdışı mod (0 API) için basit çıkarımsal özet maddeleri üretir."""
    if not (text or "").strip():
        return []

    raw_candidates: list[str] = []
    for line in text.splitlines():
        s = line.strip().lstrip("-•*").strip()
        if not s or re.match(r"^---\s*Sayfa\s+\d+\s*---$", s):
            continue
        parts = re.split(r"(?<=[.!?])\s+", s)
        for p in parts:
            cand = p.strip()
            if len(cand) >= 18:
                raw_candidates.append(cand)

    if not raw_candidates:
        return []

    scored: list[tuple[float, int, str]] = []
    for idx, cand in enumerate(raw_candidates):
        length = len(cand)
        score = 0.0
        if 35 <= length <= 180:
            score += 2.0
        elif length > 180:
            score += 0.8
        else:
            score += 1.0
        if ":" in cand or "=" in cand:
            score += 1.4
        if re.search(r"\d", cand):
            score += 0.6
        low = cand.lower()
        if any(w in low for w in _IMPORTANCE_WORDS):
            score += 1.5
        if idx < 2:
            score += 0.4
        scored.append((score, idx, cand))

    scored.sort(key=lambda x: (-x[0], x[1]))

    selected: list[tuple[int, str]] = []
    selected_token_sets: list[set[str]] = []
    for _, idx, cand in scored:
        tokens = set(re.findall(r"[a-zA-ZçğıöşüÇĞİÖŞÜ0-9]{3,}", cand.lower()))
        is_dup = False
        for prev in selected_token_sets:
            if tokens and prev:
                overlap = len(tokens & prev) / float(len(tokens | prev))
                if overlap >= 0.72:
                    is_dup = True
                    break
        if is_dup:
            continue
        selected.append((idx, cand))
        selected_token_sets.append(tokens)
        if len(selected) >= max_items:
            break

    selected.sort(key=lambda x: x[0])
    return [c for _, c in selected]


def _apply_text_patches(text: str, patches: list[Any]) -> str:
    """
    Modelin döndürdüğü kısa yama (patch) listesini ham metne güvenle uygular.
    Kısa (1-2 karakterlik) riskli değiştirmelerde yalnızca tam kelime sınırı eşleşmesini kabul eder.
    """
    if not text or not patches:
        return text

    normalized: list[tuple[str, str]] = []
    for item in patches:
        wrong = ""
        right = ""
        if isinstance(item, dict):
            wrong = str(item.get("yanlis") or item.get("wrong") or item.get("from") or "")
            right = str(item.get("dogru") or item.get("right") or item.get("to") or "")
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            wrong = str(item[0] or "")
            right = str(item[1] or "")
        wrong = wrong.strip()
        right = right.strip()
        if not wrong or wrong == right:
            continue
        normalized.append((wrong, right))

    # Önce uzun yamaları uygula (kısa yamaların uzun ifadeleri bozmasını engeller)
    normalized.sort(key=lambda pair: len(pair[0]), reverse=True)

    result = text
    word_char_class = r"a-zA-ZçğıöşüÇĞİÖŞÜ0-9_"
    for wrong, right in normalized:
        escaped = re.escape(wrong)
        if len(wrong) < 3:
            pattern = re.compile(rf"(?<![{word_char_class}]){escaped}(?![{word_char_class}])")
            result = pattern.sub(lambda _m, r=right: r, result)
            continue

        # Baş/son kelime karakteriyse kelime sınırı ile değiştirerek başka kelimeleri bozma
        prefix = rf"(?<![{word_char_class}])" if re.match(rf"^[{word_char_class}]", wrong) else ""
        suffix = rf"(?![{word_char_class}])" if re.search(rf"[{word_char_class}]$", wrong) else ""
        pattern = re.compile(f"{prefix}{escaped}{suffix}")
        new_result, count = pattern.subn(lambda _m, r=right: r, result)
        if count > 0:
            result = new_result
    return result


def _safe_parse_json(raw_text: str) -> dict:
    """Markdown kod çitlerini ve çevreleyen metni ayıklayarak JSON sözlüğü döndürür."""
    cleaned = (raw_text or "").strip()
    if not cleaned:
        raise ValueError("LLM boş yanıt döndürdü.")
    cleaned = re.sub(r"```(?:json)?", "", cleaned, flags=re.IGNORECASE).replace("```", "").strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{[\s\S]*\}", cleaned)
    if match:
        parsed = json.loads(match.group(0))
        if isinstance(parsed, dict):
            return parsed
    raise ValueError(f"Geçerli JSON ayrıştırılamadı: {cleaned[:160]}")


def is_ollama_configured(provider_preference: str = "auto") -> bool:
    """Yerel Ollama arka ucunun seçili veya ortam değişkeniyle tanımlı olup olmadığını döndürür."""
    pref = (provider_preference or "auto").strip().lower()
    if pref == "ollama":
        return True
    if pref != "auto":
        return False
    return bool((os.getenv("OLLAMA_BASE_URL") or "").strip())


def _is_ollama_configured(provider_preference: str = "auto") -> bool:
    return is_ollama_configured(provider_preference)


def has_any_llm_backend(
    api_key: str | None = None,
    provider_preference: str = "auto",
) -> bool:
    """Ollama, Gemini veya Groq'tan en az birinin kullanılabilir olup olmadığını döndürür."""
    pref = (provider_preference or "auto").strip().lower()
    if is_ollama_configured(pref):
        return True
    gemini_key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
    groq_key = (os.getenv("GROQ_API_KEY") or "").strip()
    if pref == "gemini":
        return bool(gemini_key)
    if pref == "groq":
        return bool(groq_key)
    return bool(gemini_key or groq_key)


def _normalize_formulas_output(raw_formulas: Any) -> list[dict]:
    items: list[dict] = []
    if isinstance(raw_formulas, dict):
        for fid, tex in raw_formulas.items():
            cleaned = str(tex or "").strip().strip("$").strip()
            if cleaned:
                items.append({"id": str(fid), "latex": cleaned})
    elif isinstance(raw_formulas, list):
        for entry in raw_formulas:
            if isinstance(entry, dict):
                fid = str(entry.get("id") or "").strip()
                tex = str(entry.get("latex") or "").strip().strip("$").strip()
                if fid and tex:
                    items.append({"id": fid, "latex": tex})
    return items


def _build_unified_prompt(
    cleaned_text: str,
    detected_lang: str,
    *,
    effective_corr_mode: str,
    do_summary: bool,
    do_cards: bool,
    formula_crops: list[dict] | None,
    include_formula_hints_only: bool = False,
) -> str:
    tasks: list[str] = []
    schema: dict[str, Any] = {"dil": detected_lang}

    if effective_corr_mode == "patch":
        tasks.append(
            '"duzeltmeler": Yalnızca açık OCR harf hatalarını {"yanlis":"...","dogru":"..."} listesi olarak döndür. Metni baştan yazma.'
        )
        schema["duzeltmeler"] = [{"yanlis": "...", "dogru": "..."}]
    elif effective_corr_mode == "full":
        tasks.append(
            '"duzeltilmis_metin": Yalnızca açık OCR harf hatalarını düzelt; bilgi ekleme veya cümle silme.'
        )
        schema["duzeltilmis_metin"] = "..."

    if do_summary:
        tasks.append('"ozet": Notun ana fikirlerini 3-5 kısa maddede özetle.')
        schema["ozet"] = ["..."]

    if do_cards:
        tasks.append('"kartlar": Çalışmaya uygun tam 5 soru-cevap kartı üret.')
        schema["kartlar"] = [{"soru": "...", "cevap": "..."}]

    if formula_crops:
        f_ids = ", ".join(str(fc.get("id", f"F{i}")) for i, fc in enumerate(formula_crops, 1))
        if include_formula_hints_only:
            tasks.append(
                f'"formuller": Verilen OCR ipuçlarından ({f_ids}) saf LaTeX üret.'
            )
        else:
            tasks.append(
                f'"formuller": Eklenen formül görsellerini ({f_ids}) saf LaTeX olarak çöz.'
            )
        schema["formuller"] = [{"id": "F1", "latex": "..."}]

    parts = [
        f"Ders notu ham OCR metni (dil: {detected_lang}).",
        "Görevler:",
        *[f"- {t}" for t in tasks],
        "JSON şeması:",
        json.dumps(schema, ensure_ascii=False),
    ]

    if cleaned_text:
        parts.append(f"METİN:\n{cleaned_text}")

    if formula_crops and include_formula_hints_only:
        hint_lines = [
            f"- {fc.get('id', f'F{i}')}: {(fc.get('ocr_hint') or '').strip() or '(görsel mevcut değil)'}"
            for i, fc in enumerate(formula_crops, 1)
        ]
        parts.append("FORMÜL İPUÇLARI:\n" + "\n".join(hint_lines))

    return "\n".join(parts)


def _call_ollama(
    prompt: str,
    *,
    usage: RunUsageTracker | None = None,
    max_tokens: int = 1600,
) -> tuple[dict | None, str]:
    """Yerel Ollama sunucusunu OpenAI uyumlu uçtan çağırır (0 dış API key)."""
    if OpenAI is None:
        return (None, "")
    base_url = (os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434/v1").strip()
    model_name = (os.getenv("OLLAMA_MODEL") or "qwen2.5:7b").strip()
    api_key = (os.getenv("OLLAMA_API_KEY") or "ollama").strip()

    client = OpenAI(api_key=api_key, base_url=base_url)
    resp = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": _SYSTEM_JSON_INSTRUCTION},
            {"role": "user", "content": prompt},
        ],
        max_tokens=max_tokens,
        response_format={"type": "json_object"},
    )
    usage_obj = getattr(resp, "usage", None)
    if usage is not None:
        in_tok = int(getattr(usage_obj, "prompt_tokens", 0) or 0)
        out_tok = int(getattr(usage_obj, "completion_tokens", 0) or 0)
        usage.record_call(
            "ollama",
            model=model_name,
            input_tokens=in_tok,
            output_tokens=out_tok,
            count_toward_budget=False,
        )
    choices = getattr(resp, "choices", None)
    if not choices:
        raise ValueError("LLM yanıtında choices boş.")
    content = choices[0].message.content
    return (_safe_parse_json(content), f"ollama:{model_name}")


def _call_groq_fallback(
    prompt: str,
    *,
    usage: RunUsageTracker | None = None,
    max_tokens: int = 1600,
) -> tuple[dict | None, str]:
    """Metin tabanlı Groq API yedeği."""
    groq_key = (os.getenv("GROQ_API_KEY") or "").strip()
    if not groq_key or OpenAI is None:
        return (None, "")
    if usage is not None and not usage.can_call("groq"):
        return (None, "")

    model_name = (os.getenv("GROQ_MODEL") or "openai/gpt-oss-120b").strip()
    client = OpenAI(
        api_key=groq_key,
        base_url="https://api.groq.com/openai/v1",
    )
    try:
        resp = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": _SYSTEM_JSON_INSTRUCTION},
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
        )
        usage_obj = getattr(resp, "usage", None)
        if usage is not None:
            in_tok = int(getattr(usage_obj, "prompt_tokens", 0) or 0)
            out_tok = int(getattr(usage_obj, "completion_tokens", 0) or 0)
            usage.record_call(
                "groq",
                model=model_name,
                input_tokens=in_tok,
                output_tokens=out_tok,
            )
        choices = getattr(resp, "choices", None)
        if not choices:
            raise ValueError("LLM yanıtında choices boş.")
        content = choices[0].message.content
        return (_safe_parse_json(content), f"groq:{model_name}")
    except Exception as exc:
        if usage is not None and is_quota_or_auth_error(exc):
            usage.trip_circuit("groq")
        raise


def _call_gemini_unified(
    prompt: str,
    *,
    api_key: str,
    formula_crops: list[dict] | None = None,
    model_name: str = "gemini-3.5-flash-lite",
    max_retries_per_model: int = 1,
    max_output_tokens: int = 1600,
    usage: RunUsageTracker | None = None,
) -> tuple[dict | None, str]:
    """Metin ve çözülmemiş formül görsellerini TEK bir multimodal Gemini çağrısında işler."""
    if genai is None or types is None:
        return (None, "")
    client = get_gemini_client(api_key)
    if client is None:
        return (None, "")

    env_model = (os.getenv("GEMINI_MODEL") or "").strip()
    model_queue = list(dict.fromkeys([m for m in [env_model, model_name, *GEMINI_MODELS] if m]))

    contents: list[Any] = [prompt]
    for idx, fc in enumerate(formula_crops or [], 1):
        img_bytes = fc.get("jpeg_bytes") or b""
        if not img_bytes:
            continue
        fid = str(fc.get("id") or f"F{idx}")
        hint = (fc.get("ocr_hint") or "").strip()
        label = f"Formül {fid}:" + (f" (OCR ipucu: {hint})" if hint else "")
        contents.append(label)
        contents.append(
            types.Part.from_bytes(
                data=img_bytes,
                mime_type=str(fc.get("mime_type") or "image/jpeg"),
            )
        )

    last_error: Exception | None = None
    for current_model in model_queue:
        if usage is not None and "gemini" in usage.circuit_open_providers:
            break
        max_attempts = max(1, int(max_retries_per_model) + 1)
        for attempt in range(1, max_attempts + 1):
            if usage is not None and not usage.can_call("gemini"):
                return (None, "")
            try:
                config = build_gemini_config(
                    types,
                    current_model,
                    json_mode=True,
                    max_output_tokens=max_output_tokens,
                    system_instruction=_SYSTEM_JSON_INSTRUCTION,
                )
                response = client.models.generate_content(
                    model=current_model,
                    contents=contents,
                    config=config,
                )
                in_tok, out_tok, th_tok = extract_gemini_usage_tokens(response)
                if usage is not None:
                    usage.record_call(
                        "gemini",
                        model=current_model,
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        thought_tokens=th_tok,
                    )
                parsed = _safe_parse_json(getattr(response, "text", None) or "")
                return (parsed, f"gemini:{current_model}")
            except Exception as exc:
                last_error = exc
                if is_quota_or_auth_error(exc):
                    if usage is not None:
                        usage.trip_circuit("gemini")
                    raise
                if not is_transient_server_error(exc):
                    break
                if attempt < max_attempts:
                    time.sleep(1.0)

    if last_error is not None:
        raise last_error
    return (None, "")


def _estimate_max_output_tokens(
    cleaned_text: str,
    effective_corr_mode: str,
    do_summary: bool,
    do_cards: bool,
    formula_crops: list[dict] | None,
) -> int:
    total = 256
    if effective_corr_mode == "patch":
        total += 450
    elif effective_corr_mode == "full":
        total += min(2400, max(500, int(len(cleaned_text) / 2.2) + 200))
    if do_summary:
        total += 350
    if do_cards:
        total += 600
    if formula_crops:
        total += len(formula_crops) * 140
    return max(512, min(4096, total))


def _offline_result(
    cleaned_text: str,
    detected_lang: str,
    *,
    do_summary: bool,
    provider_label: str = "local-offline",
) -> dict:
    return {
        "dil": detected_lang,
        "duzeltilmis_metin": cleaned_text,
        "ozet": extractive_summary_locally(cleaned_text, max_items=4) if do_summary else [],
        "kartlar": [],
        "formuller": [],
        "provider": provider_label,
        "correction_mode_used": "local",
        "cached": False,
    }


def _compute_cache_key(
    cleaned_text: str,
    detected_lang: str,
    *,
    effective_corr_mode: str,
    do_summary: bool,
    do_cards: bool,
    provider_preference: str,
    model_name: str,
    formula_crops: list[dict] | None,
) -> str:
    formula_hashes = []
    for idx, fc in enumerate(formula_crops or [], 1):
        img_bytes = fc.get("jpeg_bytes") or b""
        img_sha = hashlib.sha256(img_bytes).hexdigest() if img_bytes else ""
        formula_hashes.append(
            {
                "id": str(fc.get("id") or f"F{idx}"),
                "hint": str(fc.get("ocr_hint") or "").strip(),
                "sha": img_sha,
            }
        )
    payload = {
        "text": cleaned_text,
        "lang": detected_lang,
        "corr": effective_corr_mode,
        "summary": bool(do_summary),
        "cards": bool(do_cards),
        "pref": (provider_preference or "auto").strip().lower(),
        "model": (os.getenv("GEMINI_MODEL") or model_name or "").strip(),
        "groq_model": (os.getenv("GROQ_MODEL") or "openai/gpt-oss-120b").strip(),
        "ollama_model": (os.getenv("OLLAMA_MODEL") or "qwen2.5:7b").strip(),
        "formulas": formula_hashes,
    }
    return APICache.make_hash("llm_unified_v2", payload)


def postprocess_unified(
    raw_text: str,
    detected_lang: str = "unknown",
    avg_ocr_confidence: float = 0.85,
    api_key: str | None = None,
    provider_preference: str = "auto",
    do_correct: bool = True,
    do_summary: bool = True,
    do_cards: bool = True,
    correction_mode: str = "auto",
    formula_crops: list[dict] | None = None,
    usage: RunUsageTracker | None = None,
    cache: APICache | None = None,
    allow_api: bool = True,
    model_name: str = "gemini-3.5-flash-lite",
    max_retries_per_model: int = 1,
) -> dict:
    """
    Metin düzeltme (patch/full), özet, 5 çalışma kartı ve çözülmemiş formül kırpmalarını
    mümkün olan en az API çağrısıyla (ekonomik modda en fazla 1 birleştirilmiş çağrı) işler.
    """
    cleaned = clean_ocr_text_locally(raw_text)
    pending_formulas = list(formula_crops or [])

    if not (do_correct or do_summary or do_cards or pending_formulas):
        return {
            "dil": detected_lang,
            "duzeltilmis_metin": cleaned,
            "ozet": [],
            "kartlar": [],
            "formuller": [],
            "provider": "none",
            "correction_mode_used": "none",
            "cached": False,
        }

    pref = (provider_preference or "auto").strip().lower()
    if pref not in {"auto", "ollama", "gemini", "groq"}:
        pref = "auto"

    if not do_correct or correction_mode == "none" or not cleaned:
        effective_corr_mode = "none"
    elif correction_mode == "auto":
        effective_corr_mode = "patch" if float(avg_ocr_confidence or 0.0) >= 0.75 else "full"
    elif correction_mode in {"patch", "full"}:
        effective_corr_mode = correction_mode
    else:
        effective_corr_mode = "patch"

    ollama_ready = _is_ollama_configured(pref)

    # Çevrimdışı mod (ve Ollama yoksa) -> 0 API çağrısı
    if not allow_api and not ollama_ready:
        return _offline_result(
            cleaned,
            detected_lang,
            do_summary=do_summary,
            provider_label="local-offline",
        )

    cache_key = _compute_cache_key(
        cleaned,
        detected_lang,
        effective_corr_mode=effective_corr_mode,
        do_summary=do_summary,
        do_cards=do_cards,
        provider_preference=pref,
        model_name=model_name,
        formula_crops=pending_formulas,
    )

    if cache is not None:
        cached = cache.get(cache_key)
        if cached is not None:
            if usage is not None:
                usage.record_cache_hit()
            out = dict(cached)
            out["cached"] = True
            return out

    max_out_tokens = _estimate_max_output_tokens(
        cleaned, effective_corr_mode, do_summary, do_cards, pending_formulas
    )
    prompt_multimodal = _build_unified_prompt(
        cleaned,
        detected_lang,
        effective_corr_mode=effective_corr_mode,
        do_summary=do_summary,
        do_cards=do_cards,
        formula_crops=pending_formulas,
        include_formula_hints_only=False,
    )
    prompt_text_only = _build_unified_prompt(
        cleaned,
        detected_lang,
        effective_corr_mode=effective_corr_mode,
        do_summary=do_summary,
        do_cards=do_cards,
        formula_crops=pending_formulas,
        include_formula_hints_only=True,
    )

    # Sağlayıcı sırası: Yerel Ollama -> Gemini -> Groq
    providers_order: list[str] = []
    if pref == "ollama":
        providers_order = ["ollama"]
    elif pref == "gemini":
        providers_order = ["gemini"]
    elif pref == "groq":
        providers_order = ["groq"]
    else:
        if ollama_ready:
            providers_order.append("ollama")
        if allow_api:
            providers_order.extend(["gemini", "groq"])

    raw_response: dict | None = None
    used_provider = ""
    last_error: Exception | None = None
    resolved_gemini_key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()

    for provider in providers_order:
        try:
            if provider == "ollama":
                raw_response, used_provider = _call_ollama(
                    prompt_text_only,
                    usage=usage,
                    max_tokens=max_out_tokens,
                )
            elif provider == "gemini" and allow_api and resolved_gemini_key:
                raw_response, used_provider = _call_gemini_unified(
                    prompt_multimodal,
                    api_key=resolved_gemini_key,
                    formula_crops=pending_formulas,
                    model_name=model_name,
                    max_retries_per_model=max_retries_per_model,
                    max_output_tokens=max_out_tokens,
                    usage=usage,
                )
            elif provider == "groq" and allow_api:
                raw_response, used_provider = _call_groq_fallback(
                    prompt_text_only,
                    usage=usage,
                    max_tokens=max_out_tokens,
                )
        except Exception as exc:
            last_error = exc
            raw_response = None

        if raw_response is not None:
            break

    if raw_response is None:
        if not allow_api:
            return _offline_result(
                cleaned,
                detected_lang,
                do_summary=do_summary,
                provider_label="local-offline-fallback",
            )
        if usage is not None and usage.blocked_by_budget > 0 and last_error is None:
            return _offline_result(
                cleaned,
                detected_lang,
                do_summary=do_summary,
                provider_label="local-budget-fallback",
            )
        err_detail = (
            f"Son hata: {last_error}"
            if last_error is not None
            else f"Seçili sağlayıcı için API anahtarı veya SDK eksik (provider='{pref}')."
        )
        raise RuntimeError(
            "Uygun LLM sağlayıcısına ulaşılamadı (Ollama / Gemini / Groq). "
            f"Çevrimdışı mod için api_mode='offline' seçin. {err_detail}"
        )

    if effective_corr_mode == "patch":
        patches = raw_response.get("duzeltmeler") or []
        corrected_text = _apply_text_patches(cleaned, patches) if isinstance(patches, list) else cleaned
    elif effective_corr_mode == "full":
        corrected_text = str(raw_response.get("duzeltilmis_metin") or cleaned)
    else:
        corrected_text = cleaned

    summary_list = raw_response.get("ozet", []) if do_summary else []
    if not isinstance(summary_list, list):
        summary_list = [str(summary_list)] if summary_list else []

    raw_cards = raw_response.get("kartlar", []) if do_cards else []
    cards_list: list[dict] = []
    if isinstance(raw_cards, list):
        for k in raw_cards:
            if isinstance(k, dict):
                cards_list.append(
                    {
                        "soru": str(k.get("soru", "")),
                        "cevap": str(k.get("cevap", "")),
                    }
                )

    formulas_out = _normalize_formulas_output(raw_response.get("formuller", []))

    result = {
        "dil": str(raw_response.get("dil") or detected_lang),
        "duzeltilmis_metin": corrected_text,
        "ozet": summary_list,
        "kartlar": cards_list,
        "formuller": formulas_out,
        "provider": used_provider,
        "correction_mode_used": effective_corr_mode,
        "cached": False,
    }

    if cache is not None:
        cache.set(cache_key, "llm_unified_v2", result)

    return result


def postprocess_with_llm(
    raw_text: str,
    detected_lang: str = "unknown",
    api_key: str | None = None,
    model_name: str = "gemini-3.5-flash-lite",
    max_retries_per_model: int = 2,
    avg_ocr_confidence: float = 0.85,
    provider_preference: str = "auto",
    do_correct: bool = True,
    do_summary: bool = True,
    do_cards: bool = True,
    correction_mode: str = "auto",
    usage: RunUsageTracker | None = None,
    cache: APICache | None = None,
    allow_api: bool = True,
) -> dict:
    """Geriye uyumlu sarmalayıcı — tüm çağrıları postprocess_unified üzerine yönlendirir."""
    return postprocess_unified(
        raw_text=raw_text,
        detected_lang=detected_lang,
        avg_ocr_confidence=avg_ocr_confidence,
        api_key=api_key,
        provider_preference=provider_preference,
        do_correct=do_correct,
        do_summary=do_summary,
        do_cards=do_cards,
        correction_mode=correction_mode,
        usage=usage,
        cache=cache,
        allow_api=allow_api,
        model_name=model_name,
        max_retries_per_model=max(0, min(1, max_retries_per_model)),
    )