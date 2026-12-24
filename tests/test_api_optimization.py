from __future__ import annotations

import json
import os
import tempfile
import types as py_types
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np

import api_manager
import formula_ocr
import graph_vectorizer
import layout_analyzer
import llm_processor


def _make_fake_genai_types():
    class FakeThinkingConfig:
        def __init__(self, thinking_level=None, **kwargs):
            self.thinking_level = thinking_level
            self.extra = kwargs

    class FakeGenerateContentConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class FakePart:
        @staticmethod
        def from_bytes(data: bytes, mime_type: str):
            return {"data": data, "mime_type": mime_type}

    return py_types.SimpleNamespace(
        ThinkingConfig=FakeThinkingConfig,
        GenerateContentConfig=FakeGenerateContentConfig,
        Part=FakePart,
    )


def _make_fake_response(text: str, prompt_tokens: int = 100, output_tokens: int = 50, thought_tokens: int = 0):
    meta = py_types.SimpleNamespace(
        prompt_token_count=prompt_tokens,
        candidates_token_count=output_tokens,
        thoughts_token_count=thought_tokens,
    )
    return py_types.SimpleNamespace(text=text, usage_metadata=meta)


def _make_synthetic_line_image(width: int = 1000, height: int = 600, rect=(100, 120, 760, 175)) -> np.ndarray:
    img = np.full((height, width, 3), 255, dtype=np.uint8)
    x1, y1, x2, y2 = rect
    # Yoğun yatay bir metin/formül şeridi çiz (aspect > 2.0)
    cv2.putText(img, "Sample Line Content", (x1 + 10, y2 - 12), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (20, 20, 20), 3)
    return img


class TestAPIOptimization(unittest.TestCase):
    def test_layout_turkish_prose_not_marked_as_formula(self):
        img = _make_synthetic_line_image(rect=(80, 120, 820, 175))
        blocks = [
            {
                "bbox": [[80, 120], [820, 120], [820, 175], [80, 175]],
                "text": "Tanım ve kesin kurallar - Hafta 3 (24/12/2026)",
                "confidence": 0.94,
            }
        ]
        regions = layout_analyzer.detect_regions_opencv(img, ocr_blocks=blocks)
        self.assertTrue(regions, "En az bir bölge tespit edilmeli")
        self.assertEqual(regions[0]["type"], "text")
        self.assertAlmostEqual(regions[0]["ocr_conf"], 0.94, places=2)
        self.assertIn("Tanım", regions[0]["ocr_text"])

    def test_layout_real_formulas_detected(self):
        for expr in (r"E = m * c^2", r"\int x^2 dx"):
            with self.subTest(expr=expr):
                img = _make_synthetic_line_image(rect=(120, 200, 560, 260))
                blocks = [
                    {
                        "bbox": [[120, 200], [560, 200], [560, 260], [120, 260]],
                        "text": expr,
                        "confidence": 0.91,
                    }
                ]
                regions = layout_analyzer.detect_regions_opencv(img, ocr_blocks=blocks)
                self.assertTrue(regions)
                self.assertEqual(regions[0]["type"], "formula")

    def test_formula_tier0_local_skips_gemini(self):
        crop = _make_synthetic_line_image(width=300, height=80, rect=(10, 10, 280, 65))
        with patch.object(formula_ocr, "_call_gemini_formula") as mock_gem:
            res = formula_ocr.extract_formula_with_candidates(
                crop,
                api_key="dummy-key",
                ocr_hint_text="F = m * a",
                ocr_hint_conf=0.92,
            )
            mock_gem.assert_not_called()
            self.assertEqual(res["engine"], "ocr-local")
            self.assertIn(r"\cdot", res["latex"])
            self.assertFalse(res["needs_api_batch"])

    def test_formula_tier1_pix2tex_skips_gemini(self):
        crop = _make_synthetic_line_image(width=300, height=80, rect=(10, 10, 280, 65))
        fake_model = MagicMock(return_value=r"\frac{a}{b}")
        with (
            patch.object(formula_ocr, "_get_pix2tex", return_value=fake_model),
            patch.object(formula_ocr, "_call_gemini_formula") as mock_gem,
        ):
            res = formula_ocr.extract_formula_with_candidates(
                crop,
                api_key="dummy-key",
                ocr_hint_text="",
                ocr_hint_conf=0.0,
            )
            mock_gem.assert_not_called()
            self.assertEqual(res["engine"], "pix2tex")
            self.assertEqual(res["latex"], r"\frac{a}{b}")
            self.assertFalse(res["needs_review"])

    def test_formula_allow_api_false_never_calls_gemini(self):
        crop = _make_synthetic_line_image(width=300, height=80, rect=(10, 10, 280, 65))
        with (
            patch.object(formula_ocr, "_get_pix2tex", return_value=None),
            patch.object(formula_ocr, "_call_gemini_formula") as mock_gem,
        ):
            res = formula_ocr.extract_formula_with_candidates(
                crop,
                api_key="dummy-key",
                allow_api=False,
            )
            mock_gem.assert_not_called()
            self.assertEqual(res["engine"], "none")
            self.assertTrue(res["needs_api_batch"])

    def test_svg_local_first_and_valid_xmlns(self):
        img = np.full((240, 320, 3), 255, dtype=np.uint8)
        cv2.rectangle(img, (40, 40), (260, 190), (0, 0, 0), 3)
        cv2.circle(img, (150, 115), 40, (0, 0, 0), 3)

        with patch.object(graph_vectorizer, "_call_gemini_svg") as mock_gem:
            res = graph_vectorizer.vectorize_drawing_to_svg(img, api_key="dummy-key")
            mock_gem.assert_not_called()

        self.assertEqual(res["engine"], "opencv-trace")
        svg = res["svg"]
        self.assertIn('xmlns="http://www.w3.org/2000/svg"', svg)
        self.assertNotIn("](http://www.w3.org/2000/svg)", svg)
        self.assertIn('fill-rule="evenodd"', svg)

    def test_apply_text_patches_safe(self):
        text = "Bu arabada kalem ve fizik kuralari anlatiliyor. a = b dir."
        patches = [
            {"yanlis": "kuralari", "dogru": "kurallari"},
            {"yanlis": "a", "dogru": "X"},
            {"yanlis": "kal", "dogru": "TAM"},
        ]
        patched = llm_processor._apply_text_patches(text, patches)
        self.assertIn("kurallari", patched)
        self.assertIn("arabada", patched)
        self.assertIn("kalem", patched)
        self.assertIn("X = b dir.", patched)

    def test_build_gemini_config_per_model(self):
        fake_types = _make_fake_genai_types()
        cfg_lite = api_manager.build_gemini_config(fake_types, "gemini-3.5-flash-lite", json_mode=True, max_output_tokens=512)
        self.assertNotIn("temperature", cfg_lite.kwargs)
        self.assertEqual(cfg_lite.kwargs["thinking_config"].thinking_level, "MINIMAL")
        self.assertEqual(cfg_lite.kwargs["response_mime_type"], "application/json")

        cfg_38 = api_manager.build_gemini_config(fake_types, "gemini-3.8-flash", json_mode=True, max_output_tokens=512)
        self.assertNotIn("temperature", cfg_38.kwargs)
        self.assertEqual(cfg_38.kwargs["thinking_config"].thinking_level, "LOW")

    def test_unified_eco_single_call_and_cache_hit(self):
        fake_types = _make_fake_genai_types()
        fake_client = MagicMock()
        payload = {
            "dil": "tr",
            "duzeltmeler": [{"yanlis": "hızlanm", "dogru": "hızlanma"}],
            "ozet": ["Newton yasası kuvvet ve ivmeyi ilişkilendirir."],
            "kartlar": [{"soru": "F nedir?", "cevap": "m * a"}],
            "formuller": [
                {"id": "F1", "latex": r"F = m \cdot a"},
                {"id": "F2", "latex": r"E = m \cdot c^2"},
            ],
        }
        fake_client.models.generate_content.return_value = _make_fake_response(
            json.dumps(payload, ensure_ascii=False),
            prompt_tokens=220,
            output_tokens=90,
        )

        # Büyük bir görseli sıkıştırıp 2 formül kırpması oluştur
        big_crop = np.full((900, 1200, 3), 255, dtype=np.uint8)
        cv2.putText(big_crop, "F = ma", (250, 460), cv2.FONT_HERSHEY_SIMPLEX, 3.0, (0, 0, 0), 6)
        jpeg_bytes, mime = api_manager.compress_crop_for_vision(big_crop, max_side=512, grayscale=True)
        self.assertEqual(mime, "image/jpeg")
        self.assertTrue(jpeg_bytes)
        decoded = cv2.imdecode(np.frombuffer(jpeg_bytes, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        self.assertLessEqual(max(decoded.shape[:2]), 512)

        formula_crops = [
            {"id": "F1", "jpeg_bytes": jpeg_bytes, "mime_type": mime, "ocr_hint": "F=ma"},
            {"id": "F2", "jpeg_bytes": jpeg_bytes, "mime_type": mime, "ocr_hint": "E=mc2"},
        ]
        three_page_text = (
            "--- Sayfa 1 ---\nNewton yasasi hızlanm ilkesini anlatir.\n\n"
            "--- Sayfa 2 ---\nKuvvet kutle ile ivmenin carpimidir.\n\n"
            "--- Sayfa 3 ---\nEnerji kutle esdegerligi bagintisi vardir."
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            cache = api_manager.APICache(db_path=os.path.join(tmpdir, "cache.sqlite"))
            usage = api_manager.RunUsageTracker(api_mode="eco", use_cache=True)

            with (
                patch.object(llm_processor, "genai", object()),
                patch.object(llm_processor, "types", fake_types),
                patch.object(llm_processor, "get_gemini_client", return_value=fake_client),
            ):
                out1 = llm_processor.postprocess_unified(
                    raw_text=three_page_text,
                    detected_lang="tr",
                    avg_ocr_confidence=0.88,
                    api_key="fake-gem-key",
                    formula_crops=formula_crops,
                    usage=usage,
                    cache=cache,
                    allow_api=True,
                )
                self.assertEqual(fake_client.models.generate_content.call_count, 1)
                self.assertEqual(usage.api_calls, 1)
                self.assertEqual(out1["correction_mode_used"], "patch")
                self.assertIn("hızlanma", out1["duzeltilmis_metin"])
                self.assertEqual(len(out1["formuller"]), 2)
                self.assertFalse(out1["cached"])

                # Aynı istek ikinci kez -> önbellekten dönmeli (0 yeni API)
                out2 = llm_processor.postprocess_unified(
                    raw_text=three_page_text,
                    detected_lang="tr",
                    avg_ocr_confidence=0.88,
                    api_key="fake-gem-key",
                    formula_crops=formula_crops,
                    usage=usage,
                    cache=cache,
                    allow_api=True,
                )
                self.assertEqual(fake_client.models.generate_content.call_count, 1)
                self.assertEqual(usage.api_calls, 1)
                self.assertEqual(usage.cache_hits, 1)
                self.assertTrue(out2["cached"])

                # Bütçe sınırı doğrulaması (eco modda max 1 çağrı)
                self.assertFalse(usage.can_call("gemini"))
                self.assertEqual(usage.blocked_by_budget, 1)

    def test_offline_mode_zero_api_calls_even_with_keys(self):
        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "secret", "GROQ_API_KEY": "secret", "OLLAMA_BASE_URL": ""}),
            patch.object(llm_processor, "_call_gemini_unified") as mock_gem,
            patch.object(llm_processor, "_call_groq_fallback") as mock_groq,
        ):
            usage = api_manager.RunUsageTracker(api_mode="offline")
            out = llm_processor.postprocess_unified(
                raw_text="Tanım: İvme hızın zamana göre türevidir.\nSonuç: Kuvvet arttıkça ivme artar.",
                detected_lang="tr",
                api_key="secret",
                usage=usage,
                allow_api=False,
            )
            mock_gem.assert_not_called()
            mock_groq.assert_not_called()
            self.assertEqual(usage.api_calls, 0)
            self.assertEqual(out["provider"], "local-offline")
            self.assertTrue(out["ozet"])

    def test_circuit_breaker_on_429_falls_back_to_groq(self):
        fake_types = _make_fake_genai_types()
        fake_gem_client = MagicMock()
        fake_gem_client.models.generate_content.side_effect = RuntimeError("429 RESOURCE_EXHAUSTED quota exceeded")

        groq_resp = py_types.SimpleNamespace(
            choices=[
                py_types.SimpleNamespace(
                    message=py_types.SimpleNamespace(
                        content=json.dumps(
                            {
                                "dil": "tr",
                                "duzeltmeler": [],
                                "ozet": ["Yedek özet"],
                                "kartlar": [{"soru": "S1", "cevap": "C1"}],
                            }
                        )
                    )
                )
            ],
            usage=py_types.SimpleNamespace(prompt_tokens=80, completion_tokens=40),
        )
        fake_openai_cls = MagicMock()
        fake_openai_cls.return_value.chat.completions.create.return_value = groq_resp

        usage = api_manager.RunUsageTracker(api_mode="eco")
        with (
            patch.dict(os.environ, {"GROQ_API_KEY": "fake-groq-key", "OLLAMA_BASE_URL": ""}),
            patch.object(llm_processor, "genai", object()),
            patch.object(llm_processor, "types", fake_types),
            patch.object(llm_processor, "get_gemini_client", return_value=fake_gem_client),
            patch.object(llm_processor, "OpenAI", fake_openai_cls),
        ):
            out = llm_processor.postprocess_unified(
                raw_text="Bu bir test notudur ve yedek sağlayıcıyı doğrular.",
                detected_lang="tr",
                avg_ocr_confidence=0.90,
                api_key="fake-gem-key",
                usage=usage,
                allow_api=True,
                max_retries_per_model=2,
            )

        self.assertEqual(fake_gem_client.models.generate_content.call_count, 1)
        self.assertIn("gemini", usage.circuit_open_providers)
        self.assertTrue(out["provider"].startswith("groq:"))
        self.assertEqual(out["ozet"], ["Yedek özet"])
        self.assertEqual(usage.api_calls, 1)


if __name__ == "__main__":
    unittest.main()
