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
import image_enhancer
import llm_processor
import pdf_exporter


class TestPrePushRegressions(unittest.TestCase):
    def test_imread_unicode_turkish_filename(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "fizik_ödevi_şubat_çalışma.png")
            img = np.full((80, 120, 3), 240, dtype=np.uint8)
            cv2.rectangle(img, (20, 20), (100, 60), (30, 40, 200), -1)
            ok, encoded = cv2.imencode(".png", img)
            self.assertTrue(ok)
            encoded.tofile(path)

            loaded = image_enhancer.imread_unicode(path)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.shape, img.shape)
            self.assertIsNone(image_enhancer.imread_unicode(os.path.join(tmpdir, "yok.png")))

    def test_pdf_optional_dependencies_guarded(self):
        with patch.object(pdf_exporter, "plt", None):
            self.assertIsNone(pdf_exporter.render_latex_to_data_uri(r"E = mc^2"))

        with tempfile.TemporaryDirectory() as tmpdir:
            out_pdf = os.path.join(tmpdir, "out.pdf")
            with patch.object(pdf_exporter, "HTML", None):
                with self.assertRaises(RuntimeError) as ctx:
                    pdf_exporter.export_note_to_pdf(output_path=out_pdf, corrected_text="test")
                self.assertIn("weasyprint", str(ctx.exception).lower())

    def test_pale_cyan_curve_survives_svg_prepare_and_trace(self):
        # (235, 220, 130) BGR -> BGR2GRAY ~ 188; daha açık bir turkuaz test et
        img = np.full((220, 320, 3), 255, dtype=np.uint8)
        # (255, 250, 200) BGR -> BGR2GRAY ~ 236 >= 235 (eski cvtColor kodu tamamen silerdi!)
        cv2.line(img, (40, 180), (280, 50), (255, 250, 200), 5)
        luma = cv2.cvtColor(img[50:180, 40:280], cv2.COLOR_BGR2GRAY)
        self.assertGreaterEqual(int(luma.min()), 235, "Test rengi klasik gray>=235 eşiğini aşmalı")

        prepared = graph_vectorizer._prepare_clean_crop(img)
        # Renkli çizgi hala beyazlatılmamış olmalı
        self.assertLess(int(image_enhancer.compute_ink_gray(prepared).min()), 235)

        # Ayrıca (235, 220, 130) ile geçerli SVG path üretimi
        img_cyan = np.full((220, 320, 3), 255, dtype=np.uint8)
        cv2.line(img_cyan, (40, 180), (280, 50), (235, 220, 130), 5)
        res = graph_vectorizer.vectorize_drawing_to_svg(img_cyan, allow_api=False, prefer_local=True)
        self.assertEqual(res["engine"], "opencv-trace")
        self.assertIn("<path ", res["svg"])

    def test_bgra_and_grayscale_channel_safety(self):
        bgra = np.full((120, 160, 4), 255, dtype=np.uint8)
        # Şeffaf arka plan (alpha=0, RGB=0 -> düz alfa atılırsa siyah olur!)
        bgra[:, :, :3] = 0
        bgra[:, :, 3] = 0
        # Ortada opak koyu çizgi
        bgra[40:80, 30:130, :3] = 20
        bgra[40:80, 30:130, 3] = 255

        norm = image_enhancer.normalize_illumination(bgra)
        self.assertEqual(norm.shape, (120, 160, 3))
        # Şeffaf köşe beyaz zemin olarak kalmalı
        self.assertGreater(int(norm[5, 5].mean()), 230)

        scanner = image_enhancer.hybrid_scanner_binarize(norm)
        white_bg, out_bgra = image_enhancer.build_clean_white_and_alpha(bgra, scanner)
        self.assertEqual(white_bg.shape, (120, 160, 3))
        self.assertEqual(out_bgra.shape, (120, 160, 4))

        gray_2d = np.full((120, 160), 245, dtype=np.uint8)
        white_g, out_bgra_g = image_enhancer.build_clean_white_and_alpha(gray_2d, np.full_like(gray_2d, 255))
        self.assertEqual(white_g.shape, (120, 160, 3))
        self.assertEqual(out_bgra_g.shape, (120, 160, 4))

        with patch.object(formula_ocr, "_get_pix2tex", return_value=None):
            res_bgra = formula_ocr.extract_formula_with_candidates(
                bgra, allow_api=False, ocr_hint_text="F = m * a", ocr_hint_conf=0.92
            )
            self.assertEqual(res_bgra["engine"], "ocr-local")
            res_gray = formula_ocr.extract_formula_with_candidates(
                gray_2d, allow_api=False, ocr_hint_text="E = mc^2", ocr_hint_conf=0.92
            )
            self.assertEqual(res_gray["engine"], "ocr-local")

    def test_env_default_helpers(self):
        with patch.dict(os.environ, {"API_MODE": "offline", "API_CACHE_ENABLED": "0"}):
            self.assertEqual(api_manager.resolve_default_api_mode(), "offline")
            self.assertFalse(api_manager.resolve_default_cache_enabled())
        with patch.dict(os.environ, {"API_MODE": "gecersiz", "API_CACHE_ENABLED": "true"}):
            self.assertEqual(api_manager.resolve_default_api_mode(), "eco")
            self.assertTrue(api_manager.resolve_default_cache_enabled())

    def test_malformed_cards_normalized_safely(self):
        payload = {
            "dil": "tr",
            "duzeltmeler": [],
            "ozet": ["Özet"],
            "kartlar": ["bozuk", {"soru": "S1", "cevap": "C1"}, None, 123],
        }
        fake_openai = MagicMock()
        fake_openai.return_value.chat.completions.create.return_value = py_types.SimpleNamespace(
            choices=[py_types.SimpleNamespace(message=py_types.SimpleNamespace(content=json.dumps(payload)))],
            usage=py_types.SimpleNamespace(prompt_tokens=20, completion_tokens=15),
        )
        with (
            patch.dict(os.environ, {"OLLAMA_BASE_URL": "http://localhost:11434/v1", "OLLAMA_MODEL": "qwen2.5:7b"}),
            patch.object(llm_processor, "OpenAI", fake_openai),
        ):
            usage = api_manager.RunUsageTracker(api_mode="offline")
            out = llm_processor.postprocess_unified(
                raw_text="Bu test cümlesi Ollama çevrimdışı kart üretimini doğrular.",
                detected_lang="tr",
                do_cards=True,
                usage=usage,
                allow_api=False,
            )
        self.assertEqual(out["kartlar"], [{"soru": "S1", "cevap": "C1"}])
        self.assertEqual(usage.api_calls, 0)
        self.assertTrue(out["provider"].startswith("ollama:"))

    def test_cache_key_tracks_groq_and_ollama_models(self):
        with patch.dict(os.environ, {"GROQ_MODEL": "m1", "OLLAMA_MODEL": "o1"}):
            k1 = llm_processor._compute_cache_key(
                "metin", "tr", effective_corr_mode="patch", do_summary=True,
                do_cards=True, provider_preference="auto", model_name="g1", formula_crops=[]
            )
        with patch.dict(os.environ, {"GROQ_MODEL": "m2", "OLLAMA_MODEL": "o1"}):
            k2 = llm_processor._compute_cache_key(
                "metin", "tr", effective_corr_mode="patch", do_summary=True,
                do_cards=True, provider_preference="auto", model_name="g1", formula_crops=[]
            )
        with patch.dict(os.environ, {"GROQ_MODEL": "m1", "OLLAMA_MODEL": "o2"}):
            k3 = llm_processor._compute_cache_key(
                "metin", "tr", effective_corr_mode="patch", do_summary=True,
                do_cards=True, provider_preference="auto", model_name="g1", formula_crops=[]
            )
        self.assertNotEqual(k1, k2)
        self.assertNotEqual(k1, k3)

    def test_missing_key_error_message_not_none(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "", "GROQ_API_KEY": "", "OLLAMA_BASE_URL": ""}):
            with self.assertRaises(RuntimeError) as ctx:
                llm_processor.postprocess_unified(
                    raw_text="Deneme metni.",
                    detected_lang="tr",
                    api_key="",
                    provider_preference="gemini",
                    allow_api=True,
                )
            msg = str(ctx.exception)
            self.assertNotIn("Son hata: None", msg)
            self.assertIn("provider='gemini'", msg)


if __name__ == "__main__":
    unittest.main()
