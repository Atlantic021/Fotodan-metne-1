from __future__ import annotations

import os
import tempfile
import unittest

import cv2
import numpy as np

import image_enhancer
import pdf_exporter
import vision_ocr


def _legacy_scanner_binarize(img_bgr: np.ndarray, bg_threshold: int = 210) -> np.ndarray:
    """Eski vision_ocr.py içindeki dilate+medianBlur+medianBlur(3)+adaptiveThreshold(21,10) hattı."""
    planes = cv2.split(img_bgr)
    ref_planes = []
    dilate_kernel = np.ones((7, 7), np.uint8)
    for p in planes:
        dilated = cv2.dilate(p, dilate_kernel)
        illum = cv2.medianBlur(dilated, 21)
        ref_planes.append(cv2.divide(p, illum, scale=255))
    shadow_free = cv2.merge(ref_planes)
    gray = cv2.cvtColor(shadow_free, cv2.COLOR_BGR2GRAY)
    gray_smooth = cv2.medianBlur(gray, 3)
    alpha = np.clip(
        (bg_threshold - gray_smooth.astype(np.float32)) / max(bg_threshold, 1) * 255.0 * 2.5,
        0,
        255,
    ).astype(np.uint8)
    alpha[gray_smooth >= bg_threshold] = 0
    alpha_f = (alpha.astype(np.float32) / 255.0)[:, :, None]
    white_bg = (shadow_free.astype(np.float32) * alpha_f + 255.0 * (1.0 - alpha_f)).astype(np.uint8)
    white_gray = cv2.cvtColor(white_bg, cv2.COLOR_BGR2GRAY)
    return cv2.adaptiveThreshold(
        white_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 10
    )


class TestImageProcessing(unittest.TestCase):
    def test_heavy_shadow_and_yellow_cast(self):
        h, w = 600, 900
        # Sarı ampul ışığı + soldan sağa ağır gölge (240 -> 95)
        grad_x = np.linspace(1.0, 95.0 / 240.0, w, dtype=np.float32)[None, :]
        base = np.zeros((h, w, 3), dtype=np.float32)
        base[:, :, 0] = 195.0 * grad_x  # B (sarımsı etki için düşük)
        base[:, :, 1] = 232.0 * grad_x  # G
        base[:, :, 2] = 242.0 * grad_x  # R

        ink_mask = np.zeros((h, w), dtype=bool)
        for y in (120, 220, 320, 420):
            canvas = np.zeros((h, w), dtype=np.uint8)
            cv2.putText(canvas, "Ders Notu Ornegi 1234", (60, y), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 255, 4)
            ink_mask |= canvas > 0
            # Mürekkep gölge altında da kâğıda göre koyu (~%25 yansıma)
            base[canvas > 0] *= 0.25

        img = np.clip(base, 0, 255).astype(np.uint8)
        norm = image_enhancer.normalize_illumination(img)
        new_bin = image_enhancer.hybrid_scanner_binarize(norm, method="hybrid", k=0.20, despeckle=True)

        # Arka plan (mürekkebin uzağında)
        dilated_ink = cv2.dilate(ink_mask.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        bg_mask = ~dilated_ink
        bg_white_ratio = float(np.mean(new_bin[bg_mask] == 255))

        # Ağır gölge bölgesindeki (sağ yarı) mürekkep koruma
        shadow_ink = ink_mask[:, w // 2 :]
        shadow_recall = float(np.mean(new_bin[:, w // 2 :][shadow_ink] == 0))

        self.assertGreater(bg_white_ratio, 0.98, f"Arka plan beyaz oranı düşük: {bg_white_ratio:.4f}")
        self.assertGreater(shadow_recall, 0.80, f"Gölge içi mürekkep kurtarma düşük: {shadow_recall:.4f}")

    def test_thick_marker_no_hollowing(self):
        img = np.full((300, 600, 3), 255, dtype=np.uint8)
        # 28px+ kalınlığında dolu siyah başlık / şerit
        cv2.rectangle(img, (80, 90), (520, 140), (25, 25, 25), -1)  # 50px yüksek dolu çubuk
        interior = np.zeros((300, 600), dtype=bool)
        interior[100:130, 100:500] = True

        old_bin = _legacy_scanner_binarize(img)
        new_norm = image_enhancer.normalize_illumination(img)
        new_bin = image_enhancer.hybrid_scanner_binarize(new_norm, method="hybrid", k=0.20)

        old_fill = float(np.mean(old_bin[interior] == 0))
        new_fill = float(np.mean(new_bin[interior] == 0))

        self.assertLess(old_fill, 0.25, "Eski yöntem kalın şeklin içini oymalıydı")
        self.assertGreater(new_fill, 0.95, f"Yeni yöntem kalın şeklin içini korumalıydı: {new_fill:.4f}")

    def test_colored_and_pale_pencil_preservation(self):
        img = np.full((360, 720, 3), 248, dtype=np.uint8)
        # Kırmızı, parlak mavi, yeşil ve soluk kurşun kalem çizgileri
        red_mask = np.zeros((360, 720), dtype=np.uint8)
        blue_mask = np.zeros((360, 720), dtype=np.uint8)
        green_mask = np.zeros((360, 720), dtype=np.uint8)
        pencil_mask = np.zeros((360, 720), dtype=np.uint8)

        cv2.line(red_mask, (60, 70), (640, 70), 255, 5)
        cv2.line(blue_mask, (60, 140), (640, 140), 255, 5)
        cv2.line(green_mask, (60, 210), (640, 210), 255, 5)
        cv2.line(pencil_mask, (60, 280), (640, 280), 255, 4)

        img[red_mask > 0] = (60, 60, 225)       # Parlak kırmızı
        img[blue_mask > 0] = (235, 165, 65)     # Parlak açık mavi
        img[green_mask > 0] = (80, 215, 80)     # Parlak yeşil
        img[pencil_mask > 0] = (175, 175, 175)  # Soluk kurşun kalem

        norm = image_enhancer.normalize_illumination(img)
        hyb = image_enhancer.hybrid_scanner_binarize(norm, method="hybrid", k=0.20)
        wolf = image_enhancer.hybrid_scanner_binarize(norm, method="wolf", k=0.25)

        for name, mask in (("red", red_mask), ("blue", blue_mask), ("green", green_mask)):
            recall = float(np.mean(hyb[mask > 0] == 0))
            self.assertGreater(recall, 0.85, f"{name} kalem korunamadı: {recall:.3f}")

        pencil_recall_hyb = float(np.mean(hyb[pencil_mask > 0] == 0))
        pencil_recall_wolf = float(np.mean(wolf[pencil_mask > 0] == 0))
        self.assertGreater(pencil_recall_hyb, 0.85, f"Hybrid kurşun kalem: {pencil_recall_hyb:.3f}")
        self.assertGreater(pencil_recall_wolf, 0.85, f"Wolf kurşun kalem: {pencil_recall_wolf:.3f}")

        # pdf_exporter enhance_drawing_for_pdf de renkli ekseni kaybetmemeli
        with tempfile.TemporaryDirectory() as tmpdir:
            p = os.path.join(tmpdir, "color_plot.png")
            cv2.imwrite(p, img)
            uri = pdf_exporter.enhance_drawing_for_pdf(p)
            self.assertTrue(uri.startswith("data:image/png;base64,"))

    def test_turkish_diacritics_preserved_while_isolated_noise_removed(self):
        binary = np.full((240, 400), 255, dtype=np.uint8)
        # Harf gövdesi (büyük blok, area >= 10)
        binary[100:145, 120:136] = 0
        # Harf üstü 2x2/3x3 Türkçe nokta (gövdeye 8px mesafede)
        binary[89:91, 126:128] = 0  # area = 4 -> test için area=3 kullan
        binary[89:91, 126:127] = 0
        # Gerçek 2x1 = 2px nokta
        dot_mask = np.zeros((240, 400), dtype=bool)
        binary = np.full((240, 400), 255, dtype=np.uint8)
        binary[100:145, 120:136] = 0
        binary[89:91, 126:128] = 0  # 2x2 -> 4, o yüzden (89,126),(89,127),(90,126) = 3px
        binary[90, 127] = 255
        dot_mask[89, 126] = True
        dot_mask[89, 127] = True
        dot_mask[90, 126] = True

        # Boş marjindeki izole 2px toz gürültüsü
        noise_mask = np.zeros((240, 400), dtype=bool)
        binary[25, 340] = 0
        binary[25, 341] = 0
        noise_mask[25, 340] = True
        noise_mask[25, 341] = True

        cleaned = image_enhancer.despeckle_binary_preserve_diacritics(
            binary, max_noise_area=3, protect_radius=14
        )
        self.assertTrue(np.all(cleaned[dot_mask] == 0), "Türkçe nokta korunmalı")
        self.assertTrue(np.all(cleaned[noise_mask] == 255), "İzole marjin gürültüsü silinmeli")

    def test_projection_deskew_accuracy(self):
        base = np.full((700, 1000, 3), 255, dtype=np.uint8)
        for i in range(7):
            y = 110 + i * 75
            cv2.putText(
                base,
                f"Fizik ve Matematik Ders Notu Satir {i + 1}",
                (90, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.05,
                (20, 20, 20),
                2,
            )

        h, w = base.shape[:2]
        for target_skew in (5.0, -4.5):
            with self.subTest(target_skew=target_skew):
                mat = cv2.getRotationMatrix2D((w // 2, h // 2), target_skew, 1.0)
                tilted = cv2.warpAffine(
                    base, mat, (w, h), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255)
                )
                _, applied = image_enhancer.deskew_image_accurate(tilted, max_angle=12.0)
                # target_skew kadar döndürülen görüntüyü düzeltmek için -target_skew gerekir
                self.assertAlmostEqual(
                    applied, -target_skew, delta=0.7, msg=f"Beklenen: {-target_skew}, Bulunan: {applied}"
                )

    def test_smart_dark_background_distinguishes_desk_vs_blackboard(self):
        # 1) Siyah masa üzerinde beyaz kağıt (%38 alan -> merkezde koyu pikseller çoğunlukta ama bütünleşik kağıt var)
        desk_scene = np.full((600, 900, 3), 25, dtype=np.uint8)
        cv2.rectangle(desk_scene, (260, 130), (640, 470), (240, 240, 240), -1)
        # Kağıdı biraz daha küçük tut ki merkez medyan < 110 olsun ama tek parça alan >= %22
        desk_scene_small_center = np.full((600, 900, 3), 20, dtype=np.uint8)
        cv2.rectangle(desk_scene_small_center, (40, 40), (360, 440), (240, 240, 240), -1)
        # Alan = 320 * 400 = 128000 / 540000 = %23.7 (>= %22), merkez medyan = 20
        self.assertFalse(image_enhancer.is_dark_background_smart(desk_scene_small_center))

        # 2) Gerçek kara tahta (koyu zemin + ince beyaz yazılar)
        blackboard = np.full((600, 900, 3), 25, dtype=np.uint8)
        for y in (160, 260, 360, 460):
            cv2.putText(blackboard, "Kara tahta notlari E=mc2", (80, y), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (235, 235, 235), 2)
        self.assertTrue(image_enhancer.is_dark_background_smart(blackboard))

    def test_smart_notebook_line_removal(self):
        img = np.full((600, 900, 3), 252, dtype=np.uint8)
        line_mask_gt = np.zeros((600, 900), dtype=bool)
        for y in (120, 220, 320, 420, 520):
            cv2.line(img, (20, y), (880, y), (190, 195, 200), 2)
            line_mask_gt[y - 1 : y + 2, 20:880] = True

        # Çizgiyle kesişen koyu yazı + kısa grafik ekseni (genişlik < %18)
        ink_gt = np.zeros((600, 900), dtype=bool)
        ink_canvas = np.zeros((600, 900), dtype=np.uint8)
        cv2.putText(ink_canvas, "Merhaba Dunya", (120, 226), cv2.FONT_HERSHEY_SIMPLEX, 1.8, 255, 5)
        cv2.line(ink_canvas, (620, 390), (740, 390), 255, 3)  # 120px = %13.3 < %18
        ink_gt |= ink_canvas > 0
        img[ink_gt] = (30, 30, 30)

        cleaned, _ = image_enhancer.remove_notebook_lines_smart(img, remove_horizontal_lines=True)
        cleaned_gray = image_enhancer.compute_ink_gray(cleaned)

        non_ink_lines = line_mask_gt & ~ink_gt
        removed_ratio = float(np.mean(cleaned_gray[non_ink_lines] >= 245))
        kept_ink_ratio = float(np.mean(cleaned_gray[ink_gt] < 120))

        self.assertGreater(removed_ratio, 0.80, f"Defter çizgisi temizleme düşük: {removed_ratio:.3f}")
        self.assertGreater(kept_ink_ratio, 0.85, f"Mürekkep/eksen koruma düşük: {kept_ink_ratio:.3f}")

    def test_pipeline_preprocess_only_and_quality_diagnostics(self):
        img = np.full((600, 900, 3), 245, dtype=np.uint8)
        cv2.putText(img, "Test Notlari 2026", (100, 260), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (25, 25, 25), 4)
        pipeline = vision_ocr.NotebookVisionPipeline(
            binarization_method="hybrid",
            binarization_k=0.20,
            enable_ocr=False,
        )
        out = pipeline.preprocess_only(img)
        self.assertIn("white_bg", out)
        self.assertIn("scanner_image", out)
        self.assertIn("transparent_bgra", out)
        self.assertIn("quality", out)
        self.assertEqual(out["quality"]["binarization_method"], "hybrid")
        self.assertFalse(out["quality"]["is_blurry"])

        blurry = cv2.GaussianBlur(img, (21, 21), 8.0)
        blur_q = image_enhancer.assess_image_quality(blurry, scanner_binary=out["scanner_image"])
        self.assertTrue(blur_q["is_blurry"])
        self.assertTrue(any("bulanık" in w.lower() for w in blur_q["warnings"]))


if __name__ == "__main__":
    unittest.main()
