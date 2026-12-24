from __future__ import annotations

import os
os.environ["FLAGS_use_mkldnn"] = "0"  # Paddle 3.x / oneDNN (PIR) çakışmasını kapatır

import cv2
import numpy as np

from image_enhancer import (
    assess_image_quality,
    build_clean_white_and_alpha,
    deskew_image_accurate,
    detect_and_warp_safe,
    hybrid_scanner_binarize,
    imread_unicode,
    is_dark_background_smart,
    normalize_illumination,
    normalize_polarity_smart,
    remove_notebook_lines_smart,
)

try:
    from paddleocr import PaddleOCR
except ImportError:
    PaddleOCR = None  # type: ignore[assignment]

try:
    import paddle
except ImportError:
    paddle = None  # type: ignore[assignment]

try:
    from langdetect import detect_langs, DetectorFactory
    DetectorFactory.seed = 0  # Deterministik dil algılama için sabit seed
except ImportError:
    detect_langs = None  # type: ignore[assignment]


def is_dark_background(img_bgr: np.ndarray, dark_median_threshold: float = 110.0) -> bool:
    """Koyu zemin (kara tahta / dark mode) tespitini koyu masa hatasından koruyarak yapar."""
    return is_dark_background_smart(img_bgr, dark_median_threshold=dark_median_threshold)


def normalize_polarity(img_bgr: np.ndarray, mode: str = "auto") -> tuple[np.ndarray, bool]:
    """
    mode: "auto", "light", "dark"
    Dönüş: (işlenecek_bgr_görüntü, ters_çevrildi_mi)
    """
    return normalize_polarity_smart(img_bgr, mode=mode)


class NotebookVisionPipeline:
    """
    Ders Notu Tarayıcı — Gelişmiş Görüntü Ön İşleme, Auto-Crop, Eğim Düzeltme,
    Çok Ölçekli S/B (Sauvola/Wolf), Dil Algılama ve OCR Modülü.
    """

    def __init__(
        self,
        lang: str = "tr",
        max_width: int = 1800,
        bg_threshold: int = 210,
        ink_protect_thresh: int | None = 155,
        conf_threshold: float = 0.5,
        remove_horizontal_lines: bool = True,
        remove_vertical_lines: bool = False,
        det_unclip_ratio: float = 1.7,
        border_trim_ratio: float = 0.015,
        binarization_method: str = "hybrid",
        binarization_k: float = 0.20,
        polarity_mode: str = "auto",
        enable_ocr: bool = True,
    ):
        self.max_width = max_width
        self.bg_threshold = bg_threshold
        self.ink_protect_thresh = ink_protect_thresh
        self.conf_threshold = conf_threshold
        self.remove_horizontal_lines = remove_horizontal_lines
        self.remove_vertical_lines = remove_vertical_lines
        self.border_trim_ratio = border_trim_ratio
        self.binarization_method = binarization_method
        self.binarization_k = float(binarization_k)
        self.polarity_mode = polarity_mode
        self.ocr = None

        if enable_ocr and PaddleOCR is not None:
            ocr_device = (
                "gpu"
                if (paddle is not None and paddle.device.is_compiled_with_cuda())
                else "cpu"
            )
            ocr_kwargs = dict(
                lang=lang,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=True,
                enable_mkldnn=False,
                device=ocr_device,
            )
            try:
                self.ocr = PaddleOCR(**ocr_kwargs, text_det_unclip_ratio=det_unclip_ratio)
            except ValueError:
                self.ocr = PaddleOCR(**ocr_kwargs)

    def _resize_image(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        if w <= self.max_width:
            return img
        scale = self.max_width / float(w)
        return cv2.resize(img, (self.max_width, int(h * scale)), interpolation=cv2.INTER_AREA)

    @staticmethod
    def _order_points(pts: np.ndarray) -> np.ndarray:
        rect = np.zeros((4, 2), dtype="float32")
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]
        rect[2] = pts[np.argmax(s)]
        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)]
        rect[3] = pts[np.argmax(diff)]
        return rect

    def _four_point_transform(self, image: np.ndarray, pts: np.ndarray) -> np.ndarray:
        rect = self._order_points(pts)
        tl, tr, br, bl = rect
        max_w = max(int(np.linalg.norm(br - bl)), int(np.linalg.norm(tr - tl)))
        max_h = max(int(np.linalg.norm(tr - br)), int(np.linalg.norm(tl - bl)))
        dst = np.array(
            [[0, 0], [max_w - 1, 0], [max_w - 1, max_h - 1], [0, max_h - 1]],
            dtype="float32",
        )
        mat = cv2.getPerspectiveTransform(rect, dst)
        return cv2.warpPerspective(image, mat, (max_w, max_h))

    def detect_and_warp(self, img: np.ndarray) -> tuple[np.ndarray, bool]:
        """Dışbükeylik, alan ve iç açı kontrollü sayfa perspektif düzeltmesi."""
        return detect_and_warp_safe(img)

    @staticmethod
    def auto_crop_paper(img: np.ndarray, pad_ratio: float = 0.02) -> tuple[np.ndarray, bool]:
        """Maskeyi ölçeklenmiş görüntüde hesaplayıp kırpma koordinatlarını tam çözünürlüğe eşler."""
        h, w = img.shape[:2]
        scale = min(1.0, 600.0 / float(max(w, 1)))
        small = (
            cv2.resize(
                img, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA
            )
            if scale < 1.0
            else img
        )
        sh, sw = small.shape[:2]
        small_area = float(sh * sw)

        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
        l_channel = lab[:, :, 0]
        blurred = cv2.GaussianBlur(l_channel, (9, 9), 0)

        _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        k_dim = max(9, int(round(min(sh, sw) * 0.04)))
        if k_dim % 2 == 0:
            k_dim += 1
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_dim, k_dim))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return img, False

        largest = max(contours, key=cv2.contourArea)
        sx, sy, scw, sch = cv2.boundingRect(largest)
        box_area = float(scw * sch)

        if 0.25 * small_area <= box_area <= 0.92 * small_area:
            inv_scale = 1.0 / scale
            x = int(round(sx * inv_scale))
            y = int(round(sy * inv_scale))
            cw = int(round(scw * inv_scale))
            ch = int(round(sch * inv_scale))
            pad_x = int(cw * pad_ratio)
            pad_y = int(ch * pad_ratio)
            x1, y1 = max(0, x - pad_x), max(0, y - pad_y)
            x2, y2 = min(w, x + cw + pad_x), min(h, y + ch + pad_y)
            if x2 > x1 and y2 > y1:
                return img[y1:y2, x1:x2], True

        return img, False

    def deskew_image(self, bgr: np.ndarray, max_angle: float = 12.0) -> tuple[np.ndarray, float]:
        """Projeksiyon profili tabanlı eğim düzeltme (OpenCV 4.5+ uyumlu)."""
        return deskew_image_accurate(bgr, max_angle=max_angle, min_angle=0.35)

    def _trim_borders(self, img: np.ndarray) -> np.ndarray:
        """Kenar siyah şerit ve tarama parazitlerini içe doğru kırpar."""
        h, w = img.shape[:2]
        px_x = int(w * self.border_trim_ratio)
        px_y = int(h * self.border_trim_ratio)
        if w - 2 * px_x > 100 and h - 2 * px_y > 100:
            return img[px_y : h - px_y, px_x : w - px_x]
        return img

    def remove_notebook_lines(self, shadow_free_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Renkli/soluk mürekkep ve grafik eksenlerini koruyarak defter çizgilerini siler."""
        return remove_notebook_lines_smart(
            shadow_free_bgr,
            remove_horizontal_lines=self.remove_horizontal_lines,
            remove_vertical_lines=self.remove_vertical_lines,
            ink_protect_thresh=self.ink_protect_thresh,
        )

    def clean_page(self, img: np.ndarray) -> dict:
        img = self._trim_borders(img)
        shadow_free_bgr = normalize_illumination(img)
        lineless_bgr, line_mask = self.remove_notebook_lines(shadow_free_bgr)

        scanner_img = hybrid_scanner_binarize(
            lineless_bgr,
            method=self.binarization_method,
            k=self.binarization_k,
            bg_threshold=self.bg_threshold,
            despeckle=True,
        )
        white_bg, transparent_bgra = build_clean_white_and_alpha(
            lineless_bgr,
            scanner_img,
            bg_threshold=self.bg_threshold,
        )

        return {
            "white_bg": white_bg,
            "scanner_image": scanner_img,
            "transparent_bgra": transparent_bgra,
            "line_mask": line_mask,
        }

    @staticmethod
    def _sort_blocks(blocks: list[dict]) -> list[dict]:
        if not blocks:
            return []

        median_h = float(np.median([b["h"] for b in blocks]))
        line_tol = max(10.0, median_h * 0.55)

        blocks_by_y = sorted(blocks, key=lambda b: b["y"])
        lines = []
        current_line = [blocks_by_y[0]]
        current_y_avg = float(blocks_by_y[0]["y"])

        for b in blocks_by_y[1:]:
            if abs(b["y"] - current_y_avg) <= line_tol:
                current_line.append(b)
                current_y_avg = float(np.mean([item["y"] for item in current_line]))
            else:
                lines.append(sorted(current_line, key=lambda item: item["x"]))
                current_line = [b]
                current_y_avg = float(b["y"])

        lines.append(sorted(current_line, key=lambda item: item["x"]))
        return [b for line in lines for b in line]

    @staticmethod
    def detect_note_language(text: str) -> dict:
        if detect_langs is None:
            return {"lang": "unknown", "confidence": 0.0}
        cleaned = text.strip()
        if len(cleaned) < 20:
            return {"lang": "unknown", "confidence": 0.0}
        try:
            top = detect_langs(cleaned)[0]
            return {"lang": top.lang, "confidence": round(float(top.prob), 3)}
        except Exception:
            return {"lang": "unknown", "confidence": 0.0}

    def run_ocr(self, image_bgr: np.ndarray) -> dict:
        if self.ocr is None:
            raise RuntimeError("PaddleOCR yüklü değil veya enable_ocr=False olarak başlatıldı.")

        results = self.ocr.predict(image_bgr)
        blocks = []
        annotated = image_bgr.copy()

        for res in results:
            polys = res.get("rec_polys", res.get("dt_polys", []))
            texts = res.get("rec_texts", [])
            scores = res.get("rec_scores", [])

            for poly, text, conf in zip(polys, texts, scores):
                if float(conf) < self.conf_threshold:
                    continue

                pts = np.array(poly, dtype=np.int32)
                box_h = int(np.max(pts[:, 1]) - np.min(pts[:, 1]))
                blocks.append(
                    {
                        "bbox": pts.tolist(),
                        "text": text,
                        "confidence": round(float(conf), 3),
                        "y": int(np.mean(pts[:, 1])),
                        "x": int(np.min(pts[:, 0])),
                        "h": max(box_h, 1),
                    }
                )
                cv2.polylines(annotated, [pts], isClosed=True, color=(0, 180, 0), thickness=2)

        sorted_blocks = self._sort_blocks(blocks)
        full_text = "\n".join(b["text"] for b in sorted_blocks)

        return {
            "full_text": full_text,
            "blocks": sorted_blocks,
            "annotated_image": annotated,
        }

    def preprocess_only(self, image_bgr: np.ndarray, polarity_mode: str | None = None) -> dict:
        mode = self.polarity_mode if polarity_mode is None else polarity_mode
        image_bgr, was_inverted = normalize_polarity(image_bgr, mode=mode)

        resized = self._resize_image(image_bgr)
        warped, perspective_applied = self.detect_and_warp(resized)
        auto_cropped = False
        skew_deg = 0.0

        if not perspective_applied:
            cropped, auto_cropped = self.auto_crop_paper(image_bgr)
            if auto_cropped:
                warped = self._resize_image(cropped)
            warped, skew_deg = self.deskew_image(warped, max_angle=12.0)
        else:
            # Perspektif sonrası kalabilecek küçük artık eğimleri düzelt
            warped, skew_deg = self.deskew_image(warped, max_angle=5.0)

        cleaned = self.clean_page(warped)
        quality = assess_image_quality(warped, scanner_binary=cleaned["scanner_image"])
        quality["binarization_method"] = self.binarization_method

        cleaned["original_resized"] = resized
        cleaned["perspective_applied"] = perspective_applied
        cleaned["auto_cropped"] = auto_cropped
        cleaned["skew_deg"] = skew_deg
        cleaned["was_inverted"] = was_inverted
        cleaned["quality"] = quality
        return cleaned

    def process_image(self, image_bgr: np.ndarray) -> dict:
        cleaned = self.preprocess_only(image_bgr)
        ocr_out = self.run_ocr(cleaned["white_bg"])
        lang_info = self.detect_note_language(ocr_out["full_text"])
        quality = cleaned["quality"]

        return {
            "original_resized": cleaned["original_resized"],
            "white_bg": cleaned["white_bg"],
            "scanner_image": cleaned["scanner_image"],
            "transparent_bgra": cleaned["transparent_bgra"],
            "line_mask": cleaned["line_mask"],
            "annotated_image": ocr_out["annotated_image"],
            "full_text": ocr_out["full_text"],
            "blocks": ocr_out["blocks"],
            "meta": {
                "perspective_applied": cleaned["perspective_applied"],
                "auto_cropped": cleaned["auto_cropped"],
                "skew_deg": cleaned["skew_deg"],
                "was_inverted": cleaned["was_inverted"],
                "detected_lang": lang_info["lang"],
                "lang_confidence": lang_info["confidence"],
                "line_count": len(ocr_out["blocks"]),
                "avg_confidence": round(
                    float(np.mean([b["confidence"] for b in ocr_out["blocks"]])), 3
                )
                if ocr_out["blocks"]
                else 0.0,
                "binarization_method": quality["binarization_method"],
                "sharpness": quality["sharpness"],
                "contrast": quality["contrast"],
                "ink_ratio": quality["ink_ratio"],
                "is_blurry": quality["is_blurry"],
                "quality_warnings": quality["warnings"],
            },
        }

    def process(self, image_path: str) -> dict:
        img = imread_unicode(image_path)
        if img is None:
            raise FileNotFoundError(f"Görsel okunamadı: {image_path}")
        return self.process_image(img)