from __future__ import annotations

import os
os.environ["FLAGS_use_mkldnn"] = "0"  # Paddle 3.x / oneDNN (PIR) çakışmasını kapatır

import cv2
import numpy as np
from paddleocr import PaddleOCR
from langdetect import detect_langs, DetectorFactory
import paddle

DetectorFactory.seed = 0  # Deterministik dil algılama için sabit seed

def is_dark_background(img_bgr: np.ndarray, dark_median_threshold: float = 110.0) -> bool:
    """
    Görüntünün arka planının koyu (siyah zemin + beyaz yazı) olup olmadığını tespit eder.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    pad_y, pad_x = int(h * 0.12), int(w * 0.12)
    center = gray[pad_y:h - pad_y, pad_x:w - pad_x] if h > 20 and w > 20 else gray

    median_val = float(np.median(center))
    dark_pixel_ratio = float(np.mean(center < 100))

    return median_val < dark_median_threshold and dark_pixel_ratio > 0.55


def normalize_polarity(img_bgr: np.ndarray, mode: str = "auto") -> tuple[np.ndarray, bool]:
    """
    mode: "auto", "light", "dark"
    Dönüş: (işlenecek_bgr_görüntü, ters_çevrildi_mi)
    """
    if mode == "light":
        return img_bgr, False

    if mode == "dark":
        return cv2.bitwise_not(img_bgr), True

    if is_dark_background(img_bgr):
        return cv2.bitwise_not(img_bgr), True

    return img_bgr, False

class NotebookVisionPipeline:
    """
    Ders Notu Tarayıcı — Görüntü Ön İşleme, Auto-Crop, Dil Algılama ve OCR Modülü.
    """

    def __init__(
        self,
        lang: str = "tr",
        max_width: int = 1800,
        bg_threshold: int = 210,
        ink_protect_thresh: int = 155,
        conf_threshold: float = 0.5,
        remove_horizontal_lines: bool = True,
        remove_vertical_lines: bool = False,
        det_unclip_ratio: float = 1.7,
        border_trim_ratio: float = 0.015,
    ):
        self.max_width = max_width
        self.bg_threshold = bg_threshold
        self.ink_protect_thresh = ink_protect_thresh
        self.conf_threshold = conf_threshold
        self.remove_horizontal_lines = remove_horizontal_lines
        self.remove_vertical_lines = remove_vertical_lines
        self.border_trim_ratio = border_trim_ratio

        ocr_device = "gpu" if paddle.device.is_compiled_with_cuda() else "cpu"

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
        M = cv2.getPerspectiveTransform(rect, dst)
        return cv2.warpPerspective(image, M, (max_w, max_h))

    def detect_and_warp(self, img: np.ndarray) -> tuple[np.ndarray, bool]:
        h, w = img.shape[:2]
        gray_tmp = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blurred_tmp = cv2.GaussianBlur(gray_tmp, (5, 5), 0)
        edged = cv2.Canny(blurred_tmp, 50, 150)

        contours, _ = cv2.findContours(edged, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]

        for c in contours:
            approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
            if len(approx) == 4 and cv2.contourArea(approx) > 0.2 * (h * w):
                return self._four_point_transform(img, approx.reshape(4, 2)), True

        return img.copy(), False

    @staticmethod
    def auto_crop_paper(img: np.ndarray, pad_ratio: float = 0.02) -> tuple[np.ndarray, bool]:
        h, w = img.shape[:2]
        img_area = h * w

        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l_channel = lab[:, :, 0]
        blurred = cv2.GaussianBlur(l_channel, (11, 11), 0)

        _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return img, False

        largest = max(contours, key=cv2.contourArea)
        x, y, cw, ch = cv2.boundingRect(largest)
        box_area = cw * ch

        if 0.25 * img_area <= box_area <= 0.92 * img_area:
            pad_x = int(cw * pad_ratio)
            pad_y = int(ch * pad_ratio)
            x1, y1 = max(0, x - pad_x), max(0, y - pad_y)
            x2, y2 = min(w, x + cw + pad_x), min(h, y + ch + pad_y)
            return img[y1:y2, x1:x2], True

        return img, False
    
    def deskew_image(self, bgr: np.ndarray, max_angle: float = 12.0) -> tuple[np.ndarray, float]:
        """Metin/çizgi yoğunluğuna göre küçük eğimleri (deskew) düzeltir."""
        if bgr is None or bgr.size == 0:
            return bgr, 0.0

        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        thresh = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 15
        )

        coords = np.column_stack(np.where(thresh > 0))
        if coords.size < 200:
            return bgr, 0.0

        angle = cv2.minAreaRect(coords)[-1]
        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle

        if abs(angle) > max_angle or abs(angle) < 0.35:
            return bgr, 0.0

        h, w = bgr.shape[:2]
        center = (w // 2, h // 2)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(
            bgr,
            matrix,
            (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return rotated, round(float(angle), 2)

    def _trim_borders(self, img: np.ndarray) -> np.ndarray:
        """Kenar siyah şerit ve tarama parazitlerini içe doğru kırpar."""
        h, w = img.shape[:2]
        px_x = int(w * self.border_trim_ratio)
        px_y = int(h * self.border_trim_ratio)
        if w - 2 * px_x > 100 and h - 2 * px_y > 100:
            return img[px_y : h - px_y, px_x : w - px_x]
        return img

    def remove_notebook_lines(self, shadow_free_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h, w = shadow_free_bgr.shape[:2]
        gray = cv2.cvtColor(shadow_free_bgr, cv2.COLOR_BGR2GRAY)

        ink_mask = (gray < self.ink_protect_thresh).astype(np.uint8) * 255
        thresh = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 5
        )
        line_mask = np.zeros((h, w), dtype=np.uint8)

        if self.remove_horizontal_lines:
            horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, w // 18), 1))
            horiz_raw = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, horiz_kernel)
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(horiz_raw)
            for i in range(1, num_labels):
                if stats[i, cv2.CC_STAT_WIDTH] >= w * 0.10 and stats[i, cv2.CC_STAT_HEIGHT] <= 8:
                    line_mask[labels == i] = 255

        if self.remove_vertical_lines:
            vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(40, h // 18)))
            vert_raw = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, vert_kernel)
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(vert_raw)
            for i in range(1, num_labels):
                if stats[i, cv2.CC_STAT_HEIGHT] >= h * 0.10 and stats[i, cv2.CC_STAT_WIDTH] <= 8:
                    line_mask[labels == i] = 255

        if cv2.countNonZero(line_mask) == 0:
            return shadow_free_bgr, line_mask

        line_mask = cv2.dilate(line_mask, np.ones((3, 3), np.uint8), iterations=1)
        safe_line_mask = cv2.bitwise_and(line_mask, cv2.bitwise_not(ink_mask))

        cleaned = shadow_free_bgr.copy()
        cleaned[safe_line_mask > 0] = 255
        return cleaned, safe_line_mask

    def clean_page(self, img: np.ndarray) -> dict:
        img = self._trim_borders(img)
        planes = cv2.split(img)
        reflectance_planes = []
        dilate_kernel = np.ones((7, 7), np.uint8)

        for p in planes:
            dilated = cv2.dilate(p, dilate_kernel)
            illumination = cv2.medianBlur(dilated, 21)
            reflectance = cv2.divide(p, illumination, scale=255)
            reflectance_planes.append(reflectance)

        shadow_free_bgr = cv2.merge(reflectance_planes)
        lineless_bgr, line_mask = self.remove_notebook_lines(shadow_free_bgr)
        gray = cv2.cvtColor(lineless_bgr, cv2.COLOR_BGR2GRAY)
        gray_smooth = cv2.medianBlur(gray, 3)

        alpha = np.clip(
            (self.bg_threshold - gray_smooth.astype(np.float32))
            / max(self.bg_threshold, 1)
            * 255.0
            * 2.5,
            0,
            255,
        ).astype(np.uint8)
        alpha[gray_smooth >= self.bg_threshold] = 0

        # En dış 6 piksellik çerçevede alfa gürültüsünü sıfırla
        border_px = 6
        alpha[:border_px, :] = 0
        alpha[-border_px:, :] = 0
        alpha[:, :border_px] = 0
        alpha[:, -border_px:] = 0

        alpha_f = (alpha.astype(np.float32) / 255.0)[:, :, None]
        white_bg = (
            lineless_bgr.astype(np.float32) * alpha_f + 255.0 * (1.0 - alpha_f)
        ).astype(np.uint8)

        b, g, r = cv2.split(lineless_bgr)
        transparent_bgra = cv2.merge([b, g, r, alpha])

        white_gray = cv2.cvtColor(white_bg, cv2.COLOR_BGR2GRAY)
        scanner_img = cv2.adaptiveThreshold(
            white_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 10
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
        cleaned = text.strip()
        if len(cleaned) < 20:
            return {"lang": "unknown", "confidence": 0.0}
        try:
            top = detect_langs(cleaned)[0]
            return {"lang": top.lang, "confidence": round(float(top.prob), 3)}
        except Exception:
            return {"lang": "unknown", "confidence": 0.0}

    def run_ocr(self, image_bgr: np.ndarray) -> dict:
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
    def preprocess_only(self, image_bgr: np.ndarray, polarity_mode: str = "auto") -> dict:
        # 1. Koyu zemin + beyaz yazıysa başta ters çevir (tüm adımlar açık zemin varsayar)
        image_bgr, was_inverted = normalize_polarity(image_bgr, mode=polarity_mode)

        resized = self._resize_image(image_bgr)
        warped, perspective_applied = self.detect_and_warp(resized)
        auto_cropped = False
        skew_deg = 0.0

        if not perspective_applied:
            cropped, auto_cropped = self.auto_crop_paper(image_bgr)
            if auto_cropped:
                warped = self._resize_image(cropped)
            warped, skew_deg = self.deskew_image(warped)

        cleaned = self.clean_page(warped)
        cleaned["original_resized"] = resized
        cleaned["perspective_applied"] = perspective_applied
        cleaned["auto_cropped"] = auto_cropped
        cleaned["skew_deg"] = skew_deg
        cleaned["was_inverted"] = was_inverted
        return cleaned

    def process_image(self, image_bgr: np.ndarray) -> dict:
        cleaned = self.preprocess_only(image_bgr)
        ocr_out = self.run_ocr(cleaned["white_bg"])
        lang_info = self.detect_note_language(ocr_out["full_text"])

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
                "detected_lang": lang_info["lang"],
                "lang_confidence": lang_info["confidence"],
                "line_count": len(ocr_out["blocks"]),
                "avg_confidence": round(
                    float(np.mean([b["confidence"] for b in ocr_out["blocks"]])), 3
                )
                if ocr_out["blocks"]
                else 0.0,
            },
        }

    def process(self, image_path: str) -> dict:
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(f"Görsel okunamadı: {image_path}")
        return self.process_image(img)