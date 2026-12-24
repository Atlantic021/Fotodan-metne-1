from __future__ import annotations

import re
import cv2
import numpy as np

from image_enhancer import hybrid_scanner_binarize

_STRONG_MATH_PATTERN = re.compile(
    r"[=∑∫√∂∇≈≠≤≥^_]|\\(?:frac|int|sum|lim|sqrt)|\b(?:sin|cos|tan|cot|sec|csc|log|ln|lim|dx|dy|dt|dA)\b"
)
_DATE_PATTERN = re.compile(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b")
_BINARY_OP_PATTERN = re.compile(
    r"(?<![a-zA-ZçğıöşüÇĞİÖŞÜ])(?:\d+(?:\.\d+)?|[a-zA-Z])\s*[+\-*/<>]\s*"
    r"(?=(?:\d+(?:\.\d+)?|[a-zA-Z])(?![a-zA-ZçğıöşüÇĞİÖŞÜ]))"
)
_PROSE_WORD_PATTERN = re.compile(r"\b[a-zA-ZçğıöşüÇĞİÖŞÜ]{4,}\b")


def _count_math_signals(text: str) -> tuple[int, int, int]:
    """(strong_hits, op_hits, prose_word_count) döndürür."""
    cleaned = _DATE_PATTERN.sub(" ", text or "")
    strong_hits = len(_STRONG_MATH_PATTERN.findall(cleaned))
    op_hits = len(_BINARY_OP_PATTERN.findall(cleaned))
    prose_words = len(_PROSE_WORD_PATTERN.findall(cleaned))
    return strong_hits, op_hits, prose_words


def detect_regions_opencv(
    white_bg_bgr: np.ndarray,
    ocr_blocks: list[dict] | None = None,
) -> list[dict]:
    """
    Sayfayı 'text', 'formula' ve 'drawing' bölgelerine ayırır.
    """
    h, w = white_bg_bgr.shape[:2]
    scanner = hybrid_scanner_binarize(
        white_bg_bgr, method="hybrid", k=0.20, despeckle=True
    )
    binary = (scanner == 0).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (max(25, w // 45), max(14, h // 65))
    )
    merged = cv2.dilate(binary, kernel, iterations=2)
    contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    ocr_boxes = []
    for b in (ocr_blocks or []):
        pts = np.array(b.get("bbox", []), dtype=np.float32)
        if pts.size:
            conf_val = float(b["confidence"]) if "confidence" in b and b["confidence"] is not None else None
            ocr_boxes.append(
                (
                    float(np.min(pts[:, 0])),
                    float(np.min(pts[:, 1])),
                    float(np.max(pts[:, 0])),
                    float(np.max(pts[:, 1])),
                    str(b.get("text", "")),
                    conf_val,
                )
            )

    regions: list[dict] = []
    min_area = (h * w) * 0.006

    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        if cw * ch < min_area or cw < 50 or ch < 25:
            continue

        pad_x, pad_y = int(cw * 0.02), int(ch * 0.02)
        x1, y1 = max(0, x - pad_x), max(0, y - pad_y)
        x2, y2 = min(w, x + cw + pad_x), min(h, y + ch + pad_y)

        roi = binary[y1:y2, x1:x2]
        ink_ratio = float(np.mean(roi > 0))

        overlap_texts: list[str] = []
        overlap_confs: list[float] = []
        overlap_area = 0.0
        for ox1, oy1, ox2, oy2, otxt, oconf in ocr_boxes:
            ix1, iy1 = max(x1, ox1), max(y1, oy1)
            ix2, iy2 = min(x2, ox2), min(y2, oy2)
            if ix2 > ix1 and iy2 > iy1:
                overlap_texts.append(otxt)
                if oconf is not None:
                    overlap_confs.append(oconf)
                overlap_area += (ix2 - ix1) * (iy2 - iy1)

        joined_txt = " ".join(overlap_texts)
        strong_hits, op_hits, prose_words = _count_math_signals(joined_txt)
        math_hits = strong_hits + op_hits
        avg_overlap_conf = float(np.mean(overlap_confs)) if overlap_confs else 0.0

        aspect = cw / max(ch, 1)
        text_area_ratio = overlap_area / max(float(cw * ch), 1.0)
        total_chars = sum(len(t.strip()) for t in overlap_texts)

        touches_border = x1 <= 4 or y1 <= 4 or x2 >= w - 4 or y2 >= h - 4

        is_labeled_graph = (
            not touches_border
            and cw >= w * 0.14
            and ch >= h * 0.11
            and aspect < 3.2
            and ink_ratio > 0.02
            and len(overlap_texts) <= 8
            and total_chars <= 35
            and text_area_ratio < 0.22
        )

        is_formula = (
            (strong_hits >= 1 and ch < h * 0.35 and prose_words <= 4)
            or (math_hits >= 2 and ch < h * 0.30 and prose_words <= 3)
        )
        is_low_conf_formula = (
            bool(overlap_confs)
            and avg_overlap_conf < 0.55
            and math_hits >= 1
            and ch < h * 0.25
            and prose_words <= 3
        )

        if (len(overlap_texts) == 0 and ink_ratio > 0.025 and not touches_border) or is_labeled_graph:
            rtype = "drawing"
        elif is_formula or is_low_conf_formula:
            rtype = "formula"
        else:
            rtype = "text"

        regions.append(
            {
                "type": rtype,
                "bbox": [x1, y1, x2, y2],
                "score": round(ink_ratio, 3),
                "ocr_text": joined_txt.strip(),
                "ocr_conf": round(avg_overlap_conf, 3),
            }
        )

    regions.sort(key=lambda r: (r["bbox"][1], r["bbox"][0]))
    return regions


def analyze_layout(
    white_bg_bgr: np.ndarray,
    ocr_blocks: list[dict] | None = None,
) -> tuple[list[dict], np.ndarray]:
    """Bölge listesi ve renkli etiketli önizleme görseli döndürür."""
    regions = detect_regions_opencv(white_bg_bgr, ocr_blocks=ocr_blocks)
    vis = white_bg_bgr.copy()
    colors = {
        "text": (200, 120, 0),
        "formula": (0, 140, 255),
        "drawing": (40, 180, 40),
    }

    for idx, r in enumerate(regions, 1):
        x1, y1, x2, y2 = r["bbox"]
        color = colors.get(r["type"], (128, 128, 128))
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            vis,
            f"{idx}:{r['type']}",
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )

    return regions, vis
