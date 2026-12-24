from __future__ import annotations

import os

import cv2
import numpy as np


def imread_unicode(path: str, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    """Windows dahil tüm sistemlerde Türkçe/Unicode dosya yollarını güvenle okur."""
    if not path or not os.path.exists(path):
        return None
    try:
        data = np.fromfile(path, dtype=np.uint8)
        if data.size == 0:
            return None
        return cv2.imdecode(data, flags)
    except Exception:
        return None


def _make_odd(val: int, minimum: int = 3) -> int:
    n = max(minimum, int(val))
    return n if n % 2 == 1 else n + 1


def _local_mean_std(gray_f64: np.ndarray, window_size: int) -> tuple[np.ndarray, np.ndarray]:
    """float64 hassasiyetinde O(N) yerel ortalama ve standart sapma hesaplar."""
    win = _make_odd(window_size, minimum=3)
    mean = cv2.boxFilter(
        gray_f64, cv2.CV_64F, (win, win), normalize=True, borderType=cv2.BORDER_REPLICATE
    )
    mean_sq = cv2.boxFilter(
        gray_f64 * gray_f64,
        cv2.CV_64F,
        (win, win),
        normalize=True,
        borderType=cv2.BORDER_REPLICATE,
    )
    variance = np.maximum(0.0, mean_sq - mean * mean)
    std = np.sqrt(variance)
    return mean, std


def is_dark_background_smart(img_bgr: np.ndarray, dark_median_threshold: float = 110.0) -> bool:
    """
    Kara tahta / dark mode ile 'koyu masa üstündeki beyaz kağıt' senaryosunu ayırt eder.
    Büyük bir bağlı parlak bölge (>= %22 alan) varsa bu beyaz kağıttır; ters çevirme yapılmaz.
    """
    if img_bgr is None or img_bgr.size == 0:
        return False

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    h, w = gray.shape[:2]
    pad_y, pad_x = int(h * 0.12), int(w * 0.12)
    center = gray[pad_y : h - pad_y, pad_x : w - pad_x] if h > 20 and w > 20 else gray

    median_val = float(np.median(center))
    dark_pixel_ratio = float(np.mean(center < 100))
    if not (median_val < dark_median_threshold and dark_pixel_ratio > 0.55):
        return False

    # Hızlı bağlı bileşen kontrolü (en fazla 600px genişlikte)
    scale = min(1.0, 600.0 / float(max(w, 1)))
    small = (
        cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else gray
    )
    otsu_t, _ = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright_thresh = max(120.0, float(otsu_t))
    bright_mask = (small >= bright_thresh).astype(np.uint8)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(bright_mask, connectivity=8)
    if num_labels <= 1:
        return True

    largest_area = int(np.max(stats[1:, cv2.CC_STAT_AREA]))
    total_area = float(small.shape[0] * small.shape[1])
    if (largest_area / max(total_area, 1.0)) >= 0.22:
        # Koyu masa üzerinde duran bütünleşik beyaz kağıt tespit edildi
        return False

    return True


def normalize_polarity_smart(img_bgr: np.ndarray, mode: str = "auto") -> tuple[np.ndarray, bool]:
    """
    mode: 'auto' | 'light' | 'dark'
    Dönüş: (işlenecek_bgr, ters_çevrildi_mi)
    """
    mode_norm = (mode or "auto").strip().lower()
    if mode_norm == "light":
        return img_bgr, False
    if mode_norm == "dark":
        return cv2.bitwise_not(img_bgr), True
    if is_dark_background_smart(img_bgr):
        return cv2.bitwise_not(img_bgr), True
    return img_bgr, False


def compute_ink_gray(img_bgr: np.ndarray) -> np.ndarray:
    """
    Renkli mürekkep (kırmızı, açık mavi, yeşil, turkuaz) korumalı gri tonlama üretir.
    Beyaz kağıt üzerindeki renkli kalemlerde en az bir kanal düşük olduğundan min_ch baskın tutulur.
    """
    if img_bgr is None or img_bgr.size == 0:
        return np.zeros((1, 1), dtype=np.uint8)
    if img_bgr.ndim == 2:
        return img_bgr.copy()
    if img_bgr.shape[2] == 4:
        alpha = img_bgr[:, :, 3:4].astype(np.float32) / 255.0
        bgr = (img_bgr[:, :, :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
    else:
        bgr = img_bgr

    luma = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    min_ch = np.min(bgr, axis=2).astype(np.float32)
    ink_gray = np.minimum(luma, 0.65 * min_ch + 0.35 * luma)
    return np.clip(ink_gray, 0.0, 255.0).astype(np.uint8)


def normalize_illumination(img_bgr: np.ndarray, target_width: int = 280) -> np.ndarray:
    """
    Çok ölçekli hızlı gölge ve ışık normalizasyonu (halesiz + yerel beyaz dengesi).
    Görüntüyü ~280px genişliğe ölçekleyip geniş eliptik MORPH_CLOSE ile kalın başlık
    ve dolu çizimleri dahi tamamen kaldırarak yalnızca kağıt aydınlatma yüzeyini çıkarır;
    ardından tam çözünürlükte güvenli bölme yapar.
    """
    if img_bgr is None or img_bgr.size == 0:
        return img_bgr
    if img_bgr.ndim == 2:
        bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
    elif img_bgr.ndim == 3 and img_bgr.shape[2] == 4:
        alpha = img_bgr[:, :, 3:4].astype(np.float32) / 255.0
        bgr = (img_bgr[:, :, :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
    else:
        bgr = img_bgr

    h, w = bgr.shape[:2]
    scale = min(1.0, float(target_width) / float(max(w, 1)))
    sw = max(16, int(round(w * scale)))
    sh = max(16, int(round(h * scale)))

    small = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA) if scale < 1.0 else bgr
    ksize = _make_odd(int(np.clip(round(max(sw, sh) * 0.14), 25, 45)), minimum=25)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    blur_sigma = max(4.0, ksize * 0.28)

    out_channels = []
    for ch_idx in range(3):
        ch_full = bgr[:, :, ch_idx]
        ch_small = small[:, :, ch_idx]
        closed = cv2.morphologyEx(ch_small, cv2.MORPH_CLOSE, kernel)
        bg_small = cv2.GaussianBlur(closed, (0, 0), sigmaX=blur_sigma, sigmaY=blur_sigma)
        bg_full = (
            cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
            if scale < 1.0
            else bg_small
        )
        bg_f = np.maximum(bg_full.astype(np.float32), 18.0)
        reflectance = np.clip((ch_full.astype(np.float32) / bg_f) * 255.0, 0.0, 255.0).astype(
            np.uint8
        )
        out_channels.append(reflectance)

    return cv2.merge(out_channels)


def sauvola_binarize(
    gray: np.ndarray,
    window_size: int | None = None,
    k: float = 0.20,
    r: float = 128.0,
) -> np.ndarray:
    """
    Hızlı vektörize Sauvola adaptif eşikleme:
      T(x,y) = m(x,y) * (1 + k * (s(x,y) / R - 1))
    Boş kağıt bölgelerinde s ≈ 0 olduğundan eşiği düşürerek tuz-biber gürültüsünü önler.
    """
    if gray is None or gray.size == 0:
        return gray
    if gray.ndim == 3:
        gray = compute_ink_gray(gray)
    if window_size is None:
        window_size = _make_odd(int(np.clip(gray.shape[1] // 35, 25, 61)), minimum=15)

    gray_f = gray.astype(np.float64)
    mean, std = _local_mean_std(gray_f, window_size)
    thresh = mean * (1.0 + float(k) * ((std / max(float(r), 1e-6)) - 1.0))
    return np.where(gray_f <= thresh, 0, 255).astype(np.uint8)


def wolf_binarize(
    gray: np.ndarray,
    window_size: int | None = None,
    k: float = 0.25,
) -> np.ndarray:
    """
    Wolf-Jolion adaptif eşikleme: soluk kurşun kalem ve düşük kontrastlı notlar için idealdir.
      T(x,y) = (1 - k)*m + k*M + k*(s/R)*(m - M)
    """
    if gray is None or gray.size == 0:
        return gray
    if gray.ndim == 3:
        gray = compute_ink_gray(gray)
    if window_size is None:
        window_size = _make_odd(int(np.clip(gray.shape[1] // 35, 25, 61)), minimum=15)

    gray_f = gray.astype(np.float64)
    mean, std = _local_mean_std(gray_f, window_size)
    m_min = float(np.percentile(gray_f, 1))
    r_max = float(np.max(std)) + 1e-6
    k_val = float(k)
    thresh = (1.0 - k_val) * mean + k_val * m_min + k_val * (std / r_max) * (mean - m_min)
    return np.where(gray_f <= thresh, 0, 255).astype(np.uint8)


def otsu_local_binarize(gray: np.ndarray, tile_size: int = 200) -> np.ndarray:
    """Kontrastlı bölgelerde yerel Otsu, boş beyaz karelerde sıfır gürültü uygular."""
    if gray is None or gray.size == 0:
        return gray
    if gray.ndim == 3:
        gray = compute_ink_gray(gray)

    h, w = gray.shape[:2]
    step = max(64, int(tile_size))
    out = np.full((h, w), 255, dtype=np.uint8)
    global_otsu, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ink_core = min(135.0, float(global_otsu) * 0.80)

    for y0 in range(0, h, step):
        y1 = min(h, y0 + step)
        for x0 in range(0, w, step):
            x1 = min(w, x0 + step)
            tile = gray[y0:y1, x0:x1]
            if float(np.std(tile)) < 8.0:
                if float(np.median(tile)) < ink_core:
                    out[y0:y1, x0:x1] = 0
                continue
            local_t, tile_bin = cv2.threshold(tile, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            if local_t > 235:
                tile_bin = np.where(tile < 220, 0, 255).astype(np.uint8)
            out[y0:y1, x0:x1] = tile_bin
    return out


def despeckle_binary_preserve_diacritics(
    binary_255: np.ndarray,
    max_noise_area: int = 3,
    protect_radius: int = 14,
) -> np.ndarray:
    """
    Boş marjinlerdeki küçük izole tuz-biber gürültülerini (area <= max_noise_area) temizler;
    harf gövdelerinin (area >= 10) protect_radius çevresindeki Türkçe noktaları (i, ö, ü, ç, ş) korur.
    """
    if binary_255 is None or binary_255.size == 0:
        return binary_255

    inv = (binary_255 == 0).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
    if num_labels <= 1:
        return binary_255.copy()

    areas = stats[:, cv2.CC_STAT_AREA]
    body_lut = np.zeros(num_labels, dtype=np.uint8)
    body_lut[1:] = (areas[1:] >= 10).astype(np.uint8) * 255
    body_mask = body_lut[labels]

    radius = max(1, int(protect_radius))
    k_diam = 2 * radius + 1
    protect_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_diam, k_diam))
    near_text_mask = cv2.dilate(body_mask, protect_kernel)

    near_counts = np.bincount(labels[near_text_mask > 0], minlength=num_labels)
    remove_lut = np.zeros(num_labels, dtype=bool)
    remove_lut[1:] = (areas[1:] <= int(max_noise_area)) & (near_counts[1:] == 0)

    out = binary_255.copy()
    out[remove_lut[labels]] = 255
    return out


def hybrid_scanner_binarize(
    img_bgr: np.ndarray,
    method: str = "hybrid",
    k: float = 0.20,
    bg_threshold: int = 210,
    despeckle: bool = True,
) -> np.ndarray:
    """
    Renkli mürekkep korumalı, kenar koruyucu ve çok ölçekli siyah-beyaz (tarayıcı) dönüşümü.
    Desteklenen metodlar: 'hybrid' | 'sauvola' | 'wolf' | 'otsu_local'
    """
    if img_bgr is None or img_bgr.size == 0:
        return np.zeros((1, 1), dtype=np.uint8)

    ink_gray = compute_ink_gray(img_bgr)
    smooth = cv2.bilateralFilter(ink_gray, d=5, sigmaColor=18, sigmaSpace=18)

    mode = (method or "hybrid").strip().lower()
    if mode == "sauvola":
        binary = sauvola_binarize(smooth, k=k)
    elif mode == "wolf":
        binary = wolf_binarize(smooth, k=max(0.08, float(k)))
    elif mode == "otsu_local":
        binary = otsu_local_binarize(smooth)
    else:
        _, w = smooth.shape[:2]
        w_fine = _make_odd(int(np.clip(w // 45, 25, 51)), minimum=15)
        w_coarse = _make_odd(int(np.clip(w // 12, 81, 151)), minimum=41)

        smooth_f = smooth.astype(np.float64)
        mean_f, std_f = _local_mean_std(smooth_f, w_fine)
        t_fine = mean_f * (1.0 + float(k) * ((std_f / 128.0) - 1.0))

        mean_c, std_c = _local_mean_std(smooth_f, w_coarse)
        t_coarse = mean_c * (1.0 + float(k) * ((std_c / 128.0) - 1.0))

        otsu_t, _ = cv2.threshold(smooth, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        ink_core = min(135.0, float(otsu_t) * 0.78)
        paper_guard = float(min(248, max(226, int(bg_threshold) + 22)))

        is_ink = (
            (smooth_f < t_fine) | (smooth_f < t_coarse) | (smooth_f < ink_core)
        ) & ~((smooth_f >= paper_guard) & (std_f < 12.0))
        binary = np.where(is_ink, 0, 255).astype(np.uint8)

    if despeckle:
        binary = despeckle_binary_preserve_diacritics(binary, max_noise_area=3, protect_radius=14)
    return binary


def estimate_skew_angle_projection(bgr: np.ndarray, max_angle: float = 12.0) -> float:
    """
    OpenCV 4.5+ açı belirsizliğinden bağımsız, yatay projeksiyon profili tabanlı eğim tahmini.
    Satır toplamlarının türev enerjisini (sum(diff(row_sums)^2)) maksimize eden açıyı döndürür.
    """
    if bgr is None or bgr.size == 0:
        return 0.0

    gray = compute_ink_gray(bgr) if bgr.ndim == 3 else bgr
    h, w = gray.shape[:2]
    if h < 40 or w < 40:
        return 0.0

    # Kenarlardaki gürültü ve çerçeveyi hariç tut (%5)
    my, mx = max(2, int(h * 0.05)), max(2, int(w * 0.05))
    inner = gray[my : h - my, mx : w - mx]
    if inner.size == 0:
        return 0.0

    ih, iw = inner.shape[:2]
    scale = min(1.0, 600.0 / float(max(iw, 1)))
    if scale < 1.0:
        small = cv2.resize(
            inner, (max(1, int(iw * scale)), max(1, int(ih * scale))), interpolation=cv2.INTER_AREA
        )
    else:
        small = inner

    # Hızlı Otsu + yerel temizleme ile ikili metin maskesi (mürekkep=255)
    norm = normalize_illumination(small)
    norm_gray = cv2.cvtColor(norm, cv2.COLOR_BGR2GRAY)
    otsu_t, _ = cv2.threshold(norm_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    text_mask = (norm_gray < min(215.0, float(otsu_t) * 0.96)).astype(np.uint8) * 255
    if int(np.count_nonzero(text_mask)) < 80:
        return 0.0

    # Satırları yatay birleştirerek projeksiyon tepelerini keskinleştir
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
    band_mask = cv2.morphologyEx(text_mask, cv2.MORPH_CLOSE, horiz_kernel)

    sh, sw = band_mask.shape[:2]
    center = (sw / 2.0, sh / 2.0)

    def _score_angle(angle_deg: float) -> float:
        mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
        rot = cv2.warpAffine(
            band_mask,
            mat,
            (sw, sh),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        row_sums = np.sum(rot > 0, axis=1).astype(np.float64)
        diffs = np.diff(row_sums)
        return float(np.sum(diffs * diffs))

    max_ang = max(1.0, float(max_angle))
    coarse_angles = np.arange(-max_ang, max_ang + 0.01, 1.0)
    coarse_scores = [_score_angle(float(a)) for a in coarse_angles]
    best_coarse_idx = int(np.argmax(coarse_scores))
    best_coarse = float(coarse_angles[best_coarse_idx])
    median_score = float(np.median(coarse_scores))

    fine_start = max(-max_ang, best_coarse - 1.2)
    fine_end = min(max_ang, best_coarse + 1.2)
    fine_angles = np.arange(fine_start, fine_end + 0.01, 0.2)
    fine_scores = [_score_angle(float(a)) for a in fine_angles]
    best_fine_idx = int(np.argmax(fine_scores))
    best_angle = float(fine_angles[best_fine_idx])
    best_score = float(fine_scores[best_fine_idx])

    if best_score <= 0.0 or median_score <= 0.0:
        return 0.0
    if (best_score / (median_score + 1e-6)) < 1.12:
        # Belirgin satır hizası yoksa (boş sayfa / yalnızca daire çizimi) döndürme yapma
        return 0.0

    return round(best_angle, 2)


def deskew_image_accurate(
    bgr: np.ndarray,
    max_angle: float = 12.0,
    min_angle: float = 0.35,
) -> tuple[np.ndarray, float]:
    """Projeksiyon profili eğim açısını bulur ve |açı| >= min_angle ise görüntüyü düzeltir."""
    if bgr is None or bgr.size == 0:
        return bgr, 0.0

    angle = estimate_skew_angle_projection(bgr, max_angle=max_angle)
    if abs(angle) < float(min_angle):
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


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def _quad_angles_valid(rect: np.ndarray, min_deg: float = 55.0, max_deg: float = 125.0) -> bool:
    for i in range(4):
        p_prev = rect[(i - 1) % 4]
        p_curr = rect[i]
        p_next = rect[(i + 1) % 4]
        v1 = p_prev - p_curr
        v2 = p_next - p_curr
        norm1 = float(np.linalg.norm(v1))
        norm2 = float(np.linalg.norm(v2))
        if norm1 < 1e-3 or norm2 < 1e-3:
            return False
        cos_theta = float(np.clip(np.dot(v1, v2) / (norm1 * norm2), -1.0, 1.0))
        deg = float(np.degrees(np.arccos(cos_theta)))
        if deg < min_deg or deg > max_deg:
            return False
    return True


def detect_and_warp_safe(
    img: np.ndarray,
    min_area_ratio: float = 0.30,
    angle_range: tuple[float, float] = (55.0, 125.0),
) -> tuple[np.ndarray, bool]:
    """
    Adaptif Canny + kırık kenar kapama + dışbükeylik/alan/iç açı doğrulamasıyla
    sayfa köşelerini tespit eder; iç diyagram kutularını sayfa sanıp kırpmaz.
    """
    if img is None or img.size == 0:
        return img, False

    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    med = float(np.median(blurred))
    lower = int(max(10.0, 0.66 * med))
    upper = int(min(255.0, 1.33 * med))
    if upper <= lower:
        lower, upper = 50, 150

    edged = cv2.Canny(blurred, lower, upper)
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    edged = cv2.morphologyEx(edged, cv2.MORPH_CLOSE, close_kernel)

    contours, _ = cv2.findContours(edged, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:8]

    min_area = float(min_area_ratio) * float(h * w)
    for c in contours:
        peri = cv2.arcLength(c, True)
        if peri < 100.0:
            continue
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        if cv2.contourArea(approx) < min_area:
            continue

        rect = _order_quad_points(approx.reshape(4, 2).astype("float32"))
        if not _quad_angles_valid(rect, min_deg=angle_range[0], max_deg=angle_range[1]):
            continue

        tl, tr, br, bl = rect
        max_w = max(int(np.linalg.norm(br - bl)), int(np.linalg.norm(tr - tl)))
        max_h = max(int(np.linalg.norm(tr - br)), int(np.linalg.norm(tl - bl)))
        if max_w < 100 or max_h < 100:
            continue

        dst = np.array(
            [[0, 0], [max_w - 1, 0], [max_w - 1, max_h - 1], [0, max_h - 1]],
            dtype="float32",
        )
        mat = cv2.getPerspectiveTransform(rect, dst)
        warped = cv2.warpPerspective(img, mat, (max_w, max_h))
        return warped, True

    return img.copy(), False


def remove_notebook_lines_smart(
    shadow_free_bgr: np.ndarray,
    remove_horizontal_lines: bool = True,
    remove_vertical_lines: bool = False,
    ink_protect_thresh: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Renkli mürekkep ve soluk kurşun kalemi koruyarak yalnızca gerçek defter çizgilerini temizler.
    Kısa kesir çizgileri ve küçük grafik eksenleri geometrik en-boy filtresiyle korunur.
    """
    h, w = shadow_free_bgr.shape[:2]
    ink_gray = compute_ink_gray(shadow_free_bgr)

    thresh = cv2.adaptiveThreshold(
        ink_gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 5
    )
    line_mask = np.zeros((h, w), dtype=np.uint8)

    if remove_horizontal_lines:
        horiz_len = max(40, int(w * 0.06))
        horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (horiz_len, 1))
        horiz_raw = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, horiz_kernel)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(horiz_raw)
        for i in range(1, num_labels):
            cw = int(stats[i, cv2.CC_STAT_WIDTH])
            ch = int(stats[i, cv2.CC_STAT_HEIGHT])
            if cw >= w * 0.18 and ch <= 7 and (cw / max(ch, 1)) >= 12.0:
                line_mask[labels == i] = 255

    if remove_vertical_lines:
        vert_len = max(40, int(h * 0.06))
        vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, vert_len))
        vert_raw = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, vert_kernel)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(vert_raw)
        for i in range(1, num_labels):
            cw = int(stats[i, cv2.CC_STAT_WIDTH])
            ch = int(stats[i, cv2.CC_STAT_HEIGHT])
            if ch >= h * 0.18 and cw <= 7 and (ch / max(cw, 1)) >= 12.0:
                line_mask[labels == i] = 255

    if cv2.countNonZero(line_mask) == 0:
        return shadow_free_bgr.copy(), line_mask

    otsu_t, _ = cv2.threshold(ink_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    auto_ink_thresh = int(np.clip(round(float(otsu_t) * 0.88), 120, 195))
    if ink_protect_thresh is None:
        protect_cut = auto_ink_thresh
    else:
        protect_cut = min(195, max(int(ink_protect_thresh), int(round(float(otsu_t) * 0.82))))

    # Kesişen koyu mürekkep pikselleri çizgi medyan parlaklığından belirgin şekilde koyudur
    line_median = float(np.median(ink_gray[line_mask > 0]))
    if line_median > 185.0:
        effective_cut = min(195, max(protect_cut, int(round(line_median - 18.0))))
    else:
        effective_cut = protect_cut
    ink_mask = (ink_gray < effective_cut).astype(np.uint8) * 255

    dilated_line = cv2.dilate(line_mask, np.ones((3, 3), np.uint8), iterations=1)
    safe_line_mask = cv2.bitwise_and(dilated_line, cv2.bitwise_not(ink_mask))

    cleaned = shadow_free_bgr.copy()
    cleaned[safe_line_mask > 0] = (255, 255, 255)
    return cleaned, safe_line_mask


def build_clean_white_and_alpha(
    lineless_bgr: np.ndarray,
    scanner_binary: np.ndarray,
    bg_threshold: int = 210,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Kenar koruyucu bilateral filtre + scanner_binary rehberli yumuşak geçişli alfa kanalı.
    Kağıt zemini saf (255,255,255) kalırken soluk/renkli mürekkep OCR için korunur.
    """
    if lineless_bgr.ndim == 2:
        bgr = cv2.cvtColor(lineless_bgr, cv2.COLOR_GRAY2BGR)
    elif lineless_bgr.ndim == 3 and lineless_bgr.shape[2] == 4:
        a = lineless_bgr[:, :, 3:4].astype(np.float32) / 255.0
        bgr = (lineless_bgr[:, :, :3].astype(np.float32) * a + 255.0 * (1.0 - a)).astype(np.uint8)
    else:
        bgr = lineless_bgr

    ink_gray = compute_ink_gray(bgr)
    smooth = cv2.bilateralFilter(ink_gray, d=5, sigmaColor=18, sigmaSpace=18)

    bg_t = max(float(bg_threshold), 1.0)
    alpha_f = np.clip((bg_t - smooth.astype(np.float32)) / bg_t * 255.0 * 2.6, 0.0, 255.0)
    alpha_f[smooth >= bg_t] = 0.0

    # Hibrit S/B motorunun mürekkep olarak doğruladığı soluk/renkli pikselleri koru
    confirmed_ink = scanner_binary == 0
    boost_alpha = np.clip((250.0 - smooth.astype(np.float32)) * 3.0, 90.0, 255.0)
    alpha_f[confirmed_ink] = np.maximum(alpha_f[confirmed_ink], boost_alpha[confirmed_ink])

    alpha = alpha_f.astype(np.uint8)

    # Dış 6px çerçevedeki alfa gürültüsünü temizle
    border_px = 6
    if alpha.shape[0] > 2 * border_px and alpha.shape[1] > 2 * border_px:
        alpha[:border_px, :] = 0
        alpha[-border_px:, :] = 0
        alpha[:, :border_px] = 0
        alpha[:, -border_px:] = 0

    alpha_norm = (alpha.astype(np.float32) / 255.0)[:, :, None]
    white_bg = (
        bgr.astype(np.float32) * alpha_norm + 255.0 * (1.0 - alpha_norm)
    ).astype(np.uint8)

    # Yalnızca mürekkep piksellerinde hafif unsharp mask (zemin saf 255 kalır)
    blurred = cv2.GaussianBlur(white_bg, (0, 0), 0.9)
    sharpened = cv2.addWeighted(white_bg, 1.25, blurred, -0.25, 0)
    ink_region = alpha > 0
    white_bg[ink_region] = sharpened[ink_region]

    b, g, r = cv2.split(bgr)
    transparent_bgra = cv2.merge([b, g, r, alpha])
    return white_bg, transparent_bgra


def assess_image_quality(
    original_bgr: np.ndarray,
    scanner_binary: np.ndarray | None = None,
) -> dict:
    """Bulanıklık (Laplacian varyansı), kontrast ve mürekkep yoğunluğu tanılaması yapar."""
    if original_bgr is None or original_bgr.size == 0:
        return {
            "sharpness": 0.0,
            "contrast": 0.0,
            "ink_ratio": 0.0,
            "is_blurry": True,
            "warnings": ["Görüntü boş."],
        }

    gray = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2GRAY) if original_bgr.ndim == 3 else original_bgr
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    contrast = float(np.percentile(gray, 95) - np.percentile(gray, 5))
    mean_lum = float(np.mean(gray))
    ink_ratio = float(np.mean(scanner_binary == 0)) if scanner_binary is not None else 0.0

    warnings: list[str] = []
    is_blurry = sharpness < 60.0
    if is_blurry:
        warnings.append(f"Görüntü bulanık olabilir (netlik skoru: {sharpness:.1f}).")
    if contrast < 45.0:
        warnings.append(f"Düşük kontrast tespit edildi (kontrast: {contrast:.1f}).")
    if mean_lum < 60.0:
        warnings.append("Görüntü oldukça karanlık görünüyor.")
    if scanner_binary is not None and ink_ratio < 0.002:
        warnings.append("Sayfada çok az mürekkep/metin algılandı.")

    return {
        "sharpness": round(sharpness, 2),
        "contrast": round(contrast, 2),
        "ink_ratio": round(ink_ratio, 4),
        "is_blurry": is_blurry,
        "warnings": warnings,
    }
