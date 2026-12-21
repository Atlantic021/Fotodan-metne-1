# Ders Notu Tarayıcı (Ekip 2)

El yazısı defter fotoğraflarını doğrudan bir LLM'e göndermek yerine görüntüyü aşama aşama işleyen çok katmanlı ders notu sayısallaştırma sistemi.

## Mimari ve İşleme Hattı (Pipeline)

1. **Çözünürlük Normalizasyonu & Sayfa Tespiti (`vision_ocr.py`):**
   - Görüntüler en-boy oranı korunarak en fazla `1800 px` genişliğe ölçeklenir.
   - Geçici bulanık kopyada `Canny` + `findContours` ile 4 köşe tespit edilirse perspektif düzeltilir (`warpPerspective`).
   - 4 köşe kadrajda görünmüyorsa CIELAB `L` kanalı ve Otsu tabanlı **`auto_crop_paper`** devreye girer; koyu masa/arka plan kırpılırken sayfadaki diyagramlar korunur.
2. **Çarpımsal Gölge Temizleme, Kenar Kırpma & Mürekkep Korumalı Çizgi Silme:**
   - Fiziksel aydınlatma-yansıma modeli ($I = R \cdot L$) üzerinden `dilate + medianBlur` ile aydınlatma yüzeyi çıkarılır ve `cv2.divide` ile gölgeler temizlenir.
   - Sayfa kenarındaki koyu çerçeve ve tarama parazitleri `border_trim_ratio` ile içe doğru kırpılır; alfa kanalının dış çerçevesi sıfırlanır.
   - Koyu mürekkep pikselleri (`gray < 155`) korunarak yalnızca boş kağıttaki yatay/dikey defter çizgileri morfolojik açma (`MORPH_OPEN`) ile silinir.
   - Tek geçişte 3 çıktı üretilir: `white_bg` (OCR girdisi), `scanner_image` (siyah-beyaz tarayıcı çıktısı) ve `transparent_bgra` (çizim kırpma ve gömme için şeffaf PNG).
3. **Metin Okuma & Dil Algılama:**
   - **PaddleOCR 3.x** (`.predict()`, `enable_mkldnn=False`, `text_det_unclip_ratio=1.7`) ile metin kutuları çıkarılır ve medyan satır yüksekliğine göre dinamik olarak okuma sırasına dizilir.
   - Deneysel testlerde TrOCR'ın uzun/sıkışık satırlarda semantik halüsinasyon ürettiği görüldüğü için karakter iskeletini koruyan PaddleOCR tercih edilmiştir.
   - Okunan ham metnin baskın dili `langdetect` ile otomatik belirlenir.
4. **Bölge Ayrıştırma (`layout_analyzer.py`):**
   - Temizlenmiş sayfa ve OCR kutuları analiz edilerek bölgeler `text`, `formula` ve `drawing` olarak etiketlenir; renkli önizleme görseli ve JSON çıktısı üretilir.
5. **Formülden LaTeX'e Çeviri (`formula_ocr.py`):**
   - Tespit edilen `formula` kırpımları önce `pix2tex` (`LatexOCR`) ile, kullanılamıyorsa Gemini fallback ile saf LaTeX ifadesine çevrilir.
6. **LLM Düzeltme, Özet ve 5 Çalışma Kartı (`llm_processor.py`):**
   - Ham OCR çıktısı düşük sıcaklıklı (`temperature=0.1`) ve katı JSON şemalı Gemini çağrısıyla bağlamsal olarak düzeltilir, özetlenir ve 5 çalışma kartına (flashcard) dönüştürülür.
7. **Gradio Web Arayüzü ve Çizim Gömme (`app.py`):**
   - **Temizlenmiş Görseller**, **Bölge Ayrıştırma** (görsel + JSON), **Formüller (LaTeX)** (düzenlenebilir kutu + canlı `$$...$$` önizleme), **Metin Karşılaştırma** ve **Özet ve 5 Kart** sekmelerini sunar.
   - Tespit edilen `drawing` bölgeleri `outputs/drawings/` altına şeffaf PNG olarak kaydedilir, galeride listelenir ve düzeltilmiş nota gömülür.

## Proje Dosya Yapısı

```text
Fotodan-metne-1/
├── vision_ocr.py       # OpenCV ön işleme, kenar temizliği, auto-crop, PaddleOCR 3.x ve dil algılama
├── layout_analyzer.py  # Bölge ayrıştırma (text, formula, drawing) ve etiketli görsel üretimi
├── formula_ocr.py      # Formül kırpımlarından LaTeX üretimi (pix2tex + Gemini fallback)
├── llm_processor.py    # Gemini API ile OCR düzeltme, özet ve 5 çalışma kartı (JSON)
├── main.py             # Tüm boru hattını uçtan uca çalıştıran CLI/giriş dosyası
├── app.py              # Gradio web demo arayüzü, canlı LaTeX önizleme ve çizim gömme
├── requirements.txt    # Gerekli Python kütüphaneleri
├── .env.example        # API anahtarı şablonu
├── .gitignore          # GitHub'a gönderilmeyecek geçici, gizli ve çıktı dosyaları
└── README.md           # Proje dokümantasyonu
