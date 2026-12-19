# Ders Notu Tarayıcı (Ekip 2)

El yazısı defter fotoğraflarını doğrudan bir LLM'e göndermek yerine görüntüyü aşama aşama işleyen çok katmanlı ders notu sayısallaştırma sistemi.

## Mimari ve İşleme Hattı (Pipeline)

1. **Çözünürlük Normalizasyonu & Sayfa Tespiti (`vision_ocr.py`):**
   - Görüntüler en-boy oranı korunarak en fazla `1800 px` genişliğe ölçeklenir.
   - Geçici bulanık kopyada `Canny` + `findContours` ile 4 köşe tespit edilirse perspektif düzeltilir (`warpPerspective`).
   - 4 köşe kadrajda görünmüyorsa CIELAB `L` kanalı ve Otsu tabanlı **`auto_crop_paper`** devreye girer; koyu masa/arka plan kırpılırken sayfadaki diyagramlar korunur.
2. **Çarpımsal Gölge Temizleme & Mürekkep Korumalı Çizgi Silme:**
   - Fiziksel aydınlatma-yansıma modeli ($I = R \cdot L$) üzerinden `dilate + medianBlur` ile aydınlatma yüzeyi çıkarılır ve `cv2.divide` ile gölgeler temizlenir.
   - Koyu mürekkep pikselleri (`gray < 155`) korunarak yalnızca boş kağıttaki yatay/dikey defter çizgileri morfolojik açma (`MORPH_OPEN`) ile silinir.
   - Tek geçişte 3 çıktı üretilir: `white_bg` (OCR girdisi), `scanner_image` (siyah-beyaz tarayıcı çıktısı) ve `transparent_bgra` (bonus diyagram gömme için şeffaf PNG).
3. **Metin Okuma & Dil Algılama:**
   - **PaddleOCR 3.x** (`.predict()`, `enable_mkldnn=False`, `text_det_unclip_ratio=1.7`) ile metin kutuları çıkarılır ve medyan satır yüksekliğine göre dinamik olarak okuma sırasına dizilir.
   - Deneysel testlerde TrOCR'ın uzun/sıkışık satırlarda semantik halüsinasyon ürettiği görüldüğü için karakter iskeletini koruyan PaddleOCR tercih edilmiştir.
   - Okunan ham metnin baskın dili `langdetect` ile otomatik belirlenir.
4. **LLM Düzeltme, Özet ve 5 Çalışma Kartı (`llm_processor.py`):**
   - Ham OCR çıktısı düşük sıcaklıklı (`temperature=0.1`) ve katı JSON şemalı `gemini-3.5-flash-lite` çağrısıyla bağlamsal olarak düzeltilir, özetlenir ve 5 çalışma kartına (flashcard) dönüştürülür.
5. **Gradio Web Arayüzü (`app.py`):**
   - Fotoğraf yükleme, temizlenmiş görselleri inceleme, ham/düzeltilmiş metni karşılaştırma, özet ve 5 çalışma kartını görüntüleme arayüzü.

## Proje Dosya Yapısı

```text
ders-notu-tarayici/
├── vision_ocr.py       # OpenCV ön işleme, auto-crop, PaddleOCR 3.x ve dil algılama
├── llm_processor.py    # Gemini API ile OCR düzeltme, özet ve 5 çalışma kartı (JSON)
├── main.py             # Tüm boru hattını uçtan uca çalıştıran CLI/giriş dosyası
├── app.py              # Gradio web demo arayüzü
├── requirements.txt    # Gerekli Python kütüphaneleri
├── .env.example        # API anahtarı şablonu
├── .gitignore          # GitHub'a gönderilmeyecek geçici ve gizli dosyalar
└── README.md           # Proje dokümantasyonu
```

## Kurulum

### Yerel Ortam
```bash
pip install -r requirements.txt
```

`.env.example` dosyasını `.env` olarak kopyalayıp kendi Gemini API anahtarınızı ekleyin.

### Google Colab (T4 GPU)
```python
!git clone https://github.com/KULLANICI_ADIN/ders-notu-tarayici.git
%cd ders-notu-tarayici
!pip install -q -r requirements.txt
```

## Kullanım

### Komut Satırı (CLI)
```bash
# Tam boru hattı (OpenCV + PaddleOCR + Gemini LLM)
python main.py test_not.jpg

# Kareli defter notu için dikey çizgi temizlemeyi de açarak
python main.py test_not.jpg --kareli

# Yalnızca OpenCV + PaddleOCR (API anahtarı olmadan)
python main.py test_not.jpg --no-llm
```

### Gradio Web Arayüzü
```bash
# Yerel bilgisayarda
python app.py

# Google Colab'da herkese açık demo linki (.gradio.live) almak için
GEMINI_API_KEY="ANAHTARIN" python app.py --share
```

## Kaynakça

- **Gonzalez, R. C., & Woods, R. E. (2018).** *Digital Image Processing* (4th ed.), Pearson.
- **OpenCV Official Documentation:** *Geometric Transformations, Image Thresholding, Color Conversions (CIELAB) & Morphological Operations* (`docs.opencv.org/4.x/`).
- **PaddlePaddle / PaddleOCR 3.x Documentation:** *PP-OCR Pipeline & Python `.predict()` API* (`paddlepaddle.github.io/PaddleOCR`).
- **Li, M. et al. (2021).** *TrOCR: Transformer-based Optical Character Recognition with Pre-trained Models*, AAAI / Microsoft Research.
- **Shuyo, N. (2010).** *Language Detection Library (`langdetect`)* (`pypi.org/project/langdetect/`).
- **Google AI for Developers:** *Gemini API Python SDK (`google-genai`) & Structured JSON Outputs* (`ai.google.dev/gemini-api/docs`).
- **Gradio Official Documentation:** *Blocks & Sharing Your App* (`gradio.app/docs`).
