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
   - Tespit edilen dil otomatik belirlenir ve işlem akışı buna göre yönlendirilir.

4. **Bölge Ayrıştırma & Formül-LaTeX (`layout_analyzer.py`, `formula_ocr.py`):**
   - Sayfadaki metin, çizim/diyagram ve matematiksel formül bölgeleri ayrıştırılır.
   - Formül bölgeleri LaTeX formatına dönüştürülür; API kaynaklı yoğunluk/bağlantı hatalarında (`503` vb.) `try/except` koruması sayesinde uygulamanın çökmesi engellenerek OCR ve görsel çıktılar sorunsuz üretilir.

5. **LLM Düzeltme, Özet, 5 Çalışma Kartı & Yedek (Fallback) Sistemi (`llm_processor.py`):**
   - Ham OCR metni bağlama göre düzeltilir, ana fikirler maddeler halinde özetlenir ve nota özel 5 adet soru-cevap (flashcard) üretilir.
   - Birincil olarak **Google Gemini** (`gemini-3.5-flash-lite` → `gemini-3.8-flash`) modelleri denenir.
   - Geçici hatalarda (`503` / `429`) otomatik tekrar deneme (**retry**) uygulanır; Gemini yanıt vermezse sistem otomatik olarak **Groq API (`openai/gpt-oss-120b`)** yedeğine geçer.

6. **Çoklu Sayfa Arayüzü (`app.py`):**
   - Gradio tabanlı arayüzde yüklenen tüm sayfalar `gr.Gallery` bileşeniyle yan yana görüntülenir ve tıklanarak büyütülebilir.
   - Temizlenmiş görseller, bölge ayrıştırma, formüller (LaTeX), metin karşılaştırma ve özet/5 kart çıktıları sekmeli yapıda sunulur.

## Kurulum ve Çalıştırma

### 1. Depoyu Klonlayın
```bash
git clone https://github.com/Atlantic021/Fotodan-metne-1.git
cd Fotodan-metne-1
```

### 2. Gerekli Paketleri Kurun
```bash
pip install -r requirements.txt
pip install openai
```

### 3. Ortam Değişkenlerini (`.env`) Ayarlayın
Proje ana dizininde `.env.example` (veya `env.example`) dosyasını `.env` olarak kopyalayıp kendi API anahtarlarınızı girin:

```env
GEMINI_API_KEY=gemini_api_anahtariniz
GROQ_API_KEY=groq_api_anahtariniz
```

> **Not:** `.env` dosyası `.gitignore` içinde tanımlı olduğu için GitHub'a yüklenmez.

### 4. Uygulamayı Başlatın
```bash
python app.py
```

Terminalde verilen yerel adresi (varsayılan: `http://localhost:7860`) tarayıcınızda açarak kullanabilirsiniz.
