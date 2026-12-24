# Ders Notu Tarayıcı (Ekip 2)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Atlantic021/Fotodan-metne-1/blob/optimize/minimize-api-usage/Fotodan_Metne_Colab.ipynb)

El yazısı defter fotoğraflarını doğrudan bir LLM'e göndermek yerine görüntüyü aşama aşama işleyen çok katmanlı ders notu sayısallaştırma sistemi.

## Mimari ve İşleme Hattı (Pipeline)

1. **Çözünürlük Normalizasyonu, Akıllı Polarite & Güvenli Sayfa Tespiti (`image_enhancer.py`, `vision_ocr.py`):**
   - Akıllı koyu zemin tespiti (`is_dark_background_smart`) koyu masa üstündeki beyaz kağıdı yanlışlıkla ters çevirmez; yalnızca gerçek kara tahta / dark mode notlarını çevirir.
   - Adaptif Canny + kırık kenar kapama + dışbükeylik/alan/iç açı doğrulamasıyla (`detect_and_warp_safe`) iç diyagram kutularının sayfa sanılıp kırpılması önlenir.
   - 4 köşe görünmüyorsa ölçeklenmiş maskeyle hızlı **`auto_crop_paper`** çalışır; ardından OpenCV 4.5+ açı belirsizliğinden bağımsız **yatay projeksiyon profili eğim düzeltmesi** (`deskew_image_accurate`) uygulanır.

2. **Çok Ölçekli Gölge Temizleme, Renkli Mürekkep Koruması & Hibrit Sauvola/Wolf Siyah-Beyaz Sistemi:**
   - Geniş eliptik `MORPH_CLOSE` + Gaussian aydınlatma tahmini (`normalize_illumination`) kalın başlık ve dolu şekillerde oyulma/hale oluşturmadan ağır gölgeyi ve sarı ışık tonunu temizler.
   - `compute_ink_gray` renkli kalemleri (kırmızı, açık mavi, yeşil, turkuaz) solmadan korur.
   - **S/B Tarayıcı Motoru (`hybrid_scanner_binarize`):** Varsayılan **Hibrit Çok Ölçekli Sauvola** (ince + geniş pencere + koyu mürekkep çekirdeği + beyaz kağıt koruması + Türkçe nokta korumalı gürültü temizleme); ayrıca `sauvola`, `wolf` (soluk kurşun kalem) ve `otsu_local` seçenekleri desteklenir.
   - `remove_notebook_lines_smart` çizgi geometrisini kontrol ederek kısa grafik eksenlerini ve kesişen soluk/koyu mürekkebi korur.
   - Tek geçişte 3 çıktı (`white_bg`, `scanner_image`, `transparent_bgra`) ve bulanıklık/kontrast kalite tanılaması (`assess_image_quality`) üretilir.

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

> **Google Colab ile Çalıştırma:** Kurulum yapmadan tarayıcıda çalıştırmak için yukarıdaki **Open In Colab** rozetine tıklayın veya `Fotodan_Metne_Colab.ipynb` dosyasını Colab'da açın. API anahtarlarınızı sol menüdeki **Secrets** (`GEMINI_API_KEY`, opsiyonel `GROQ_API_KEY`) kısmına ekleyebilir ya da `offline` (0 API) modunu seçebilirsiniz.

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

## API Kullanımını Minimuma İndirme Rehberi

Bu sürümde gereksiz API anahtarı tüketimini önlemek için çok katmanlı maliyet koruması bulunur:

| Mod | Dış API Çağrı Limiti | Davranış |
| --- | --- | --- |
| **`offline`** | **0 API** | OpenCV temizleme, PaddleOCR, yerel formül OCR (`ocr-local` / `pix2tex`), yerel OpenCV SVG ve çıkarımsal (extractive) özet. |
| **`eco` (Varsayılan)** | **En fazla 1 API** | Tüm sayfaların metni + çözülmemiş formül kırpmaları sıkıştırılıp **tek bir birleştirilmiş** çağrıda gönderilir. |
| **`quality`** | Kontrollü (varsayılan `6`) | İsteğe bağlı AI SVG yeniden çizim ve çoklu çağrıya izin verir (`MAX_API_CALLS_PER_RUN`). |

### Uygulanan Tasarruf Mekanizmaları
- **Merkezi API Yöneticisi (`api_manager.py`):** SQLite tabanlı SHA-256 disk önbelleği (aynı not/formül için **0 API**), çalıştırma bazlı bütçe limiti, devre kesici (`429`/`401`/`403` hatalarında boşa retry yapmaz), singleton Gemini istemcisi ve JPEG görsel sıkıştırma.
- **Sıkı Formül Filtresi (`layout_analyzer.py`):** Türkçe kelimeler (`sinir`, `kesin`, `tanım`), tarihler (`24/12/2026`) ve geniş düz metin satırları artık yanlışlıkla `formula` olarak işaretlenmez.
- **3 Katmanlı Formül OCR (`formula_ocr.py`):** `Tier 0` yerel OCR-to-LaTeX → `Tier 1` yerel `pix2tex` → yalnızca güven düşükse `Tier 2` koşullu Gemini.
- **Yerel-Öncelikli SVG (`graph_vectorizer.py`):** Varsayılan olarak düzeltilmiş OpenCV kontur izleme (`RETR_TREE` + `fill-rule="evenodd"`) çalışır (**0 API**).
- **Patch Modu & Tek Çağrı (`llm_processor.py`):** Yüksek güvenli OCR metinlerinde tüm notu tekrar yazdırmak yerine yalnızca hatalı kelimeler (`duzeltmeler`) istenir; çıkış tokenları büyük ölçüde düşürülür.

### CLI Kullanım Örnekleri
```bash
# Tamamen çevrimdışı (0 API key)
python main.py test_not.jpg --api-mode offline

# Yerel Ollama ile özet + kart (0 dış API key)
OLLAMA_BASE_URL=http://localhost:11434/v1 OLLAMA_MODEL=qwen2.5:7b python main.py test_not.jpg --provider ollama

# Ekonomik mod (en fazla 1 birleştirilmiş çağrı, önbellek açık)
python main.py test_not.jpg --api-mode eco

# Sadece düzeltme + özet (5 kart kapalı -> daha az çıkış tokenı)
python main.py test_not.jpg --api-mode eco --no-cards
```
