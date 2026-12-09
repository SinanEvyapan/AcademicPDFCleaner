# AcademicPDFCleaner

**Taranmış makale ve kitap PDF’lerini temizleyen, aranabilir yapan ve küçülten macOS uygulaması.**
*A macOS app that cleans, OCRs and shrinks scanned academic PDFs. [English overview below](#english).*

---

## Türkçe Kurulum ve Kullanım

### Ne yapar?

- **Taramayı temizler:** eğik (0,05° hassasiyetle), ters, yan yatmış veya çift sayfalı taramaları düzeltir; kenar gölgelerini, lekeleri ve boş sayfaları atar. Sayfa kenarındaki numaralar, dipnot numaraları (1.–999.), üst bilgiler ve aksan işaretleri (ğ ş ç ö ü ı İ â î û é è ä ß) **asla silinmez**.
- **Matbaa kalitesinde çıktı verir:** varsayılan **Print-Ready** kipi 300 DPI, pürüzsüz anti-alias gri ton ve kayıpsız (Flate) sıkıştırma kullanır; sayfa başına yaklaşık 250–340 KB (300 sayfalık kitap ≈ 75–100 MB) üretir ve kitap boyutunda sayfa kenar boşlukları (15 mm) ekler.
- **Şekilleri korur:** nota, diyagram, fotoğraf, renkli kapak ve soluk/yan yatmış tabloları ayrı tanır ve hiçbir kipte siyah-beyaza zorlamaz.
- **Aranabilir yapar (OCR):** Türkçe, İngilizce, Fransızca ve Almanca metni tanır; ana dili ve (varsa) ikinci/üçüncü dili kendisi seçer (ör. `tur+eng`).
- **İçindekiler ve sayfa numaraları ekler:** tıklanabilir yer imleri, Romen/Arap sayfa etiketleri; çok yazarlı kitaplarda üst bilgileri yer imine karıştırmaz.
- **JSTOR / ProQuest / Google Books / Internet Archive tanıtım sayfalarını** (isterseniz) otomatik atar.
- **Dosyayı küçültür** (isterseniz **Compact 1-Bit** kipi) ve isterseniz metni `.md` olarak da verir.
- **İnternete dosya göndermez:** her şey kendi Mac’inizde yapılır. (İnternet yalnızca kurulum için gerekir.)

### Kurulum (bir kez)

**Terminal**’i açın (⌘ + Boşluk → “Terminal” yazın), aşağıdaki satırı kopyalayıp yapıştırın ve Enter’a basın:

```bash
git clone https://github.com/SinanEvyapan/AcademicPDFCleaner.git && cd AcademicPDFCleaner && ./install_mac.sh
```

Kurulum sırasında:

- Mac’iniz **“Komut Satırı Araçları”** kurmak isterse **Yükle**’ye basın, bitince aynı satırı tekrar çalıştırın. (Klasör zaten indiyse: `cd AcademicPDFCleaner && ./install_mac.sh`)
- **Homebrew** yoksa kurulum bunu sorar; `y` yazıp Enter’a basın. Mac şifreniz istenebilir (yazarken ekranda görünmez, normaldir).
- İlk kurulum birkaç yüz MB indirir ve 10–20 dakika sürebilir.

### Uygulamayı açma

⌘ + Boşluk tuşlarına basıp **AcademicPDFCleaner** yazın, ya da **Uygulamalar (Applications)** klasöründen açın.

### Kullanım

1. PDF’inizi pencereye sürükleyip bırakın. Uygulama dosyayı kendisi inceler ve ayarları seçer.
2. İsterseniz **Quality Mode** (Print-Ready / Compact 1-Bit), **Margin Style** (Book / Compact), **Auto Secondary Language** ve **Drop Archive Splash Pages** ayarlarına bakın; varsayılanlar çoğu kitap için uygundur.
3. **Clean & Restore Active PDF** düğmesine basın.
4. Temiz dosya `AcademicPDFCleaner/output` klasörüne kaydedilir (**Output Folder** düğmesiyle açılır).

> **`AcademicPDFCleaner` klasörünü silmeyin veya taşımayın.** Uygulama bu klasörden çalışır. Taşırsanız klasördeki `Install_Mac.command` dosyasını tekrar çalıştırın.

### macOS izin vermezse

- **“Apple doğrulayamadı / açılamıyor” uyarısı:** **Sistem Ayarları → Gizlilik ve Güvenlik** bölümüne gidin, en altta **Yine de Aç**’a basın. (Bu uyarı genelde GitHub’dan *ZIP olarak* indirip `Install_Mac.command` dosyasına çift tıklayınca çıkar; yukarıdaki Terminal komutu kullanılırsa çıkmaz.)
- **“Klasöre erişmek istiyor” sorusu:** **İzin Ver**’e basın. Yanlışlıkla reddettiyseniz: **Sistem Ayarları → Gizlilik ve Güvenlik → Dosyalar ve Klasörler → AcademicPDFCleaner**.
- **Uygulama açılmıyorsa:** ekrandaki hata mesajını okuyun; ayrıntılar `~/Library/Logs/AcademicPDFCleaner.log` dosyasındadır. Çoğu sorun `Install_Mac.command` tekrar çalıştırılınca düzelir.

### Güncelleme

```bash
cd ~/AcademicPDFCleaner && git pull && ./install_mac.sh
```

---

## English

AcademicPDFCleaner restores scanned books, photocopies and journal articles: it fixes orientation and skew, splits two-page spreads, removes edge shadows, highlighter and blank pages, runs OCR, adds bookmarks and page labels, compresses and linearizes the PDF, and can export de-hyphenated Markdown. Born-digital PDFs keep their vector text. Each file is diagnosed automatically, and processing is fully offline.

### Publisher-grade restoration engine

| Area | What it does |
|---|---|
| **Quality Mode** | **Print-Ready (default):** 300 DPI, illumination flattened to pure white, smooth anti-aliased tone curve (cores 0, edges kept), stored as lossless **4-bit indexed Flate** (16 gray levels, stepping down to 12/8/6/5 only if a page would exceed ~340 KB; figures, music and gray fills always keep 16; photographs stay JPEG q90). Real scans: 250-340 KB/page instead of 700-1500 KB with plain 8-bit Flate. **Compact 1-Bit:** supersampled, stroke-preserving Sauvola threshold, lossless JBIG2 (never `--jbig2-lossy`); OCR still reads a smooth grayscale twin of every page. |
| **Margin Style** | **Book (default):** 15 mm sides/top, 17.5 mm bottom on one uniform portrait canvas. **Compact:** 6 mm. **Custom:** your own value. |
| **Zero data loss** | A text-line map protects glyphs on a baseline (hanging note numbers 1.–999., page numbers, running headers, flush-left first letters, diacritics). Only stripes physically attached to the page edge — or tall, continuous, uniform dark bars — are removed as spine shadows; dust is removed only in open whitespace (> 1.5× glyph height from any glyph). |
| **Per-page classifier** | Halftone photos, colour plates, line art / diagrams, music staves, ruled or faint / 90°-rotated tables and blanks are detected per page and kept as whitened grayscale (colour for colour pages) — never thresholded, never cropped into. |
| **Geometry** | 0.05° deskew (text-baseline projection + rule verification), conditional polynomial dewarp above a curvature threshold, median text-column scaling that never stretches short or narrow pages, running headers locked to one baseline. |
| **OCR & navigation** | Latin-only OCR with automatic primary + secondary language (e.g. `eng+tur`, `eng+fra+deu`; manual override and an *Auto Secondary Language* switch), Roman / Arabic page labels, robust bookmarks for edited volumes, de-hyphenated Markdown. |
| **Splash pages** | JSTOR, ProQuest, Google Books, Internet Archive, HathiTrust and Project MUSE cover sheets are detected on front-matter pages 1-6 and the last 2 pages (title and copyright pages are never flagged) and can be dropped (*Drop Archive Splash Pages*). |

### Supported systems

- **macOS on Apple Silicon or Intel** (macOS 12 or later). Developed and tested on Apple Silicon; the Intel path is not tested.
- **Windows and Linux are not supported**, and there is no supported browser fallback. The interface is served by a local FastAPI backend, so developers could try `uvicorn backend.app:app` and open it in a browser, but this is untested.

### Install

```bash
git clone https://github.com/SinanEvyapan/AcademicPDFCleaner.git && cd AcademicPDFCleaner && ./install_mac.sh
```

The installer uses Homebrew to install `python@3.12`, `ocrmypdf`, `tesseract`, `tesseract-lang`, `jbig2enc` and `qpdf`, creates `.venv`, builds `AcademicPDFCleaner.app` and optionally copies it to Applications. The app is a small launcher that records the project folder, so keep that folder, and run the installer again if you move it.

### Tests

```bash
.venv/bin/python tests/smoke_test.py        # end-to-end pipeline, UI settings, launcher
.venv/bin/python tests/regression_test.py   # synthetic publisher-grade regression suite (8 scenarios + unit checks)
```

The regression suite generates its own pages (no real books): left-margin preservation, thin serif strokes and faint rotated tables, music/diagram protection, mixed Latin diacritics with header dust, 1.2° deskew with zoom drift / short last page / archive splash page, a multi-author edited volume, a full-bleed photographic cover (never peeled off as a scanner border), and a 2-up spread whose right half is a sideways table (turned upright, edge caption not clipped). The left-margin scenario also proves it has teeth: with the typography guard switched off the same page loses its hanging note numbers.

### Development

```bash
.venv/bin/python scripts/build_macos_app.py   # rebuild the app (--install to copy it to Applications)
.venv/bin/python tests/smoke_test.py          # end-to-end tests (build the app first)
```

## License

The code in this repository is released under the [MIT License](LICENSE). It depends on third-party software with its own terms; in particular [PyMuPDF](https://github.com/pymupdf/PyMuPDF) is licensed under the **AGPL-3.0** (or a commercial license), which matters if you redistribute a bundled build or offer this as a service.
