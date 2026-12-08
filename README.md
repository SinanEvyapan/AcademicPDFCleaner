# AcademicPDFCleaner

**Taranmış makale ve kitap PDF’lerini temizleyen, aranabilir yapan ve küçülten macOS uygulaması.**
*A macOS app that cleans, OCRs and shrinks scanned academic PDFs. [English overview below](#english).*

---

## Türkçe Kurulum ve Kullanım

### Ne yapar?

- **Taramayı temizler:** eğik, ters veya çift sayfalı taramaları düzeltir; kenar gölgelerini, lekeleri ve boş sayfaları atar.
- **Aranabilir yapar (OCR):** Türkçe, İngilizce, Fransızca ve Almanca metni tanır; kopyalayıp arayabilirsiniz.
- **İçindekiler ve sayfa numaraları ekler:** tıklanabilir yer imleri ve basılı sayfa numaraları.
- **Dosyayı küçültür** ve isterseniz metni `.md` olarak da verir.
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
2. **Clean & Restore Active PDF** düğmesine basın.
3. Temiz dosya `AcademicPDFCleaner/output` klasörüne kaydedilir (**Output Folder** düğmesiyle açılır).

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

### Supported systems

- **macOS on Apple Silicon or Intel** (macOS 12 or later). Developed and tested on Apple Silicon; the Intel path is not tested.
- **Windows and Linux are not supported**, and there is no supported browser fallback. The interface is served by a local FastAPI backend, so developers could try `uvicorn backend.app:app` and open it in a browser, but this is untested.

### Install

```bash
git clone https://github.com/SinanEvyapan/AcademicPDFCleaner.git && cd AcademicPDFCleaner && ./install_mac.sh
```

The installer uses Homebrew to install `python@3.12`, `ocrmypdf`, `tesseract`, `tesseract-lang`, `jbig2enc` and `qpdf`, creates `.venv`, builds `AcademicPDFCleaner.app` and optionally copies it to Applications. The app is a small launcher that records the project folder, so keep that folder, and run the installer again if you move it.

### Development

```bash
.venv/bin/python scripts/build_macos_app.py   # rebuild the app (--install to copy it to Applications)
.venv/bin/python tests/smoke_test.py          # end-to-end tests (build the app first)
```

## License

The code in this repository is released under the [MIT License](LICENSE). It depends on third-party software with its own terms; in particular [PyMuPDF](https://github.com/pymupdf/PyMuPDF) is licensed under the **AGPL-3.0** (or a commercial license), which matters if you redistribute a bundled build or offer this as a service.
