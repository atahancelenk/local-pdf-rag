# Local PDF RAG

Kendi bilgisayarınızda çalışan, PDF dosyalarına soru sormak için hazırlanmış küçük bir Streamlit uygulaması. PDF metnini parçalara ayırır, Ollama üzerinden yerel embedding üretir, ilgili parçaları FAISS ile bulur ve seçilen yerel dil modeliyle yanıt oluşturur.

Bu proje kişisel kullanım için başladı. Başkalarının da kendi bilgisayarlarında deneyebilmesi için paylaşılıyor.

## Gerekenler

- Python ve pip
- [Ollama](https://ollama.com/download)
- Modeller ve PDF'ler için yeterli disk alanı ve RAM. Gereksinim, seçtiğiniz modele ve dosyaların büyüklüğüne göre değişir.

İlk kurulumda Python paketlerini ve Ollama modellerini indirmek için internet gerekir. Modeller indirildikten sonra uygulama, Ollama yerel bilgisayarda çalıştığı sürece bulut AI API'si kullanmadan çalışabilir.

## Kurulum

Depoyu indirdikten sonra proje klasöründe sanal ortam oluşturup bağımlılıkları yükleyin.

**Windows / PowerShell**

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**macOS / Linux**

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
```

Ollama'yı kurup uygulamada varsayılan olarak kullanılan modelleri indirin:

```bash
ollama pull bge-m3
ollama pull qwen2.5:3b
```

Uygulamada `llama3.2:3b` veya `qwen2.5:7b` seçerseniz o modeli de `ollama pull <model-adı>` komutuyla indirin. Ollama servisinin çalışıyor olması gerekir. Otomatik başlamadıysa ayrı bir terminalde `ollama serve` komutunu çalıştırın.

## Çalıştırma

**Windows / PowerShell**

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

**macOS / Linux**

```bash
./.venv/bin/python -m streamlit run app.py
```

Streamlit'in terminalde gösterdiği yerel adresi tarayıcıda açın. Sol menüden PDF dosyalarını seçin, **PDF'leri İşle ve İndeksle** düğmesine basın, ardından soru sorun. Embedding modelini değiştirirseniz PDF'leri yeniden indeksleyin. Sohbet modelini sorular arasında değiştirebilirsiniz.

## Koleksiyonlarla çalışma

Önce **Koleksiyonlar → Oluştur** sekmesinde `A Konusu` ve `B Konusu` gibi adlar oluşturun. PDF yüklerken **Yüklenecek PDF'lerin koleksiyonu** listesinden uygun koleksiyonu seçin. Aynı PDF'yi başka bir koleksiyon seçerek tekrar yüklerseniz embedding yeniden hesaplanmaz; kayıtlı dosya yeni koleksiyona taşınır.

**Kaydedilmiş dosyalar** bölümü PDF adını ve yanındaki parantezde koleksiyonunu gösterir. Önceden indekslenmiş PDF'ler **Genel** koleksiyonundadır. Bunları yeniden yüklemeden taşımak için **Koleksiyonlar → Düzenle / Sil** sekmesinde PDF'yi ve hedef koleksiyonu seçip **PDF'yi Taşı** düğmesine basın. Aynı sekmede koleksiyon adını değiştirebilir veya koleksiyonu silebilirsiniz. Koleksiyonu silmek PDF indekslerini silmez; içindeki PDF'ler **Genel**'e taşınır.

Soru sormadan önce **Soru için koleksiyon** listesinden bir koleksiyon veya **Tümü** seçin. Belirli bir koleksiyon seçildiğinde arama yalnızca o koleksiyonun PDF indekslerinde yapılır. **Tümü** bütün kayıtlı PDF'lerde arar; PDF yükleme hedefi değildir. Koleksiyon adları ve atamalar yerel olarak saklanır; uygulamayı tekrar açınca korunur.

## Nasıl çalışır?

1. PDF sayfalarından seçilebilir metin çıkarılır.
2. Metin, örtüşen küçük parçalara bölünür.
3. `bge-m3` gibi bir Ollama embedding modeli parçaları vektörlere dönüştürür; FAISS indeksleri yerel `data/indexes/` klasörüne PDF başına kaydedilir.
4. Soruyla ilgili parçalar bulunur ve seçilen Ollama sohbet modeline bağlam olarak verilir.
5. Yanıtla birlikte bulunan parçaların dosya adı, sayfa numarası ve kısa alıntıları gösterilir.

Gösterilen kaynaklar aramada bulunan parçalardır; model yanıtındaki her ifadenin doğrulandığı anlamına gelmez. Önemli bilgileri PDF'nin kendisinden kontrol edin.

## Yerel çalışma ve veri

Kodda harici bir AI API'sine doğrudan çağrı yoktur. PDF'ler tarayıcıdan yerel Streamlit sunucusuna aktarılır; embedding ve yanıt işlemleri Ollama'ya gönderilir. Gizli dosyalarla çalışırken Streamlit ve Ollama'nın kendi bilgisayarınızda çalıştığını, `OLLAMA_HOST` gibi ayarların uzak bir sunucuyu göstermediğini kontrol edin.

PDF'ler işlenirken bellekte okunur. Çıkarılan metin parçaları ve arama indeksleri yerel `data/indexes/` klasöründe saklanır; orijinal PDF bu klasöre kopyalanmaz. Uygulamayı yeniden açınca kaydedilen indeksler yüklenir. Bu klasörde PDF metni bulunduğu için bilgisayarınıza erişimi olan kişilerden koruyun ve GitHub'a yüklemeyin (`.gitignore` bunu dışlar).

Kaydedilen indeksleri kaldırmak için uygulamayı kapatıp `data/indexes/` klasörünü silin. Sohbet mesajları kalıcı olarak kaydedilmez.

## Bilinen sınırlar

- Taranmış veya yalnızca görsel içeren PDF'ler için OCR yoktur; seçilebilir metin gerekir.
- Boş metin içeren PDF'ler indekslenmez; OCR gerektiren dosyalar için uyarı gösterilir.
- Büyük dosyalar veya çok sayıda PDF daha fazla RAM ve işlem süresi gerektirir.
- Tamamlanan PDF'ler tek tek kaydedilir. Bir dosyada işlem kesilirse daha önce kaydedilenler korunur; aynı dosyalar tekrar seçildiğinde kayıtlı olanlar atlanır.
- Embedding modeli değişirse o model için ayrı indeks oluşturulur. **Sohbeti Temizle** yalnızca mesajları temizler.
- Yanıt kalitesi metin çıkarma, arama sonuçları ve seçilen modelin kapasitesine bağlıdır.

## Sorun giderme

- **Ollama bağlantı hatası:** Ollama'nın çalıştığını ve yerel adrese erişilebildiğini kontrol edin.
- **Model bulunamadı:** Seçilen sohbet modelini ve embedding modelini `ollama pull` ile indirin; `ollama list` ile kurulu modelleri görün.
- **PDF'den metin gelmiyor:** Dosyada seçilebilir metin olup olmadığını kontrol edin. Görsel PDF'ler için önce OCR gerekir.
