# Tasarım: Tanımadığı nesneleri bulup Claude'a soran ve öğrenen kamera

Tarih: 2026-12-10
Donanım: Raspberry Pi 4 + Raspberry Pi AI Camera (Sony IMX500)
Mevcut durum: `detect.py`, IMX500'de hazır MobileNet SSD (COCO) ile nesne tespiti yapıyor ve Pi'de çalıştığı doğrulandı.

## 1. Amaç ve neden

Kamera, hareket eden başka bir cihazın (robot ya da araç gibi) üstünde duracak. Etrafında gördüğü **her** nesneyi kutu içinde göstermeli:

- **Tanıdığı nesneler** IMX500'deki model tarafından bulunur ve adıyla gösterilir.
- **Tanımadığı nesneler** de bulunur. Cihaz bunları Claude'a sorarak ne olduklarını öğrenir.
- Öğrendiklerini **hatırlar**. Aynı nesneyi tekrar gördüğünde sormadan tanır.

Öncelik sırası (kullanıcının kararı):

1. Aynı nesneyi tekrar tanımak (örnek: "bu, dün gördüğüm kırmızı termos")
2. Aynı türden yeni nesneleri tanımak (örnek: "bu farklı bir termos")

İkincisi istenen bir şey, ama bu aşamada sadece kısmen karşılanacak (bkz. 4.6).

## 2. Hedefler, kapsam dışı olanlar, kaçınılacaklar

**Hedefler**

- Tanınan ve tanınmayan nesnelerin hepsi kutu içinde, renkleri farklı olarak görünür.
- Bilinmeyen kararlı bir nesne için Claude'a **bir kez** sorulur. Cevap hem ekranda etiket olur hem de hafızaya yazılır.
- Hafıza diskte kalır. Cihaz yeniden başlasa da öğrendikleri kaybolmaz.
- Masaüstünde önizleme modunda ya da SSH üzerinden `--headless` modda çalışır.

**Kapsam dışı (sonraki aşamalar)**

- Modeli yeniden eğitmek (gerçek tür öğrenmesi)
- IMX500'e sınıf ayırt etmeyen "her şeyi kutulayan" bir model yüklemek (2. bölümdeki C yolu)
- Cihazın hareketini kontrol etmek
- Web arayüzü
- Claude'un yanlış cevaplarını kullanıcının elle düzeltmesi

**Kaçınılacaklar** (teknik olarak çalışsa bile bunlar olursa başarısızlık sayılır)

- Claude'un cevabı beklenirken görüntünün donması
- Aynı nesnenin tekrar tekrar sorulması ya da faturanın kontrolsüz büyümesi
- Hafızanın "nesne olmayan" gürültü kutularıyla dolması
- API anahtarının repoya girmesi

## 3. Kısıtlar

- **Kamera hareket ediyor.** Arka plan çıkarma ya da hareket algılamaya dayalı bir yöntem kullanılamaz.
- **IMX500 aynı anda tek model çalıştırır.** Şu anki model COCO SSD.
- **Pi 4'ün işlemcisi sınırlı.** İşlemcide yapılan her şey (aday bulma, parmak izi çıkarma) düşük çözünürlükte ve seyrek yapılmalı.
- **Claude'un cevabı birkaç saniye sürer, internet gerektirir ve ücretlidir.**

## 4. Yaklaşımlar

| Yol | Özeti | Artısı | Eksisi |
|---|---|---|---|
| **A. İşlemcide klasik görüntü işleme (SEÇİLDİ)** | OpenCV ile kenar ve kontur çıkarılır, IMX500 kutularıyla çakışmayan bölgeler "bilinmeyen aday" kabul edilir | Ücretsiz, internetsiz, hemen başlanabilir | Kalabalık ya da desenli arka planlarda gürültü üretir, ayar gerektirir |
| B. Bulma işini de Claude yapar | Ara ara bütün kare Claude'a gönderilip nesneler ve konumları istenir | Gerçekten her şeyi bulur | Yavaş ve ücretli, kutular yaklaşık olur, sürekli Claude'a bağımlı kalınır ve bu "öğrenme" hedefiyle çelişir |
| C. Kamerada sınıf ayırt etmeyen model | IMX500'e "burada bir nesne var" diyen bir model eğitilip yüklenir | En temiz ve hızlı sonuç | Önce model eğitimi ve dönüştürme gerekir, bu büyük bir iş |

Kullanıcı **A**'yı seçti. Mimari, "aday bulma" parçası değiştirilebilecek şekilde kurulacak. A yetersiz kalırsa sadece o parça C ile değiştirilir.

## 5. Tasarım

### 5.1 Kare akışı

```
IMX500 (COCO) tespitleri ─┐
                          ├─► birleştir ─► takipçi ─► (kararlı & bilinmeyen) ─► parmak izi ─► hafıza?
CPU aday bulucu ──────────┘                                                        │ evet: etiketi göster
                                                                                   │ hayır: Claude kuyruğu (arka plan)
                                                                     cevap ─► hafızaya yaz ─► etiketi göster
```

Ana döngü hiçbir zaman Claude'u beklemez. Soru sorma işi ayrı bir iş parçacığında yürür.

### 5.2 Bilinmeyen aday bulucu (A)

- Ana görüntü küçültülür (yaklaşık 320 piksel genişlik) ve gri tona çevrilir.
- Sırasıyla bulanıklaştırma, Canny kenar bulma, morfolojik kapama/genişletme ve dış kontur bulma uygulanır. Her konturun sınırlayıcı kutusu alınır.
- Şu filtreler uygulanır:
  - Alan, karenin yaklaşık %0,5'i ile %40'ı arasında olmalı
  - Aşırı ince ya da uzun kutular atılır
  - Birbiriyle çok çakışan kutular birleştirilir
- IMX500 kutularından biriyle belirgin biçimde çakışan ya da onun içinde kalan aday atılır. O nesne zaten tanınıyor.
- Bu modül tek bir arayüz sunar: `kare → kutu listesi`. C yoluna geçilirse bu arayüz korunur.
- Eşikler ayar dosyasından okunur ve Pi'de gerçek ortamda ayarlanır.

### 5.3 Takipçi

- IoU tabanlı basit bir takipçi kullanılır. Tanınan ve aday kutuların hepsini takip eder, her birine bir takip numarası verir.
- Bir aday, birkaç kare boyunca (varsayılan 5) görünmeden "kararlı" sayılmaz. Bu, tek karelik gürültüyü eler.
- Birkaç kare boyunca (varsayılan 10) görünmeyen takip silinir.
- Her takip numarası için karar **bir kez** verilir. Takip kaybolup yeniden bulunursa karar tekrar verilir, ama bu sefer hafızadan hızlıca karşılanır.

### 5.4 Parmak izi (gömme vektörü)

- Pi'nin işlemcisinde ONNX Runtime ile ImageNet üzerinde önceden eğitilmiş küçük bir CNN çalıştırılır (MobileNet ailesi). Sınıflandırıcıdan önceki havuzlanmış özellik vektörü L2 ile normalize edilir.
- Şart: Pi 4'te kırpım başına 100 ms'yi geçmemeli ve internetsiz çalışmalı. Hangi modelin seçileceği ve nereden alınacağı uygulayıcıya bırakıldı (bkz. 6).
- Kırpım, nesnenin kutusuna her yönde %15 pay eklenerek yapılır.

### 5.5 Hafıza

- Konum: `data/memory/` (`.gitignore`'da). İçinde SQLite dosyası ve küçük resimler tutulur.
- **Nesneler** tablosu: id, ad, tür, `is_object`, ilk ve son görülme zamanı, görülme sayısı.
- **Parmak izleri** tablosu: nesne id'si, vektör, eklenme zamanı. Nesne başına en fazla 20 parmak izi tutulur.
- **Eşleştirme:** Kosinüs benzerliğiyle, en benzer parmak izi bulunur.
  - Benzerlik ≥ `T_ayni` (başlangıç değeri 0,85): Aynı nesne. Hafızadaki etiket gösterilir, Claude'a sorulmaz.
    - Benzerlik `T_ayni` ile 0,95 arasındaysa yeni parmak izi o nesneye **eklenir**. Böylece nesne farklı açılardan da öğrenilir.
  - Benzerlik `T_tur` ile `T_ayni` arasında (başlangıç değeri 0,70): "Muhtemelen X?" diye gösterilir ve Claude'a sorulur. Cevap yeni bir nesne kaydı olarak eklenir.
  - Benzerlik `T_tur`'un altında: Claude'a sorulur.
- **Nesne olmayanlar:** Claude "bu bir nesne değil" derse (`is_object=false`), kayıt yine hafızaya yazılır. Benzer görüntüler bir daha sorulmaz ve ekranda gösterilmez. Bu, A'nın ürettiği gürültünün hafızayı ve faturayı şişirmesini engeller.
- Eşikler ayar dosyasında tutulur ve Pi'de ayarlanır.

### 5.6 Claude'a sorma

- Resmi `anthropic` Python SDK'sı kullanılır. Kimlik bilgisi Pi'de `ANTHROPIC_API_KEY` ortam değişkeninden ya da `ant auth login` ile okunur. Koda ya da repoya yazılmaz.
- **Model:** Varsayılan `claude-haiku-5-5` (kullanıcının kararı, maliyet için), `output_config.effort="low"`. Model adı ayar dosyasından değiştirilebilir (örneğin `claude-opus-5-5`).
- `stop_reason == "refusal"` durumu ele alınacak (nesne "?" kalır). Haiku 5.5'te sunucu tarafı fallback yoktur. Model Opus ya da Sonnet ailesine çevrilirse istek `betas=["server-side-fallback-2026-07-01"]`, `fallbacks="default"` ile gönderilir.
- **Gönderilen içerik:** Kırpılmış görüntü (en uzun kenarı 512 pikseli geçmeyen JPEG, base64) ve kısa bir Türkçe talimat.
- **Yapılandırılmış çıktı** (`output_config.format`, JSON şeması):
  - `is_object` (bool)
  - `ad` (kısa Türkçe ad, örnek: "kırmızı termos")
  - `tur` (genel tür, örnek: "termos")
  - `aciklama` (bir cümle)
  - `guven` (`dusuk` / `orta` / `yuksek`)
- **Kuyruk:** Tek bir arka plan iş parçacığı kullanılır. Kuyrukta en fazla 5 iş tutulur, dolarsa en eski iş atılır. İki istek arasında en az 2 saniye beklenir. Günlük üst sınır varsayılan olarak 200 sorudur, sayaç diskte tutulur ve sınıra ulaşılınca soru sorulmaz.
- **Hata durumu:** İnternet yoksa ya da API hatası olursa nesne "?" olarak kalır. Daha sonra artan bekleme süreleriyle yeniden denenir. Görüntü akışı etkilenmez.

### 5.7 Görüntü ve kayıt

- Kutu renkleri:
  - **Yeşil:** IMX500 tanıdı (COCO etiketi)
  - **Mavi:** Hafızadan tanındı
  - **Turuncu "?":** Bilinmeyen ya da soruluyor ("soruluyor…" etiketiyle)
  - Nesne değil: gösterilmez
- `--headless` modda saniyede bir özet satırı yazılır. Önemli olaylar ayrıca yazılır, örneğin `YENİ ÖĞRENİLDİ: kırmızı termos (termos)` ve `HAFIZADAN: kırmızı termos`.

### 5.8 Kod yapısı

```
rpicam/
  camera.py      IMX500 + Picamera2 kurulumu, COCO tespitleri (detect.py'deki mantık)
  proposals.py   Bilinmeyen aday bulucu (A), değiştirilebilir arayüz
  tracker.py     IoU takipçisi
  embedder.py    ONNX parmak izi
  memory.py      SQLite hafıza + eşleştirme
  oracle.py      Claude istemcisi, kuyruk, hız ve günlük sınır
  config.py      Varsayılanlar + ayar dosyası okuma
explore.py       Ana uygulama (önizleme / --headless)
config.example.toml
tests/           Pi'siz çalışan birim testleri
```

`detect.py` olduğu gibi kalır.

### 5.9 Test

- **Windows'ta, Pi olmadan çalışan testler:**
  - Takipçi
  - Hafıza ve eşleştirme eşikleri
  - Aday bulucu (örnek görüntülerle)
  - Oracle (sahte Claude istemcisiyle, kuyruk, hız sınırı ve günlük sınır dahil)
  - Karar mantığı
- **Pi'de elle yapılacak testler:**
  - Saniyedeki kare sayısı ölçülür
  - Bilinen bir nesne tanıtılır, cihaz başka yöne çevrilip geri getirilir ve nesnenin Claude'a sorulmadan hafızadan tanındığı doğrulanır

## 6. Uygulayıcıya bırakılanlar

- Parmak izi modelinin seçimi, nereden alınacağı ve Pi'ye nasıl kurulacağı (şart: 100 ms/kırpım, internetsiz çalışma)
- OpenCV aday bulucunun tam parametreleri ve birleştirme yöntemi
- Ana ve küçük akış çözünürlükleri, aday bulucunun her karede mi yoksa her N karede mi çalışacağı
- Claude'a gönderilen talimatın tam metni
- Ayar dosyası biçimi (TOML önerilir)

## 7. Benim verdiğim kararlar (kullanıcı kontrol etmeli)

- **Claude modeli (kullanıcı seçti):** `claude-haiku-5-5`, düşük effort. Tahmini maliyet soru başına ~0,03 sent, günlük 200 soru sınırında en fazla ~0,06 $/gün. Zor nesnelerde yetersiz kalırsa ayar dosyasından `claude-opus-5-5`'e geçilebilir (~1 sent/soru). API ücreti Pro aboneliğine dahil değildir, Anthropic Console hesabından ödenir.
- **Günlük soru sınırı:** 200
- **Claude'a yalnızca kırpılmış parça gönderilir,** bütün kare gönderilmez. Bu maliyeti düşük tutar, ama bağlam azaldığı için bazı nesnelerin tanınması zorlaşabilir.
- **"Nesne değil" cevapları da hafızaya yazılır** ve gürültü filtresi olarak kullanılır.
- **Hafıza dosyaları Pi'de `data/` altında tutulur** ve git'e girmez.
- **IMX500'ün tanıdığı (COCO) nesneler hafızaya alınmaz.** Bu aşamada yalnızca genel adlarıyla gösterilirler (örneğin "cup"). Nesne bazında hatırlama yalnızca bilinmeyen nesneler için yapılır.
- **Python ortamı:** Pi'de `python3 -m venv --system-site-packages` ile sanal ortam kurulur. Böylece apt'tan gelen `picamera2` ve OpenCV kullanılabilir, `onnxruntime` ve `anthropic` ise pip ile kurulur.
