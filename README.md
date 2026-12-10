# rpi_cam_deneme

Raspberry Pi 4 ve Raspberry Pi AI Camera (Sony IMX500) ile yapılan denemeler.

AI Camera'da sinir ağı modeli kameranın kendi içinde çalışır. Pi'ye görüntüyle birlikte modelin çıktısı gelir. Bu yüzden Pi 4'te bile işlemciyi yormadan gerçek zamanlı tespit yapılabilir.

## İçerik

| Dosya | Açıklama |
|---|---|
| `detect.py` | Hazır MobileNet SSD modeliyle nesne tespiti. Kutuları önizlemeye çizer ya da sonuçları terminale yazar. |
| `explore.py` | Tanıdığı ve tanımadığı tüm nesneleri kutular; tanımadıklarını Claude'a sorup öğrenir (aşağıya bakın). |
| `rpicam/` | `explore.py`'nin parçaları: kamera, aday bulucu, takipçi, parmak izi, hafıza, Claude istemcisi. |
| `config.example.toml` | Tüm ayarlar ve varsayılan değerleri. |
| `tools/prepare_embedder.py` | Parmak izi modelini indirip hazırlar (bir kez). |
| `assets/coco_labels.txt` | COCO sınıf etiketleri (`-` satırları modelde kullanılmayan sınıf numaraları; sıra önemli, silmeyin). |

## Pi'de kurulum

Raspberry Pi OS **Bookworm 64-bit** gerekir.

1. Sistemi güncelle:

   ```bash
   sudo apt update && sudo apt full-upgrade -y
   ```

2. IMX500 firmware'ini ve hazır modelleri kur (modeller `/usr/share/imx500-models/` altına gelir):

   ```bash
   sudo apt install -y imx500-all
   ```

3. Python bağımlılıkları (picamera2 Raspberry Pi OS'ta hazır gelir):

   ```bash
   sudo apt install -y python3-opencv python3-munkres
   ```

4. Yeniden başlat:

   ```bash
   sudo reboot
   ```

5. Kamerayı kontrol et. Listede `imx500` görünmeli:

   ```bash
   rpicam-hello --list-cameras
   ```

6. Python'a geçmeden önce resmi araçla bir tespit denemesi yap (masaüstü gerekir):

   ```bash
   rpicam-hello -t 0s --post-process-file /usr/share/rpi-camera-assets/imx500_mobilenet_ssd.json --viewfinder-width 1920 --viewfinder-height 1080 --framerate 30
   ```

> İlk çalıştırmada model kameraya yüklenir, bu birkaç dakika sürebilir. Sonraki açılışlarda önbellekten hızlı gelir.

## Projeyi Pi'ye alma

```bash
git clone https://github.com/7lacrimosa/rpi_cam_deneme.git
cd rpi_cam_deneme
```

Güncellemeler için: `git pull`

## Çalıştırma

Masaüstünde (monitör ya da VNC), önizleme penceresiyle:

```bash
python3 detect.py
```

SSH üzerinden, pencere olmadan (tespitler saniyede bir terminale yazılır):

```bash
python3 detect.py --headless
```

Seçenekler:

| Seçenek | Varsayılan | Açıklama |
|---|---|---|
| `--model` | `imx500_network_ssd_mobilenetv2_fpnlite_320x320_pp.rpk` | Kullanılacak `.rpk` modeli |
| `--labels` | `assets/coco_labels.txt` | Etiket dosyası (model kendi etiketlerini içermiyorsa) |
| `--threshold` | `0.55` | Bu skorun altındaki tespitler gösterilmez |
| `--headless` | kapalı | Önizleme açmaz, sonuçları terminale yazar |

Diğer hazır modelleri görmek için:

```bash
ls /usr/share/imx500-models/
```

## Sorun giderme

- **`IMX500: Requested camera dev-node not found`**: Kamera algılanmamış. Şerit kablonun yönünü kontrol edin, `rpicam-hello --list-cameras` ile bakın, `imx500-all` kurulduktan sonra yeniden başlattığınızdan emin olun.
- **Önizleme penceresi açılmıyor (SSH)**: `--headless` kullanın ya da VNC üzerinden çalıştırın.
- **`No module named cv2`**: `sudo apt install python3-opencv`

## Bilinmeyen nesneleri öğrenme (`explore.py`)

Cihaz etrafındaki her nesneyi kutu içinde gösterir:

| Kutu rengi | Anlamı |
|---|---|
| Yeşil | Kameradaki model tanıdı (COCO etiketi, İngilizce) |
| Mavi | Hafızadan tanındı (daha önce Claude'a sorulmuş) |
| Turuncu | Bilinmeyen nesne: `soruluyor…`, `muhtemelen X? soruluyor…` ya da `?` (soru bekliyor / hata) |

Tanınmayan bir nesne birkaç kare boyunca kararlı göründüğünde cihaz önce kendi hafızasına bakar. Bulamazsa nesnenin kırpılmış görüntüsünü arka planda Claude'a sorar, cevabı hafızaya yazar ve bir daha sormaz. Claude "bu bir nesne değil" derse (gölge, duvar dokusu vb.) o da hatırlanır ve bir daha gösterilmez.

Tasarım: [docs/superpowers/specs/2026-12-10-bilinmeyen-nesne-ogrenme-design.md](docs/superpowers/specs/2026-12-10-bilinmeyen-nesne-ogrenme-design.md)

### Kurulum (Pi'de, bir kez)

Yukarıdaki temel kurulum yapılmış olmalı (`detect.py` çalışıyor olmalı). Ardından repo klasöründe:

```bash
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -r requirements-pi.txt
.venv/bin/python tools/prepare_embedder.py
```

`--system-site-packages` sayesinde apt'tan gelen `picamera2` ve OpenCV sanal ortamda da kullanılabilir.

### Claude erişimi

Claude'a soru sormak bir Anthropic API hesabı gerektirir. **Ücreti Claude Pro aboneliğine dahil değildir**; Anthropic Console hesabından kullandıkça ödenir. Pi'de:

```bash
ant auth login   # ya da ANTHROPIC_API_KEY ortam değişkenini ayarlayın
```

Varsayılan model `claude-haiku-5-5`: soru başına yaklaşık 0,03 sent. Günde en fazla 200 soru sorulur (`config.toml` içinde `oracle.daily_limit`). Hafıza doldukça soru sayısı düşer, çünkü öğrenilen nesneler bir daha sorulmaz. İnternet ya da kimlik bilgisi yoksa uygulama çalışmaya devam eder; bilinmeyen nesneler `?` olarak kalır ve artan aralıklarla yeniden denenir.

### Çalıştırma

```bash
.venv/bin/python explore.py              # önizleme penceresiyle
.venv/bin/python explore.py --headless   # SSH: olaylar terminale yazılır
```

Headless modda şu satırları görürsünüz:

```
[14:02:11]  9.8 kare/sn | 2 nesne: cup, soruluyor…
[14:02:13] YENİ ÖĞRENİLDİ: kırmızı termos (termos)
[14:05:40] HAFIZADAN: kırmızı termos
```

Ayarları değiştirmek için `cp config.example.toml config.toml` yapıp istediğiniz satırları açın. Model değiştirmek için: `--model claude-opus-5-5` (daha iyi isimler, soru başına ~1 sent).

Hafıza `data/memory/` klasöründe durur (veritabanı + küçük resimler). Sıfırlamak için uygulama kapalıyken bu klasörü silin.

### Testler

Kamera gerektirmeyen birim testleri herhangi bir bilgisayarda çalışır:

```bash
pip install -r requirements-dev.txt
python -m pytest
```
