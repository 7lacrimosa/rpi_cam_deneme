# rpi_cam_deneme

Raspberry Pi 4 ve Raspberry Pi AI Camera (Sony IMX500) ile yapılan denemeler.

AI Camera'da sinir ağı modeli kameranın kendi içinde çalışır. Pi'ye görüntüyle birlikte modelin çıktısı gelir. Bu yüzden Pi 4'te bile işlemciyi yormadan gerçek zamanlı tespit yapılabilir.

## İçerik

| Dosya | Açıklama |
|---|---|
| `detect.py` | Hazır MobileNet SSD modeliyle nesne tespiti. Kutuları önizlemeye çizer ya da sonuçları terminale yazar. |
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
