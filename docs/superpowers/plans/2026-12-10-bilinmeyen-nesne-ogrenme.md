# Bilinmeyen Nesne Bulma ve Öğrenme: Uygulama Planı

> **Ajanlar için:** Bu plan görev görev uygulanmalı. GEREKLİ ALT BECERİ: `superpowers:subagent-driven-development` (önerilen) ya da `superpowers:executing-plans`. Adımlar `- [ ]` onay kutularıyla takip edilir.

**Amaç:** IMX500'ün tanıdığı nesnelere ek olarak, tanımadığı nesneleri de işlemcide bulup kutulamak. Bu nesneleri Claude'a sorup cevapları diskteki bir hafızada saklamak, böylece aynı nesne bir daha görüldüğünde sormadan tanımak.

**Mimari:**
- IMX500 tanıdığı (COCO) nesneleri tespit eder.
- İşlemcide OpenCV tabanlı bir aday bulucu bilinmeyen nesne adaylarını çıkarır.
- Her iki kaynaktan gelen kutular ortak bir IoU takipçisinden geçer.
- Kararlı bilinmeyen takipler için ONNX ile bir parmak izi (gömme vektörü) hesaplanır ve SQLite hafızasında aranır.
- Hafızada bulunamayanlar, arka planda çalışan bir iş parçacığı üzerinden Claude'a sorulur.
- Karar mantığı (`Pipeline`) donanımdan bağımsızdır, bu yüzden Windows'ta test edilebilir.

**Teknoloji:** Python 3.11 (Pi OS Bookworm), picamera2, OpenCV, NumPy, onnxruntime, sqlite3, `anthropic` SDK, pytest

**Tasarım belgesi:** `docs/superpowers/specs/2026-12-10-bilinmeyen-nesne-ogrenme-design.md`

## Genel Kısıtlar

- **Kutu biçimi:** Her yerde `(x, y, w, h)`, ana görüntü pikseli cinsinden, `int`.
- **Görüntü biçimi:** Ana akış `RGB888`, 640×480. NumPy dizisi BGR sırasındadır ve OpenCV'ye doğrudan verilir.
- **Kararlılık:** `min_hits = 5`, `max_missed = 10`, takipçi IoU eşiği `0.3`.
- **Aday alanı:** Karenin `%0.5` ile `%40`'ı arası. Aday bulucu yaklaşık 320 piksel genişliğe küçültülmüş görüntüde çalışır.
- **Kırpma:** Kutuya her yönde `%15` pay eklenir. Claude'a giden JPEG'in en uzun kenarı en fazla `512` pikseldir.
- **Hafıza eşikleri:**
  - `T_ayni = 0.85`, `T_tur = 0.70`
  - Benzerlik `T_ayni` ile `0.95` arasındaysa yeni görünüm eklenir
  - Nesne başına en fazla `20` görünüm tutulur
- **Claude:**
  - Model `claude-haiku-5-5`, `output_config.effort = "low"`
  - Fallback yalnızca model `claude-opus-` ya da `claude-sonnet-` ile başlıyorsa gönderilir: `betas=["server-side-fallback-2026-07-01"]`, `fallbacks="default"`
  - Çıktı alanları: `is_object`, `ad`, `tur`, `aciklama`, `guven ∈ {dusuk, orta, yuksek}`
- **Sorma kuyruğu:** En fazla `5` iş (dolarsa en eski atılır), istekler arası en az `2` saniye, günde en fazla `200` soru (sayaç diskte tutulur).
- **Kimlik bilgisi:** Yalnızca `ANTHROPIC_API_KEY` ortam değişkeninden ya da `ant auth login` ile alınır. Koda ve repoya asla yazılmaz.
- **Git'e girmeyecekler:** `data/` ve `models/*.onnx`
- **Yerelde test:** Testler `picamera2`, `onnxruntime` ya da `anthropic` olmadan Windows'ta çalışmalı. Bu paketler yalnızca kullanıldıkları yerde (fonksiyon içinde) import edilir.

## İnceleme Odağı

1. **İnternet yok ya da kimlik bilgisi yok:** Uygulama çökmemeli. Kutular "?" olarak kalmalı ve artan bekleme süreleriyle yeniden denenmeli. (Görev 6 ve 7 testleri)
2. **Gece yarısı geçişi:** Günlük sayaç tarih değişince sıfırlanmalı. Sınır dolduğunda yeni soru kabul edilmemeli. (Görev 6)
3. **Cevap gelmeden takip kaybolursa:** Cevap yine hafızaya yazılmalı, uygulama çökmemeli. (Görev 7)
4. **Kare kenarındaki kutular:** Pay eklenmiş kırpım görüntü sınırlarına kırpılmalı. Boş kırpım üretilmemeli. (Görev 2)
5. **Yeniden başlatma:** Hafıza ve günlük sayaç diskten geri gelmeli. İlk çalıştırmada klasör ve veritabanı otomatik oluşturulmalı. (Görev 4 ve 6)

---

### Task 1 (Görev 1): Proje iskeleti ve ayarlar

**Dosyalar:**
- Oluştur: `rpicam/__init__.py`, `rpicam/config.py`, `config.example.toml`, `requirements-dev.txt`, `tests/conftest.py`, `tests/test_config.py`
- Değiştir: `.gitignore` (dosyaya `data/` ve `models/*.onnx` eklenecek)

**Arayüzler:**
- Üretir:
  - `@dataclass` sınıfları: `ProposalConfig`, `TrackerConfig`, `MemoryConfig`, `OracleConfig`, `CameraConfig`, `Config`. Alanlar ve varsayılan değerler aşağıdaki testte verilmiştir.
  - `load_config(path: Path | None) -> Config`: Dosya yoksa ya da `None` verilirse varsayılanları döndürür. TOML'daki bölüm adları alan adlarıyla aynıdır (`[proposal]`, `[tracker]` vb.). Okuma `tomllib` ile yapılır.

- [ ] **Adım 1: `requirements-dev.txt` dosyasını yaz** (`pytest`, `numpy`, `opencv-python-headless`) ve `python -m pip install -r requirements-dev.txt` ile kur.
- [ ] **Adım 2: Başarısız olacak testi yaz**

```python
def test_defaults_match_spec():
    c = load_config(None)
    assert (c.tracker.iou_threshold, c.tracker.min_hits, c.tracker.max_missed) == (0.3, 5, 10)
    assert (c.proposal.min_area_frac, c.proposal.max_area_frac, c.proposal.work_width) == (0.005, 0.40, 320)
    assert (c.memory.t_same, c.memory.t_type, c.memory.add_view_below, c.memory.max_views) == (0.85, 0.70, 0.95, 20)
    assert c.memory.db_path == Path("data/memory/memory.sqlite")
    assert (c.oracle.model, c.oracle.effort) == ("claude-haiku-5-5", "low")
    assert (c.oracle.max_queue, c.oracle.min_interval_s, c.oracle.daily_limit) == (5, 2.0, 200)
    assert (c.oracle.crop_pad_frac, c.oracle.max_side_px) == (0.15, 512)
    assert c.camera.main_size == (640, 480)

def test_toml_overrides_one_field(tmp_path):
    p = tmp_path / "c.toml"; p.write_text('[oracle]\nmodel = "claude-opus-5-5"\n')
    c = load_config(p)
    assert c.oracle.model == "claude-opus-5-5" and c.oracle.daily_limit == 200
```

- [ ] **Adım 3:** `pytest tests/test_config.py -v` çalıştır. Beklenen: FAIL (import hatası).
- [ ] **Adım 4:** `rpicam/config.py` dosyasını yaz. `tests/conftest.py` repo kökünü `sys.path`'e eklesin. `config.example.toml` tüm varsayılanları yorumlu olarak listelesin.
- [ ] **Adım 5:** `pytest -v` çalıştır. Beklenen: PASS.
- [ ] **Adım 6:** Commit: `feat: add config and test scaffolding`

### Task 2 (Görev 2): Kutu yardımcıları ve takipçi

**Dosyalar:**
- Oluştur: `rpicam/geometry.py`, `rpicam/tracker.py`, `tests/test_geometry.py`, `tests/test_tracker.py`

**Arayüzler:**
- Tüketir: `TrackerConfig`
- Üretir:
  - `Box = tuple[int, int, int, int]`
  - `iou(a: Box, b: Box) -> float`
  - `containment(inner: Box, outer: Box) -> float`: `inner` alanının `outer` içinde kalan oranı
  - `crop_with_pad(frame: np.ndarray, box: Box, pad_frac: float) -> np.ndarray | None`: Yatay pay `round(w * pad_frac)`, dikey pay `round(h * pad_frac)` olarak hesaplanır, sonra görüntü sınırlarına kırpılır. Sonuç boşsa `None` döner.
  - `@dataclass Detection(box: Box, source: Literal["coco", "proposal"], label: str | None = None, score: float = 1.0)`
  - `@dataclass Track(id: int, box: Box, source: str, label: str | None, hits: int, missed: int)`, `stable` özelliği ile (`hits >= min_hits`)
  - `Tracker(cfg: TrackerConfig)`: `.update(dets: list[Detection]) -> list[Track]`. Yalnızca bu karede görülen takipleri döndürür.
  - `Tracker.removed_ids` (list[int]): Son `update` çağrısında silinen takiplerin numaraları.

- [ ] **Adım 1: Başarısız olacak testleri yaz**

```python
def test_iou_identical_and_disjoint():
    assert iou((0,0,10,10),(0,0,10,10)) == 1.0 and iou((0,0,10,10),(20,20,5,5)) == 0.0
def test_containment():
    assert containment((2,2,4,4),(0,0,10,10)) == 1.0
def test_crop_clamps_at_edges():
    f = np.zeros((100,100,3), np.uint8)
    c = crop_with_pad(f, (90,90,10,10), 0.15)
    assert c.shape[:2] == (12,12)   # pay = round(10*0.15) = 2 → 88..100 (sağ/alt sınıra kırpıldı)
def test_crop_outside_returns_none():
    assert crop_with_pad(np.zeros((10,10,3),np.uint8),(50,50,5,5),0.15) is None

def test_track_becomes_stable_after_min_hits():
    t = Tracker(TrackerConfig())
    for i in range(4): tracks = t.update([Detection((10+i,10,50,50),"proposal")])
    assert not tracks[0].stable
    tracks = t.update([Detection((14,10,50,50),"proposal")])
    assert len(tracks) == 1 and tracks[0].stable
def test_same_id_across_small_motion():
    t = Tracker(TrackerConfig()); a = t.update([Detection((10,10,50,50),"proposal")])[0].id
    assert t.update([Detection((15,12,50,50),"proposal")])[0].id == a
def test_sources_never_merge():
    t = Tracker(TrackerConfig())
    assert len(t.update([Detection((0,0,50,50),"coco","cup"), Detection((0,0,50,50),"proposal")])) == 2
def test_removed_after_max_missed():
    t = Tracker(TrackerConfig()); tid = t.update([Detection((0,0,50,50),"proposal")])[0].id
    for _ in range(10): t.update([]); assert tid not in t.removed_ids
    t.update([]); assert tid in t.removed_ids   # missed > max_missed olduğu karede silinir
```

- [ ] **Adım 2:** `pytest tests/test_geometry.py tests/test_tracker.py -v` çalıştır. Beklenen: FAIL.
- [ ] **Adım 3:** Kodu yaz. Takipçi her kaynağı kendi içinde açgözlü (greedy) IoU eşleştirmesiyle işler: en yüksek IoU'dan başlar, eşik `0.3`'tür. Eşleşmeyen tespitler yeni takip açar.
- [ ] **Adım 4:** Testleri çalıştır. Beklenen: PASS.
- [ ] **Adım 5:** Commit: `feat: add geometry helpers and IoU tracker`

### Task 3 (Görev 3): Bilinmeyen aday bulucu (A)

**Dosyalar:**
- Oluştur: `rpicam/proposals.py`, `tests/test_proposals.py`

**Arayüzler:**
- Tüketir: `ProposalConfig`, `Box`, `iou`, `containment`
- Üretir:
  - `find_candidates(frame_bgr: np.ndarray, cfg: ProposalConfig) -> list[Box]`: Kutular orijinal kare koordinatlarında döner.
  - `filter_known(cands: list[Box], known: list[Box], iou_thr: float = 0.3, contain_thr: float = 0.6) -> list[Box]`

- [ ] **Adım 1: Başarısız olacak testleri yaz** (640×480 sentetik görüntülerle)

```python
def blank(): return np.full((480,640,3), 40, np.uint8)
def test_two_objects_found():
    f = blank(); cv2.rectangle(f,(50,50),(150,170),(220,220,220),-1); cv2.circle(f,(450,300),60,(0,200,255),-1)
    boxes = find_candidates(f, ProposalConfig())
    assert len(boxes) == 2
    assert any(iou(b,(50,50,101,121)) > 0.6 for b in boxes)
def test_uniform_frame_has_none():
    assert find_candidates(blank(), ProposalConfig()) == []
def test_tiny_and_huge_rejected():
    f = blank(); cv2.rectangle(f,(10,10),(13,13),(255,255,255),-1); cv2.rectangle(f,(0,0),(639,479),(255,255,255),8)
    assert find_candidates(f, ProposalConfig()) == []
def test_filter_known_drops_overlap_and_contained():
    assert filter_known([(0,0,100,100),(300,300,50,50),(10,10,20,20)], [(0,0,100,100)]) == [(300,300,50,50)]
```

- [ ] **Adım 2:** Testleri çalıştır. Beklenen: FAIL.
- [ ] **Adım 3:** `find_candidates` fonksiyonunu yaz. Adımlar:
  1. Görüntüyü `work_width` genişliğe küçült ve gri tona çevir.
  2. `GaussianBlur 5×5` uygula.
  3. `Canny(50, 150)` ile kenarları bul.
  4. 5×5 çekirdekle `morphologyEx(CLOSE)` ve ardından `dilate` uygula.
  5. `findContours(RETR_EXTERNAL)` ile dış konturları bul ve `boundingRect` ile kutularını al.
  6. Alan oranı ve en/boy oranı filtresini uygula (en/boy oranı `1:6` ile `6:1` arasında olmalı).
  7. IoU değeri `0.5`'ten büyük olan kutuları birleştir.
  8. Kutuları orijinal ölçeğe geri çevir.

  Parametreler `ProposalConfig` sınıfına eklenir.
- [ ] **Adım 4:** Testleri çalıştır. Beklenen: PASS.
- [ ] **Adım 5:** Commit: `feat: add CPU unknown-object proposal finder`

### Task 4 (Görev 4): Hafıza (SQLite)

**Dosyalar:**
- Oluştur: `rpicam/memory.py`, `tests/test_memory.py`

**Arayüzler:**
- Tüketir: `MemoryConfig`
- Üretir:
  - `@dataclass Match(object_id: int, name: str, category: str, is_object: bool, similarity: float)`
  - `classify(sim: float, cfg: MemoryConfig) -> Literal["same", "type", "new"]`
  - `Memory(cfg: MemoryConfig)`: Klasörü ve tabloları otomatik oluşturur.
    - `.match(vec: np.ndarray) -> Match | None`: Kosinüs benzerliğine göre en yakın görünümü döndürür. Hafıza boşsa `None`.
    - `.add_object(name, category, is_object, description, vec, thumb_jpeg: bytes | None) -> int`
    - `.add_view(object_id, vec) -> bool`: Görünüm sayısı `max_views`'e ulaşmışsa `False`.
    - `.mark_seen(object_id) -> None`: `last_seen` ve `seen_count` alanlarını günceller.
    - `.close()`
  - Vektörler `float32` BLOB olarak saklanır. Açılışta tüm vektörler bir NumPy matrisine yüklenir ve eşleştirme matris çarpımıyla yapılır.
  - Küçük resimler `data/memory/thumbs/<id>.jpg` altına yazılır.

- [ ] **Adım 1: Başarısız olacak testleri yaz**

```python
def unit(v): v = np.asarray(v, np.float32); return v/np.linalg.norm(v)
def test_empty_returns_none(tmp_path): assert mem(tmp_path).match(unit([1,0,0])) is None
def test_add_then_match_same(tmp_path):
    m = mem(tmp_path); oid = m.add_object("kırmızı termos","termos",True,"",unit([1,0,0]),None)
    r = m.match(unit([1,0.1,0])); assert r.object_id == oid and r.similarity > 0.99
def test_classify_thresholds():
    c = MemoryConfig(); assert [classify(s,c) for s in (0.9,0.85,0.75,0.70,0.5)] == ["same","same","type","type","new"]
def test_view_cap(tmp_path):
    m = mem(tmp_path, max_views=2); oid = m.add_object("a","a",True,"",unit([1,0]),None)
    assert m.add_view(oid, unit([1,0.1])) is True and m.add_view(oid, unit([1,0.2])) is False
def test_persists_across_reopen(tmp_path):
    m = mem(tmp_path); m.add_object("nesne değil","",False,"",unit([0,1]),b"\xff\xd8x"); m.close()
    r = mem(tmp_path).match(unit([0,1])); assert r.name == "nesne değil" and r.is_object is False
```

`mem(tmp_path, **kw)` test yardımcısı, `db_path=tmp_path/"m/memory.sqlite"` ile bir `Memory` nesnesi oluşturur. Klasörün henüz olmaması da test edilmiş olur.
- [ ] **Adım 2:** Testleri çalıştır. Beklenen: FAIL.
- [ ] **Adım 3:** Kodu yaz.
- [ ] **Adım 4:** Testleri çalıştır. Beklenen: PASS.
- [ ] **Adım 5:** Commit: `feat: add persistent object memory`

### Task 5 (Görev 5): Parmak izi çıkarıcı (ONNX)

**Dosyalar:**
- Oluştur: `rpicam/embedder.py`, `tools/prepare_embedder.py`, `tests/test_embedder.py`

**Arayüzler:**
- Üretir:
  - `preprocess(crop_bgr: np.ndarray) -> np.ndarray`: Şekil `(1, 3, 224, 224)`, tip `float32`, RGB sıralı, ImageNet ortalama ve standart sapmasıyla normalize edilmiş.
  - `Embedder(model_path: Path)`: `onnxruntime` fonksiyon içinde import edilir.
    - `.embed(crop_bgr) -> np.ndarray`: 1 boyutlu, L2 normalize vektör.
  - `tools/prepare_embedder.py`:
    1. ONNX Model Zoo'daki `mobilenetv2-12.onnx` modelini indirir (`https://github.com/onnx/models/raw/main/validated/vision/classification/mobilenet/model/mobilenetv2-12.onnx`).
    2. `onnx` paketiyle son `GlobalAveragePool` düğümünün çıktısını grafiğin çıktısı yapar. Sonuç 1280 boyutlu bir vektördür.
    3. Modeli `models/embedder.onnx` olarak kaydeder.

    Pi'de bir kez çalıştırılır. Düğüm adı modeli inceleyerek bulunmalı, tahmin edilmemelidir.

- [ ] **Adım 1: Başarısız olacak testleri yaz**

```python
def test_preprocess_shape_and_norm():
    x = preprocess(np.full((50,80,3), 255, np.uint8))
    assert x.shape == (1,3,224,224) and x.dtype == np.float32
    assert np.allclose(x[0,:,0,0], [(1-0.485)/0.229,(1-0.456)/0.224,(1-0.406)/0.225], atol=1e-3)

@pytest.mark.skipif(not Path("models/embedder.onnx").exists() or importlib.util.find_spec("onnxruntime") is None, reason="model yok")
def test_embed_is_unit_and_stable():
    e = Embedder(Path("models/embedder.onnx")); img = np.random.default_rng(0).integers(0,255,(120,90,3),np.uint8)
    v = e.embed(img); assert v.ndim == 1 and abs(np.linalg.norm(v)-1) < 1e-4 and np.allclose(v, e.embed(img))
```

- [ ] **Adım 2:** Testleri çalıştır. Beklenen: `preprocess` testi FAIL.
- [ ] **Adım 3:** Kodu ve hazırlık betiğini yaz.
- [ ] **Adım 4:** `pytest tests/test_embedder.py -v` çalıştır. Beklenen: ilk test PASS, ikincisi SKIP (Pi'de PASS).
- [ ] **Adım 5:** Commit: `feat: add ONNX embedder and model prep script`

### Task 6 (Görev 6): Claude'a sorma (oracle)

**Dosyalar:**
- Oluştur: `rpicam/oracle.py`, `tests/test_oracle.py`, `requirements-pi.txt` (`anthropic`, `onnxruntime`, `onnx`)

**Arayüzler:**
- Tüketir: `OracleConfig`
- Üretir:
  - `@dataclass Answer(is_object: bool, ad: str, tur: str, aciklama: str, guven: str)`
  - `ANSWER_SCHEMA: dict`: JSON şeması. Beş alan da zorunludur, `additionalProperties: False`, `guven` alanı enum'dur.
  - `parse_answer(text: str) -> Answer`: Geçersiz girdide `OracleError` fırlatır.
  - `encode_jpeg(crop_bgr, max_side_px) -> bytes`
  - `ClaudeIdentifier(cfg: OracleConfig, client=None)`: `client` verilmezse `anthropic.Anthropic()` oluşturulur (fonksiyon içinde import edilir).
    - `.identify(jpeg: bytes) -> Answer`: `client.messages.create(model=cfg.model, max_tokens=1024, output_config={"effort": cfg.effort, "format": {"type": "json_schema", "schema": ANSWER_SCHEMA}}, messages=[görüntü bloğu (base64, image/jpeg) + Türkçe talimat])` çağrısını yapar. Model `claude-opus-` ya da `claude-sonnet-` ile başlıyorsa aynı parametrelerle `client.beta.messages.create(..., betas=["server-side-fallback-2026-07-01"], fallbacks="default")` kullanılır. `stop_reason == "refusal"` ise ya da `anthropic.APIError` gelirse `OracleError` fırlatır.
  - `OracleWorker(identify: Callable[[bytes], Answer], cfg: OracleConfig, counter_path: Path, clock=time.monotonic, today=lambda: date.today().isoformat())`
    - `.submit(job_id: int, jpeg: bytes) -> bool`: Günlük sınır dolmuşsa `False` döner. Kuyruk doluysa en eski iş atılır ve yenisi kabul edilir.
    - `.run_once() -> bool`: Kuyrukta iş varsa ve `min_interval_s` ile hata sonrası bekleme süresi dolmuşsa bir iş işler. Sayacı artırıp diske yazar.
    - `.poll() -> list[tuple[int, Answer | None, str | None]]`: Biten işleri `(job_id, cevap, hata)` olarak döndürür.
    - `.start()` / `.stop()`: Arka plan iş parçacığı `run_once()`'ı döngüde çağırır, aralarda 0.1 saniye bekler.
    - Hata sonrası bekleme: Ardışık hatalarda `5, 10, 20, …` saniye, en fazla `300`. Başarılı bir istekte sıfırlanır.
  - Sayaç dosyası biçimi: `{"date": "YYYY-MM-DD", "count": n}`

- [ ] **Adım 1: Başarısız olacak testleri yaz.** Testlerde sahte saat (`clock`) ve sahte `identify` kullanılır.

```python
def test_parse_answer_ok_and_bad():
    a = parse_answer('{"is_object":true,"ad":"termos","tur":"termos","aciklama":"x","guven":"orta"}'); assert a.ad == "termos"
    with pytest.raises(OracleError): parse_answer('{"ad":1}')
def test_min_interval_respected(tmp_path):
    clk = FakeClock(); w = worker(tmp_path, clk); w.submit(1,b"a"); w.submit(2,b"b")
    assert w.run_once() and not w.run_once(); clk.t += 2.0; assert w.run_once()
def test_queue_drops_oldest(tmp_path):
    w = worker(tmp_path); [w.submit(i,b"x") for i in range(6)]; drain(w)
    assert [j for j,_,_ in w.poll()] == [1,2,3,4,5]
def test_daily_limit_and_midnight_reset(tmp_path):
    day = ["2026-12-10"]; w = worker(tmp_path, daily_limit=1, today=lambda: day[0])
    assert w.submit(1,b"x"); drain(w); assert not w.submit(2,b"x")
    day[0] = "2026-12-11"; assert w.submit(3,b"x")
def test_counter_persists(tmp_path):
    w = worker(tmp_path, daily_limit=1); w.submit(1,b"x"); drain(w)
    assert not worker(tmp_path, daily_limit=1).submit(2,b"x")
def test_error_reported_and_backoff(tmp_path):
    clk = FakeClock(); w = worker(tmp_path, clk, identify=raising(OracleError("ağ yok")))
    w.submit(1,b"x"); w.run_once(); assert w.poll()[0][2] == "ağ yok"
    w.submit(2,b"x"); clk.t += 2.0; assert not w.run_once(); clk.t += 5.0; assert w.run_once()
def test_identifier_handles_refusal():
    with pytest.raises(OracleError): ClaudeIdentifier(OracleConfig(), client=fake_client(stop_reason="refusal")).identify(b"j")
def test_identifier_sends_expected_request():
    fc = fake_client(text='{"is_object":false,"ad":"","tur":"","aciklama":"","guven":"dusuk"}')
    a = ClaudeIdentifier(OracleConfig(), client=fc).identify(b"j")
    kw = fc.last_kwargs; assert a.is_object is False and kw["model"] == "claude-haiku-5-5" and "fallbacks" not in kw
    assert kw["output_config"]["effort"] == "low" and kw["messages"][0]["content"][0]["type"] == "image"
def test_identifier_uses_fallback_for_opus():
    fc = fake_client(text='{"is_object":true,"ad":"a","tur":"a","aciklama":"","guven":"orta"}')
    ClaudeIdentifier(OracleConfig(model="claude-opus-5-5"), client=fc).identify(b"j")
    assert fc.last_kwargs["fallbacks"] == "default" and fc.last_endpoint == "beta"
```

`FakeClock`, `worker(...)`, `drain(w)` (iş kalmayana kadar saati ilerletip `run_once` çağırır), `raising(...)` ve `fake_client(...)` (`.messages.create(**kw)` ve `.beta.messages.create(**kw)` çağrılarını `last_kwargs` ve `last_endpoint` (`"messages"` / `"beta"`) olarak kaydedip `stop_reason` ve `content=[text bloğu]` içeren bir nesne döndürür) test dosyasında yazılacak yardımcılardır.
- [ ] **Adım 2:** Testleri çalıştır. Beklenen: FAIL.
- [ ] **Adım 3:** Kodu yaz. `ClaudeIdentifier`, `anthropic.APIError`'ı yalnızca `anthropic` paketi kuruluysa yakalar (import fonksiyon içinde yapılır). Claude'a giden talimat Türkçe olmalı. Talimat "yalnızca görüntüdeki ana nesneyi adlandır; nesne değilse (duvar dokusu, gölge, boşluk) is_object=false" demeli.
- [ ] **Adım 4:** Testleri çalıştır. Beklenen: PASS.
- [ ] **Adım 5:** Commit: `feat: add Claude identifier and rate-limited worker`

### Task 7 (Görev 7): Karar mantığı (Pipeline)

**Dosyalar:**
- Oluştur: `rpicam/pipeline.py`, `tests/test_pipeline.py`

**Arayüzler:**
- Tüketir: Görev 2–6'daki her şey. `embed`, `memory` ve `oracle` dışarıdan verilir (testlerde sahteleri kullanılır).
- Üretir:
  - `@dataclass Shown(box: Box, text: str, kind: Literal["coco", "memory", "pending"])`
  - `Pipeline(cfg: Config, embed: Callable[[np.ndarray], np.ndarray], memory: Memory, oracle: OracleWorker, clock=time.monotonic)`
    - `.process(frame_bgr: np.ndarray, coco: list[Detection]) -> tuple[list[Shown], list[str]]`: İkinci değer olay satırlarıdır.
  - Takip başına durumlar: `waiting`, `asking`, `known`, `hidden`, `retry`.
  - Akış:
    1. `find_candidates` → `filter_known(coco kutuları)` → `Tracker.update(coco + adaylar)`
    2. COCO takipleri her zaman `kind="coco"` olarak, `text=label` ile gösterilir.
    3. Bilinmeyen takip ancak `stable` olduktan sonra gösterilir. Durumu yoksa: kırp, `embed`, `memory.match`, `classify`:
       - `same`: `mark_seen` çağrılır. Benzerlik `0.95`'in altındaysa `add_view` çağrılır. `is_object` doğruysa `known` (text = ad), değilse `hidden`. Olay: `HAFIZADAN: <ad>`
       - `type`: Tahmin `muhtemelen <tur>?` olarak tutulur, ardından sorulur.
       - `new`: Sorulur.
    4. **Sorma:** `oracle.submit(job_id, encode_jpeg(...))` çağrılır.
       - Kabul edilirse durum `asking` olur, text = `soruluyor…` ya da `<tahmin> soruluyor…`.
       - Kabul edilmezse durum `retry` olur, 5 saniye sonra tekrar denenir, text = `?`.
       - `job_id → (track_id, vec, thumb)` eşlemesi tutulur.
    5. **Her karede `oracle.poll()`:**
       - Cevap gelirse `memory.add_object(...)` her durumda çağrılır (takip silinmiş olsa bile). Olay: `YENİ ÖĞRENİLDİ: <ad> (<tur>)` ya da `NESNE DEĞİL`. Takip hâlâ varsa `known` ya da `hidden` olur.
       - Hata gelirse durum `retry` olur. Bekleme süresi `5·2^n` saniye, en fazla `300`. Olay: `HATA: <mesaj>`.
    6. `known` ve `memory` durumundaki takipler `kind="memory"`, `waiting`/`asking`/`retry` durumundakiler `kind="pending"` olarak gösterilir. `hidden` olanlar gösterilmez. `Tracker.removed_ids` içindeki takiplerin durumları silinir.

- [ ] **Adım 1: Başarısız olacak testleri yaz.** Sentetik kare olarak Görev 3'teki dikdörtgenli görüntü kullanılır. `FakeOracle` `submit` çağrılarını kaydeder ve `poll` için sonuç kuyruğu tutar. `embed` sabit bir birim vektör döndürür. Hafıza gerçek `Memory` (tmp_path) olur.

```python
def test_coco_shown_immediately(): ...      # tek karede coco Detection → Shown(kind="coco", text="cup")
def test_unknown_hidden_until_stable(): ... # ilk 4 karede proposal Shown yok, 5.de kind="pending"
def test_new_object_asked_once(): ...       # 10 kare boyunca submit sayısı == 1, text "soruluyor…"
def test_answer_learned_then_recognized_without_asking():
    ...  # poll'a Answer("termos") koy → kind="memory", text="termos", olay "YENİ ÖĞRENİLDİ: termos (termos)"
    ...  # yeni Pipeline (aynı memory) aynı kare → 5. karede kind="memory", submit sayısı 0, olay "HAFIZADAN: termos"
def test_not_object_hidden_and_not_reasked(): ...  # Answer(is_object=False) → Shown yok; yeni pipeline'da da submit 0
def test_answer_after_track_lost_still_stored(): ... # submit sonrası 11 boş kare, sonra poll cevabı → memory.match bulur, çökme yok
def test_error_retries_with_backoff(): ...  # poll hata döner → kind="pending" text "?"; 4.9 sn sonra submit yok, 5 sn sonra 2. submit
def test_rejected_submit_retries_later(): ... # submit False → "?" ; 5 sn sonra tekrar submit
```

Her testin gövdesi yorumdaki girdi ve beklentiye göre yazılır. Beklenen değerler yorumlarda verilmiştir.
- [ ] **Adım 2:** Testleri çalıştır. Beklenen: FAIL.
- [ ] **Adım 3:** `rpicam/pipeline.py` dosyasını yaz.
- [ ] **Adım 4:** `pytest -v` ile tüm testleri çalıştır. Beklenen: PASS (embedder testi SKIP).
- [ ] **Adım 5:** Commit: `feat: add detection/learning pipeline`

### Task 8 (Görev 8): Kamera, ana uygulama ve belgeler

**Dosyalar:**
- Oluştur: `rpicam/camera.py`, `explore.py`
- Değiştir: `README.md` (yeni "Bilinmeyen nesneleri öğrenme" bölümü)
- `detect.py` olduğu gibi kalır.

**Arayüzler:**
- Tüketir: `Pipeline`, `Shown`, `Memory`, `Embedder`, `ClaudeIdentifier`, `OracleWorker`, `load_config`, `Detection`
- Üretir:
  - `ImxCamera(cfg: CameraConfig, model: str, labels_path: Path, threshold: float)`: `detect.py`'deki IMX500 ve intrinsics mantığı buraya taşınır.
    - `.start(show_preview: bool)`: Ana akış `{"format": "RGB888", "size": (640, 480)}`.
    - `.capture() -> tuple[np.ndarray, list[Detection]]`: `capture_request()` ile kare (`make_array("main")`) ve metadata alınır, istek serbest bırakılır, COCO tespitleri `Detection(source="coco")` olarak döner.
    - `.set_overlay(shown: list[Shown])`: `pre_callback` bu listeyi çizer.
    - `.stop()`
  - `explore.py`: `--config`, `--headless` ve `--model` argümanlarını alır.
    - Başlangıçta `models/embedder.onnx` yoksa açık bir hata mesajıyla çıkar: `python3 tools/prepare_embedder.py çalıştırın`.
    - `OracleWorker.start()` ile arka plan işçisini başlatır.
    - Döngü: `capture` → `pipeline.process` → `set_overlay`. Headless modda olay satırları anında, özet satırı saniyede bir yazılır.
    - Ctrl+C ile çıkarken işçi durdurulur, hafıza kapatılır, kamera durdurulur.
  - Renkler (BGR): coco `(0, 200, 0)`, memory `(255, 128, 0)`, pending `(0, 165, 255)`.

- [ ] **Adım 1:** `camera.py` ve `explore.py` dosyalarını yaz. `python -m py_compile rpicam/camera.py explore.py` çalıştır. Beklenen: hata yok.
- [ ] **Adım 2:** README'ye şunları ekle:
  - Pi kurulumu: `python3 -m venv --system-site-packages .venv`, `.venv/bin/pip install -r requirements-pi.txt`, `python3 tools/prepare_embedder.py`
  - Kimlik bilgisi: `ant auth login   # ya da ANTHROPIC_API_KEY ayarlayın`
  - Çalıştırma, renklerin anlamı, maliyet ve günlük sınır notu, hafızayı sıfırlamak için `data/memory` klasörünü silme
- [ ] **Adım 3:** `pytest -v` çalıştır. Beklenen: tüm testler PASS.
- [ ] **Adım 4:** Commit: `feat: add explore app with IMX500 camera`
- [ ] **Adım 5: Pi'de elle doğrulama** (kullanıcıyla birlikte):
  1. `python3 explore.py --headless` ile saniyedeki kare sayısını not et.
  2. COCO dışında bir nesne göster (örneğin bir zımba). `YENİ ÖĞRENİLDİ` satırı yazılmalı.
  3. Kamerayı başka yöne çevir ve geri getir. `HAFIZADAN` satırı yazılmalı ve yeni bir soru sorulmamalı.
  4. Uygulamayı kapatıp yeniden aç ve 3. adımı tekrarla.
  5. İnterneti kes: kutular `?` olarak kalmalı, uygulama çalışmaya devam etmeli.
