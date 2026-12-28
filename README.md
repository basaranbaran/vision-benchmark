# vision-benchmark: RF-DETR, YOLO11 ve YOLO26 karşılaştırması (Apple M5 CPU)

Bu proje üç nesne tespit modeli ailesini aynı koşulda karşılaştırır: RF-DETR, YOLO11 ve YOLO26.
Ölçümü Roboflow'un [Single Artifact Benchmarking (SAB)](https://github.com/roboflow/single_artifact_benchmarking) aracı yapar.
RF-DETR deposundaki benchmark tablosu da bu araçla üretilir.

![RF-DETR, YOLO11 ve YOLO26: COCO doğruluğu ve Apple M5 CPU gecikmesi](assets/vision-benchmark-card.png)

## Ne ölçülür

- **Doğruluk:** COCO val2017 üzerinde AP50:95, 5000 görsel, pycocotools.
- **Gecikme:** Grafik çağrısının median süresi, batch 1, milisaniye.
- **Isıl durum:** macOS `thermalState`. `serious` ve üstü "throttled" sayılır.

Doğruluk ve gecikme aynı ONNX dosyasından, aynı runtime ve aynı hassasiyetle ölçülür.
Ön işlem ve son işlem süreye girmez.
Her görselden sonra 50 ms beklenir.

## Klasör yapısı

```
vision-benchmark/
├── compare.py      # karşılaştırma: modeller, runtime'lar, filtreler
├── latency.py      # dönüşümlü gecikme ölçümü
├── power.py        # adaptör kontrolü (pmset)
├── report.py       # sonuç JSON'undan HTML grafik ve Markdown tablo
├── card.py         # paylaşım görseli (PNG, 1200x1500)
├── tests/          # pytest testleri
├── assets/         # paylaşım görseli
├── results/        # *.json sonuçlar, *_report.html, *_summary.md
├── sab/            # SAB deposunun klonu (değiştirilmedi, depoda yok)
├── artifacts/      # SAB bucket'ından inen ONNX dosyaları (~600 MB, depoda yok)
└── data/coco/      # val2017 görselleri ve anotasyonlar (~1 GB, depoda yok)
```

## Kurulum

1. SAB'ı klonla. Ölçüm SAB'ın `3c05d95` commit'iyle yapıldı.
   ```bash
   git clone https://github.com/roboflow/single_artifact_benchmarking.git sab && git -C sab checkout 3c05d95
   ```
2. Bağımlılıkları kur.
   ```bash
   cd sab && uv sync --python 3.12 --extra mac --group dev && cd ..
   ```
3. COCO val2017 görsellerini indir.
   ```bash
   mkdir -p data/coco && curl -L -o data/coco/val2017.zip http://images.cocodataset.org/zips/val2017.zip
   ```
4. COCO anotasyonlarını indir.
   ```bash
   curl -L -o data/coco/annotations_trainval2017.zip http://images.cocodataset.org/annotations/annotations_trainval2017.zip
   ```
5. Görselleri aç.
   ```bash
   unzip -q data/coco/val2017.zip -d data/coco
   ```
6. Anotasyon dosyasını aç.
   ```bash
   unzip -q -j data/coco/annotations_trainval2017.zip annotations/instances_val2017.json -d data/coco/annotations
   ```

ONNX dosyalarını SAB ilk çalıştırmada kendisi indirir.

## Çalıştırma

Önce 50 görselle kısa bir deneme yap.

```bash
uv run --project sab python compare.py --max_images=50 --output=results/smoke.json
```

Sonra tam ölçümü yap. Bu komut 9 modeli ONNX Runtime fp32 ile ölçer.

```bash
caffeinate -i uv run --project sab python compare.py --runtimes=onnxruntime
```

YOLO26'yı OpenVINO fp16 ile de ölç.

```bash
caffeinate -i uv run --project sab python compare.py --families=yolo26 --runtimes=openvino --precisions=fp16
```

Raporu üret.

```bash
uv run --project sab python report.py
```

Filtreler virgülle ayrılır: `--families=rf-detr,yolo26`, `--sizes=n,s`, `--runtimes=openvino`, `--precisions=fp16`.
Biten satırlar dosyada kalır. Ölçüm yarıda kalırsa aynı komutu tekrar çalıştır. SAB yalnızca eksik satırları ölçer.
Ölçüm sırasında Mac'i ağır işlerde kullanma. Başka yük gecikme sayılarını bozar.

### Güç kuralı

Ölçümü yalnızca adaptör takılıyken yap.
Pildeyken macOS Düşük Güç Modu'nu açabilir. Bu mod işlemciyi yavaşlatır, ama SAB'ın ısıl izleyicisi bunu görmez.
Bu projede pilde ölçülen YOLO26-N satırı 33 ms çıktı. Aynı satır adaptörde 16 ms idi.

`compare.py` her satırdan önce ve sonra güç kaynağını okur (`pmset -g batt`):

- Mac pildeyse betik yeni satıra başlamaz.
- Bir satır pilde biterse betik o satırı siler ve durur.
- Pilde ölçmek için `--allow_battery` ver.

Pilde ölçülen satırlar `results/invalid_battery_rows.json` dosyasında saklanır. Rapor bu satırları göstermez.

### Testler

```bash
uv run --project sab pytest tests -q
```

## Modeller

| Aile | Boylar | ONNX dosyası | Lisans |
|:--|:--|:--|:--|
| RF-DETR | N, S, M | `rf-detr-{nano,small,medium}.onnx` | Apache 2.0 |
| YOLO11 | N, S, M | `yolo11{n,s,m}_nms_conf_0.01.onnx` (NMS grafiğin içinde) | AGPL-3.0 |
| YOLO26 | N, S, M | `yolo26{n,s,m}.onnx` (NMS gerektirmez) | AGPL-3.0 |

Yeni bir model eklemek için `compare.py` içindeki `MODELS` listesine bir satır ekle.
Model SAB'da yoksa önce `sab/sab/models/` altına bir `Processor` yaz.

### Gecikmeyi yeniden ölçme (dönüşümlü)

`latency.py` tam ölçümdeki satırların gecikmesini yeniden ölçer:

- 12 model aynı anda belleğe yüklenir.
- Her turda her model aynı 50 görseli işler. Model sırası her turda kayar.
- Arka plandaki yük böylece bütün modellere eşit düşer.
- Güç kaynağı 5 saniyede bir okunur. Mac bir an pile geçerse hiçbir sonuç kaydedilmez.

```bash
caffeinate -i uv run --project sab python latency.py --images=1000
```

`report.py`, `results/mac_latency.json` varsa gecikmeyi oradan alır. Doğruluk her zaman tam COCO ölçümünden gelir.

## Sonuçlar (19 Aralık 2026, Apple M5, macOS 27, 32 GB)

- Doğruluk: COCO val2017, 5000 görsel.
- Gecikme: dönüşümlü ölçüm, model başına 1000 görsel, adaptörde, ısıl yavaşlama yok.
- Rapor: `results/mac_coco_report.html`. Tablo: `results/mac_coco_summary.md`.

### ONNX Runtime fp32 (üç aile, aynı koşul)

| Model | COCO AP50:95 | Median gecikme (ms) | p90 (ms) |
|:--|--:|--:|--:|
| YOLO26-N | 40.3 | 18.9 | 27.0 |
| YOLO11-N | 38.4 | 20.9 | 29.4 |
| YOLO26-S | 47.7 | 42.5 | 61.9 |
| YOLO11-S | 45.7 | 43.8 | 60.6 |
| RF-DETR-N | 48.4 | 49.2 | 76.8 |
| RF-DETR-S | 53.0 | 91.9 | 151.2 |
| YOLO26-M | 52.5 | 111.9 | 156.6 |
| YOLO11-M | 50.4 | 113.0 | 153.4 |
| RF-DETR-M | 54.8 | 125.5 | 203.3 |

### OpenVINO fp16 (yalnızca YOLO26)

| Model | COCO AP50:95 | Median gecikme (ms) | p90 (ms) |
|:--|--:|--:|--:|
| YOLO26-N | 40.2 | 16.8 | 21.5 |
| YOLO26-S | 47.7 | 32.7 | 41.2 |
| YOLO26-M | 52.5 | 71.2 | 91.7 |

### Bulgular

1. **RF-DETR her boyda en doğru model.** RF-DETR-N, YOLO26-S'den 0.7 puan daha doğru, ama 6.8 ms daha yavaş. RF-DETR-S, YOLO26-M'den 20 ms daha hızlı ve 0.5 puan daha doğru.
2. **En düşük gecikme YOLO26'da.** 20 ms altında kalan tek model YOLO26-N.
3. **YOLO26, YOLO11'i her boyda geçiyor.** Doğrulukta yaklaşık 2 puan önde ve her boyda biraz daha hızlı.
4. **OpenVINO fp16, YOLO26'yı hızlandırıyor ve doğruluğu koruyor.** M boyunda gecikme 112 ms'den 71 ms'ye iniyor, AP değişmiyor.
5. **Doğruluk Roboflow'un T4 tablosuyla örtüşüyor.** RF-DETR ve YOLO26 değerleri 0.1 puan içinde aynı. YOLO11 burada 1–2 puan yüksek; nedeni araştırılmadı.
6. **RF-DETR'ın gecikmesi daha oynak.** Tur medyanları RF-DETR-S için 84–194 ms, YOLO26-S için 38–68 ms.

### OpenVINO fp32 eki (28 Aralık 2026)

RF-DETR ve YOLO26, OpenVINO fp32 ile de 5000 görselde ölçüldü.
Ardından 18 satırın hepsinin gecikmesi tek bir dönüşümlü ölçümde yeniden alındı (satır başına 1000 görsel, adaptörde, ısıl yavaşlama yok).

| Model | COCO AP50:95 (fp32) | ONNX Runtime fp32 (ms) | OpenVINO fp32 (ms) | OpenVINO fp16 (ms) |
|:--|--:|--:|--:|--:|
| RF-DETR-N | 48.4 | 44.3 | 67.4 | doğruluk çöküyor |
| RF-DETR-S | 53.0 | 83.5 | 123.0 | doğruluk çöküyor |
| RF-DETR-M | 54.8 | 115.4 | 159.6 | doğruluk çöküyor |
| YOLO26-N | 40.3 | 16.0 | 19.5 | 15.1 |
| YOLO26-S | 47.7 | 35.4 | 46.3 | 29.7 |
| YOLO26-M | 52.5 | 101.6 | 124.3 | 67.5 |

- fp32'de AP iki runtime'da aynı (0.1 puan içinde).
- OpenVINO fp32, ONNX Runtime'dan yavaş: RF-DETR'da %38-52, YOLO26'da %22-31.
- YOLO26'yı hızlandıran fp16. RF-DETR fp16'da doğruluğunu kaybediyor; bu yalnızca 50 görselle ölçüldü (aşağıdaki tablo).
- Bu ölçümün süreleri 19 Aralık'takinden %5-17 düşük. Nedeni araştırılmadı. İki ölçümün sürelerini birbiriyle karşılaştırma.

18 satırın tablosu: [results/openvino/mac_coco_summary.md](results/openvino/mac_coco_summary.md). Süreler `results/mac_latency_openvino.json` dosyasında.

Bu tabloyu üretmek için gecikme dosyasını açıkça ver. Varsayılan `report.py` komutu 6 yeni satır için dönüşümlü olmayan gecikmeyi kullanır.

```bash
uv run --project sab python report.py --latency=results/mac_latency_openvino.json --out_dir=results/openvino
```

### Runtime hataları (50 görsellik denemede bulundu)

Bu satırlar tam ölçüme alınmadı. Kanıt `results/smoke.json` ve `results/smoke_summary.md` dosyalarında.

| Satır | ONNX Runtime fp32 AP | Bozuk AP | Neden |
|:--|--:|--:|:--|
| RF-DETR-N/S/M, OpenVINO fp16 | 53.9 / 58.3 / 57.1 | 5.0 / 10.0 / 10.9 | Araştırılmadı; aynı model OpenVINO fp32'de doğruluğunu koruyor |
| YOLO11-N/S/M, OpenVINO fp32 ve fp16 | 47.3 / 53.1 / 55.0 | 29–37 | OpenVINO (ARM) gömülü NMS'i uygulamıyor; tek görselde 236 kopya kutu |

YOLO26 ve RF-DETR'da NMS yok. Bu yüzden ikinci hata onları etkilemiyor.

### Ölçüm sırasında olanlar

- İlk tam ölçümde Mac iki kez pile geçti. Pilde Düşük Güç Modu açık. Bu satırlar `results/invalid_battery_rows.json` dosyasında.
- Tam ölçüm boyunca başka bir uygulama bir çekirdeği %90 doldurdu. ONNX Runtime gecikmeleri bu yüzden şişti. Örnek: YOLO11-N 35.5 ms çıktı, temiz ölçümde 20.9 ms.
- Bu iki olay doğruluğu değiştirmez. Gecikme bu yüzden `latency.py` ile yeniden ölçüldü.

## Sınırlar

- Ölçüm yalnızca CPU üzerinde. GPU ve Neural Engine (Core ML) ölçülmedi.
- T4 + TensorRT sayılarıyla doğrudan karşılaştırma yapılamaz. Donanım ve runtime farklı.
- RF-DETR Atto/Femto/Pico ve DEIMv2 yok. ONNX dosyaları SAB bucket'ında yok.
- D-FINE, LW-DETR ve RT-DETR yok. SAB bu modeller için yalnızca TensorRT satırı veriyor.
- YOLO modelleri AGPL-3.0 lisanslı.

## Sonraki adımlar

- Core ML ile Neural Engine satırları ekle. Bunun için `.mlpackage` dışa aktarımı gerekir.
- D-FINE için ONNX Runtime CPU satırı dene.
- Kendi veri setinle ince ayar yapıp karşılaştır (RF100-VL yöntemi).

## Paylaşım görseli

`card.py`, sonuçlardan 1200x1500 boyutunda bir PNG üretir. Görsel LinkedIn için 4:5 oranındadır.
Komut Google Chrome'u başsız modda kullanır.

```bash
uv run --project sab python card.py
```

Çıktı `assets/vision-benchmark-card.png` dosyasıdır.

## Lisans

Bu depodaki kod MIT lisanslıdır.
Modellerin kendi lisansları vardır: RF-DETR N/S/M Apache 2.0, YOLO11 ve YOLO26 AGPL-3.0.
COCO anotasyonları CC BY 4.0 lisanslıdır.
