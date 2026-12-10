# EdgeCAM Deney 1 — kısa Ubuntu runbook

## 1. Veri kaynakları

| Veri | Önerilen kaynak | Durum |
|---|---|---|
| CASIAv2 görüntü + düzeltilmiş maske | `SunnyHaze/CASIA2.0-Corrected-Groundtruth`, Drive ID `1JN93ts7VxJ4bbJL9TlE9uxM3ZeYuCN9M` | Görüntü ve maskeyi birlikte verir; pratikte en tutarlı başlangıç. Yazarların birebir sürümü olduğu kanıtlanmış değildir. |
| CASIAv2 topluluk maskesi | `namtpham/casia2groundtruth`, `CASIA2.0_Groundtruth.zip` | Pham vd. maskeleri; eski paketlerde isim ve maske gürültüsü raporlanmıştır. |
| CASIAv1 değiştirilmiş görüntüler | `namtpham/casia1groundtruth`, Drive ID `14f3jU2VsxTYopgSE1Vvv4hMlFvpAKHUY` | 800 gerçek/920 sahte sürüme en yakın erişilebilir paket. |
| CASIAv1 maskeleri | `namtpham/casia1groundtruth`, `CASIA 1.0 groundtruth.zip` | Topluluk maskesi; görüntülerle audit zorunlu. |

Önemli: yaygın CASIAv2 sürümü 5.123 sahte görüntü bildirirken EdgeCAM Tablo 1, 5.063
bildirir. Yazarların dosya listesi yayımlanmadığından tam aynı split doğrulanamaz. Kullanılan
ZIP'in SHA-256'sı ve manifest sayıları rapora yazılmalıdır.

MVSS-Net ayrıca bazı CASIAv1 gerçek görüntülerinin CASIAv2 içinde de bulunduğunu belgeler.
EdgeCAM literatür karşılaştırması için özgün CASIAv1 sonucu aynen tutulmalı; sızıntısız
ikincil analizde CASIAv1plus veya SHA-256 ile CASIAv2 çakışmaları çıkarılmış CASIAv1 ayrı
satırda raporlanmalıdır. Bu iki protokolün sonuçları birbirinin yerine kullanılmamalıdır.

Ubuntu'da, proje dışında:

```bash
mkdir -p /data/edgecam/downloads /data/edgecam/datasets

uvx gdown 1JN93ts7VxJ4bbJL9TlE9uxM3ZeYuCN9M \
  -O /data/edgecam/downloads/CASIA2_corrected.zip
uv run python -m zipfile -e /data/edgecam/downloads/CASIA2_corrected.zip \
  /data/edgecam/datasets/CASIA2_corrected

uvx gdown 14f3jU2VsxTYopgSE1Vvv4hMlFvpAKHUY \
  -O /data/edgecam/downloads/CASIA1_modified.zip
uv run python -m zipfile -e /data/edgecam/downloads/CASIA1_modified.zip \
  /data/edgecam/datasets/CASIA1_modified

uv run python scripts/download_file.py \
  "https://raw.githubusercontent.com/namtpham/casia1groundtruth/master/CASIA%201.0%20groundtruth.zip" \
  /data/edgecam/downloads/CASIA1_groundtruth.zip
uv run python -m zipfile -e /data/edgecam/downloads/CASIA1_groundtruth.zip \
  /data/edgecam/datasets/CASIA1_groundtruth

sha256sum /data/edgecam/downloads/*.zip
```

CASIA2 corrected paket zaten `Au/Tp/Gt` içerir. Çıkan gerçek kökleri kontrol edip aşağıdaki
komutlardaki yolları gerektiği kadar düzeltin.

## 2. SOP

Bu çalışmada yazarların precomputed SOP paketi kullanılmaz. Tek proposal üreticisi resmî
`jponttuset/mcg` deposunun `pre-trained` sürümüdür ve sonuçlar açıkça
`MCG-reconstructed SOP` olarak raporlanır. Baidu indirmesi ve yazar e-postası iş akışından
çıkarılmıştır.

Ubuntu smoke testinde MATLAB R2026b, gerekli toolbox'lar, `install.m` ve
`im2mcg(I,'accurate',0)` doğrulanmıştır. Resmî MCG çıktısı zaten azalan proposal skoruna göre
sıralıdır. İlk 50 maske, bütün binlerce maskeyi materialize etmek yerine
`ismember(proposals.superpixels, proposals.labels{i})` ile çıkarılır.

Ortak cache sözleşmesi kayıpsız sıkıştırılmış NPZ'dir:

- `masks`: `[H,W,50]`, binary `uint8`;
- `scores`: resmî MCG'nin sıralı ilk 50 skoru, `float64`;
- `ranks`: `1..50`, `int32`.

Bu cache görüntüye bağlıdır; EdgeCAM, Finer-CAM ve ilerideki füzyon deneyleri aynı dosyaları
kullanabilir. Üretim ve değerlendirme komutları Bölüm 12'dedir.

## 3. Git, ortam ve test sırası

İlk kurulum:

```bash
git clone https://github.com/busrakalyon/ClassActivationMap.git
cd ClassActivationMap
uv venv --python 3.12 .venv
source .venv/bin/activate
# PyTorch resmî seçicisindeki uygun CUDA wheel komutunu uv pip ile çalıştırın.
uv pip install -e .
uv pip freeze | tee results/dependencies.freeze.txt
uv run python scripts/audit_environment.py | tee results/environment.json
uv run python -m unittest discover -s tests -v
```

Sonraki çalıştırmalarda güvenli güncelleme ve test:

```bash
uv run python scripts/ubuntu_sync.py --then tests
```

Script yalnız `fetch + ff-only merge` yapar; `reset`, `clean` veya sonuç silme işlemi yoktur.
Tracked yerel değişiklik varsa pull etmeyi reddeder. `results/`, checkpoint, veri, manifest ve
SOP dizinleri Git tarafından izlenmez.

NumPy–PyTorch parite ve ArcFace testlerini özellikle çalıştırmak için:

```bash
uv run python -m unittest tests.test_edgecam_math.EdgeCAMTorchParityTests -v
uv run python -m unittest tests.test_arcface.ArcFaceTests -v
uv run python -m unittest tests.test_deterministic_cam_pipeline.DeterministicCAMPipelineTests -v
```

## 4. Uçtan uca smoke test

Veri gerektirmeden gerçek EfficientNet-B0 + ArcFace üzerinde iki küçük epoch çalıştırır;
checkpoint kaydeder/yükler, EdgeCAM üretir, epoch CAM'lerini birleştirir ve metrik hesaplar:

```bash
uv run python scripts/ubuntu_sync.py --then smoke --device cuda
```

Çıktı `results/smoke/<UTC-zaman>/report.json` altındadır ve Git pull ile silinmez. Sentetik
metrikler bilimsel sonuç değildir. Tam eğitime ancak `status=passed`, iki checkpoint,
`edgecam_finite=true` ve deterministik kontroldeki üç boolean alan `true` olduktan sonra
geçin. EfficientNet kolunda `valid_epochs=0` olması mümkündür; deterministik kontrol bunun
yerine CAM/fusion mekanizmasını zorunlu olarak sınar.

## 5. Manifest, eğitim ve değerlendirme

```bash
uv run python scripts/build_casia_manifest.py \
  --dataset casia_v2 \
  --image-root /data/edgecam/datasets/CASIA2_corrected \
  --mask-root /data/edgecam/datasets/CASIA2_corrected/Gt \
  --output manifests/casia_v2.csv \
  --source-revision "ZIP_SHA256" --validation-fraction 0.10 --seed 42 --hashes

uv run python scripts/audit_manifest.py \
  --manifest manifests/casia_v2.csv \
  --image-root /data/edgecam/datasets/CASIA2_corrected \
  --mask-root /data/edgecam/datasets/CASIA2_corrected/Gt --verify-hashes \
  | tee results/casia_v2_audit.json

uv run python scripts/build_casia_manifest.py \
  --dataset casia_v1 \
  --image-root /data/edgecam/datasets/CASIA1_modified \
  --mask-root /data/edgecam/datasets/CASIA1_groundtruth \
  --authentic-dir Au --tampered-dir Sp \
  --output manifests/casia_v1.csv --source-revision "ZIP_SHA256" --hashes

uv run python scripts/train_edgecam_classifier.py \
  --config configs/experiment1_edgecam.toml \
  --manifest manifests/casia_v2.csv \
  --image-root /data/edgecam/datasets/CASIA2_corrected \
  --mask-root /data/edgecam/datasets/CASIA2_corrected/Gt \
  --output-dir /data/edgecam/checkpoints/experiment1 --device cuda
```

Kullanıcı dizini altındaki düzeltilmiş paket için karşılığı:

```bash
uv run python scripts/train_edgecam_classifier.py \
  --config configs/experiment1_edgecam.toml \
  --manifest manifests/casia_v2.csv \
  --image-root ~/edgecam_data/datasets/CASIA2_corrected/casia \
  --mask-root ~/edgecam_data/datasets/CASIA2_corrected/casia/Gt \
  --output-dir ~/edgecam_data/checkpoints/experiment1 \
  --device cuda
```

`--mask-root` yalnız manifest dosya/hash doğrulamasında kullanılır. Sınıflandırıcı
`ManifestClassificationDataset` üzerinden yalnız görüntü, image-level gerçek/sahte etiketi
ve örnek kimliği alır; maske loss'a veya model girdisine verilmez.

CAM üretimi, validation eşiği ve değerlendirme CLI'larının ayrıntıları `--help` çıktılarında
bulunur. Piksel eşiği CASIAv2 validation'da seçilmeli; CASIAv1'de değiştirilmemelidir.

## 6. Protokol farkları

| Bileşen | Makale | İndirilen kod | Bu altyapı |
|---|---|---|---|
| LR scheduler | `1e-4` periyodik olarak `1e-8`; kilometre taşları yok | Cosine, `T_max=10` | 100-epoch cosine; açık yeniden-uygulama varsayımı |
| Augmentation | Flip, blur, compression | JPEG `p=.5`, flip `p=.5`; blur yorumda; ek CAM-masking yolu var | JPEG/flip + varsayımsal blur `p=.2,k=5`; CAM-masking yok |
| ArcFace inference | Açıklanmamış | Gerçek etiketi margin hesabına verir | Label-free `s*cos(theta)`; sızıntısız fakat koddan farklı |
| CAM sonrası | Denklem 2–4; normalizasyon/final ReLU açık değil | Haritayı kareler, `uint8`, resize | İsteğe bağlı final ReLU + min-max; kare alma yok |
| Epoch füzyonu | Fake olasılığı `>=.5`, max en iyi | Argmax fake, piksel max | Fake olasılığı `>=.5`, float max |
| SOP üretimi | MCG tabanlı, top 50 | Üretici yok; kısmi `seg.py` UCM denemesi | Resmî MCG `accurate`, sıralı top-50; `MCG-reconstructed` olarak raporlanır |
| Validation | Belirtilmemiş | Train/val yolları çoğu config'de aynı | Kaynak-gruplu %10 CASIAv2 val; test tuning yok |

## 7. EdgeCAM matematik diagnostikleri (mevcut Ubuntu ortamı)

Bu bölüm, çalışan `.venv` ortamını değiştirmez ve otomatik bağımlılık senkronizasyonu yapmaz.
Komutlar yalnız CASIAv2 pilot `val` ayrımını okur; checkpoint, manifest, ana EdgeCAM kodu ve
veri seti değiştirilmez. CASIAv1 bu diagnostik seçimlerde kullanılmamalıdır.

Önce kodu ve mevcut ortamı doğrulayın:

```bash
cd ~/Desktop/ClassActivationMap
git pull --ff-only
source .venv/bin/activate
python -c "import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.version.cuda, torch.cuda.get_device_name(0))"
python -m unittest discover -s tests -v
```

Özellikle NumPy–PyTorch paritesi, label-free ArcFace ve yeni diagnostik testleri:

```bash
python -m unittest tests.test_edgecam_math.EdgeCAMTorchParityTests -v
python -m unittest tests.test_arcface.ArcFaceTests -v
python -m unittest tests.test_edgecam_diagnostics -v
```

Deney 1 kapsamı 78 testtir. Windows'ta PyTorch olmadan 69 test geçer ve
9 PyTorch/CUDA testi atlanır. Deney 2 testleri Bölüm 14'te açıklanır.

İlk çalışma için, sabit seed ile seçilen ve iki sınıfı da içeren 8 görüntülük küçük alt küme:

```bash
PILOT_ARCHIVE="$(ls -dt ~/edgecam_archive/preliminary_* | head -n 1)"

python scripts/diagnose_edgecam.py \
  --config "$PILOT_ARCHIVE/configs/experiment1_pilot.toml" \
  --manifest "$PILOT_ARCHIVE/manifests/casia_v2_pilot.csv" \
  --image-root ~/edgecam_data/datasets/CASIA2_corrected/casia \
  --mask-root ~/edgecam_data/datasets/CASIA2_corrected/casia/Gt \
  --checkpoint-dir "$PILOT_ARCHIVE/pilot/training/checkpoints" \
  --output-root "$PILOT_ARCHIVE/diagnostics/edgecam_math" \
  --split val --device cuda --batch-size 4 --limit 8 \
  --batch-consistency-count 8
```

Alt küme tamamlandıktan sonra 128 pilot validation görüntüsünün tamamı:

```bash
python scripts/diagnose_edgecam.py \
  --config "$PILOT_ARCHIVE/configs/experiment1_pilot.toml" \
  --manifest "$PILOT_ARCHIVE/manifests/casia_v2_pilot.csv" \
  --image-root ~/edgecam_data/datasets/CASIA2_corrected/casia \
  --mask-root ~/edgecam_data/datasets/CASIA2_corrected/casia/Gt \
  --checkpoint-dir "$PILOT_ARCHIVE/pilot/training/checkpoints" \
  --output-root "$PILOT_ARCHIVE/diagnostics/edgecam_math" \
  --split val --device cuda --batch-size 4 \
  --batch-consistency-count 8
```

Her çalıştırma `$PILOT_ARCHIVE/diagnostics/edgecam_math/<UTC-zaman>/` altında yeni bir dizin açar; var olan
çıktının üzerine yazmaz. `--keep-epoch-maps` verilmedikçe ara NPZ önbelleği raporlar üretildikten
sonra kaldırılır. Varsayılan sınır bantları 3×3 dilation/erosion ile 1, 2 ve 3 iterasyondur.
Varsayılan eşik grid'i `0.001`–`0.5` aralığındaki genişletilmiş diagnostik listedir. Bunlar yalnız
validation diagnostikleridir ve nihai test sonucu değildir.

Ana raporlar: `summary.json`, `gradient_statistics.csv`, `alpha_statistics.csv`,
`cam_statistics.csv`, `per_image_metrics.csv`, `variant_comparison.csv`,
`threshold_analysis.csv`, `batch_consistency.json`, `gate_comparison.json` ve
`visualizations/`. Ground-truth yalnız bu değerlendirme dosyalarında kullanılır; forward,
gradyan, CAM hesabı veya loss'a girmez.

## 8. Batch-shape sayısal diagnostik ve tam eğitim

Bu test ana EdgeCAM formülünü, `epsilon=1e-8` değerini veya gate davranışını değiştirmez.
Aynı checkpoint ve aynı örnekleri batch 1/4 altında dört CUDA profilinde karşılaştırır:
TF32 açık/kapalı × deterministik açık/kapalı. Stage 2'den embedding ve ArcFace logits'e kadar
katman çıktıları, gradyanlar, ana/diagnostik CAM paritesi, korelasyon, eşik maskesi IoU ve gate
kararları kaydedilir. Aynı görüntünün üç ayrı batch-1 çalıştırması da sınanır.

```bash
cd ~/Desktop/ClassActivationMap
git pull --ff-only
source .venv/bin/activate
PILOT_ARCHIVE="$(ls -dt ~/edgecam_archive/preliminary_* | head -n 1)"

python -m unittest discover -s tests -v

python scripts/diagnose_batch_consistency.py \
  --config "$PILOT_ARCHIVE/configs/experiment1_pilot.toml" \
  --manifest "$PILOT_ARCHIVE/manifests/casia_v2_pilot.csv" \
  --image-root ~/edgecam_data/datasets/CASIA2_corrected/casia \
  --checkpoint "$PILOT_ARCHIVE/pilot/training/checkpoints/epoch_003.pt" \
  --output-root "$PILOT_ARCHIVE/diagnostics/batch_consistency" \
  --split val --samples 4 --repeat-count 3 \
  --thresholds 0.05 0.5
```

CPU float64 referansı daha yavaştır. Gerçek batch 1/4 karşılaştırması için yine dört örnek gerekir:

```bash
python scripts/diagnose_batch_consistency.py \
  --config "$PILOT_ARCHIVE/configs/experiment1_pilot.toml" \
  --manifest "$PILOT_ARCHIVE/manifests/casia_v2_pilot.csv" \
  --image-root ~/edgecam_data/datasets/CASIA2_corrected/casia \
  --checkpoint "$PILOT_ARCHIVE/pilot/training/checkpoints/epoch_003.pt" \
  --output-root "$PILOT_ARCHIVE/diagnostics/batch_consistency" \
  --split val --samples 4 --repeat-count 3 \
  --thresholds 0.05 0.5 --include-cpu-float64
```

Her çalışma yeni UTC dizininde `summary.json` ve `per_sample_comparisons.csv` üretir. Toleranslar
`atol=1e-5`, `rtol=1e-4` olarak raporlanır; test geçsin diye otomatik genişletilmez. Deterministik
algoritmalar sabit işlem şeklinin tekrarlanabilirliğini hedefler, farklı batch şekillerinin bit-eşit
olacağını garanti etmez.

Batch-1 tekrarları kararlı fakat batch 1/4 CAM maskeleri anlamlı biçimde farklıysa bilimsel CAM
çıkarımı batch size 1 ile yapılmalıdır. Bu, eğitim batch size 16 değerini değiştirmez:

```bash
python scripts/generate_edgecam.py \
  --config configs/experiment1_edgecam.toml \
  --manifest manifests/casia_v2.csv \
  --image-root ~/edgecam_data/datasets/CASIA2_corrected/casia \
  --checkpoint results/01_shared_training/checkpoints/epoch_100.pt \
  --output-dir results/02_edgecam/casia_v2_val/materialized_epoch_100 \
  --split val --device cuda --batch-size 1
```

### Sıfırdan 100 epoch eğitim

Komut resume içermez. `build_model(config)` ImageNet başlangıç ağırlıklarını yükler; pilot
checkpoint kullanılmaz. Devam eden eğitime müdahale etmeyin veya bu komutu ikinci kez
başlatmayın. Yalnız gelecekteki temiz bir başlangıç için kayıtlı komut:

```bash
cd ~/Desktop/ClassActivationMap
source .venv/bin/activate
python scripts/train_edgecam_classifier.py \
  --config configs/experiment1_edgecam.toml \
  --manifest manifests/casia_v2.csv \
  --image-root ~/edgecam_data/datasets/CASIA2_corrected/casia \
  --mask-root ~/edgecam_data/datasets/CASIA2_corrected/casia/Gt \
  --output-dir results/01_shared_training --device cuda
```

Her epoch terminalde tek satır JSON olarak yazılır. Aynı değerler `training_metrics.csv` ve
`training_metrics.json` içinde tutulur: epoch, train/validation loss, I-F1, AUC, sensitivity,
specificity, epoch sırasında kullanılan LR ve eğitim+validation süresi. Config'teki
`checkpoint_every=1` nedeniyle `epoch_001.pt`–`epoch_100.pt` korunur; eski dosya otomatik
silinmez. Aynı çıktı dizininde önceden eğitim metriği varsa kod üzerine yazmayı reddeder.

Checkpoint ve CAM alanını gerçek dosyalardan hesaplamak için:

```bash
du -ch results/01_shared_training/checkpoints/epoch_*.pt
python -c "from pathlib import Path; p=list(Path('results/01_shared_training/checkpoints').glob('epoch_*.pt')); a=sum(x.stat().st_size for x in p)/len(p); print('100 checkpoint GiB:', a*100/2**30)"
python -c "print('CASIAv1 100x512x512 float32 GiB:', 1720*100*512*512*4/2**30); print('CASIAv2 val GiB:', 901*100*512*512*4/2**30)"
```

Ham float32 CAM tahmini CASIAv1 için yaklaşık 168 GiB, 901 örneklik CASIAv2 validation için
yaklaşık 88 GiB'dir. Mevcut `np.savez_compressed` kayıpsızdır fakat sıkıştırma oranı haritaya
bağlıdır. Alan sınırlıysa epoch haritalarını kalıcı saklamak yerine checkpoint'leri sırayla okuyup
her örnek için yalnız çalışan piksel maksimumu ve `valid_epochs` sayısını tutan streaming
max-fusion kullanılmalıdır. Bu mod ayrı sonuç dizinine yazılmalı; var olan CAM veya checkpoint
dosyaları silinmemelidir.

## 9. Kayıpsız streaming epoch max-fusion

`stream_edgecam_fusion.py` checkpoint'leri epoch sırasıyla işler fakat tekil epoch CAM'lerini
saklamaz. Her örneğin normalize edilmiş 512×512 float32 çalışan maksimumu, gate'i geçen epoch
sayısı ve en son checkpoint sınıflandırma çıktısı atomik bir durum NPZ'sinde tutulur. Finalde
mevcut araçlarla uyumlu `sample.npy`, `sample__pre_sop.npy`, `sample.json` ve
`image_predictions.csv` üretilir. SOP ve threshold araçlarının girdi sözleşmesi değişmez.

Bilimsel CAM profili iki üretim yolunda da kod tarafından zorunlu uygulanır ve doğrulanır:
batch size 1, float32, AMP kapalı, CUDA matmul TF32 kapalı, cuDNN TF32 kapalı ve model eval.
Gerçek backend değerleri her çalışmanın metadata dosyasına yazılır. Batch size 1 dışında bir
değer verilirse çalışma başlamadan reddedilir.

Checkpoint dizininde yalnız tam olarak `epoch_<integer>.pt` biçimindeki dosyalar kabul edilir.
Epoch'lar config'teki `training.epochs` ile karşılaştırılarak 1'den son epoch'a kadar eksiksiz ve
sayısal sırada doğrulanır. `best_validation_f1.pt` hiçbir zaman ek epoch olarak seçilmez.

### Arşivdeki üç pilot checkpoint ile materyalize/streaming eşdeğerlik testi

İki yol aynı bilimsel backend profilini ve batch size 1'i kullanır. Config, manifest, checkpoint ve
yeni test sonuçları `~/edgecam_archive/preliminary_*` altında kalır; bilimsel `results/` dizinine
diagnostik çıktı yazılmaz:

```bash
cd ~/Desktop/ClassActivationMap
source .venv/bin/activate
PILOT_ARCHIVE="$(ls -dt ~/edgecam_archive/preliminary_* | head -n 1)"
PILOT_CONFIG="$PILOT_ARCHIVE/configs/experiment1_pilot.toml"
PILOT_MANIFEST="$PILOT_ARCHIVE/manifests/casia_v2_pilot.csv"
PILOT_CHECKPOINTS="$PILOT_ARCHIVE/pilot/training/checkpoints"
EQ_ROOT="$PILOT_ARCHIVE/equivalence_tests/streaming_$(date -u +%Y%m%dT%H%M%SZ)"

python scripts/generate_edgecam.py \
  --config "$PILOT_CONFIG" --manifest "$PILOT_MANIFEST" \
  --image-root ~/edgecam_data/datasets/CASIA2_corrected/casia \
  --checkpoint "$PILOT_CHECKPOINTS/epoch_001.pt" \
  --output-dir "$EQ_ROOT/materialized_cams" --split val --device cuda --batch-size 1

python scripts/generate_edgecam.py \
  --config "$PILOT_CONFIG" --manifest "$PILOT_MANIFEST" \
  --image-root ~/edgecam_data/datasets/CASIA2_corrected/casia \
  --checkpoint "$PILOT_CHECKPOINTS/epoch_002.pt" \
  --output-dir "$EQ_ROOT/materialized_cams" --split val --device cuda --batch-size 1

python scripts/generate_edgecam.py \
  --config "$PILOT_CONFIG" --manifest "$PILOT_MANIFEST" \
  --image-root ~/edgecam_data/datasets/CASIA2_corrected/casia \
  --checkpoint "$PILOT_CHECKPOINTS/epoch_003.pt" \
  --output-dir "$EQ_ROOT/materialized_cams" --split val --device cuda --batch-size 1

python scripts/fuse_epoch_cams.py \
  --manifest "$PILOT_MANIFEST" \
  --cam-dir "$EQ_ROOT/materialized_cams/epoch_001" \
  --cam-dir "$EQ_ROOT/materialized_cams/epoch_002" \
  --cam-dir "$EQ_ROOT/materialized_cams/epoch_003" \
  --output-dir "$EQ_ROOT/materialized_fused" --split val --method max --threshold 0.5

python scripts/stream_edgecam_fusion.py \
  --config "$PILOT_CONFIG" --manifest "$PILOT_MANIFEST" \
  --image-root ~/edgecam_data/datasets/CASIA2_corrected/casia \
  --checkpoint-dir "$PILOT_CHECKPOINTS" \
  --output-dir "$EQ_ROOT/streaming_fused" \
  --metadata-output "$EQ_ROOT/metadata/streaming_run.json" \
  --split val --device cuda --batch-size 1 --threshold 0.5

python scripts/compare_fused_outputs.py \
  --manifest "$PILOT_MANIFEST" \
  --reference-dir "$EQ_ROOT/materialized_fused" \
  --candidate-dir "$EQ_ROOT/streaming_fused" \
  --output "$EQ_ROOT/comparison.json" --split val --atol 0 --rtol 0

diff "$EQ_ROOT/materialized_cams/epoch_003/image_predictions.csv" \
  "$EQ_ROOT/streaming_fused/image_predictions.csv"
```

Her materyalize checkpoint dizinindeki `cam_run_metadata.json` ile streaming
`metadata/streaming_run.json` dosyaları aynı profilin gerçekten uygulandığını göstermelidir.
`comparison.json` için beklenen sonuç `status=passed`, maksimum fark `0.0` ve bütün
`valid_epochs` değerlerinin eşit olmasıdır. Fark çıkarsa önce iki yolun batch size ve backend
ayarlarının aynı olduğu doğrulanmalıdır; tolerans yükseltilmemelidir.

### Tam deneyde validation streaming fusion

Batch diagnostikleri nedeniyle bilimsel CAM çıkarımında batch size 1 kullanılır:

```bash
python scripts/stream_edgecam_fusion.py \
  --config configs/experiment1_edgecam.toml \
  --manifest manifests/casia_v2.csv \
  --image-root ~/edgecam_data/datasets/CASIA2_corrected/casia \
  --checkpoint-dir results/01_shared_training/checkpoints \
  --output-dir results/02_edgecam/casia_v2_val \
  --metadata-output results/00_metadata/edgecam_casia_v2_val.json \
  --split val --device cuda --batch-size 1 --threshold 0.5

python scripts/select_pixel_threshold.py \
  --manifest manifests/casia_v2.csv \
  --mask-root ~/edgecam_data/datasets/CASIA2_corrected/casia/Gt \
  --fused-cam-dir results/02_edgecam/casia_v2_val \
  --output results/00_metadata/edgecam_validation_threshold.json --split val \
  --candidates 0.001 0.0025 0.005 0.01 0.015 0.02 0.025 0.03 0.04 0.05 0.075 0.1 0.2 0.3 0.4 0.5
```

CASIAv1 çalıştırmasında `VALIDATION_THRESHOLD`, yalnız yukarıdaki CASIAv2 validation
raporundan alınmalıdır:

```bash
VALIDATION_THRESHOLD=0.05  # Yalnız CASIAv2 validation'da seçilmiş değer

python scripts/stream_edgecam_fusion.py \
  --config configs/experiment1_edgecam.toml \
  --manifest manifests/casia_v1.csv \
  --image-root ~/edgecam_data/datasets/CASIA1_ready \
  --checkpoint-dir results/01_shared_training/checkpoints \
  --output-dir results/02_edgecam/casia_v1_test \
  --metadata-output results/00_metadata/edgecam_casia_v1_test.json \
  --split test --device cuda --batch-size 1 --threshold "$VALIDATION_THRESHOLD"

python scripts/evaluate.py \
  --manifest manifests/casia_v1.csv \
  --mask-root ~/edgecam_data/datasets/CASIA1_groundtruth/CASIA\ 1.0\ groundtruth \
  --prediction-dir results/02_edgecam/casia_v1_test \
  --image-predictions results/02_edgecam/casia_v1_test/image_predictions.csv \
  --output-dir results/02_edgecam/casia_v1_test/evaluation_pre_sop \
  --split test --prediction-suffix __pre_sop.npy --pixel-scope fake
```

MCG-reconstructed SOP akışı ve güncel test komutları Bölüm 12'dedir.

### Güvenli devam

Kesinti sonrasında ilk komutun bütün seçeneklerini aynen koruyup yalnız `--resume` ekleyin:

```bash
python scripts/stream_edgecam_fusion.py \
  --config configs/experiment1_edgecam.toml \
  --manifest manifests/casia_v2.csv \
  --image-root ~/edgecam_data/datasets/CASIA2_corrected/casia \
  --checkpoint-dir results/01_shared_training/checkpoints \
  --output-dir results/02_edgecam/casia_v2_val \
  --metadata-output results/00_metadata/edgecam_casia_v2_val.json \
  --split val --device cuda --batch-size 1 --threshold 0.5 --resume
```

Her örnek güncellemesi geçici dosya + `os.replace` ile atomiktir. Durumdaki
`processed_checkpoint_count` yeniden başlatmada aynı epoch'un iki kez sayılmasını engeller.
Config, manifest, checkpoint hash'leri, batch size, cihaz ve sayısal backend sözleşmesi farklıysa
resume reddedilir. `.streaming_state/` finalden sonra denetim için korunur; kod mevcut durum,
checkpoint veya CAM dosyalarını otomatik silmez.

## 10. CASIAv1/CASIAv2 sızıntı denetimi

Denetim; dosya SHA-256, decode edilmiş RGB SHA-256, 64-bit DCT perceptual hash ve manifestteki
CASIA kaynak kimliklerini ayrı ayrı raporlar. Perceptual-hash eşleşmesi yalnız manuel inceleme
adayıdır ve tek başına test örneğini otomatik dışlamaz. Train–test ve validation–test sayıları ile
gerçek/sahte sınıf çiftleri `summary.json` içinde ayrı tutulur.

Her çalıştırma yeni zaman damgalı bir dizine yazılır; önceki metadata üzerine yazılmaz:

```bash
cd ~/Desktop/ClassActivationMap
source .venv/bin/activate
OVERLAP_OUT="results/00_metadata/dataset_overlap/run_$(date -u +%Y%m%dT%H%M%SZ)"

python scripts/audit_dataset_overlap.py \
  --casia-v2-manifest manifests/casia_v2.csv \
  --casia-v2-image-root ~/edgecam_data/datasets/CASIA2_corrected/casia \
  --casia-v1-manifest manifests/casia_v1.csv \
  --casia-v1-image-root ~/edgecam_data/datasets/CASIA1_ready \
  --output-dir "$OVERLAP_OUT" \
  --phash-max-distance 8
```

Çıktılar:

- `exact_file_sha256.csv`: kodlanmış dosya baytları birebir aynı çiftler.
- `exact_decoded_rgb.csv`: dosya biçimi farklı olsa da boyut ve RGB pikselleri aynı çiftler.
- `perceptual_hash_candidates.csv`: Hamming uzaklığı en fazla 8 olan manuel inceleme adayları.
- `shared_source_ids.csv`: ortak CASIA host/donor kimliği taşıyan türevler.
- `recommended_test_exclusions.csv`: kesin eşleşme veya ortak kaynak nedeniyle önerilen dışlamalar.
- `casia_v1_source_disjoint_proposed.csv`: önerilen dışlama varsa üretilen ayrı test manifesti.

Önerilen manifest ana `manifests/casia_v1.csv` dosyasını değiştirmez. Literatürle karşılaştırılan
özgün CASIAv1 sonucu ve sızıntısız ikincil sonuç ayrı satırlarda raporlanmalıdır. Perceptual-hash
adayları görüntüler yan yana doğrulanmadan temiz manifeste eklenmemelidir.

## 11. Mevcut fused CAM'leri yeniden eşikleme

Bu işlem checkpoint yüklemez ve CAM üretmez. `results/02_edgecam/casia_v2_val/*.npy` içindeki
yerel çözünürlüklü float32 fused CAM'leri okur. Seçim yalnız sahte validation görüntülerindeki
makro P-F1 ile yapılır; eşitlikte önce yüksek IoU, sonra düşük eşik seçilir. Sıfır CAM pozitif
eşiklerde boş kalır.

```bash
python scripts/rethreshold_fused_cams.py \
  --manifest manifests/casia_v2.csv \
  --mask-root ~/edgecam_data/datasets/CASIA2_corrected/casia/Gt \
  --fused-cam-dir results/02_edgecam/casia_v2_val \
  --output-dir results/02_edgecam/casia_v2_selected_threshold \
  --split val \
  --thresholds 0.001 0.005 0.01 0.02 0.03 0.04 0.05 0.075 0.1 0.15 0.5

python scripts/evaluate.py \
  --manifest manifests/casia_v2.csv \
  --mask-root ~/edgecam_data/datasets/CASIA2_corrected/casia/Gt \
  --prediction-dir results/02_edgecam/casia_v2_selected_threshold/masks \
  --image-predictions results/02_edgecam/casia_v2_val/image_predictions.csv \
  --output-dir results/02_edgecam/casia_v2_selected_threshold/evaluation \
  --split val --prediction-suffix __pre_sop.npy --pixel-scope fake
```

`threshold_analysis.csv` her eşik için P-F1, IoU, sahte örneklerde ortalama tahmini alan,
tüm validation kümesindeki tahmini alan ve gerçek manipülasyon alanı oranını içerir.
`selection.json` tamamen boş/tam dolu referanslarını ve seçilen eşiği kaydeder. Yalnız seçilen
eşik maskeleri `masks/` altına yazılır. Çıktı dizini doluysa betik üzerine yazmayı reddeder.

CASIAv1 testinde yeni eşik seçimi yapılmaz. Validation'da seçilen değer CASIAv1 komutuna sabit
olarak aktarılır.

## 12. MCG-reconstructed SOP ile EdgeCAM baseline

### 12.1 Ortam değişkenleri

```bash
cd ~/Desktop/ClassActivationMap
source .venv/bin/activate

MCG_ROOT=~/edgecam_tools/mcg/pre-trained
MATLAB_BIN=~/edgecam_tools/MATLAB/bin/matlab
SOP_ROOT=results/06_shared_sop/mcg_reconstructed

test -x "$MATLAB_BIN"
test -f "$MCG_ROOT/im2mcg.m"
git -C "$MCG_ROOT" rev-parse HEAD
```

MATLAB her parçada yalnız sıralı ilk 50 binary maskeyi üretir. Python bunları
`np.savez_compressed` ile kayıpsız NPZ cache'e dönüştürür ve başarılı dönüşümden sonra büyük
geçici binary dosyaları kaldırır. Varsayılan parça büyüklüğü 10 görüntüdür. Kesinti sonrasında
aynı komut tekrar çalıştırılır; geçerli NPZ+metadata çiftleri hash ve şekil kontrolünden sonra
atlanır, tamamlanmış MATLAB ara çıktıları finalize edilir.

Resmî `im2mcg.m`, 2.5 megapiksel üzerindeki görüntülerde istenen `accurate` modu sessizce
`fast` moda çevirir. Cache üreticisi yanlış metadata oluşmaması için bu durumda örneği hata
olarak kaydeder; otomatik resize veya SCG fallback uygulamaz.

### 12.2 CASIAv2 validation proposal cache

```bash
python scripts/generate_mcg_proposals.py \
  --manifest manifests/casia_v2.csv \
  --image-root ~/edgecam_data/datasets/CASIA2_corrected/casia \
  --split val \
  --output-dir "$SOP_ROOT/casia_v2_val" \
  --metadata-dir "$SOP_ROOT/metadata/casia_v2_val" \
  --mcg-root "$MCG_ROOT" \
  --matlab-bin "$MATLAB_BIN" \
  --mode accurate --top-k 50 --chunk-size 10

python scripts/generate_mcg_proposals.py \
  --manifest manifests/casia_v2.csv \
  --image-root ~/edgecam_data/datasets/CASIA2_corrected/casia \
  --split val \
  --output-dir "$SOP_ROOT/casia_v2_val" \
  --metadata-dir "$SOP_ROOT/metadata/casia_v2_val" \
  --mcg-root "$MCG_ROOT" \
  --matlab-bin "$MATLAB_BIN" \
  --mode accurate --top-k 50 --verify-only
```

İkinci komut 901 örneğin tamamında dosya, görüntü SHA-256, çözünürlük, top-50 sayısı, binary
değerler, ranking ve metadata sözleşmesini yeniden doğrular. Örnek metadata; toplam MCG
proposal sayısı, MATLAB sürümü, resmî MCG kaynak yolu/commit'i ve NPZ yolunu içerir.

### 12.3 EdgeCAM SOP scoring

Ground-truth ve görüntü etiketi bu komuta verilmez. Seçim, sürekli float32 fused CAM ile makale
Denklem 7–8'deki `sum(proposal_boundary * fused_cam)` skoruna göre yapılır:

```bash
python scripts/apply_sop.py \
  --manifest manifests/casia_v2.csv \
  --fused-cam-dir results/02_edgecam/casia_v2_val \
  --proposal-dir "$SOP_ROOT/casia_v2_val" \
  --proposal-metadata-dir "$SOP_ROOT/metadata/casia_v2_val" \
  --proposal-format mcg_hwk \
  --output-dir results/02_edgecam/casia_v2_val_sop \
  --split val --expected-count 50 --kernel-size 3 --iterations 1
```

Kesinti olursa aynı seçeneklerle `--resume` eklenir. Mevcut fused CAM dosyaları değiştirilmez.
`kernel-size=3` ve tek morfoloji iterasyonu yeniden-uygulama parametreleridir; makale Denklem 7
genişletme/erozyon işlemlerini tanımlar fakat structuring-element ayrıntısını belirtmez.

### 12.4 Validation değerlendirme ve görseller

```bash
python scripts/evaluate.py \
  --manifest manifests/casia_v2.csv \
  --mask-root ~/edgecam_data/datasets/CASIA2_corrected/casia/Gt \
  --prediction-dir results/02_edgecam/casia_v2_val_sop \
  --image-predictions results/02_edgecam/casia_v2_val/image_predictions.csv \
  --output-dir results/02_edgecam/casia_v2_val_sop_evaluation \
  --split val --prediction-suffix __post_sop.npy --pixel-scope fake --report-provenance

python scripts/visualize_sop_results.py \
  --manifest manifests/casia_v2.csv \
  --image-root ~/edgecam_data/datasets/CASIA2_corrected/casia \
  --mask-root ~/edgecam_data/datasets/CASIA2_corrected/casia/Gt \
  --fused-cam-dir results/02_edgecam/casia_v2_val \
  --prediction-dir results/02_edgecam/casia_v2_val_sop \
  --output-dir results/02_edgecam/casia_v2_val_sop_visualizations \
  --split val --sample-count 20

python scripts/build_experiment_summary.py --run-dir results/02_edgecam/casia_v2_val
```

`evaluate.py` P-F1, IoU, I-F1, AUC ve C-F1 üretir. Ground-truth yalnız bu değerlendirme ve
görselleştirme adımlarında kullanılır. Görselleştirme renk dönüşümü metrik girdilerini değiştirmez.

### 12.5 CASIAv1 test karar ve çalışma sırası

Önce Bölüm 10'daki overlap denetimi çalıştırılır. Karar kuralı:

- Literatürdeki EdgeCAM protokolüyle doğrudan karşılaştırılacak ana satır
  `manifests/casia_v1.csv` ile üretilir.
- `recommended_test_exclusions.csv` boş değilse
  `casia_v1_source_disjoint_proposed.csv` değiştirilmeden korunur ve ayrıca sızıntı-kontrollü
  ikincil test olarak raporlanır.
- Perceptual-hash-only adayları manuel doğrulama olmadan dışlanmaz.

CASIAv1'in tamamı için MCG cache yalnız bir kez üretilir; temiz alt manifest gerekirse aynı cache'i
yeniden kullanır:

```bash
python scripts/generate_mcg_proposals.py \
  --manifest manifests/casia_v1.csv \
  --image-root ~/edgecam_data/datasets/CASIA1_ready \
  --split test \
  --output-dir "$SOP_ROOT/casia_v1_test" \
  --metadata-dir "$SOP_ROOT/metadata/casia_v1_test" \
  --mcg-root "$MCG_ROOT" \
  --matlab-bin "$MATLAB_BIN" \
  --mode accurate --top-k 50 --chunk-size 10
```

Ana literatür karşılaştırması için:

```bash
TEST_MANIFEST=manifests/casia_v1.csv
TEST_TAG=casia_v1_test
VALIDATION_THRESHOLD=0.05  # Daha önce yalnız CASIAv2 validation'da seçilen değer

python scripts/stream_edgecam_fusion.py \
  --config configs/experiment1_edgecam.toml \
  --manifest "$TEST_MANIFEST" \
  --image-root ~/edgecam_data/datasets/CASIA1_ready \
  --checkpoint-dir results/01_shared_training/checkpoints \
  --output-dir "results/02_edgecam/$TEST_TAG" \
  --metadata-output "results/00_metadata/edgecam_${TEST_TAG}.json" \
  --split test --device cuda --batch-size 1 --threshold "$VALIDATION_THRESHOLD"

python scripts/apply_sop.py \
  --manifest "$TEST_MANIFEST" \
  --fused-cam-dir "results/02_edgecam/$TEST_TAG" \
  --proposal-dir "$SOP_ROOT/casia_v1_test" \
  --proposal-metadata-dir "$SOP_ROOT/metadata/casia_v1_test" \
  --proposal-format mcg_hwk \
  --output-dir "results/02_edgecam/${TEST_TAG}_sop" \
  --split test --expected-count 50 --kernel-size 3 --iterations 1

python scripts/evaluate.py \
  --manifest "$TEST_MANIFEST" \
  --mask-root ~/edgecam_data/datasets/CASIA1_groundtruth/CASIA\ 1.0\ groundtruth \
  --prediction-dir "results/02_edgecam/${TEST_TAG}_sop" \
  --image-predictions "results/02_edgecam/$TEST_TAG/image_predictions.csv" \
  --output-dir "results/02_edgecam/${TEST_TAG}_sop_evaluation" \
  --split test --prediction-suffix __post_sop.npy --pixel-scope fake --report-provenance

python scripts/build_experiment_summary.py --run-dir "results/02_edgecam/$TEST_TAG"
```

Source-disjoint ikincil test çalıştırılacaksa yalnız `TEST_MANIFEST` ve `TEST_TAG` yeni bir shell'de
önerilen manifestin gerçek yoluna göre değiştirilir; original ve temiz test çıktıları aynı dizine
yazılmaz. CASIAv1 üzerinde eşik veya başka hiperparametre seçilmez.

## 13. COVERAGE HiFi-IFDL EdgeCAM testi

Varsayılan veri kökü `$HOME/edgecam_data/datasets/HiFi_IFDL/data/Coverage`. Betik
`image/` içindeki 200 TIFF'i ve `fake.txt` listesini karşılaştırır. Her listedeki
`<id>t` görüntüsünün özgün `<id>` eşi ve üç ayrı maske dosyası diskte doğrulanır.
Dosyaların görünen adları korunur ve eksik ya da birden çok eşleşme hata sayılır.

Wen vd. (ICIP 2016) Bölüm 1–2 ve Şekil 1, kopyalanan kaynak ile üzerine yapıştırılan
değişmiş hedefi ayırır. HiFi-IFDL'in `ValCoverage` yükleyicisi bu hedef için
`<id>forged.tif` seçer. Bu akış aynı maskeyi kullanır. Diğer iki maske envanterde
raporlanır ve değerlendirmeye katılmaz. EdgeCAM §4.1 ilgili veri setini ve metrik
protokolünü verir. Yazarların kullandığı kesin maske dosya adları ile HiFi
paketinin resmî dosyalarla bayt eşdeğerliği doğrulanmış değildir.

- [COVERAGE makalesi ve Şekil 1](https://stefan.winklerbros.net/Publications/icip2016b.pdf)
- [HiFi-IFDL ValCoverage](https://github.com/CHELSEA234/HiFi_IFDL/blob/main/utils/load_edata.py#L122-L143)
- [Zhou vd., EdgeCAM (2024)](https://doi.org/10.1016/j.eswa.2024.123501)
- [SunnyHaze COVERAGE düzeltme listesi](https://github.com/SunnyHaze/IML-Dataset-Corrections#23-coverage-dataset)
- [COVERAGE revised masks.zip](https://drive.google.com/file/d/1kZWnj5oWjIOC4oOBRAkXjvmWohao7zrk/view)

### 13.1 Hazırlama ve audit

SunnyHaze, 41, 48, 55, 56, 57, 58, 59, 61 ve 95 numaralı çiftlerin
her biri için üç çözünürlük düzeltmesi yayımladı. Bağlantıdaki ZIP dosyasını
`$HOME/edgecam_data/downloads/coverage_mask_fixes/COVERAGE revised masks.zip`
olarak kaydedin. Çıkartılan dizinde yalnız yayımlanan 27 TIFF olmalı.
İç içe ZIP sarmalayıcı dizini desteklenir. Kaynak `Coverage/mask` dizini ayrı kalır.

Ubuntu'daki dosya kontrolünde bu paketin düzeltilmiş `95copy.tif` ve `95paste.tif`
maskeleri 578×314, `95.tif`, `95t.tif` ve düzeltilmiş `95forged.tif` ise 579×314
çıktı (genişlik × yükseklik). Bu iki yardımcı anotasyon için istisna yalnız bu
dosya adları, yayımlanan override kaynağı ve bu kesin boyut çiftiyle geçerlidir.
Boyut farkı raporda korunur. `95forged.tif` dahil 100 `forged` maskesinin tam
boyutu zorunludur. Piksel metrikleri bu maskelerden üretilen 100 sahte örneğin
PNG ground-truth'larını kullanır.

ZIP daha önce çıkarıldıysa önceki dizini kullanın ve açma adımını atlayın.

```bash
cd ~/Desktop/ClassActivationMap
git pull --ff-only
source .venv/bin/activate
export COVERAGE_MASK_FIX_ROOT="$HOME/edgecam_data/downloads/coverage_mask_fixes/extracted"
mkdir -p "$COVERAGE_MASK_FIX_ROOT"
unzip -n "$HOME/edgecam_data/downloads/coverage_mask_fixes/COVERAGE revised masks.zip" \
  -d "$COVERAGE_MASK_FIX_ROOT" -x '__MACOSX/*'
python -m unittest discover -s tests -v
bash scripts/run_coverage_baseline.sh --prepare-only
```

Çıktılar `manifests/coverage_hifi_test.csv` ve
`$HOME/edgecam_data/derived_masks/coverage_hifi_png/` altında oluşur. İsteğe bağlı
`COVERAGE_ROOT` ve `COVERAGE_MASK_ROOT` ortam değişkenleri bu iki kökü ayarlar.
Hazırlayıcı `scripts/prepare_coverage_hifi.py` için karşılık gelen CLI seçeneği
`--mask-override-root`. Override belirtilmezse ham boyut uyuşmazlığı hatadır.
Override belirtilirse betik 27 tam dosya adını ve eşleşen görüntü boyutlarını
doğrular. 200 görüntüyü, 300 ham maskeyi ve seçilen 300 anotasyonun boyutunu
denetler. Her rol için özgün TIFF çözünürlüğü ve SHA256, kullanılan
düzeltmenin çözünürlüğü ve SHA256 ve kaynak bağlantıları hazırlama JSON'una
kaydedilir. SHA256 özetleri kullanılan yerel dosyaların parmak izleridir.
Maskeler doğal boyutta PIL gri tonunda `>=128` ile 0/255 PNG yapılır. Özgün
görüntülere boş maske atanır. Sahte eşi ile özgün görüntü arasındaki mutlak RGB
farkının maske içinde dışarıdan daha kuvvetli olması gerekir. Ters veya
belirsiz örnekte işlem durur. Maske otomatik ters çevrilmez.

Yaklaşık 1–3 dakika. `results/00_metadata/coverage_hifi_test_logs/run.*/audit.json`
içinde `error_count=0`, `rows=200`, `empty_authentic_mask_count=100`,
`mixed_tampered_mask_count=100` beklenir.
`results/00_metadata/datasets/coverage_hifi_test_build.json` maskelerin değerlerini
ve alan oranlarını kaydeder.
JSON'da `images_resolution_checked=200`, `raw_masks_resolution_checked=300`,
`effective_masks_resolution_checked=300` ve `mask_override_count=27` beklenir.
Yukarıdaki iki uyuşmazlık bulunan pakette build ve audit raporu
`ground_truth_masks_dimension_valid=100`, `auxiliary_masks_dimension_valid=198`,
`documented_auxiliary_size_exceptions=2` ve `exception_files=["95copy.tif","95paste.tif"]`
göstermeli. Ayrıntılarda her dosyanın boyutu, kaynak bağlantısı ve SHA256'sı bulunur.
Audit bu özeti aynı manifest SHA256'sına ait build raporundan alır ve kendi
okuduğu sahte GT boyut sayısıyla karşılaştırır.
Aynı dizindeki `coverage_hifi_test_build_corrected_previews/` altında dokuz
düzeltilen çiftin özgün ve sahte görüntüsünü, `forged` GT bindirmesini ve RGB farkını
kontrol edin. `coverage_hifi_test_build_previews/` genel 12 örneği içerir.
Başarılı hazırlama ve audit sonrası terminaldeki `Corrected build SHA256` satırını
saklayın. Bu güncellemeden sonra üretilen yeni SHA256 ile onay verin.
Polarite kontrolü belirsiz bir çift bulursa hazırlama durur ve görseli
`coverage_hifi_test_build_rejected_previews/` altında bırakır.

### 13.2 Tam test ve devam ettirme

```bash
cd ~/Desktop/ClassActivationMap
source .venv/bin/activate
export COVERAGE_MASK_FIX_ROOT="$HOME/edgecam_data/downloads/coverage_mask_fixes/extracted"
read -r -p "Görselleri incelenen Corrected build SHA256: " COVERAGE_REVIEWED_SHA
bash scripts/run_coverage_baseline.sh --reviewed-build-sha256 "$COVERAGE_REVIEWED_SHA"
```

Betik mevcut `.venv/bin/python`, `$HOME/edgecam_tools/mcg/pre-trained` ve
`$HOME/edgecam_tools/MATLAB/bin/matlab` kullanır. Gerekirse `PYTHON_BIN`,
`MCG_ROOT`, `MATLAB_BIN` ile yol alınır. Her çalıştırmanın terminal çıktısı
ve audit raporu ayrı `results/00_metadata/coverage_hifi_test_logs/run.*/`
dizinine kaydedilir. Override etkin olduğunda audit ve incelenen raporun SHA256
eşleşmesi tamamlandıktan sonra MCG başlar. Onaysız komut hazırlama ve auditte durur.

| Aşama | Yaklaşık süre | Kontrol |
|---|---:|---|
| MCG accurate + doğrulama | 1–3 saat + birkaç dakika | `MCG_COMPLETED` satırları ve ardından `status=verified, samples=200`. İlk chunk uzun süre hiç çıktı üretmezse MATLAB loguna bakın. |
| Streaming CAM | 1–4 saat | `results/02_edgecam/coverage_hifi_test/.streaming_state/progress.json` ilerler. `completed.json` içinde 200 örnek ve 100 epoch beklenir. |
| SOP + metrik + görseller | 3–20 dakika | SOP'da `completed.json`, değerlendirmede `metrics.json`, görsellerde `visualization_manifest.json` beklenir. |

Süreler daha önceki akışa dayalı tahminlerdir. MCG top-50 cache'i
`results/06_shared_sop/mcg_reconstructed/coverage_hifi_test/` altında
daha sonraki yöntemlere de girdi olabilir. `results/02_edgecam/` altında
`coverage_hifi_test/`, `coverage_hifi_test_sop/`,
`coverage_hifi_test_sop_evaluation/` ve `coverage_hifi_test_sop_visualizations/`
oluşur. Son satır metrik JSON'unun tam yolunu bildirir.

Kesintiden sonra aynı komutu çalıştırın. MCG mevcut doğrulanmış cache'i kullanır,
streaming run contract eşleşirse devam eder ve SOP tamamlanan maske/JSON çiftlerini
yeniden kullanır. Çok dar bir kesinti aralığında tek SOP dosyası yazılmışsa mevcut
SOP koruması hata verir. Log'da belirtilen kısmi dosyayı ayrı bir arşiv yoluna
aldıktan sonra komutu yeniden çalıştırın. `selection_index.csv` ve `completed.json`
çiftinden yalnız biri kalırsa aynı işlem kısmi tamamlanma dosyasına uygulanır.
Değerlendirme ve görselleştirme geçici dizinde tamamlanıp yayımlanır. Başarısız
geçici dizinler ve önceki çıktı dizinleri yerinde kalır.

### 13.3 Metrik protokolü

Streaming `--threshold 0.05` yalnız `fused >= threshold` ile yazılan
`__pre_sop.npy` piksel maskesini etkiler. Değer önceki CASIAv2 validation seçimine
dayanır. Epoch kapısının `classification_gate=0.5` ayarı ayrı tutulur. SOP
Denklem 7–8'de sürekli fused CAM'i kullanır. Görüntü tahminleri ve AUC skorları
100. checkpoint'tendir. Değerlendirme I-F1 ve AUC için 200 görüntünün tamamını,
makro P-F1 ve IoU için 100 sahte görüntüyü kullanır. C-F1, I-F1 ile P-F1'in
harmonik ortalamasıdır. COVERAGE üzerinde eşik aranmaz.

EdgeCAM'in yayımlanmış referansı (Tablo 3–4) AUC 0.729, I-F1 0.343, P-F1 0.262
ve C-F1 0.297. Bu akışın ürettiği değerler HiFi-IFDL dağıtımı ve yeniden
oluşturulan MCG-SOP ile yapılan test olarak raporlanır.

## 14. Deney 2 — Image forgery için Finer-CAM

Sınıflandırıcının etiketsiz ArcFace çıktıları için `J = y_fake − 0.6 × y_real`,
kanal ağırlığı için `α_k = mean_HW(∂J/∂A_k)`, harita için
`M = ReLU(Σ_k α_k A_k)` kullanılır. Zhang vd. Bölüm 3.1–3.2, Denklem 1, 2 ve 5–7
bu hesaplamayı tanımlar. Denklem 8 bu koşuda tek referansla uygulanır.
`γ=0` standart Grad-CAM'e indirgenir. Makalenin Bölüm 4.1'de kullandığı varsayılan
`γ=0.6` bu deneyde sabittir. Fake=1 hedef, real=0 tek referanstır.
[CVPR 2025 makalesi](https://openaccess.thecvf.com/content/CVPR2025/papers/Zhang_Finer-CAM_Spotting_the_Difference_Reveals_Finer_Details_for_Visual_Explanation_CVPR_2025_paper.pdf)

Makaledeki fine-grained deneyler CLIP görsel omurgasını ve üç benzer referansı
kullanır. Bu uyarlama ikili sınıflarla, mevcut EfficientNet-B0 + ArcFace
checkpoint'leriyle ve `backbone.features.2` katmanıyla çalışır. Epoch max-fusion
ve MCG-reconstructed SOP, EdgeCAM karşılaştırma protokolünden gelir.
Resmî deponun güncel `FinerWeightedTarget` uygulaması softmax ağırlıklı
referanslar ve `alpha` parametresi sunar. Deney 2'nin tek referanslı hedefi
doğrudan makaledeki logit formülünü uygular.
[Finer-CAM resmî kodu](https://github.com/Imageomics/Finer-CAM)

### Protokol ve denetimler

- `configs/experiment2_finer_cam.toml` model, girdi dönüşümleri, epoch sayısı
  ve sınıf sırası için mevcut baseline config'ine başvurur. Etiketsiz çıkarım
  `forward_logits` ile yapılır. CUDA profili batch 1, eval, FP32, AMP/TF32 kapalı,
  deterministik algoritmalar ve `CUBLAS_WORKSPACE_CONFIG=:4096:8` gerektirir.
- Her epoch için mevcut EdgeCAM koşulu `softmax(logits)[1] >= 0.5` uygulanır.
  Fused harita geçerli epoch'ların piksel maksimumudur. Geçerli epoch yoksa
  sıfır harita elde edilir. `--threshold` EdgeCAM akışında yalnız
  `__pre_sop.npy` üretir. Finer-CAM aynı veri setinin tamamlanmış EdgeCAM
  metadata'sından bu piksel eşiğini okur. SOP sürekli fused CAM'i kullanır.
- Sıra ReLU → görüntü başına min–max → model boyutuna bilinear → gated max →
  özgün boyuta bilinear. Sıfır veya sabit CAM sıfır normalize edilir.
  NaN/Inf bulunan girdi veya harita işlemi durdurur.
- `classification_parity.json` son checkpoint'in sınıf kararlarını, AUC ve
  I-F1 değerlerini ve örnek başına geçerli epoch sayılarını karşılaştırır.
  Fake olasılığı toleransı mutlak `1e-5` değerindedir. Diğer karşılaştırmalar
  tam eşitlik ister. Baseline epoch bazlı bayrakları saklamadığı için sayı
  eşitliği tek tek epoch kararlarının eşitliğini kanıtlamaz. Determinizm
  ayarları baseline'dan farklıysa ve parite bozulursa SOP aşamasına geçilmez.
- Ön kontrol manifesti, 100 checkpoint'in sırasını ve SHA256 değerlerini,
  EdgeCAM referans metadata'sını ve MCG cache çiftlerini doğrular. MCG
  `accurate` / top-50 doğrulaması salt okunur yapılır. COVERAGE için tamamlanmış
  EdgeCAM SOP ve metrik JSON'u da aranır. SOP 3×3 ve 1 iterasyonla uygulanır.

### Ubuntu çalışma sırası

COVERAGE EdgeCAM çalışması bittikten sonra mevcut sanal ortamı kullanın.

```bash
cd ~/Desktop/ClassActivationMap
git pull --ff-only
source .venv/bin/activate
python -m unittest discover -s tests -v

bash scripts/run_finer_cam_experiment.sh --dataset casia_v2_val --verify-only
bash scripts/run_finer_cam_experiment.sh --dataset casia_v2_val
```

CASIAv2 validation denemesi bittikten sonra COVERAGE'a geçin.

```bash
bash scripts/run_finer_cam_experiment.sh --dataset coverage_hifi_test --verify-only
bash scripts/run_finer_cam_experiment.sh --dataset coverage_hifi_test
```

`--prepare-only`, salt okunur `--verify-only` ile aynı işlemdir. Başarılı
ön kontrol `"status": "verified"` yazar. Kesinti sonrası aynı commit ve
girdilerle `--resume` kullanın.

```bash
bash scripts/run_finer_cam_experiment.sh --dataset casia_v2_val --resume
# COVERAGE çalıştırması kesildiyse
bash scripts/run_finer_cam_experiment.sh --dataset coverage_hifi_test --resume
```

Çıktılar `results/03_finer_cam/` altında veri seti adı, `_sop`,
`_sop_evaluation` ve `_sop_visualizations` biçimindedir. Son satırlar metrik
JSON'unu gösterir. AUC ve I-F1 tüm etiketli görüntülerde, P-F1 ve IoU yalnız
sahte örneklerde görüntü başına makro ortalamayla hesaplanır. Terminal kaydı
`results/03_finer_cam/logs/<veri_seti>/run.*/run.log` ve epoch ilerlemesi
`<veri_seti>/.streaming_state/progress.json` içindedir. Akış durumu örnek
başına tek sıkıştırılmış NPZ tutar. Ortak checkpoint'ler ve proposal cache'i
`results/01_shared_training/` ve `results/06_shared_sop/` altında okunur.
SOP tek bir maske/JSON dosyasında kesilmişse Bölüm 13'teki kısmi dosya arşivleme
adımları yalnız ilgili Finer-CAM SOP dizinine uygulanır.

Resmî Finer-CAM kodu yerelde ayrıca varsa sentetik author parite testi
`FINER_CAM_UPSTREAM_PARITY=1` ve kaynak deponun `PYTHONPATH`'te olmasıyla
etkinleşir. Bu test güncel kodun `GradCAM` backend'ini açıkça `[real]`
referansı ve `alpha=0.6` ile çağırır. Toplam 92 test bulunur. Windows CPU
ortamında resmî kaynaklı parite dahil 90'ı geçti, CUDA gerektiren ikisi atlandı.
Varsayılan çağrıda isteğe bağlı upstream parite testi de atlanır.

## 15. Deney 3 — İki ayrı hibrit lokalizasyon koşusu

- **A / `map_average`** — `M = 0.5 × M_EdgeCAM + 0.5 × M_FinerCAM`.
  Girdiler iki baseline'ın ayrı ayrı epoch max-fusion ve özgün boyuta resize
  aşamalarından geçmiş sürekli FP32 CAM'leridir. Piksel maskesi, yeniden
  normalizasyon veya model çıkarımı kullanılmaz. `--verify-only` her native
  CAM'i aynı sample ID'yi taşıyan saklı `.streaming_state` ile karşılaştırır.
  Eksik durum, yanlış örnek, yanlış boyut/dtype, NaN/Inf ya da `[0,1]` aralığı
  dışındaki değer (FP32 bilinear yuvarlama payı hariç) hatadır.
- **B / `contrastive_edgecam`** — etiketsiz ArcFace logits'leri için
  `J = y_fake − 0.6 × y_real` ve `g = ∂J/∂A`. Bu gradyan mevcut EdgeCAM
  `paper_edgecam_tensor` fonksiyonuna verilir. EdgeCAM'in konumsal alfa
  katsayıları, epsilon değeri, pozitif gradyan ağırlıkları, final ReLU,
  min–max normalizasyonu ve resize sırası korunur. Bu, özgün EdgeCAM ve
  Finer-CAM formüllerinden türetilmiş araştırma uyarlamasıdır.
  [EdgeCAM makalesi](https://doi.org/10.1016/j.eswa.2024.123501) · [Finer-CAM makalesi](https://arxiv.org/abs/2501.11309)

Her iki yöntemin sabit ayarları `configs/experiment3_fusion.toml` dosyasındadır.
Ön kontrol iki baseline'ın manifest SHA256'sını, örnek sırasını, checkpoint
SHA256 listesini, CAM sözleşmesini, epoch sayılarını ve image-level
tahminlerini karşılaştırır. Kaynak görüntü hash'leri manifest ve MCG
metadata'sıyla doğrulanır. A, CNN checkpoint dosyalarını açmaz. B, diskteki
100 checkpoint'i aynı sayısal sırada doğrular ve `backbone.features.2`
üzerinden batch 1, eval, deterministik FP32, AMP/TF32 kapalı çıkarım yapar.
Epoch kapısı `softmax(logits)[fake] >= 0.5` olarak kalır. Geçerli epoch yoksa
sıfır CAM üretilir. B'de image-level parite bozulursa SOP aşamasından önce
durur. Baseline arşivleri yalnız örnek başına geçerli epoch sayısını
sakladığından tek tek epoch kararlarının eşitliği sonradan ispatlanamaz.

MCG accurate top-50 cache'i salt okunur doğrulanır. Ortak SOP Denklem 7–8,
3×3 çekirdek ve 1 iterasyonla sürekli CAM'e uygulanır. Önceden kullanılan
piksel eşiği yalnız `__pre_sop.npy` çıktısını etkiler. Ground-truth maskeleri
CAM ve SOP skorlama girdisi değildir. P-F1 ve IoU sahte örnekler üzerinde
makro ortalamayla, AUC ve I-F1 tüm örnekler üzerinde hesaplanır. C-F1
mevcut değerlendirme kodundan gelir.

### Ubuntu çalışma sırası

Önce CASIAv2 validation üzerinde her iki koşuyu doğrulayın ve çalıştırın.
`--verify-only` çıktı üretmeden girdi denetimi yapar. `--prepare-only` eşdeğerdir.

```bash
cd ~/Desktop/ClassActivationMap
git pull --ff-only
source .venv/bin/activate
python -m unittest discover -s tests -v

bash scripts/run_hybrid_experiment.sh --method map_average --dataset casia_v2_val --verify-only &&
  bash scripts/run_hybrid_experiment.sh --method map_average --dataset casia_v2_val

bash scripts/run_hybrid_experiment.sh --method contrastive_edgecam --dataset casia_v2_val --verify-only &&
  bash scripts/run_hybrid_experiment.sh --method contrastive_edgecam --dataset casia_v2_val
```

CASIAv2 çalışmaları tamamlanınca aynı ayarlarla COVERAGE'a geçin.

```bash
bash scripts/run_hybrid_experiment.sh --method map_average --dataset coverage_hifi_test --verify-only &&
  bash scripts/run_hybrid_experiment.sh --method map_average --dataset coverage_hifi_test

bash scripts/run_hybrid_experiment.sh --method contrastive_edgecam --dataset coverage_hifi_test --verify-only &&
  bash scripts/run_hybrid_experiment.sh --method contrastive_edgecam --dataset coverage_hifi_test
```

Kesinti sonrası aynı commit, yöntem ve veri setiyle `--resume` ekleyin. A
tamamlanmış dosyaların içeriğini doğrular, B epoch durumundan devam eder.
SOP kesintisinde yalnız tek dosyası yazılmış bir maske/JSON çifti varsa
Bölüm 13'teki kısmi dosya arşivleme adımını o yöntemin sonuç dizinine
uygulayın.

Ana CAM'ler `results/04_fusion/<yöntem>/<veri_seti>/` altında kalır.
SOP, metrik ve görsel dizinleri aynı yöntem kökünde `<veri_seti>_sop`,
`<veri_seti>_sop_evaluation` ve `<veri_seti>_sop_visualizations` adını alır.
Metrik JSON'u çalıştırmanın sonunda yazdırılır. `run_metadata.json` iki
baseline, checkpoint ve MCG kimliğini ve yöntem ayarlarını kaydeder.

COVERAGE baseline sonuçları daha önce incelendi. Buradaki iki COVERAGE
koşusunu sabit ayarlı karşılaştırma olarak raporlayın. Bağımsız doğrulama
için daha önce incelenmemiş bir veri seti ve sabit bir protokol kullanın.

## 16. Otomatik deney raporları

COVERAGE, Finer-CAM ve hibrit çalıştırıcıları değerlendirme ve görseller
tamamlanınca ortak rapor üreticisini çağırır. Aşama hataları log dizinine
kaydedilir ve özet güncellenir. Daha önce tamamlanmış bir koşunun başarısız
tekrarı ayrı bir deneme bilgisi olarak görünür. Elle yürütülen EdgeCAM
CASIA adımlarının sonundaki `--run-dir` çağrısı da ana raporu günceller.
Yeni değerlendirme çağrıları `--report-provenance` ile ayrı
`evaluation_provenance.json` üretir. Bu dosya manifest, kullanılan GT
maskeleri, CAM/SOP kayıtları ve değerlendirme dosyalarının hash bağlantılarını taşır.

Önceden üretilmiş tüm sonuçlardan rapor almak için:

```bash
cd ~/Desktop/ClassActivationMap
git pull --ff-only
source .venv/bin/activate
python scripts/build_experiment_summary.py --all
cat results/00_metadata/experiment_summary.md
```

Bu komut kaydedilmiş metadata, manifest, değerlendirme CSV/JSON dosyaları ve
kısa log izlerini okur. CNN, CAM, MCG, SOP veya metrik hesabı çalıştırmaz.
Bir koşunun karşılaştırılabilirlik denetimi başarısız olursa rapor yine
yazılır ve CLI hata kodu döndürür. Uyuşmazlığın nedeni koşunun JSON kaydındadır.

```bash
# Ana makine-okunabilir kayıt
cat results/00_metadata/experiment_summary.json

# Tek koşunun raporu
cat results/04_fusion/contrastive_edgecam/coverage_hifi_test/experiment_summary.md
cat results/04_fusion/contrastive_edgecam/coverage_hifi_test/experiment_summary.json
```

Raporlar CAM dizinindeki `experiment_summary.md` ve `experiment_summary.json`
dosyalarına yazılır. CAM dizini oluşmadan duran koşunun raporu ilgili
log kökündeki `report/` dizinindedir. Ana JSON’daki `report_path` gerçek
konumu verir. Rapor başına atomik yazma ve ortak kilit kullanılır.
Aynı CAM dizinindeki resume tek `run_id` altında kalır.

JSON şeması `schema_version=1`. Ana JSON `status_counts`, `runs` ve
sayıyla birleştirilmiş `warnings` alanlarını içerir. Tekil koşuda `identity`,
`dataset`, `model`, `cam`, `sop`, `classification_parity`, `metrics`,
`metric_protocol`, `sources` ve `warnings` bulunur. Ölçülmeyen değerler
`null` veya `not_available` olur. Checkpoint'in diskte bulunması işlenmiş
sayılması için yeterli değildir. Map Average'da kaynak checkpoint sayısı
ve bu koşunun işlediği checkpoint sayısı ayrı tutulur.

Eski değerlendirmeler `legacy_structural` olarak etiketlenir. Manifest SHA256,
örnek kimlikleri, görüntü/piksel sayıları ve mevcut bitiş logu kontrol edilir.
Eski dosyalarda aynı örnekleri kullanan başka bir değerlendirmenin değiştirilmiş
dosyasını kesin olarak tanımak için provenance gerekir. Yeni `hash_bound`
değerlendirmelerde dosya hash’leri çapraz doğrulanır. GT maskesi kimliği,
split, manifest, checkpoint seti veya metrik/SOP protokolü eşleşmediğinde
P-F1 farkı ve en iyi değer vurgusu uygulanmaz. COVERAGE daha önce incelenmiş
veridir ve bu rapor onu kör doğrulama olarak etiketlemez.

Gelecek yöntemler `results/<yöntem>/<koşu>/reporting.json` ile kayıt
olabilir. Örnek tanımlayıcı:

```json
{
  "schema_version": 1,
  "experiment_id": "4",
  "method": "Yeni yöntem",
  "dataset": "casia_v2_val",
  "dataset_name": "CASIAv2 validation",
  "split": "val",
  "manifest_name": "casia_v2.csv",
  "sop_expected": true
}
```

Tanımlayıcı standart CAM tamamlanma sözleşmesini ve kardeş `_sop` /
`_sop_evaluation` dizinlerini kullanır. SOP’siz standart değerlendirmede
`sop_expected: false` ve kardeş `_evaluation` kullanılır. Koşu sonunda
`build_experiment_summary.py --run-dir <CAM-dizini>` çağrısı yeterlidir.

## 17. Özgün benchmark envanteri ve CASIA testleri

### 17.1 Sürümler ve beklenen kapsam

| Benchmark | Gerçek / sahte | Kaynak ve kabul koşulu |
|---|---:|---|
| CASIAv1 | 800 / 920 | Mevcut `manifests/casia_v1.csv`, Pham tarafından adları düzeltilen görüntüler ve eşleşen Pham GT. Satır kimliği yayımlanmış MVSS-Net CASIAv1 listesiyle denetlenir. Etiket `literature-comparable / overlap-known`. |
| CASIAv1plus | 800 / 920 | MVSS-Net’in sabit CASIAv1plus indeksi. 782 Corel görüntüsü, 18 özgün gerçek ve aynı 920 sahte görüntü/GT çifti. İndeksin göreli Corel yolları birebir gerekir. |
| Columbia color uncompressed | 183 / 180 | Columbia’nın TIFF/BMP `4cam_auth` ve `4cam_splc` dağıtımı ile bağımsız doğrulanmış bölge GT’si gerekir. |
| IMD2020 real-life | 414 / 2010 | Bunlar Zhou vd. Tablo 1’deki test kapsamıdır. Yazarların real-life sürümü, özgün görüntü eşleme kaydı, maskeler ve 414 authentic seçiminin kimliği gerekir. |
| NIST16 | 0 / 564 | NC2016 Kickoff provenansı ve MVSS-Net’in yayımladığı 564 manipüle örnek listesi. NIST envanterindeki yaklaşık 1.200 görüntülük Kickoff paketi ile 564 örneklik alt küme ayrı sürümlerdir. |

CASIA maskeleri özgün boyutta ve iki değerli foreground/background olarak
doğrulanır. `0369` için yalnız §17.2’deki kaynak ve görsel doğrulama ile
belgelenen bir binarization uygulanır. Pham/IML-Dataset-Corrections tarafından belgelenen
`Sp_D_NRN_A_cha0011_sec0011_0542.jpg` dosyası iki yayımlanmış indeksin
dışındadır. Audit fiziksel dosyanın ve olası maskenin varlığını ayrıca yazar.
İndekse dahil bir sahte görüntüde geçerli maske yoksa varsayılan audit durur.
Gerekçe incelendikten sonra yeni audit dizininde `--allow-pixel-exclusions`
ile o görüntü yalnız görüntü düzeyinde değerlendirilebilir. `0369` bu
genel çıkarma seçeneğiyle atlanamaz. Kaynak dosyalarda
ve mevcut manifestlerde değişiklik yapılmaz. GT maskesi uydurulmaz.
[Pham CASIAv1 ve GT](https://github.com/namtpham/casia1groundtruth)
· [Belgelenen CASIAv1 istisnası](https://github.com/SunnyHaze/IML-Dataset-Corrections#21-casiav10-dataset)

MVSS-Net makalesi s. 7, dipnot 2, CASIAv2 ile ortak 782 authentic görüntünün
değiştirildiğini belirtir. Koddaki kontrol bu 782 kaydın kimliğini ve 920
sahte görüntü/maske çiftinin eşitliğini yayımlanmış indekslerden doğrular.
Corel görüntüleri için yayımlanmış dosya hash’leri bulunmadığından kaynak
dağıtımı ayrıca belirlenmeli. [Wang SIMPLIcity koleksiyonu](https://wang.ist.psu.edu/docs/home.shtml)
MVSS-Net’in kaynak gösterdiği koleksiyondur. Düz numaralı arşivin MVSS-Net
klasör düzenine eşdeğerliği doğrulanmadan numaralara dayanarak dosya eşlemeyin.
Denetim yalnızca indeksteki `training_set/<sınıf>/<dosya>` ve
`test_set/<sınıf>/<dosya>` yollarını okur ve yerel byte hash’lerini kaydeder.
[MVSS-Net makalesi, s. 7](https://www.lixirong.net/pub/tpami2022-mvssnet.pdf#page=7)
· [Sabit CASIAv1plus indeksi](https://github.com/dong03/MVSS-Net/blob/cc2aed77a823723015f95e4a6a3e344f3ddb7ccc/data/CASIAv1plus.txt)

**Zhou vd. EdgeCAM CASIAv1 referansı.** Özgün PDF §4.1 ve Tablo 1 (s. 5),
Tablo 3–4 (s. 7) `Ours` satırı. AUC **0.836**, specificity **0.928**,
sensitivity **0.713**, I-F1 **0.806**, P-F1 **0.338**, C-F1 **0.476**.
Image AUC eşikten bağımsızdır. I-F1, sensitivity ve specificity’nin
harmonik ortalamasıdır. P-F1 piksel precision ve recall’dan türetilir.
C-F1, I-F1 ve P-F1’in harmonik ortalamasıdır. Tablo 5’teki **0.245 IoU** (s. 8)
CASIAv1 füzyon ablation satırındadır. Tablo 4 bir genel IoU sütunu içermez.
Makale görüntü skorları için epoch 100, lokalizasyon için epoch 1–100
kullanır. Bu projede piksel metrikleri geçerli GT’li sahte görüntüler
üzerinde görüntü başına makro ortalamadır. Farklı GT kapsamı veya
MCG-reconstructed SOP kullanımı birebir reprodüksiyon iddiasını sınırlar.
[Zhou vd., ESWA 249, 123501](https://www.sciencedirect.com/science/article/abs/pii/S095741742400366X)

### 17.2 Ubuntu CASIAv1

Aşağıdaki indirme satırı yalnızca küçük yayımlanmış metin indeksini getirir.
Kurulu sanal ortamla devam edilir.

```bash
cd ~/Desktop/ClassActivationMap
git pull --ff-only
source .venv/bin/activate

CASIA1_ROOT="$HOME/edgecam_data/datasets/CASIA1_ready"
CASIA1_GT="$HOME/edgecam_data/datasets/CASIA1_groundtruth/CASIA 1.0 groundtruth"
CASIA1_GT_REVIEW="$HOME/edgecam_data/derived_masks/casia1_reviewed_0369"
CASIA1_REVIEW_OUT="results/00_metadata/benchmark_audit/0369-preview-$(date -u +%Y%m%dT%H%M%SZ)"
CASIA2_ROOT="$HOME/edgecam_data/datasets/CASIA2_corrected/casia"
CASIA_INDEX_DIR="$HOME/edgecam_data/downloads/mvss_casia_indexes"
MVSS_INDEX_URL="https://raw.githubusercontent.com/dong03/MVSS-Net/cc2aed77a823723015f95e4a6a3e344f3ddb7ccc/data"
mkdir -p "$CASIA_INDEX_DIR"
test -s "$CASIA_INDEX_DIR/CASIAv1.txt" || curl -fL "$MVSS_INDEX_URL/CASIAv1.txt" -o "$CASIA_INDEX_DIR/CASIAv1.txt"
```

`Sp_D_NNN_R_cha0084_sec0061_0369_gt.png` için yayımlanan kaynak RGB PNG,
384 × 256 ve SHA256
`49bcac09654d376bdda30cc20a5909353114da65248f7eaa3ce5d36beed07ba9`.
Sıfır tabanlı `(x, y)` koordinatlarında `(117, 9)` RGB `(64, 64, 64)`,
`(365, 15)` RGB `(76, 76, 76)` ve `(179, 17)` RGB `(52, 52, 52)`
değerlerini taşır. Arşiv görüntüsü ve iki kaynak fotoğrafı üzerinde beyaz
alanın sol alttaki eklenen kano yamasıyla hizası doğrulandı. Kaynakta
önceden beyaz olan noktalar korunur.
[Pham GT arşivi](https://github.com/namtpham/casia1groundtruth/blob/c22a1922d820fa6da4fbe030f0dbee8394d5edd2/CASIA%201.0%20groundtruth.zip)
· [CASIA görüntü arşivi](https://drive.google.com/file/d/14f3jU2VsxTYopgSE1Vvv4hMlFvpAKHUY/view)

```bash
python scripts/review_casia_0369_mask.py preview \
  --manifest manifests/casia_v1.csv --image-root "$CASIA1_ROOT" \
  --mask-root "$CASIA1_GT" --output-dir "$CASIA1_REVIEW_OUT"
xdg-open "$CASIA1_REVIEW_OUT/overlay_preview.png"
cat "$CASIA1_REVIEW_OUT/mask_diagnostics.json"
```

Yerel JPEG’in SHA256 değeri görsel olarak incelenen arşiv JPEG’iyle
eşleşirse `approve` bu incelemeyi kullanır. JPEG baytları farklıysa
yerel önizlemede sınırı ve beyaz foreground yönünü kontrol edin.
Her ikisi uygunsa `approve` komutuna `--confirm-alignment-and-polarity`
ekleyin. Kaynak PNG hash’i, boyut veya histogram farklıysa işlem durur.

```bash
python scripts/review_casia_0369_mask.py approve \
  --preview-dir "$CASIA1_REVIEW_OUT" --output-mask-root "$CASIA1_GT_REVIEW"
```

Bu adım ayrı bir maske dizini oluşturur. Sadece `0369` gri tona
çevrilip `>=128` ile 0/255 PNG olarak yazılır. Beklenen sonuç **33.034
foreground, 65.270 background** pikselidir. Boş veya tam dolu maske
reddedilir. Diğer dosyalar bayt düzeyinde kopyalanır ve audit sırasında
özgün maskelerle karşılaştırılır. Onay kaydının işaret ettiği önizleme
ve JSON’u saklayın. Aynı dizin daha sonra yeniden kullanılabilir.

```bash
CASIA1_AUDIT="results/00_metadata/benchmark_audit/v1-$(date -u +%Y%m%dT%H%M%SZ)"
python scripts/audit_benchmarks.py casia \
  --casia-manifest manifests/casia_v1.csv --image-root "$CASIA1_ROOT" --mask-root "$CASIA1_GT" \
  --reviewed-mask-view "$CASIA1_GT_REVIEW" \
  --v1-index "$CASIA_INDEX_DIR/CASIAv1.txt" \
  --casia-v2-manifest manifests/casia_v2.csv --casia-v2-image-root "$CASIA2_ROOT" \
  --output-dir "$CASIA1_AUDIT"
cat "$CASIA1_AUDIT/casia_v1_benchmark.json"
```

Audit, CASIAv2 train ve validation için byte SHA256, decode edilmiş RGB
eşleşmesi, pHash adayları ve dosya adından çıkan kaynak kimliği
sayılarını ayrı verir. pHash adayları kesin eşleşme sayılmaz. Bu tek
uyuşmazlık giderildiğinde beklenen değerler `images=1720`, `pixels=920`
ve `error_count=0`. `mask_preprocessing` alanı özgün ve türetilen PNG
hash’lerini, üç RGB/koordinat kaydını ve dönüşümü taşır.

```bash
CASIA1_REPORT="$CASIA1_AUDIT/casia_v1_benchmark.json"
python scripts/run_casia_benchmark.py --dataset casia_v1_benchmark --audit "$CASIA1_REPORT" --prepare-mcg
python scripts/run_casia_benchmark.py --dataset casia_v1_benchmark --audit "$CASIA1_REPORT" --verify-only
python scripts/run_casia_benchmark.py --dataset casia_v1_benchmark --audit "$CASIA1_REPORT"
```

İlk satır sadece eksik MCG önerilerini üretir. Önceden hazırlanmış ortak
cache doğrulanmışsa `--verify-only` satırından başlanabilir. `--verify-only`
yerel dosyaları, tam 100 checkpoint’in sıralı hash’lerini ve MCG cache’ini
kontrol eder. Doğrulama başarısı `"status": "verified"`. Eksik cache normal
bir hazırlık engelidir. Kuyruk tamamlanıp yalnız çıkarım kesildiyse üçüncü
komutu aynı audit dosyasıyla ve sonuna `--resume` ekleyerek tekrar çalıştırın.
Her yöntem mevcut CAM, SOP, değerlendirme ve görselleştirme kodlarını
çağırır. Yeni koşular `casia_v1_benchmark` etiketi altında ayrı yazılır.

### 17.3 Ubuntu CASIAv1plus

Önce CASIAv1’in dört koşusu tamamlanmalı. Yayımlanmış Corel yollarını içeren
kaynak mevcutsa `COREL_ROOT` değerini doğrulanmış `corel-1k` köküne,
`COREL_SOURCE` değerini bu dosyaları aldığınız adres veya sürüm kimliğine ayarlayın.
Başka bir Corel paketinden eksik dosyalar otomatik tamamlanmaz.
CASIAv1plus aynı `CASIA1_GT_REVIEW` dizinini ve aynı `0369` dönüşüm kaydını
kullanır.

```bash
COREL_ROOT="$HOME/edgecam_data/datasets/corel-1k"
read -r -p 'Corel kaynak adresi veya sürüm kimliği: ' COREL_SOURCE
test -s "$CASIA_INDEX_DIR/CASIAv1plus.txt" || curl -fL "$MVSS_INDEX_URL/CASIAv1plus.txt" -o "$CASIA_INDEX_DIR/CASIAv1plus.txt"
CASIA_PLUS_AUDIT="results/00_metadata/benchmark_audit/v1plus-$(date -u +%Y%m%dT%H%M%SZ)"
python scripts/audit_benchmarks.py casia \
  --casia-manifest manifests/casia_v1.csv --image-root "$CASIA1_ROOT" --mask-root "$CASIA1_GT" \
  --reviewed-mask-view "$CASIA1_GT_REVIEW" \
  --v1-index "$CASIA_INDEX_DIR/CASIAv1.txt" --plus-index "$CASIA_INDEX_DIR/CASIAv1plus.txt" \
  --corel-root "$COREL_ROOT" --corel-source "$COREL_SOURCE" \
  --casia-v2-manifest manifests/casia_v2.csv \
  --casia-v2-image-root "$CASIA2_ROOT" --output-dir "$CASIA_PLUS_AUDIT"
cat "$CASIA_PLUS_AUDIT/casia_v1plus_benchmark.json"

CASIA_PLUS_REPORT="$CASIA_PLUS_AUDIT/casia_v1plus_benchmark.json"
python scripts/run_casia_benchmark.py --dataset casia_v1plus_benchmark --audit "$CASIA_PLUS_REPORT" --prepare-mcg
python scripts/run_casia_benchmark.py --dataset casia_v1plus_benchmark --audit "$CASIA_PLUS_REPORT" --verify-only
python scripts/run_casia_benchmark.py --dataset casia_v1plus_benchmark --audit "$CASIA_PLUS_REPORT"
```

Önceki koşunun audit dosyasını ve `.streaming_state/` dizinlerini saklayın.
Aynı 920 fake ve 18 authentic için mevcut MCG önerileri ve SHA256 doğrulanmış
CAM durumları tekrar kullanılır. CAM reuse görüntü byte hash’i, boyut,
yöntem kaynak kodu, model ayarları, checkpoint seti ve çalışma profili
eşliğine bağlıdır. Yalnız 782 yeni Corel satırı 100 epoch çıkarımına girer.
Map Average iki mevcut CAM’i okur. MCG cache iki veri seti için
`results/06_shared_sop/mcg_reconstructed/casia_benchmarks/` yolundadır.
Her CASIAv1plus yönteminde `casia_pixel_parity.json`, GT hash eşliğini,
örnek düzeyindeki piksel kayıtlarının eşliğini ve P-F1/IoU değerlerinin
eşliğini kontrol eder. Görüntü düzeyi metrikleri değişebilir.

Dört koşu aynı checkpoint’leri ve CAM hedef katmanını kullanır. Çıkarım
deterministik FP32, batch 1, AMP/TF32 kapalıdır. Fake epoch gate 0.5,
Finer-CAM ve Contrastive EdgeCAM gamma 0.6, Map Average 0.5/0.5’tir.
Önceki CASIA protokolündeki 0.05 yalnız SOP öncesi görüntüleme maskesini
etkiler. MCG accurate top-50 ve 3×3 tek iterasyonlu SOP, sürekli CAM ile
çalışır. İndeks seçimi, test ölçümü ve çakışma denetimi model veya eşik seçmez.

### 17.4 İncelenecek üç dış benchmark

- **Columbia.** [Resmî istek formu](https://www.ee.columbia.edu/ln/dvmm/downloads/authsplcuncmp/dlform.html)
  üzerinden renkli/uncompressed paketi isteyin. Resmî edgemask renkleri
  kamera bölgelerini ve sınırı kodlar. 180 splice için kullanılan ayrı
  bölge maskesinin kaynağı, dosya kimliği, hash’i ve boyutu doğrulanmalı.
  HiFi fake-only alt kümesi ayrı bir envanter kaydıdır.
- **IMD2020.** [Yazar veri sayfasından](https://staff.utia.cas.cz/novozada/db/)
  real-life sürümü ve örnek eşleme kaydını temin edin. Sayfaya bu çalışma
  sırasında erişilemedi. Yazar makalesi §5.2, gerçek sürümleri ve elle
  üretilmiş maskeleri belgeler. HiFi’deki 2.010 fake ve maskeleri, 414
  authentic ve örnek kimliklerini tek başına doğrulamaz. `z14/00030_fake.jpg`
  için yayımlanmış maske düzeltmesi ayrı tutulmalı.
  [Yazar makalesi](https://ietresearch.onlinelibrary.wiley.com/doi/full/10.1049/bme2.12025)
  · [IMD2020 düzeltmesi](https://github.com/SunnyHaze/IML-Dataset-Corrections#24-imd2020-dataset)
- **NIST16.** [OpenMFC](https://mfc.nist.gov/?datasets=openmfc) portalı
  programın sona erdiğini bildiriyor. NC16 Kickoff erişimini NIST irtibat
  kanalından ve hesabınızın/lisansınızın izin verdiği yoldan doğrulayın.
  [NIST IR 8377](https://doi.org/10.6028/NIST.IR.8377) §3.1, §4.3–4.7, ProbeFileID,
  IsTarget ve ProbeMaskFileName eşlemesini açıklar. Yetkili NC2016 paketini
  [sabit MVSS-Net NIST16 indeksi](https://github.com/dong03/MVSS-Net/blob/cc2aed77a823723015f95e4a6a3e344f3ddb7ccc/data/NIST16.txt)
  ile karşılaştırın ve türetilmiş probe/GT kimliğini kaynak referanslara
  bağlayın. 564 örnek yalnız sahte olduğundan AUC, I-F1 ve C-F1 tanımsızdır.
  OpenMFC’nin MCC/no-score protokolü EdgeCAM benchmark’ının P-F1
  protokolünden ayrıdır.

```bash
EXTERNAL_AUDIT="results/00_metadata/benchmark_audit/external-$(date -u +%Y%m%dT%H%M%SZ)"
python scripts/audit_benchmarks.py external --dataset columbia_full \
  --image-root "$HOME/edgecam_data/datasets/Columbia_uncompressed" \
  --output "$EXTERNAL_AUDIT/columbia_full.json"
python scripts/audit_benchmarks.py external --dataset imd2020_real_life \
  --image-root "$HOME/edgecam_data/datasets/IMD2020_real_life" \
  --output "$EXTERNAL_AUDIT/imd2020_real_life.json"
python scripts/audit_benchmarks.py external --dataset nist16_nc2016 \
  --image-root "$HOME/edgecam_data/datasets/NC2016" \
  --output "$EXTERNAL_AUDIT/nist16_nc2016.json"
```

Dış audit `source_review_required` ve çıkış kodu 2 ile envanter adımında
durur. Doğrulanmış dosyalar temin edildiğinde `--mask-root`,
`--reviewed-manifest` ve `--reviewed-source` ile yerel hash, boyut ve
GT denetimi eklenebilir. IMD2020 fake/orijinal eşlemesini kontrol etmek
için yayımlanmış sürümden alınan
`fake_relpath,original_relpath,mask_relpath` CSV’sini `--reference-pairs`
ile verin. Açık kaynak eşlemesi doğrulanana kadar bu üçünde çıkarım başlatılmaz.

### 17.5 Otomatik raporlar

```bash
python scripts/build_experiment_summary.py --all
cat results/00_metadata/experiment_summary.md
cat results/00_metadata/experiment_summary.json
cat results/02_edgecam/casia_v1_benchmark/experiment_summary.md
cat results/02_edgecam/casia_v1plus_benchmark/experiment_summary.md
```

İki CASIA test sürümü ana raporda ayrı gruplardır. JSON veri provenansı,
overlap sayılarını, geçerli piksel örneği sayısını ve cache reuse bilgisini
taşır. Gerçek benchmark sonuçları yalnızca başarıyla yazılmış
`metrics.json` ve doğrulanan koşu kayıtlarından okunur.

## 18. Deney 4–5 ve altı yöntemli benchmark

`configs/experiment45_attention.toml` ölçüm öncesi sabitlenmiş ayarları
taşır. Aynı ArcFace logits ile image-level tahminler ve fake olasılığı
üzerindeki `>=0.5` epoch kapısı korunur. Saklanan epoch sayısıyla
parite ölçülür. Eski checkpoint başına kapı kararları mevcut değildir.

- SG-CECAM yalnızca SOP skorunu değiştirir. Native RGB, model yükleyicisi
  gibi EXIF dönüşümü olmadan decode edilir. FP32 Sobel magnitude, pozitif
  değerlerin lineer P99’una bölünür ve [0,1]’e kırpılır. Skor
  `sum_FP64(B * C * (0.75 + 0.25 * G))`. Sabit görüntüde `G=0`.
  Girdi hatası örnek kimliğiyle yazılır. Başarılı koşuda aynı CECAM
  CAM’leri ve MCG cache’i kullanıldığı doğrulanır.
- GDA-CECAM, `y_fake - 0.6*y_real` için hesaplanan tek gradyanı
  kullanır. EdgeCAM’in alfa paydası ve işaretli kanal katkısı korunur.
  FP32 kanal ve uzamsal ölçekler örnek başına normalize edilir. Her iki
  beta 0.25. ReLU kanal toplamından sonra uygulanır. Min–max, model
  boyutuna resize, epoch max-fusion ve native resize sırası korunur.
  GDA’da SOP standarttır.
- CBAM kanal ve uzamsal ağırlıklandırmayı ardışık olarak uygular.
  DANet uzamsal ve kanal bağımlılıklarını ayrı modüllerle modeller.
  Bunlar motivasyondur. GDA eğitimsiz bir CAM projeksiyonudur.
  [CBAM](https://www.ecva.net/papers/eccv_2018/papers_ECCV/html/Sanghyun_Woo_Convolutional_Block_Attention_ECCV_2018_paper.php)
  · [DANet](https://openaccess.thecvf.com/content_CVPR_2019/html/Fu_Dual_Attention_Network_for_Scene_Segmentation_CVPR_2019_paper.html)
  · [EdgeCAM](https://doi.org/10.1016/j.eswa.2024.123501)
  · [Finer-CAM](https://arxiv.org/abs/2501.11309)

### 18.1 Envanter ve ön kontrol

Bu değişikliklerin bulunduğu çalışma ağacını ve mevcut sanal ortamı kullanın.
§17’deki CASIA audit’i train/val overlap sayılarını ve 0369 kaydını
üretmelidir. §13’teki COVERAGE build kaydı doğrulanır. SG ön kontrolü
checkpoint içeriklerini açmaz. GDA sıralı 100 checkpoint SHA256’sını
okur. Her iki koşu gerçek görüntü/GT kimliklerini, native boyutu, CECAM
CAM durumunu ve MCG cache’ini denetler.

```bash
cd ~/Desktop/ClassActivationMap
source .venv/bin/activate
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python -m unittest discover -s tests -p 'test_attention_experiments.py' -v
python -m unittest discover -s tests -v
python scripts/run_full_benchmark.py --verify-only
```

Envanter bütün veri setlerini yoklar. Bir veri seti engellendiğinde diğer
veri setleri denetlenir. Çıkış kodu 1, en az bir engeli veya hatayı bildirir.
`results/00_metadata/full_benchmark_progress.json` ve
`full_benchmark_logs/` her aşamanın kısa durumunu ve varsa log yolunu verir.
Belirli bir audit seçmek için `--audit casia_v1_benchmark=/tam/yol/audit.json`
kullanılabilir. Tamamlanmış CASIA baseline kendi audit yolunu sabitler.

Columbia, IMD2020 ve NIST16 için §17.4 envanterini kullanın. Yetkili kaynak,
GT semantiği ve doğru sürüm doğrulandıktan sonra aynı `audit_benchmarks.py
external` komutuna `--reviewed-manifest`, `--reviewed-source`,
`--mask-root` ve `--confirm-source-provenance` ekleyin. IMD2020 için
`--reference-pairs`, NIST16 için yayımlanmış
[sabit NIST16.txt](https://github.com/dong03/MVSS-Net/blob/cc2aed77a823723015f95e4a6a3e344f3ddb7ccc/data/NIST16.txt)
ile `--published-index` verin. GT ve edinim kanıtı yoksa onay vermeyin.
Doğrulanmış audit’i tam çalıştırıcıya `--audit DATASET=PATH` ile bağlayın.
Columbia fake-only sonuçları ayrı kalır.

### 18.2 Pilot, tam koşu ve devam

```bash
python scripts/run_attention_benchmark.py --dataset casia_v2_val --pilot attention_check --verify-only
python scripts/run_attention_benchmark.py --dataset casia_v2_val --pilot attention_check

python scripts/run_full_benchmark.py --dataset casia_v2_val --run-missing-baselines
python scripts/run_full_benchmark.py --run-missing-baselines
```

Pilot iki gerçek ve iki sahte örneği manifest sırasıyla seçer, aynı
100 epoch dizisini kullanır ve ana tabloya girmez. Örnek kimlikleri,
epoch listesi ve GDA ağırlıklarının gözlenen değişkenliği
`results/00_metadata/attention_pilots/<dataset>/<pilot>/` altında tutulur.
Kesilen pilot için aynı komuta `--resume` ekleyin. Tekrar koşusu ayrı
bir pilot adıyla açılabilir. Tam başlatıcı her yeni yöntem için uygun
durumdan devam eder. Tek bir yöntem için örnek devam komutu:

```bash
python scripts/run_attention_benchmark.py --dataset casia_v2_val --method gda_cecam --resume
```

Bir veri setinde MCG eksikse önce envanteri onaylayın ve o satırı
`--dataset <dataset> --run-missing-baselines --prepare-mcg` ile başlatın.
Mevcut cache doğrulanır ve aynı paylaşım dizininde yalnız eksik örnekler
üretilir. COVERAGE EdgeCAM eksikse §13’te incelenen SHA256’yı
`--coverage-review-sha256` ile verin ve düzeltme kökünü dışa aktarın.
Yeni yöntemlerin çalıştırıcısı MCG üretmez.

Yeni koşular `results/07_attention/<method>/<dataset>` ve komşu
`_sop`, `_sop_evaluation` dizinlerine yazar. SG için CAM dosyaları
kopyalanmaz. `_sop/selection_diagnostics.json` seçim, final maske, CAM
değişimi, sıfır harita ve Sobel durumunu sayar. Deney, değerlendirme
ve hash kayıtları tamamlanınca `benchmark_completed.json` üretir.
`_sop_evaluation/paired_diagnostics.json` ve varsa
`paired_pixel_differences.csv` eşleştirilmiş mutlak [0,1] farkları verir.
CASIAv1plus yeni GDA durumlarını tam protokol/kimlik eşliğiyle paylaşır.
Önceki koşu güvenle bağlanamıyorsa aynı sabit protokolle hesaplanır.
Ortak fake/GT ile aynı SOP girdileri bağımsız lokalizasyon tekrarı değildir.

Ana altı yöntemi ilgili benchmarkta tamamlayınca isteğe bağlı ayrı
ablation koşularını `--method gda_sobel`, `--method gda_channel_only` veya
`--method gda_spatial_only` ile başlatın. Birleşik koşu, tamamlanmış
GDA native CAM’ini kullanır.

### 18.3 Rapor

```bash
python scripts/build_experiment_summary.py --all --benchmark
cat results/00_metadata/full_benchmark.md
```

`full_benchmark.json` ve mevcut ana özet, doğrulanmış gerçek
`metrics.json` ve `per_image.csv` dosyalarından üretilir. Yedi sürümün
her birinde altı yöntem hücresi bulunur. Literatür satırları Zhou vd.
Tablo 1, 3 ve 4’ten gelir. Tablo 5 IoU, genel metrik sütununa alınmaz.
P-F1/IoU geçerli GT’li sahtelerde görüntü başına makro ortalamadır.
I-F1, duyarlılık ve özgüllüğün harmonik ortalamasıdır. C-F1, I-F1 ve
P-F1’in harmonik ortalamasıdır. NIST16 fake-only kapsamda image AUC,
I-F1, özgüllük ve C-F1 null olur.

## 19. Dengeli örnekleme ve ayrı benchmark

`train_edgecam_classifier.py --balanced-sampling` yalnızca train
etiketlerinden örnek ağırlığı `1 / sınıf_frekansı` hesaplar. Sampler,
deney seed'iyle başlayan ayrı bir RNG, replacement ve epoch başına
`len(train)` çekiliş kullanır. Val doğal dağılımda, sıralı ve
ağırlıksızdır. Seçenek yoksa eski shuffle kullanılır. Eğitimde
`run_metadata.json:sampling` kaydedilir. **Mevcut 100 checkpoint ile
benchmark çalıştırırken eğitim komutunu kullanmayın.**

### 19.1 Ubuntu: önce envanter, sonra benchmark

```bash
cd "$HOME/Desktop/ClassActivationMap"
git pull --ff-only
source .venv/bin/activate
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export CASIA_V2_ROOT="$HOME/edgecam_data/datasets/CASIA2_corrected/casia"
export CASIA_V2_MASK_ROOT="$CASIA_V2_ROOT/Gt"
export MCG_ROOT="$HOME/edgecam_tools/mcg/pre-trained"
COL_AUDIT="$HOME/edgecam_data/columbia_hifi_eval.C3Jt2A/audit.json"
BALANCED="results/02_balanced_benchmark"

python scripts/run_balanced_benchmark.py --verify-only --columbia-audit "$COL_AUDIT"
cat "$BALANCED/00_metadata/balanced_inventory.json"
```

`--verify-only` model inference, MATLAB veya SOP başlatmaz. Eksik cache,
veri, doğrulanmış audit veya checkpoint'i aşama bazında gösterir.
Bazı veri kümeleri engelliyse çıkış kodu 1 normaldir; diğerlerinin
hazır olup olmadığı envanterde ayrı yazılır. CASIAv1 ve CASIAv1plus için
§17 audit dizininden onaylı 0369 kaydı, COVERAGE için mevcut `forged`
build kaydı kullanılır. Özel audit seçimleri için
`--audit casia_v1_benchmark=/tam/yol/casia_v1_benchmark.json` gibi bir
argüman ekleyin; aynı seçenek IMD2020 ve NIST16 onay kayıtları için de
kullanılır.

Columbia audit'i, resmî 183 authentic / 180 spliced dağıtımını ve
gözden geçirilmiş HiFi bölge maskelerini bağlayan §17.4 audit şemasında
olmalıdır. Eski `audit.json` yalnız bir ön inceleme kaydıysa, kayıtlı
özgün görüntü kökünü, HiFi maske kökünü ve hash'li incelenmiş manifesti
kullanarak **yeni bir doğrulama kaydı** yazın. Bu üç yol eski kayıttan
doğrulanmadan komutu çalıştırmayın:

```bash
COL_VERIFIED="$HOME/edgecam_data/columbia_hifi_eval.C3Jt2A/verified_benchmark_audit.json"
python scripts/audit_benchmarks.py external --dataset columbia_full \
  --image-root "${COL_IMAGE_ROOT:?incelenmiş özgün Columbia görüntüleri}" \
  --mask-root "${COL_MASK_ROOT:?incelenmiş HiFi bölge maskeleri}" \
  --reviewed-manifest "${COL_MANIFEST:?incelenmiş hash içeren manifest}" \
  --reviewed-source "$COL_AUDIT" --confirm-source-provenance --output "$COL_VERIFIED"
# Sadece doğrulama başarılı olduysa:
COL_AUDIT="$COL_VERIFIED"
```

```bash
python scripts/run_balanced_benchmark.py --resume --prepare-mcg \
  --columbia-audit "$COL_AUDIT"
cat "$BALANCED/00_metadata/balanced_benchmark.md"
```

Bu komut CASIAv2 val'i önce işler. Ardından kayıtlı diğer kümelerde
EdgeCAM, Finer-CAM, Map Average, Contrastive EdgeCAM, SG-CECAM ve
GDA-CECAM çalışır. Yalnız seçili bir küme için ör.
`--dataset coverage_hifi_test` eklenebilir; validation referansı yine
önce doğrulanır. `--prepare-mcg` denetlenmiş ortak cache'te yalnız eksik
adayları üretir. İstenmezse seçeneği kaldırın. MATLAB `uint16` TIFF
girdisini tam aralık ölçeklemeyle, boyutu değiştirmeden `im2uint8` ile
dönüştürür. Geçerli eski cache yeniden üretilmez. CASIAv2 val maskeleri
`evaluate.py` ile aynı `L > 0` semantiğinde denetlenir; diğer
benchmark'larda binary maske kuralı korunur.
Columbia cache'i başka bir etiketle kaydedildiyse,
`COLUMBIA_MCG_CACHE_TAG` ile ortak MCG kökü altındaki mevcut cache
klasörünün adını verin. Her örnek için kimlik, görüntü hash'i, boyut
ve 50 aday yeniden doğrulanır; eşleşme varsayılmaz.

Aynı komut kesintiden sonra kullanılabilir. Değişen checkpoint, config,
manifest, kaynak maske veya proposal kimliği eski çıktıyla sessizce
birleşmez. Çıktılar ayrı kökte, loglar `00_metadata/balanced_logs/`
altındadır; standart `experiment_summary.md/json` ve `full_benchmark.md/json`
de üretilir. Karekök SOP bu branch'te yoktur; diğer SOP sürümleri onun
yerine çalıştırılmaz.

`balanced_benchmark.md/json` her modelin kayıtlı varsayılan kararı ile
kendi CASIAv2 val skorlarında en yüksek I-F1'yi veren, eşitlikte daha
özgül `fake_score >= eşik` kararını ayrı gösterir.
`operating_points.json`, seçimi validation CSV ve checkpoint seti
hash'lerine bağlar. Bu karar CAM epoch kapısını (0.5) veya SOP'yi
**değiştirmez**. Eski metrikler karşılaştırma için salt okunur; eski
checkpoint gerekmez. Arşivdeki Columbia EdgeCAM koşusu için opsiyonel
`--legacy-columbia-edgecam /tam/yol/cam_dizini` kullanılabilir
(kardeş `_sop` ve `_sop_evaluation` dizinleri varsa okunur).
Hash'li GT, manifest veya piksel/yöntem protokolü uyuşmazsa piksel
farkı verilmez. Verilen farklar dengeli − eski, [0,1] metrik ölçeğindedir.

### 19.2 Eski checkpoint'leri denetimli kaldırma

Bu adım ancak dengeli CASIAv2 val EdgeCAM tamamlandıktan ve eski
checkpoint kullanan işler bittikten sonra Ubuntu'da uygulanır. Eski
sonuçları okumak için checkpoint silmek gerekmez.

```bash
PLAN="$BALANCED/00_metadata/legacy_checkpoint_plan_$(date -u +%Y%m%dT%H%M%SZ).json"
python scripts/retire_legacy_checkpoints.py --plan "$PLAN"
cat "$PLAN"
```

Plan yalnız eski `results/01_shared_training/checkpoints` içindeki
sayısal epoch dosyalarını ve varsa `best_validation_f1.pt` dosyasını
listeler; hiçbir dosyayı silmez. Dosya adlarını, toplam baytı ve her
SHA-256 özetini inceleyin. **Kalıcı silmeyi gerçekten istiyorsanız**
plan çıktısındaki `plan_file_sha256` değerini girin:

```bash
read -r -p 'İncelenen plan_file_sha256: ' LEGACY_PLAN_SHA256
python scripts/retire_legacy_checkpoints.py --apply "$PLAN" --confirm-sha256 "$LEGACY_PLAN_SHA256"
```

Uygulama dengeli 1–100 serisini, validation checkpoint referansını ve
eski dosyaların değişmediğini tekrar doğrular. Makbuz `00_metadata/`
altına yazılır. Hiçbir dizin, veri seti, CAM, SOP, MCG veya metrik silinmez.

## 20. DANet-EdgeCAM — yalnız COVERAGE

[Fu vd., CVPR 2019, §3.2–3.4 ve Şekil 3](https://arxiv.org/pdf/1809.02983):
paralel PAM (`HW×HW`) ve kanal dikkati (`C×C`), satır softmax'i,
öğrenilebilir sıfır başlangıçlı ölçekler ve artık bağlantılar. Bu
uyarlama `features.7` sonrasına (512 girişte 16×16, C=320) eklenir;
iki dalın ortalaması başlangıçta donmuş sınıflandırıcının çıkışını
korur. PAM, sorgu başına tüm anahtarlara bakar; 64 sorguluk parçalar
backward'da yeniden hesaplanır. Bu, makalenin piksel denetimli
segmentasyon eğitiminin tekrarı değildir.

### 20.1 Ubuntu: disk ve çalışan işler (silmez)

```bash
cd "$HOME/Desktop/ClassActivationMap"
source .venv/bin/activate
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python scripts/audit_danet_disk.py | tee "$HOME/danet_disk_before_$(date -u +%Y%m%dT%H%M%SZ).log"
```

Denetim proje/veri disklerini, RAM'i, sonuç ve checkpoint boyutlarını,
ortak MCG cache'ini, aynı kullanıcıya ait açık yolları ve IMD2020 ile
ilişkili olası ara dizin/arşivleri listeler. Eşleşen süreç olmaması,
IMD2020'nin durduğunu tek başına kanıtlamaz; terminal veya iş kuyruğu
da kontrol edilmeli. Boyutlar diske ayrılan bayttır ve iç içe yollar
toplanmamalıdır. Kesin silme listesi, açık dosya kontrolü, gerekçeler ve
tahmini kazanım kullanıcı onayı olmadan uygulanmaz. Eski EdgeCAM/GDA
sonuçlarını, metrikleri, config'leri, checkpoint'leri ve COVERAGE MCG
cache'ini koruyun. Onaylı bir temizlik sonrasında tekrar
`df -h -- "$PWD" "$HOME/edgecam_data"` ile gerçek boş alanı ölçün.

### 20.2 Gerçek checkpoint ile GPU pilotu ve doğrulama

Önce denetimi inceleyin ve diskte yeterli boş alan olduğunu doğrulayın.
Pilot sentetik iki sınıf etiketiyle çalışır; dosyadaki CNN ağırlıklarını
değiştirmez. GPU pilotunu tam eğitim batch'i ile çalıştırın:

```bash
DANET_OUT=results/08_danet
BASE_CKPT=results/01_balanced_training/checkpoints/epoch_100.pt
PILOT="$DANET_OUT/pilot_cuda_$(date -u +%Y%m%dT%H%M%SZ).json"
python scripts/run_danet_edgecam.py pilot --device cuda:0 --pilot-batch 8 \
  --pilot-base "$BASE_CKPT" --pilot-report "$PILOT"
cat "$PILOT"
python scripts/run_danet_edgecam.py verify-only
```

Başarı için iki dal ve PAM Q/K/V projeksiyonlarında geçerli gradyan,
sıfır olmayan 512×512 EdgeCAM ve eğitim/CAM için ayrı CUDA allocated
ve reserved tepe baytları beklenir. CPU pilotunda bu iki değer null;
CPU kaydı COVERAGE işini başlatamaz. Ön kontrol §19'daki dengeli
EdgeCAM ve GDA-CECAM kayıtlarını aynı 100 checkpoint, COVERAGE
manifesti/GT, MCG accurate top-50 ve SOP Eq. 7–8 ile doğrular.
Eksik veya değişmiş kanıtı kabul etmez ve MCG üretmez. İlk dizin,
checkpoint veya audit yolu farklıysa `--baseline-root`,
`--checkpoint-dir`, `--mcg-root` ve `--coverage-audit` seçenekleri
vardır. Referans koşu kayıtları yoksa önce mevcut §19 COVERAGE
artefaktlarını bulun ve doğrulayın; bu komut diğer yöntemleri
başlatmaz. Checkpoint adı sıfır dolgulu değilse `BASE_CKPT` için kayıtlı
100. epoch'un gerçek dosya adını kullanın.
PAM bellek sınırına ulaşırsa config'deki `pam_query_chunk_size` değerini
azaltıp GPU pilotunu yeni bir rapora tekrar alın; bu değişiklik her
sorgunun anahtar kümesini veya softmax normalizasyonunu değiştirmez.

### 20.3 Üç yöntem ve sonuç tablosu

```bash
python scripts/run_danet_edgecam.py coverage --device cuda:0 --pilot-report "$PILOT"
cat "$DANET_OUT/comparison.md"
```

Aynı CASIAv2 train/val manifesti, ters frekans örneklemesi, seed 42,
eğitim görüntü artırmaları ve ArcFace görüntü etiketli loss kullanılır.
Yalnız yeni attention parametreleri, sabit AdamW ve beş epoch ile
eğitilir (ayrıntılar `configs/experiment_danet_edgecam.toml`). CNN ve
ArcFace donuktur; COVERAGE ne kayıp ne ayar seçimi için kullanılır.
DANet, donmuş 100. epoch CNN + beş adaptör snapshot'ıyla aynı EdgeCAM
projeksiyonu/katmanı ve 0.5 epoch kapısını kullanır. EdgeCAM/GDA'nın
100 CNN snapshot'ıyla farkı nedeniyle bu saf dikkat ablation'ı değildir.
Aynı komut adaptör eğitimi ve CAM'i kaldığı yerden sürdürür.

Tablo P-F1, IoU ve her yöntemde aynı kapsamda ölçülen salt-okunur SOP
+ piksel değerlendirme süresini verir. MCG üretimi, CAM çıkarımı ve
eğitim bu süreye dahil değildir. DANet eğitim/CAM süreleri ayrı
kaydedilir; kesinti CAM süresinin bir bölümünü kayıtsız bırakabilir.
SOP tekrarı eski ve yeni maskeler ile piksel sayılarını doğrular.
`comparison.json` ve `paired_pixel_f1.csv` eşleştirilmiş farkları içerir.
COVERAGE daha önce incelenmiş bir test kümesidir; kör test değildir.

### 20.4 Eğitim yapmadan Columbia (363 / 180)

```bash
cd "$HOME/Desktop/ClassActivationMap"
source .venv/bin/activate
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python scripts/run_danet_edgecam.py verify-only --dataset columbia_full &&
python scripts/run_danet_edgecam.py columbia --device cuda:0 &&
cat results/08_danet_columbia/comparison.md
```

Varsayılanlar: dengeli benchmark'ın kaydettiği Columbia + HiFi audit'i,
ortak MCG cache'i, `results/01_balanced_training/checkpoints` ve
`results/08_danet/adapter_training` altındaki beş COVERAGE adaptörü.
Özelleştirme gerekirse her iki komuta da aynı `--columbia-audit`,
`--adapter-root`, `--baseline-root`, `--checkpoint-dir` veya `--mcg-root`
seçeneklerini verin. Farklı bir Columbia cache etiketi için §19'daki
`COLUMBIA_MCG_CACHE_TAG` ayarını aynen koruyun. Ön kontrolü geçmeden
başlamaz; checkpoint eğitmez, MCG üretmez, COVERAGE çıktısına yazmaz.
Sonuç dizinindeki `paired_pixel_f1.csv` iki referansa karşı 180 eşleştirilmiş
görüntü farkını, `comparison.json` bunların ortalamasını ve iki metriği içerir.

### 20.5 Eğitim yapmadan CASIAv1 test ve CASIAv2 doğrulama

```bash
cd "$HOME/Desktop/ClassActivationMap"
source .venv/bin/activate
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
for dataset in casia_v1_benchmark casia_v2_val; do
  python scripts/run_danet_edgecam.py verify-only --dataset "$dataset" &&
  python scripts/run_danet_edgecam.py casia --dataset "$dataset" --device cuda:0
done
python scripts/build_all_results.py
```

CASIA sonuçları `results/08_danet_casia_v1_benchmark/` ve
`results/08_danet_casia_v2_val/` altına ayrı yazılır. Ön kontrol,
COVERAGE’dan alınan beş adaptörü ve donmuş CNN’i, Columbia tamamlanma
kaydındaki SHA-256 değerlerine bağlar. CASIAv1 kendi onaylı audit ve
ortak CASIA MCG cache’ini (1.720/920), CASIAv2 kendi validation
manifest ve cache’ini (901/219) kullanır. CNN ve adaptör eğitimi veya MCG
üretimi yapılmaz. Mevcut dengeli EdgeCAM/GDA sonuçları aynı manifest,
GT, checkpoint ve SOP ile hash üzerinden doğrulanır. CASIAv1plus,
IMD2020 ve NIST16 bu komutla çalıştırılmaz.

`results/00_metadata/all_results.md` kayıtlı eski/dengeli, DANet ve
karekök SOP metriklerini bir araya getirir; eksik ölçümler `Test edilmedi`
olarak görünür. Alışılmadık adla saklanmış bir karekök ölçümünü
`--sqrt-metrics casia_v2_val=results/YOL/metrics.json` ile ekleyebilirsiniz.

## 21. Eski eğitim protokolüyle üç seed

```bash
bash scripts/run_legacy_three_seeds.sh --plan
bash scripts/run_legacy_three_seeds.sh
```

Plan salt okunurdur: eski seed'i `results/01_shared_training/` altında
kayıtlı config, manifest ve eğitim metadata'sından doğrular. Model
hâlâ varsa checkpoint ve tamamlanma kayıtlarını denetler. Yalnız
aynı hash'lere bağlı, doğrulanmış sonuçları yeniden kullanır.
Eski model yoksa o seed engelli kalır; kayıtlı protokol sağlamsa
diğer iki seed bağımsız devam edebilir. Yeni TOML kopyalarında yalnız
seed değişir. ImageNet başlangıç ağırlığı zaten yerel Torch cache'inde
olmalıdır; betik indirme yapmaz. CNN'in 100 epoch eğitimi kaldığı yerden
devam etmez; yarım bir deneme korunur ve sadece o seed için yeni
`cnn_training/attempt-*` dizini açılır. DANet adaptörü epoch bazında devam eder.

Veri ve MCG adayları oluşturulmaz. Gerektiğinde mevcut onaylı
girdiyi örneğin `--audit columbia_full=/tam/yol/audit.json` ile verin.
IMD2020 ve NIST16 doğrulanmadıkça ölçülmez. CNN ve DANet eğitimleri
ters frekans örneklemesi kullanmaz. DANet her seed'in donmuş son
CNN checkpoint'iyle, yalnız görüntü etiketleriyle beş adaptör epoch'u
eğitir ve aynı ağırlıkları o seed'in bütün veri kümelerinde kullanır.

Karekök SOP'nin özgün formülü/çalıştırıcısı bu çalışma ağacında yoktur.
Özgün deneyin Python skorlayıcısı varsa aynı komuta `--sqrt-scorer /tam/yol/original.py`
ekleyin. Bu güvenilir dosya, mevcut `select_object_proposal` ile aynı
imzayı ve `SOPResult` sözleşmesini sunmalıdır; CAM ve sabit MCG maskeleri
dışında görüntü etiketi veya piksel GT aktarılmaz. Kaynak SHA-256'sı
kaydedilir. Kaynak sağlanmazsa ayrı karekök satırı boş kalır.

Loglar: `results/09_legacy_three_seeds/logs/attempt-*.log`; seed/benchmark
logları ve çıktıları `results/09_legacy_three_seeds/seed_*/` altında.
Toplu raporlar: `results/raporlar/eski_protokol_uc_seed.md` ve `.csv`.
Eksik işler nedeniyle koşu sonunda çıkış kodu 1 olabilir; hazır bağımsız
aşamalar ve tamamlanan metrikler yine kaydedilir.
