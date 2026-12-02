# Deney 4–5 durum kaydı

Yeni oturumda bu dosyayı, `git status --short` ve `git rev-parse HEAD`
çıktılarını okuyun. İlk tamamlanmamış aşamadan devam edin.

| Aşama | Sonuç | Sıradaki adım veya engel |
|---|---|---|
| Başlangıç denetimi | Yerel HEAD ve uzak main başlangıçta `533798095286c92042a8fb46636b2f807593920f`. Kullanıcının izlenmeyen `columbia_mask_preview.png` dosyası korundu. | Bu kayıt sonrasındaki kod commit’ini `git rev-parse HEAD` ile okuyun. |
| Deney 4 ve 5 | Kod hazır. SG mevcut CECAM CAM ve MCG’yi okur. GDA aynı kontrastif çıkarımın projeksiyonunu değiştirir. | Ubuntu ön kontrolü. |
| Test ve sentetik pilot | 142 test, 140 başarılı ve 2 CUDA atlandı. İki örnek ve üç sentetik checkpoint ile gerçek entry point, MCG fixture, sınıflandırma paritesi, kesinti/tekrar sonucu CAM ve maskeleri, rapor tamamlanma kaydı ve pilot izolasyonu doğrulandı. | Gerçek CASIAv2 pilotu bekliyor. |
| Windows envanteri ve rapor | Yedi sürümün ön kontrolü çalıştı. CUDA kullanılabilir değil ve Ubuntu artefaktları yerelde yok. `results/00_metadata/full_benchmark.md` ve JSON boş ölçüm hücreleriyle oluşturuldu. | Windows ilerleme kaydını Ubuntu sonuçlarıyla karıştırmayın/muadil saymayın. |
| CASIAv2 validation | Bekliyor. | Ubuntu manifest, kabul edilmiş GT, baseline CAM ve MCG doğrulaması. |
| CASIAv1 ve CASIAv1plus | Bekliyor. | Onaylı 0369 GT, §17 train/val overlap audit’i, CASIAv1plus için sabit Corel indeksi ve kaynak görüntüler. |
| COVERAGE | Bekliyor. | Ubuntu incelenmiş build kaydı, baseline ve MCG cache doğrulaması. |
| Columbia, IMD2020, NIST16 | Kaynak doğrulaması gerekli. | Sırasıyla resmî renkli dağıtım + bölge GT, gerçek/orijinal eşlemesi ve yetkili NC2016 + 564 örneklik indeks. |
| Gerçek ölçümler ve ablation | Başlatılmadı. | Önce altı ana çıkışı doğrulayın. Ardından istenirse ayrı ablation. |

İlk tamamlanmamış aşama Ubuntu envanteridir. `RUNBOOK_TR.md §18`
ortam, denetim, pilot, tam koşu, resume ve rapor komutlarını içerir.
`python scripts/run_full_benchmark.py --dataset casia_v2_val --verify-only`
ile başlayın. Ana sonuçları `results/00_metadata/full_benchmark.json`
ve `full_benchmark.md` dosyalarından doğrulayın.
