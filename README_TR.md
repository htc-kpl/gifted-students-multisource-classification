# Bilgi kaynakları ve sınıflandırma modelleri — analiz kodları

Bu depo, Hatice Küpeli, İbrahim Kuru ve Kerim Kürşat Çevik'in tezden üretilen
makalesinin analiz kodlarını ve seçilmiş örneklem düzeyindeki sonuçlarını içerir.
**Temel sürüm 1.1.0 · 27 Aralık 2026**

Bu çalışma kopyası, 28 Aralık tarihli makalenin eşik analizlerini içerir.

**Hiçbir gerçek öğrenciye ait satır düzeyinde veri bu pakette bulunmaz.**
Adlar çıkarılmış analiz dosyaları da paylaşım kapsamının dışındadır.

## Ek analizler

[Ek analiz kodları](revision_analyses/README.md) Tablo 4, 5, 8 ve A21–A27
ile ilişkilidir. Tablo 4’te algoritma her dış eğitim grubunda üç iç kat
kullanılarak seçilir. Tablo 5–8 ilk karşılaştırmadaki sabit modelleri gösterir.
[Ayrı bir komutla çalışan eşik analizi](revision_analyses/README.md#tables-a26-and-a27),
özgün eşiklerle tek boyutlu, iki kümeli K-means eşiklerini karşılaştırır.
Tablo A26 grup üyeliğinin kararlılığını, Tablo A27 ise aynı ridge tahminlerinin
iki farklı etiketleme kuralı altındaki ROC-AUC değerlerini gösterir.

Ek analizler için yalnızca kod paylaşılmıştır. Depodaki `results/` klasörü
ilk sürümün toplu sonuçlarını içerir. Ek analizlerin ürettiği yerel dosyalar
küçük gruplara ilişkin sayılar içerebilir ve erişimi kısıtlı tutulmalıdır.

## Depo içeriği

- Beş hedefin sabit yapılandırmalı sınıflandırma işlem hattı.
- Öğretmen hedefinde girdi çıkarma ve süreç/demografi karşılaştırmaları.
- Demografik göstergelerin korunduğu ek karşılaştırmalar ve öğrenci DEHB havuzları.
- Eğitim katındaki sınıf oranlarıyla hesaplanan referans ve Pearson korelasyon kodu.
- Cronbach alfa fonksiyonu, süreç göstergelerinin tanımları ve değişken sözlüğü.
- Seçilmiş toplu performans, önem, korelasyon ve güvenirlik sonuçları.
- Sabit bağımlılıklar, örnek dizilerle çalışan testler ve paket denetimi.

Paylaşım dışında tutulan bilgiler arasında ham kayıtlar, ölçek yanıtları, öğrenci düzeyindeki puan ve
etiketler, demografi satırları, öğrenci kodları, bireysel tahmin ve olasılıklar,
katlardaki öğrenci listeleri, eğitilmiş modeller, küçük hücreli dağılım/örtüşme
tabloları, kaynak veri dosyalarının parmak izleri ve özel dosya yolları bulunur.
Ölçeklerin tam formları ve platformun kaynak kodu bu depoda değildir.

Kod, gerçek veriyi indirmez. Yetkili araştırmacı kendi özel verisini ve yeni
çıktılarını depo dışında tutarak çalıştırır. Ana giriş noktası her iki konumun
depo dışında olmasını denetler; bireysel tahmin dosyası oluşturmaz. Gerçek veri
olmadan kod testleri yapılabilir; makaledeki sayısal sonuçların yeniden
hesaplanması için ayrıca yetkilendirilmiş veri erişimi gerekir.

Kurulum, komutlar ve dosya yapısı [README.md](README.md) içindedir.
Yöntem [docs/METHODS.md](docs/METHODS.md), veri koruma kapsamı
[docs/PRIVACY.md](docs/PRIVACY.md) içinde açıklanmıştır.

Bu paket veri minimizasyonu gözetilerek hazırlanmıştır; hukuki uygunluk veya
anonimlik sertifikası değildir. Yeni dosya eklenmesi yeni bir paylaşım
değerlendirmesi gerektirir. Bu açıklama, mevcut dosyalarda öğrenci düzeyinde
veri paylaşılmadığı bilgisini değiştirmez.
