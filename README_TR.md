# Bilgi kaynakları ve sınıflandırma modelleri — analiz kodları

Bu depo, Hatice Küpeli, İbrahim Kuru ve Kerim Kürşat Çevik'in tezden üretilen
makalesinin analiz kodlarını ve seçilmiş örneklem düzeyindeki sonuçlarını içerir.
Sürüm: **1.0.0 — 23 Ekim 2026**.

**Hiçbir gerçek öğrenciye ait satır düzeyinde veri bu pakette bulunmaz.**
Adlar çıkarılmış analiz dosyaları da paylaşım kapsamının dışındadır.

Paylaşılanlar:

- Beş hedefin sabit yapılandırmalı sınıflandırma işlem hattı.
- Öğretmen hedefinde girdi çıkarma ve süreç/demografi karşılaştırmaları.
- Demografik göstergelerin korunduğu ek karşılaştırmalar ve öğrenci DEHB havuzları.
- Eğitim katındaki sınıf oranlarıyla hesaplanan referans ve Pearson korelasyon kodu.
- Cronbach alfa fonksiyonu, süreç göstergelerinin tanımları ve değişken sözlüğü.
- Seçilmiş toplu performans, önem, korelasyon ve güvenirlik sonuçları.
- Sabit bağımlılıklar, yapay test girdileriyle çalışan testler ve paket denetimi.

Paylaşılmayanlar: ham kayıtlar, ölçek yanıtları, öğrenci düzeyindeki puan ve
etiketler, demografi satırları, öğrenci kodları, bireysel tahmin ve olasılıklar,
katlardaki öğrenci listeleri, eğitilmiş modeller, küçük hücreli dağılım/örtüşme
tabloları, kaynak veri dosyalarının parmak izleri ve özel dosya yolları.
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
