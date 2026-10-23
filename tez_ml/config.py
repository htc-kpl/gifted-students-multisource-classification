"""Fixed feature pools and analysis settings; no participant data."""
# ---------------------------------------------------------------------------
# LearnMate süreç özetleri (features.py'de üretilir)
# ---------------------------------------------------------------------------
PROCESS_FEATURES_12 = [
    "Toplam_Gorev_Suresi", "Ortalama_Sure", "Medyan_Sure", "Std_Sure",
    "Dogruluk_Orani", "Toplam_Dogru", "Toplam_Cevap_Degistirme",
    "IlkTiklama_Dogru_Sayisi", "Yanlistan_Dogruya", "Dogrudan_Yanlisa",
    "Tereddut_Orani", "Durtusellik_Indeksi",
]
# Kaygı ve öğrenci DEHB: süre SS ve ilk tıklama doğru sayısı havuz dışında (10 özet)
PROCESS_FEATURES_10 = [f for f in PROCESS_FEATURES_12 if f not in ("Std_Sure", "IlkTiklama_Dogru_Sayisi")]
# Öğretmen dikkat/BÇDÖ: 7 özet
PROCESS_FEATURES_7 = [
    "Toplam_Gorev_Suresi", "Ortalama_Sure", "Medyan_Sure",
    "Dogruluk_Orani", "Toplam_Dogru", "Toplam_Cevap_Degistirme", "Dogrudan_Yanlisa",
]
DEMOGRAPHICS = ["Sinif", "Cinsiyet"]

# Hedefe göre aday öznitelik havuzları (hedefi oluşturan ölçek DIŞARIDA bırakılır)
FEATURE_POOLS = {
    "teacher_adhd": ["OgrenciDEHB_Toplam", "Kaygi_Toplam", "Mukemmeliyetcilik_Toplam",
                     "BCDO_Toplam"] + PROCESS_FEATURES_12 + DEMOGRAPHICS,                  # 18
    "teacher_bcdo": ["OgrenciDEHB_Toplam", "Kaygi_Toplam", "Mukemmeliyetcilik_Toplam",
                     "Vanderbilt_Toplam", "Vanderbilt_Dikkatsizlik", "Vanderbilt_HiperDurt"]
                    + PROCESS_FEATURES_7 + DEMOGRAPHICS,                                     # 15
    "anxiety": ["Mukemmeliyetcilik_Toplam", "Mukemmeliyetcilik_Kendine", "Mukemmeliyetcilik_Sosyal",
                "OgrenciDEHB_Toplam", "Vanderbilt_Toplam", "BCDO_Toplam"]
               + PROCESS_FEATURES_10 + DEMOGRAPHICS,                                          # 18
    "student_adhd": ["Kaygi_Toplam", "Mukemmeliyetcilik_Kendine", "Mukemmeliyetcilik_Sosyal",
                     "Vanderbilt_Toplam", "Vanderbilt_Dikkatsizlik", "Vanderbilt_HiperDurt",
                     "BCDO_Toplam"] + PROCESS_FEATURES_10 + DEMOGRAPHICS,                    # 19
    "perfectionism": ["Kaygi_Toplam", "OgrenciDEHB_Toplam", "Vanderbilt_Toplam", "BCDO_Toplam"]
                     + PROCESS_FEATURES_12 + DEMOGRAPHICS,                                    # 18
}

# ---------------------------------------------------------------------------
# Hedefe özgü işlem düzeni
# ---------------------------------------------------------------------------
# Nihai analizde bütün hedeflerde design="fixed_5x5": model yapılandırmaları çapraz
# doğrulama öncesinde sabittir (öğretmen hedefleri: FIXED_PARAMS; kaygı, öğrenci DEHB,
# mükemmeliyetçilik: FINAL_SELECTED_PARAMS — Tablo 5 ve Tablo 6). Döngü içinde
# hiperparametre araması ya da örnekleyici seçimi yapılmaz.
TARGET_SETTINGS = {
    "teacher_adhd":  dict(scaler="robust",   k_best=10, sampler="jitter",  design="fixed_5x5", seed=20260823),
    "teacher_bcdo":  dict(scaler="standard", k_best=8,  sampler="jitter",  design="fixed_5x5", seed=42),
    "anxiety":       dict(scaler="robust",   k_best=8,  sampler="jitter",  design="fixed_5x5", seed=42),
    "student_adhd":  dict(scaler="robust",   k_best=8,  sampler="jitter",  design="fixed_5x5", seed=42),
    "perfectionism": dict(scaler="robust",   k_best=10, sampler="bsmote",  design="fixed_5x5", seed=20260823),
}
JITTER_SIGMA = 0.03
BSMOTE_K = 5
OUTER_SPLITS, OUTER_REPEATS, INNER_SPLITS = 5, 5, 4

# Bileşik seçim ölçütü ağırlıkları
COMPOSITE_WEIGHTS = {"roc_auc": 0.5, "macro_f1": 0.5}
COMPOSITE_WEIGHTS_PERF_SEARCH = {"roc_auc": 0.5, "macro_f1": 0.25, "balanced_accuracy": 0.25}

TARGET_LABELS_TR = {
    "teacher_adhd": "Öğretmen bildirimli dikkat ve davranış sorunları",
    "teacher_bcdo": "Öğretmen bildirimli BÇDÖ",
    "anxiety": "Kaygı",
    "student_adhd": "Öğrenci öz-bildirimli DEHB",
    "perfectionism": "Mükemmeliyetçilik",
}
