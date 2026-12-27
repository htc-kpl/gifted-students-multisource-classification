"""Target-specific candidate columns, scaling, feature limits, sampling and seeds."""

PROCESS_FEATURES_12 = [
    "Toplam_Gorev_Suresi", "Ortalama_Sure", "Medyan_Sure", "Std_Sure",
    "Dogruluk_Orani", "Toplam_Dogru", "Toplam_Cevap_Degistirme",
    "IlkTiklama_Dogru_Sayisi", "Yanlistan_Dogruya", "Dogrudan_Yanlisa",
    "Tereddut_Orani", "Durtusellik_Indeksi",
]

PROCESS_FEATURES_10 = [f for f in PROCESS_FEATURES_12 if f not in ("Std_Sure", "IlkTiklama_Dogru_Sayisi")]

PROCESS_FEATURES_7 = [
    "Toplam_Gorev_Suresi", "Ortalama_Sure", "Medyan_Sure",
    "Dogruluk_Orani", "Toplam_Dogru", "Toplam_Cevap_Degistirme", "Dogrudan_Yanlisa",
]

DEMOGRAPHICS = ["Sinif", "Cinsiyet"]

FEATURE_POOLS = {
    "teacher_adhd": ["OgrenciDEHB_Toplam", "Kaygi_Toplam", "Mukemmeliyetcilik_Toplam",
                     "BCDO_Toplam"] + PROCESS_FEATURES_12 + DEMOGRAPHICS,
    "teacher_bcdo": ["OgrenciDEHB_Toplam", "Kaygi_Toplam", "Mukemmeliyetcilik_Toplam",
                     "Vanderbilt_Toplam", "Vanderbilt_Dikkatsizlik", "Vanderbilt_HiperDurt"]
                    + PROCESS_FEATURES_7 + DEMOGRAPHICS,
    "anxiety": ["Mukemmeliyetcilik_Toplam", "Mukemmeliyetcilik_Kendine", "Mukemmeliyetcilik_Sosyal",
                "OgrenciDEHB_Toplam", "Vanderbilt_Toplam", "BCDO_Toplam"]
               + PROCESS_FEATURES_10 + DEMOGRAPHICS,
    "student_adhd": ["Kaygi_Toplam", "Mukemmeliyetcilik_Kendine", "Mukemmeliyetcilik_Sosyal",
                     "Vanderbilt_Toplam", "Vanderbilt_Dikkatsizlik", "Vanderbilt_HiperDurt",
                     "BCDO_Toplam"] + PROCESS_FEATURES_10 + DEMOGRAPHICS,
    "perfectionism": ["Kaygi_Toplam", "OgrenciDEHB_Toplam", "Vanderbilt_Toplam", "BCDO_Toplam"]
                     + PROCESS_FEATURES_12 + DEMOGRAPHICS,
}

TARGET_SETTINGS = {
    "teacher_adhd":  dict(scaler="robust",   k_best=10, sampler="jitter",  design="fixed_5x5", seed=20260823),
    "teacher_bcdo":  dict(scaler="standard", k_best=8,  sampler="jitter",  design="fixed_5x5", seed=42),
    "anxiety":       dict(scaler="robust",   k_best=8,  sampler="jitter",  design="fixed_5x5", seed=42),
    "student_adhd":  dict(scaler="robust",   k_best=8,  sampler="jitter",  design="fixed_5x5", seed=42),
    "perfectionism": dict(scaler="robust",   k_best=10, sampler="bsmote",  design="fixed_5x5", seed=20260823),
}

JITTER_SIGMA = 0.03

BSMOTE_K = 5
