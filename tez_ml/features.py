"""LearnMate ham kayıtlarının öğrenci düzeyinde özetlenmesi.

Ham yapı: 8 etkinlik x 8 soru = 64 soru; her soru için 12 kayıt türü
(CevapDeğiştirmeSayısı, CevapDoğruMu, ToplamSüre, İlkCevapİşaretlemeSüresi,
CevaplamaSüresi, SonCevapİşaretlemeSüresi, İlkTıklamaDoğru, İlkTıklamaYanlış,
İlkTıklamaDoğruSonraYanlışCevapSeçildi, İlkTıklamaDoğruSonraYineDoğru,
İlkTıklamaYanlışSonraDoğru, İlkTıklamaYanlışSonraYineYanlış) -> 768 sütun.

Özet göstergeler (tez Yöntem bölümüyle aynı tanımlar):
    Toplam_Gorev_Suresi      = sum_q t_iq
    Ortalama_Sure / Medyan_Sure / Std_Sure  (soru başına süre)
    Dogruluk_Orani           = n_dogru / n_gecerli_soru
    Toplam_Dogru             = n_dogru
    Toplam_Cevap_Degistirme  = sum_q c_iq   (c_iq: ilk seçimden sonraki değişiklik sayısı)
    IlkTiklama_Dogru_Sayisi  = sum_q f_iq
    Yanlistan_Dogruya, Dogrudan_Yanlisa (geçiş sayıları)
    Tereddut_Orani           = sum_q ilkCevapSuresi_iq / sum_q t_iq
    Durtusellik_Indeksi      = ortalama( ilk tıklaması yanlış soru oranı,
                                          en az bir kez yanıtı değiştirilen soru oranı (c_iq > 0),
                                          doğrudan yanlışa geçiş oranı )

Nihai veri dosyalarında CevapDeğiştirmeSayısı alanı ilk seçimden sonraki değişiklik
sayısıdır (ham "seçim sayısı" − 1; bkz. Düzeltme_Kaydı) ve bütün öğrencilerde 64 soruda
geçerli doğruluk kaydı vardır; payda 64'tür. Aralık dışı doğruluk değerlerini eksik sayan
maskeleme yalnız güvence olarak korunmuştur. Bu modül dosya okumaz veya yazmaz.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RECORD_TYPES = {
    "change": "CevapDeğiştirmeSayısı",
    "correct": "CevapDoğruMu",
    "total_time": "ToplamSüre",
    "first_time": "İlkCevapİşaretlemeSüresi",
    "answer_time": "CevaplamaSüresi",
    "last_time": "SonCevapİşaretlemeSüresi",
    "first_correct": "İlkTıklamaDoğru",
    "first_wrong": "İlkTıklamaYanlış",
    "c2w": "İlkTıklamaDoğruSonraYanlışCevapSeçildi",
    "c2c": "İlkTıklamaDoğruSonraYineDoğru",
    "w2c": "İlkTıklamaYanlışSonraDoğru",
    "w2w": "İlkTıklamaYanlışSonraYineYanlış",
}


# Tablo 8'deki satır sırası
PROCESS_TABLE_ORDER = [
    "Toplam_Gorev_Suresi", "Ortalama_Sure", "Medyan_Sure", "Std_Sure", "Dogruluk_Orani",
    "Toplam_Dogru", "Toplam_Cevap_Degistirme", "IlkTiklama_Dogru_Sayisi", "Yanlistan_Dogruya",
    "Dogrudan_Yanlisa", "Tereddut_Orani", "Durtusellik_Indeksi",
]


def _cols(df: pd.DataFrame, suffix: str) -> list[str]:
    # Tam eşleşme: örn. 'İlkTıklamaDoğru' ile 'İlkTıklamaDoğruSonra...' karışmasın
    return [c for c in df.columns if str(c).startswith("AnaKategori") and str(c).split(", ")[-1] == suffix]


def quality_report(raw: pd.DataFrame) -> dict:
    """Ham LearnMate sütunları için veri kalitesi özeti."""
    proc = [c for c in raw.columns if str(c).startswith("AnaKategori")]
    zero_var = [c for c in proc if raw[c].nunique(dropna=True) <= 1]
    corr = raw[_cols(raw, RECORD_TYPES["correct"])]
    out_of_range = int(((corr != 0) & (corr != 1) & corr.notna()).sum().sum())
    fc, fw = raw[_cols(raw, RECORD_TYPES["first_correct"])], raw[_cols(raw, RECORD_TYPES["first_wrong"])]
    complement_viol = int(((fc.values + fw.values) != 1).sum())
    chg = raw[_cols(raw, RECORD_TYPES["change"])]
    corr_n = corr.notna().sum(axis=1)
    return {
        "ham_surec_sutunu": len(proc),
        "ogrenci_basina_gecerli_dogruluk_min": int(corr_n.min()),
        "ogrenci_basina_gecerli_dogruluk_max": int(corr_n.max()),
        "degisiklik_sayisi_0_olan_kayit_orani": round(float((chg.values == 0).mean()), 4),
        "sifir_varyansli_sutun": len(zero_var),
        "aralik_disi_CevapDogruMu": out_of_range,
        "ilk_tiklama_tamamlayicilik_ihlali": complement_viol,
    }


def summarize_learnmate(raw: pd.DataFrame) -> pd.DataFrame:
    """768 ham sütunu 12 öğrenci düzeyi özete indirger."""
    t = raw[_cols(raw, RECORD_TYPES["total_time"])].apply(pd.to_numeric, errors="coerce")
    ft = raw[_cols(raw, RECORD_TYPES["first_time"])].apply(pd.to_numeric, errors="coerce")
    corr = raw[_cols(raw, RECORD_TYPES["correct"])].apply(pd.to_numeric, errors="coerce")
    corr = corr.where(corr.isin([0, 1]))  # aralık dışı -> eksik
    chg = raw[_cols(raw, RECORD_TYPES["change"])].apply(pd.to_numeric, errors="coerce")
    fc = raw[_cols(raw, RECORD_TYPES["first_correct"])].apply(pd.to_numeric, errors="coerce")
    fw = raw[_cols(raw, RECORD_TYPES["first_wrong"])].apply(pd.to_numeric, errors="coerce")
    c2w = raw[_cols(raw, RECORD_TYPES["c2w"])].apply(pd.to_numeric, errors="coerce")
    w2c = raw[_cols(raw, RECORD_TYPES["w2c"])].apply(pd.to_numeric, errors="coerce")

    n_q = t.shape[1]
    n_valid = corr.notna().sum(axis=1).replace(0, np.nan)
    total_time = t.sum(axis=1)

    out = pd.DataFrame(index=raw.index)
    out["Toplam_Gorev_Suresi"] = total_time
    out["Ortalama_Sure"] = t.mean(axis=1)
    out["Medyan_Sure"] = t.median(axis=1)
    out["Std_Sure"] = t.std(axis=1)
    out["Toplam_Dogru"] = corr.sum(axis=1)
    out["Dogruluk_Orani"] = corr.sum(axis=1) / n_valid
    out["Toplam_Cevap_Degistirme"] = chg.sum(axis=1)
    out["IlkTiklama_Dogru_Sayisi"] = fc.sum(axis=1)
    out["Yanlistan_Dogruya"] = w2c.sum(axis=1)
    out["Dogrudan_Yanlisa"] = c2w.sum(axis=1)
    out["Tereddut_Orani"] = ft.sum(axis=1) / total_time.replace(0, np.nan)
    out["Durtusellik_Indeksi"] = (
        fw.sum(axis=1) / n_q
        + (chg > 0).sum(axis=1) / n_q
        + c2w.sum(axis=1) / n_q
    ) / 3.0
    return out
