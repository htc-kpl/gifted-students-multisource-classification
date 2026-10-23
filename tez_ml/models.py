"""Model aileleri, sabit yapılandırmalar ve hiperparametre arama uzayları.

Beş model ailesi: SVM (RBF), Karar Ağacı, Rastgele Orman, MLP ve
scikit-learn GradientBoostingClassifier (XGBoost kullanılmamıştır).
"""
from __future__ import annotations

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

MODEL_NAMES_TR = {
    "svm": "Destek Vektör Makinesi",
    "dt": "Karar Ağacı",
    "rf": "Rastgele Orman",
    "mlp": "Çok Katmanlı Algılayıcı",
    "gb": "Gradyan Artırma",
}


def make_model(name: str, params: dict | None = None, seed: int = 42):
    p = dict(params or {})
    if name == "svm":
        return SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=seed, **p)
    if name == "dt":
        return DecisionTreeClassifier(class_weight="balanced", random_state=seed, **p)
    if name == "rf":
        return RandomForestClassifier(class_weight="balanced", random_state=seed, n_jobs=1, **p)
    if name == "mlp":
        return MLPClassifier(random_state=seed, **p)
    if name == "gb":
        return GradientBoostingClassifier(random_state=seed, **p)
    raise ValueError(name)


# ---------------------------------------------------------------------------
# Sabit yapılandırmalar (öğretmen DEHB ve öğretmen bildirimli BÇDÖ) — Tablo 5
# ---------------------------------------------------------------------------
FIXED_PARAMS = {
    "teacher_adhd": {
        "svm": dict(C=2.0, gamma="scale"),
        "dt": dict(max_depth=3, min_samples_split=6),
        "rf": dict(n_estimators=100, max_depth=3),
        "mlp": dict(hidden_layer_sizes=(16, 8), alpha=0.1, max_iter=1000),
        "gb": dict(n_estimators=40, max_depth=2, learning_rate=0.05),
    },
    "teacher_bcdo": {
        "svm": dict(C=2.0, gamma="scale"),
        "dt": dict(max_depth=3, min_samples_split=6),
        "rf": dict(n_estimators=100, max_depth=3),
        "mlp": dict(hidden_layer_sizes=(16, 8), alpha=0.1, learning_rate_init=0.01, max_iter=500),
        "gb": dict(n_estimators=40, max_depth=2, learning_rate=0.05),
    },
}

# ---------------------------------------------------------------------------
# İç ızgara arama uzayları (kaygı ve öğrenci öz-bildirim DEHB – iç içe CV)
# ---------------------------------------------------------------------------
GRIDS = {
    "anxiety": {
        "svm": dict(C=[0.5, 1, 2, 5, 10], gamma=["scale", 0.01, 0.1]),
        "rf": dict(n_estimators=[100, 200], max_depth=[2, 3, 4], min_samples_leaf=[1, 2, 4]),
        "gb": dict(n_estimators=[20, 40, 80], max_depth=[1, 2, 3], learning_rate=[0.02, 0.05, 0.1]),
        "dt": dict(max_depth=[2, 3, 4], min_samples_split=[4, 6, 10], min_samples_leaf=[1, 2, 4]),
        "mlp": dict(hidden_layer_sizes=[(8,), (16,), (32,)], alpha=[0.1, 0.5, 1.0],
                    solver=["lbfgs"], max_iter=[500]),
    },
    "student_adhd": {
        "rf": dict(n_estimators=[100, 200], max_depth=[2, 3, 4], min_samples_leaf=[1, 2]),
        "gb": dict(n_estimators=[20, 40, 80], max_depth=[1, 2], learning_rate=[0.02, 0.05]),
        "svm": dict(C=[0.5, 1, 2, 5], gamma=["scale", 0.01, 0.1]),
        "mlp": dict(hidden_layer_sizes=[(8,), (16, 8), (32, 16)], alpha=[0.01, 0.1],
                    learning_rate_init=[0.001, 0.01], max_iter=[1000]),
        "dt": dict(max_depth=[2, 3, 4], min_samples_split=[4, 6, 10], min_samples_leaf=[1, 2]),
    },
    # Mükemmeliyetçilik: örnekleyici + hiperparametre seçimi, ardından 5x5 değerlendirme
    "perfectionism": {
        "svm": dict(C=[0.1, 1, 2, 10, 50], gamma=["scale", "auto", 0.01, 0.001]),
        "dt": dict(max_depth=[2, 3, 4, 5], min_samples_split=[2, 5, 10], min_samples_leaf=[1, 2, 4],
                   criterion=["gini", "entropy"]),
        "rf": dict(n_estimators=[50, 100, 200], max_depth=[2, 3, 4, 6], max_features=["sqrt", "log2"],
                   min_samples_split=[2, 5]),
        "mlp": dict(hidden_layer_sizes=[(16,), (16, 8), (32, 16)], activation=["relu", "tanh"],
                    alpha=[0.001, 0.01, 0.1, 0.5], solver=["adam", "lbfgs"], max_iter=[1000]),
        "gb": dict(n_estimators=[30, 50, 100], max_depth=[2, 3, 4], learning_rate=[0.01, 0.05, 0.1],
                   subsample=[0.8, 1.0]),
    },
}
PERF_SAMPLERS = ["smote", "bsmote", "adasyn", "jitter"]


# ---------------------------------------------------------------------------
# Kayıtlı yapılandırmalar (kaygı, öğrenci öz-bildirimli DEHB, mükemmeliyetçilik) — Tablo 6
# Nihai 5x5 değerlendirmede bu hedefler için yalnız bu sözlük kullanılır.
# ---------------------------------------------------------------------------
FINAL_SELECTED_PARAMS = {
    "anxiety": {
        "svm": dict(C=0.5, gamma=0.01),
        "rf": dict(n_estimators=100, max_depth=3),
        "gb": dict(n_estimators=40, max_depth=2, learning_rate=0.05),
        "dt": dict(max_depth=3, min_samples_split=6),
        "mlp": dict(hidden_layer_sizes=(16,), alpha=0.5, solver="lbfgs", max_iter=500),
    },
    "student_adhd": {
        "rf": dict(n_estimators=100, max_depth=4, min_samples_leaf=1),
        "gb": dict(n_estimators=40, max_depth=2, learning_rate=0.05),
        "svm": dict(C=5, gamma=0.01),
        "mlp": dict(hidden_layer_sizes=(8,), alpha=0.01, learning_rate_init=0.001, max_iter=1000),
        "dt": dict(max_depth=2, min_samples_leaf=1, min_samples_split=4),
    },
    "perfectionism": {
        "svm": dict(C=2, gamma="auto"),
        "dt": dict(criterion="entropy", max_depth=5, min_samples_split=2, min_samples_leaf=1),
        "rf": dict(n_estimators=200, max_depth=4, max_features="sqrt", min_samples_split=5),
        "mlp": dict(hidden_layer_sizes=(16,), activation="tanh", alpha=0.001, solver="lbfgs", max_iter=1000),
        "gb": dict(n_estimators=100, max_depth=4, learning_rate=0.01, subsample=0.8),
    },
}

# Geliştirme aşamasındaki aramasız karşılaştırma yapılandırmaları (kaygı ve öğrenci DEHB).
# UYARI: Önceki sürümde bu sözlükler FIXED_PARAMS'a eklendiği için, "FIXED_PARAMS'ta varsa onu
# kullan" kuralı kaygı ve öğrenci DEHB hedeflerinde Tablo 6'daki kayıtlı yapılandırmalar yerine
# bu yapılandırmaları çalıştırıyordu. Nihai analiz Tablo 6'ya (FINAL_SELECTED_PARAMS) dayanır;
# bu yapılandırmalar yalnız tarihsel karşılaştırma için ayrı bir sözlükte tutulur.
COMPARISON_PARAMS = {}
COMPARISON_PARAMS["anxiety"] = {
    "svm": dict(C=2.0, gamma="scale"),
    "dt": dict(max_depth=3, min_samples_split=6),
    "rf": dict(n_estimators=100, max_depth=3),
    "mlp": dict(hidden_layer_sizes=(16,), alpha=0.5, solver="lbfgs", max_iter=500),
    "gb": dict(n_estimators=40, max_depth=2, learning_rate=0.05),
}
COMPARISON_PARAMS["student_adhd"] = {
    "svm": dict(C=2.0, gamma="scale"),
    "dt": dict(max_depth=3, min_samples_split=6),
    "rf": dict(n_estimators=100, max_depth=3),
    "mlp": dict(hidden_layer_sizes=(16, 8), alpha=0.1, solver="adam", learning_rate_init=0.01, max_iter=1000),
    "gb": dict(n_estimators=40, max_depth=2, learning_rate=0.05),
}


def final_params(target: str) -> dict:
    """Nihai analizde kullanılan yapılandırma: öğretmen hedefleri Tablo 5, diğerleri Tablo 6."""
    if target in ("teacher_adhd", "teacher_bcdo"):
        return FIXED_PARAMS[target]
    return FINAL_SELECTED_PARAMS[target]
