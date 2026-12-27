"""The five fixed estimators and their evaluation settings."""
from __future__ import annotations
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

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

def final_params(target: str) -> dict:
    if target in ("teacher_adhd", "teacher_bcdo"):
        return FIXED_PARAMS[target]
    return FINAL_SELECTED_PARAMS[target]
