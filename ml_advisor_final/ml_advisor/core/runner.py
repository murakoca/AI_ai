"""
Model Runner — Pipeline tabanlı, data leakage-free eğitim
Düzeltmeler:
  - Gerçek XGBoost (xgboost kütüphanesi, fallback: HistGradientBoosting)
  - ColumnTransformer + Pipeline → leakage yok
  - Factory pattern (MODEL_REGISTRY)
  - Hiperparametre optimizasyonu (RandomizedSearchCV)
  - Model kaydetme / yükleme (joblib)
"""
import numpy as np
import pandas as pd
import joblib
import warnings
from typing import Optional, List
from sklearn.model_selection import (
    cross_val_score, learning_curve, train_test_split, RandomizedSearchCV
)
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# 1.  FACTORY — model nesnesi üret
# ─────────────────────────────────────────────────────────────────────────────

def _get_model(algo_name: str, params: dict, task: str):
    p = dict(params)
    if p.get("max_depth") == 0:
        p["max_depth"] = None
    if p.get("max_features") == "None":
        p["max_features"] = None
    # "none" string → Python None (choice widget'lardan gelir)
    if p.get("class_weight") == "none":
        p["class_weight"] = None
    if p.get("penalty") == "none":
        p["penalty"] = None

    # ── Regresyon ─────────────────────────────────────────────────────────────
    if algo_name == "Linear Regression":
        from sklearn.linear_model import LinearRegression
        return LinearRegression()

    if algo_name == "Ridge Regression":
        from sklearn.linear_model import Ridge
        return Ridge(**p)

    if algo_name == "Lasso Regression":
        from sklearn.linear_model import Lasso
        return Lasso(**p)

    # ── Sınıflandırma ────────────────────────────────────────────────────────
    if algo_name == "Logistic Regression":
        from sklearn.linear_model import LogisticRegression
        p.setdefault("max_iter", 500)
        p.setdefault("random_state", 42)
        return LogisticRegression(**p)

    if algo_name == "Gaussian NB":
        from sklearn.naive_bayes import GaussianNB
        return GaussianNB()

    # ── Her ikisi de ─────────────────────────────────────────────────────────
    if algo_name == "Decision Tree":
        p.setdefault("random_state", 42)
        if task == "regression":
            from sklearn.tree import DecisionTreeRegressor
            return DecisionTreeRegressor(**p)
        from sklearn.tree import DecisionTreeClassifier
        return DecisionTreeClassifier(**p)

    if algo_name == "Random Forest":
        p.setdefault("random_state", 42)
        if task == "regression":
            from sklearn.ensemble import RandomForestRegressor
            return RandomForestRegressor(**p)
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(**p)

    if algo_name == "ExtraTrees":
        p.setdefault("random_state", 42)
        if task == "regression":
            from sklearn.ensemble import ExtraTreesRegressor
            return ExtraTreesRegressor(**p)
        from sklearn.ensemble import ExtraTreesClassifier
        return ExtraTreesClassifier(**p)

    if algo_name == "AdaBoost":
        p.setdefault("random_state", 42)
        if task == "regression":
            from sklearn.ensemble import AdaBoostRegressor
            return AdaBoostRegressor(**p)
        from sklearn.ensemble import AdaBoostClassifier
        return AdaBoostClassifier(**p)

    if algo_name == "HistGradientBoosting":
        p.setdefault("random_state", 42)
        if task == "regression":
            from sklearn.ensemble import HistGradientBoostingRegressor
            return HistGradientBoostingRegressor(**p)
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(**p)

    # ── GERÇEK XGBoost (sklearn GradientBoosting DEĞİL) ─────────────────────
    if algo_name == "XGBoost":
        p.setdefault("random_state", 42)
        p.setdefault("n_estimators", 100)
        try:
            if task == "regression":
                from xgboost import XGBRegressor
                return XGBRegressor(eval_metric="rmse", **p)
            from xgboost import XGBClassifier
            return XGBClassifier(eval_metric="logloss",
                                 use_label_encoder=False, **p)
        except ImportError:
            # Fallback: HistGradientBoosting (XGBoost'a en yakın sklearn modeli)
            safe = {k: v for k, v in p.items()
                    if k in ("max_iter", "max_depth", "learning_rate",
                              "l2_regularization", "random_state",
                              "min_samples_leaf", "max_leaf_nodes")}
            safe.setdefault("random_state", 42)
            if task == "regression":
                from sklearn.ensemble import HistGradientBoostingRegressor
                return HistGradientBoostingRegressor(**safe)
            from sklearn.ensemble import HistGradientBoostingClassifier
            return HistGradientBoostingClassifier(**safe)

    # ── LightGBM ─────────────────────────────────────────────────────────────
    if algo_name == "LightGBM":
        p.setdefault("random_state", 42)
        p.setdefault("verbose", -1)
        try:
            if task == "regression":
                from lightgbm import LGBMRegressor
                return LGBMRegressor(**p)
            from lightgbm import LGBMClassifier
            return LGBMClassifier(**p)
        except ImportError:
            raise ImportError("LightGBM kurulu değil: pip install lightgbm")

    if algo_name == "SVM":
        if task == "regression":
            from sklearn.svm import SVR
            p.pop("probability", None)
            return SVR(**p)
        from sklearn.svm import SVC
        p["probability"] = True
        return SVC(**p)

    if algo_name == "KNN":
        if task == "regression":
            from sklearn.neighbors import KNeighborsRegressor
            return KNeighborsRegressor(**p)
        from sklearn.neighbors import KNeighborsClassifier
        return KNeighborsClassifier(**p)

    # ── Kümeleme ─────────────────────────────────────────────────────────────
    if algo_name == "K-Means":
        p.setdefault("random_state", 42)
        p.setdefault("n_init", 10)
        from sklearn.cluster import KMeans
        return KMeans(**p)

    if algo_name == "DBSCAN":
        from sklearn.cluster import DBSCAN
        return DBSCAN(**p)

    # ── Boyut Azaltma ────────────────────────────────────────────────────────
    if algo_name == "PCA":
        from sklearn.decomposition import PCA
        safe = {k: v for k, v in p.items() if k in ("n_components", "svd_solver", "iterated_power", "whiten")}
        # hidden_layer_sizes string → tuple dönüşümü gerekmez
        return PCA(**safe)

    # ── Dense Neural Network (MLP) ────────────────────────────────────────────
    if algo_name == "MLP":
        p.setdefault("random_state", 42)
        # hidden_layer_sizes: string "(100, 50)" → tuple (100, 50)
        if "hidden_layer_sizes" in p and isinstance(p["hidden_layer_sizes"], str):
            try:
                p["hidden_layer_sizes"] = tuple(
                    int(x) for x in p["hidden_layer_sizes"].strip("()").split(",") if x.strip()
                )
            except Exception:
                p["hidden_layer_sizes"] = (100,)
        if task == "regression":
            from sklearn.neural_network import MLPRegressor
            return MLPRegressor(**p)
        from sklearn.neural_network import MLPClassifier
        return MLPClassifier(**p)

    # ── Anomali Tespiti ───────────────────────────────────────────────────────
    if algo_name == "Isolation Forest":
        p.setdefault("random_state", 42)
        from sklearn.ensemble import IsolationForest
        return IsolationForest(**p)

    raise ValueError(f"Bilinmeyen algoritma: '{algo_name}'")


# ─────────────────────────────────────────────────────────────────────────────
# 2.  VERİ AYIRMA — preprocessing YOK (leakage önleme, Pipeline yapacak)
# ─────────────────────────────────────────────────────────────────────────────

def _split_X_y(df: pd.DataFrame, target_col: Optional[str]):
    if target_col and target_col in df.columns:
        X = df.drop(columns=[target_col]).copy()
        y = df[target_col].copy()
    else:
        X = df.copy()
        y = None
    le = None
    if y is not None and not pd.api.types.is_numeric_dtype(y):
        le = LabelEncoder()
        y = pd.Series(le.fit_transform(y.astype(str)), name=target_col)
    return X, y, le


def _build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Sadece yapıya bakarak ColumnTransformer oluştur. fit() dışarıda yapılır."""
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()
    transformers = []
    if num_cols:
        transformers.append(("num", Pipeline([
            ("imp",   SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), num_cols))
    if cat_cols:
        try:
            ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        except TypeError:
            ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)
        transformers.append(("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("ohe", ohe),
        ]), cat_cols))
    return ColumnTransformer(transformers, remainder="drop")


def _feature_names(prep: ColumnTransformer, X: pd.DataFrame) -> List[str]:
    try:
        return list(prep.get_feature_names_out())
    except Exception:
        num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()
        names = list(num_cols)
        try:
            ohe = prep.named_transformers_["cat"]["ohe"]
            names += list(ohe.get_feature_names_out(cat_cols))
        except Exception:
            names += cat_cols
        return names


# ─────────────────────────────────────────────────────────────────────────────
# 3.  ANA EĞİTİM
# ─────────────────────────────────────────────────────────────────────────────

def run_model(df, target_col, algo_name, params, task) -> dict:
    result = {"success": False, "error": None}
    try:
        X, y, _ = _split_X_y(df, target_col)

        if task == "clustering":
            return _run_clustering(X, algo_name, params)
        if task == "anomaly":
            return _run_anomaly(X, algo_name, params)
        if task == "unsupervised" or algo_name == "PCA":
            return _run_pca(X, algo_name, params)
        if y is None:
            result["error"] = "Hedef sütun seçilmedi."
            return result

        # Leakage-free split
        strat = y if (task == "classification" and y.nunique() <= 20) else None
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=strat)

        prep = _build_preprocessor(X_tr)
        model = _get_model(algo_name, params, task)
        pipeline = Pipeline([("prep", prep), ("model", model)])
        pipeline.fit(X_tr, y_tr)

        tr_score = pipeline.score(X_tr, y_tr)
        te_score = pipeline.score(X_te, y_te)

        n_cv = max(2, min(5, len(X) // 20))
        cv_sc = cross_val_score(pipeline, X, y, cv=n_cv, error_score="raise")

        y_pred = pipeline.predict(X_te)
        metrics = _metrics(y_te, y_pred, tr_score, task)
        lc = _learning_curve(pipeline, X, y)

        gap = tr_score - te_score
        status = (
            "overfit"  if gap > 0.15 else
            "underfit" if (task == "classification" and te_score < 0.5) or
                          (task == "regression"     and te_score < 0.0) else
            "normal"
        )
        feat_names = _feature_names(prep, X_tr)

        result.update({
            "success":        True,
            "metrics":        metrics,
            "train_score":    round(float(tr_score), 4),
            "test_score":     round(float(te_score), 4),
            "cv_mean":        round(float(cv_sc.mean()), 4),
            "cv_std":         round(float(cv_sc.std()),  4),
            "cv_scores":      cv_sc.tolist(),
            "learning_curve": lc,
            "overfit_status": status,
            "gap":            round(float(gap), 4),
            "n_train":        len(X_tr),
            "n_test":         len(X_te),
            "n_features":     X.shape[1],
            "model":          pipeline.named_steps["model"],
            "model_pipeline": pipeline,
            "feature_names":  feat_names,
        })
    except Exception as e:
        import traceback
        result["error"] = f"{e}\n{traceback.format_exc()}"
    return result


# ─────────────────────────────────────────────────────────────────────────────
# 4.  METRİKLER
# ─────────────────────────────────────────────────────────────────────────────

def _metrics(y_test, y_pred, tr_score, task) -> dict:
    m = {}
    if task == "regression":
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
        m["R²"]       = round(float(r2_score(y_test, y_pred)), 4)
        m["RMSE"]     = round(float(np.sqrt(mean_squared_error(y_test, y_pred))), 4)
        m["MAE"]      = round(float(mean_absolute_error(y_test, y_pred)), 4)
        m["Train R²"] = round(float(tr_score), 4)
    else:
        from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
        avg = "binary" if len(np.unique(y_test)) == 2 else "macro"
        m["Accuracy"]       = round(float(accuracy_score(y_test, y_pred)), 4)
        m["F1 Score"]       = round(float(f1_score(y_test, y_pred, average=avg, zero_division=0)), 4)
        m["Precision"]      = round(float(precision_score(y_test, y_pred, average=avg, zero_division=0)), 4)
        m["Recall"]         = round(float(recall_score(y_test, y_pred, average=avg, zero_division=0)), 4)
        m["Train Accuracy"] = round(float(tr_score), 4)
    return m


# ─────────────────────────────────────────────────────────────────────────────
# 5.  ÖĞRENME EĞRİSİ
# ─────────────────────────────────────────────────────────────────────────────

def _learning_curve(pipeline, X, y):
    try:
        n = len(X)
        sizes = np.unique(
            np.linspace(max(10, int(n * 0.1)), int(n * 0.9), 8, dtype=int))
        ts, tr_sc, val_sc = learning_curve(
            pipeline, X, y, train_sizes=sizes, cv=3, n_jobs=1)
        return {
            "train_sizes": ts.tolist(),
            "train_mean":  tr_sc.mean(1).tolist(),
            "train_std":   tr_sc.std(1).tolist(),
            "val_mean":    val_sc.mean(1).tolist(),
            "val_std":     val_sc.std(1).tolist(),
        }
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────────────────
# 6.  KÜMELEME
# ─────────────────────────────────────────────────────────────────────────────

def _run_clustering(X, algo_name, params):
    from sklearn.metrics import silhouette_score, davies_bouldin_score
    r = {"success": False, "error": None}
    try:
        prep   = _build_preprocessor(X)
        X_t    = prep.fit_transform(X)
        model  = _get_model(algo_name, params, "clustering")
        labels = model.fit_predict(X_t)
        n_cl   = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise= int((labels == -1).sum())
        met    = {"Küme Sayısı": n_cl, "Gürültü Noktaları": n_noise}
        if n_cl >= 2:
            mask = labels != -1
            if mask.sum() > n_cl:
                met["Silhouette Score"] = round(float(silhouette_score(X_t[mask], labels[mask])), 4)
                met["Davies-Bouldin"]   = round(float(davies_bouldin_score(X_t[mask], labels[mask])), 4)
        if hasattr(model, "inertia_"):
            met["Inertia"] = round(float(model.inertia_), 2)
        sil = met.get("Silhouette Score", 0)
        r.update({"success": True, "metrics": met, "labels": labels.tolist(),
                  "train_score": sil, "test_score": sil, "cv_mean": sil,
                  "cv_std": 0, "learning_curve": None,
                  "overfit_status": "normal", "gap": 0})
    except Exception as e:
        r["error"] = str(e)
    return r


# ─────────────────────────────────────────────────────────────────────────────
# 6b.  PCA / BOYUT AZALTMA
# ─────────────────────────────────────────────────────────────────────────────

def _run_pca(X: pd.DataFrame, algo_name: str, params: dict) -> dict:
    r = {"success": False, "error": None}
    try:
        prep   = _build_preprocessor(X)
        X_t    = prep.fit_transform(X)
        model  = _get_model(algo_name, params, "unsupervised")
        X_pca  = model.fit_transform(X_t)
        var_ratio = model.explained_variance_ratio_
        cum_var   = float(var_ratio.cumsum()[-1])
        met = {
            f"PC{i+1} Varyans":  round(float(v) * 100, 2)
            for i, v in enumerate(var_ratio)
        }
        met["Toplam Açıklanan Varyans %"] = round(cum_var * 100, 2)
        r.update({
            "success": True, "metrics": met,
            "pca_components": X_pca.tolist(),
            "explained_variance": var_ratio.tolist(),
            "train_score": cum_var, "test_score": cum_var,
            "cv_mean": cum_var, "cv_std": 0,
            "learning_curve": None, "overfit_status": "normal", "gap": 0,
        })
    except Exception as e:
        r["error"] = str(e)
    return r


# ─────────────────────────────────────────────────────────────────────────────
# 7.  ANOMALİ TESPİTİ
# ─────────────────────────────────────────────────────────────────────────────

def _run_anomaly(X, algo_name, params):
    r = {"success": False, "error": None}
    try:
        prep   = _build_preprocessor(X)
        X_t    = prep.fit_transform(X)
        model  = _get_model(algo_name, params, "anomaly")
        labels = model.fit_predict(X_t)
        n_an   = int((labels == -1).sum())
        met    = {"Toplam":      len(labels),
                  "Anomali":     n_an,
                  "Anomali %":   round(n_an / len(labels) * 100, 2)}
        r.update({"success": True, "metrics": met, "labels": labels.tolist(),
                  "train_score": 0, "test_score": 0, "cv_mean": 0,
                  "cv_std": 0, "learning_curve": None,
                  "overfit_status": "normal", "gap": 0})
    except Exception as e:
        r["error"] = str(e)
    return r


# ─────────────────────────────────────────────────────────────────────────────
# 8.  HİPERPARAMETRE OPTİMİZASYONU (RandomizedSearchCV)
# ─────────────────────────────────────────────────────────────────────────────

HYPERPARAM_SPACES = {
    "Random Forest": {
        "model__n_estimators":      [50, 100, 200, 300],
        "model__max_depth":         [None, 5, 10, 20, 30],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf":  [1, 2, 4],
        "model__max_features":      ["sqrt", "log2", None],
    },
    "XGBoost": {
        "model__n_estimators":      [50, 100, 200, 300],
        "model__max_depth":         [3, 4, 5, 6, 8],
        "model__learning_rate":     [0.01, 0.05, 0.1, 0.2],
        "model__subsample":         [0.7, 0.8, 0.9, 1.0],
        "model__colsample_bytree":  [0.7, 0.8, 0.9, 1.0],
    },
    "LightGBM": {
        "model__n_estimators":  [50, 100, 200, 300],
        "model__max_depth":     [-1, 5, 10, 15],
        "model__learning_rate": [0.01, 0.05, 0.1, 0.2],
        "model__num_leaves":    [20, 31, 50, 100],
    },
    "HistGradientBoosting": {
        "model__max_iter":         [50, 100, 200, 300],
        "model__max_depth":        [None, 5, 10, 15],
        "model__learning_rate":    [0.01, 0.05, 0.1, 0.2],
        "model__min_samples_leaf": [5, 10, 20],
    },
    "ExtraTrees": {
        "model__n_estimators":      [50, 100, 200],
        "model__max_depth":         [None, 5, 10, 20],
        "model__min_samples_split": [2, 5, 10],
        "model__max_features":      ["sqrt", "log2", None],
    },
    "Decision Tree": {
        "model__max_depth":         [None, 3, 5, 10, 15, 20],
        "model__min_samples_split": [2, 5, 10, 20],
        "model__min_samples_leaf":  [1, 2, 4, 8],
        "model__max_features":      ["sqrt", "log2", None],
    },
    "AdaBoost": {
        "model__n_estimators":  [50, 100, 200, 300],
        "model__learning_rate": [0.01, 0.1, 0.5, 1.0, 2.0],
    },
    "Logistic Regression": {
        "model__C":       [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
        "model__penalty": ["l2"],
    },
    "Ridge Regression": {"model__alpha": [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]},
    "Lasso Regression": {"model__alpha": [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0]},
    "SVM": {
        "model__C":      [0.1, 1.0, 10.0, 100.0],
        "model__kernel": ["rbf", "linear", "poly"],
        "model__gamma":  ["scale", "auto"],
    },
    "KNN": {
        "model__n_neighbors": [3, 5, 7, 9, 11, 15, 21],
        "model__weights":     ["uniform", "distance"],
    },
}


def optimize_hyperparams(df, target_col, algo_name, params, task,
                         n_iter=20, cv=5) -> dict:
    r = {"success": False, "error": None}
    try:
        X, y, _ = _split_X_y(df, target_col)
        if y is None:
            r["error"] = "Hedef sütun seçilmedi."
            return r

        prep     = _build_preprocessor(X)
        model    = _get_model(algo_name, params, task)
        pipeline = Pipeline([("prep", prep), ("model", model)])

        space = HYPERPARAM_SPACES.get(algo_name, {})
        if not space:
            r["error"] = f"{algo_name} için parametre uzayı tanımlanmamış."
            return r

        # Modelde olmayan parametreleri filtrele
        model_keys = set(model.get_params().keys())
        space = {k: v for k, v in space.items()
                 if k.replace("model__", "") in model_keys}

        scoring  = "r2" if task == "regression" else "f1_weighted"
        search   = RandomizedSearchCV(
            pipeline, space,
            n_iter=min(n_iter, 30), cv=cv,
            scoring=scoring, n_jobs=-1,
            random_state=42, refit=True
        )
        search.fit(X, y)

        best = {k.replace("model__", ""): v
                for k, v in search.best_params_.items()}
        r.update({
            "success":     True,
            "best_params": best,
            "best_score":  round(float(search.best_score_), 4),
        })
    except Exception as e:
        import traceback
        r["error"] = f"{e}\n{traceback.format_exc()}"
    return r


# ─────────────────────────────────────────────────────────────────────────────
# 9.  MODEL KAYDET / YÜKLE
# ─────────────────────────────────────────────────────────────────────────────

def save_model(pipeline, path: str, metadata: dict = None) -> bool:
    try:
        joblib.dump({"pipeline": pipeline, "metadata": metadata or {}},
                    path, compress=3)
        return True
    except Exception:
        return False


def load_model(path: str):
    payload = joblib.load(path)
    return payload["pipeline"], payload.get("metadata", {})


# ─────────────────────────────────────────────────────────────────────────────
# 10. PARAMETRE SWEEP
# ─────────────────────────────────────────────────────────────────────────────

def compute_param_sweep(df, target_col, algo_name, params, task,
                        sweep_param, values):
    train_sc, test_sc, valid_v = [], [], []
    try:
        X, y, _ = _split_X_y(df, target_col)
        if y is None and task not in ("clustering", "anomaly"):
            return values, [], []
        if task not in ("clustering", "anomaly"):
            strat = y if (task == "classification" and y.nunique() <= 20) else None
            X_tr, X_te, y_tr, y_te = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=strat)
    except Exception:
        return values, [], []

    for v in values:
        p = dict(params)
        p[sweep_param] = v
        try:
            if task in ("clustering", "anomaly"):
                from sklearn.metrics import silhouette_score
                prep   = _build_preprocessor(X)
                X_t    = prep.fit_transform(X)
                model  = _get_model(algo_name, p, task)
                labels = model.fit_predict(X_t)
                n_cl   = len(set(labels)) - (1 if -1 in labels else 0)
                s = 0.0
                if n_cl >= 2:
                    mask = labels != -1
                    if mask.sum() > n_cl:
                        s = float(silhouette_score(X_t[mask], labels[mask]))
                train_sc.append(s); test_sc.append(s)
            else:
                prep  = _build_preprocessor(X_tr)
                model = _get_model(algo_name, p, task)
                pip   = Pipeline([("prep", prep), ("model", model)])
                pip.fit(X_tr, y_tr)
                train_sc.append(pip.score(X_tr, y_tr))
                test_sc.append(pip.score(X_te, y_te))
            valid_v.append(v)
        except Exception:
            continue
    return valid_v, train_sc, test_sc
