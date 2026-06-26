"""
Model Runner - Modeli eğit, metriklerini ve learning curve'ünü döndür
"""
import numpy as np
import pandas as pd
from typing import Optional
from sklearn.model_selection import cross_val_score, learning_curve, train_test_split
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings("ignore")


def get_model(algo_name: str, params: dict, task: str):
    """Algoritma adı ve parametrelerden sklearn modeli üret."""
    p = {k: v for k, v in params.items()}
    
    # max_depth=0 → None (sınırsız)
    if "max_depth" in p and p["max_depth"] == 0:
        p["max_depth"] = None
    
    # max_features "None" string → None
    if "max_features" in p and p["max_features"] == "None":
        p["max_features"] = None
    
    if algo_name == "Linear Regression":
        from sklearn.linear_model import LinearRegression
        return LinearRegression(**p)
    
    elif algo_name == "Ridge Regression":
        from sklearn.linear_model import Ridge
        return Ridge(**p)
    
    elif algo_name == "Lasso Regression":
        from sklearn.linear_model import Lasso
        return Lasso(**p)
    
    elif algo_name == "Logistic Regression":
        from sklearn.linear_model import LogisticRegression
        p.setdefault("random_state", 42)
        return LogisticRegression(**p)
    
    elif algo_name == "Random Forest":
        if task == "regression":
            from sklearn.ensemble import RandomForestRegressor
            p.setdefault("random_state", 42)
            return RandomForestRegressor(**p)
        else:
            from sklearn.ensemble import RandomForestClassifier
            p.setdefault("random_state", 42)
            return RandomForestClassifier(**p)
    
    elif algo_name == "XGBoost":
        if task == "regression":
            from sklearn.ensemble import GradientBoostingRegressor
            p.setdefault("random_state", 42)
            return GradientBoostingRegressor(**p)
        else:
            from sklearn.ensemble import GradientBoostingClassifier
            p.setdefault("random_state", 42)
            return GradientBoostingClassifier(**p)
    
    elif algo_name == "SVM":
        if task == "regression":
            from sklearn.svm import SVR
            return SVR(**{k: v for k, v in p.items() if k != "probability"})
        else:
            from sklearn.svm import SVC
            p["probability"] = True
            return SVC(**p)
    
    elif algo_name == "KNN":
        if task == "regression":
            from sklearn.neighbors import KNeighborsRegressor
            return KNeighborsRegressor(**p)
        else:
            from sklearn.neighbors import KNeighborsClassifier
            return KNeighborsClassifier(**p)
    
    elif algo_name == "K-Means":
        from sklearn.cluster import KMeans
        p.setdefault("random_state", 42)
        p.setdefault("n_init", p.pop("n_init", 10))
        return KMeans(**p)
    
    elif algo_name == "DBSCAN":
        from sklearn.cluster import DBSCAN
        return DBSCAN(**p)
    
    raise ValueError(f"Bilinmeyen algoritma: {algo_name}")


def prepare_data(df: pd.DataFrame, target_col: Optional[str], task: str):
    """
    Veriyi modele hazırla:
    - Kategorik → one-hot
    - Eksik → medyan/mod
    - Hedefi ayır
    """
    df = df.copy()
    
    # Eksik doldur
    for col in df.select_dtypes(include=[np.number]).columns:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())
    for col in df.select_dtypes(exclude=[np.number]).columns:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].mode().iloc[0])
    
    # Hedef ayır
    if target_col and target_col in df.columns:
        y = df[target_col]
        X = df.drop(columns=[target_col])
    else:
        y = None
        X = df
    
    # Kategorik → one-hot (X için)
    cat_cols = X.select_dtypes(exclude=[np.number]).columns
    if len(cat_cols) > 0:
        X = pd.get_dummies(X, columns=cat_cols, drop_first=True)
    
    # Hedef encode (classification için)
    if y is not None and not pd.api.types.is_numeric_dtype(y):
        le = LabelEncoder()
        y = pd.Series(le.fit_transform(y), name=target_col)
    
    return X, y


def run_model(df: pd.DataFrame, target_col: Optional[str], algo_name: str,
              params: dict, task: str) -> dict:
    """
    Modeli eğit ve tüm metrikleri döndür.
    Returns dict with: metrics, train_score, test_score, cv_scores, learning_curve_data
    """
    result = {"success": False, "error": None}
    
    try:
        X, y = prepare_data(df, target_col, task)
        
        if task == "clustering":
            return _run_clustering(X, algo_name, params)
        
        if y is None:
            result["error"] = "Hedef sütun seçilmedi."
            return result
        
        model = get_model(algo_name, params, task)
        
        # Train / test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        model.fit(X_train, y_train)
        
        train_score = model.score(X_train, y_train)
        test_score = model.score(X_test, y_test)
        
        # Cross-validation
        n_splits = min(5, len(X) // 10) if len(X) >= 30 else 3
        n_splits = max(2, n_splits)
        cv_scores = cross_val_score(model, X, y, cv=n_splits, scoring=None)
        
        # Detailed metrics
        metrics = {}
        if task == "regression":
            from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
            y_pred = model.predict(X_test)
            metrics["R²"] = round(float(r2_score(y_test, y_pred)), 4)
            metrics["RMSE"] = round(float(np.sqrt(mean_squared_error(y_test, y_pred))), 4)
            metrics["MAE"] = round(float(mean_absolute_error(y_test, y_pred)), 4)
            metrics["Train R²"] = round(float(train_score), 4)
        else:
            from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
            y_pred = model.predict(X_test)
            avg = "binary" if len(np.unique(y)) == 2 else "macro"
            metrics["Accuracy"] = round(float(accuracy_score(y_test, y_pred)), 4)
            metrics["F1 Score"] = round(float(f1_score(y_test, y_pred, average=avg, zero_division=0)), 4)
            metrics["Precision"] = round(float(precision_score(y_test, y_pred, average=avg, zero_division=0)), 4)
            metrics["Recall"] = round(float(recall_score(y_test, y_pred, average=avg, zero_division=0)), 4)
            metrics["Train Accuracy"] = round(float(train_score), 4)
        
        # Learning curve
        lc_data = _compute_learning_curve(model, X, y, task)
        
        # Overfitting tanı
        gap = train_score - test_score
        overfit_status = "normal"
        if gap > 0.15:
            overfit_status = "overfit"
        elif test_score < 0.5 and task == "classification":
            overfit_status = "underfit"
        elif test_score < 0.0 and task == "regression":
            overfit_status = "underfit"
        
        result.update({
            "success": True,
            "metrics": metrics,
            "train_score": round(float(train_score), 4),
            "test_score": round(float(test_score), 4),
            "cv_mean": round(float(cv_scores.mean()), 4),
            "cv_std": round(float(cv_scores.std()), 4),
            "cv_scores": cv_scores.tolist(),
            "learning_curve": lc_data,
            "overfit_status": overfit_status,
            "gap": round(float(gap), 4),
            "n_train": len(X_train),
            "n_test": len(X_test),
            "n_features": X.shape[1],
            "model": model,
        })
        
    except Exception as e:
        result["error"] = str(e)
    
    return result


def _compute_learning_curve(model, X, y, task):
    """Öğrenme eğrisi hesapla."""
    try:
        n = len(X)
        train_sizes_abs = np.linspace(max(10, n * 0.1), n * 0.9, 8, dtype=int)
        train_sizes_abs = np.unique(train_sizes_abs)
        
        train_sizes, train_scores, val_scores = learning_curve(
            model, X, y,
            train_sizes=train_sizes_abs,
            cv=3,
            n_jobs=1,
            error_score="raise",
        )
        return {
            "train_sizes": train_sizes.tolist(),
            "train_mean": train_scores.mean(axis=1).tolist(),
            "train_std": train_scores.std(axis=1).tolist(),
            "val_mean": val_scores.mean(axis=1).tolist(),
            "val_std": val_scores.std(axis=1).tolist(),
        }
    except Exception:
        return None


def _run_clustering(X, algo_name, params):
    """Clustering görevi için özel çalıştırıcı."""
    from sklearn.metrics import silhouette_score, davies_bouldin_score
    
    result = {"success": False, "error": None}
    try:
        model = get_model(algo_name, params, "clustering")
        labels = model.fit_predict(X)
        
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = int((labels == -1).sum())
        
        metrics = {"Küme Sayısı": n_clusters, "Gürültü Noktaları": n_noise}
        
        if n_clusters >= 2 and n_clusters < len(X):
            mask = labels != -1
            if mask.sum() > n_clusters:
                sil = silhouette_score(X[mask], labels[mask])
                db = davies_bouldin_score(X[mask], labels[mask])
                metrics["Silhouette Score"] = round(float(sil), 4)
                metrics["Davies-Bouldin"] = round(float(db), 4)
        
        if hasattr(model, "inertia_"):
            metrics["Inertia"] = round(float(model.inertia_), 2)
        
        result.update({
            "success": True,
            "metrics": metrics,
            "labels": labels.tolist(),
            "n_clusters": n_clusters,
            "n_noise": n_noise,
            "train_score": metrics.get("Silhouette Score", 0),
            "test_score": metrics.get("Silhouette Score", 0),
            "cv_mean": metrics.get("Silhouette Score", 0),
            "cv_std": 0,
            "learning_curve": None,
            "overfit_status": "normal",
            "gap": 0,
        })
    except Exception as e:
        result["error"] = str(e)
    
    return result


def compute_param_sweep(df, target_col, algo_name, params, task,
                        sweep_param, values):
    """
    Tek bir parametreyi değiştirerek model skorlarını hesapla.
    Returns: (param_values, train_scores, test_scores)
    """
    train_scores, test_scores = [], []
    
    try:
        X, y = prepare_data(df, target_col, task)
        if y is None and task != "clustering":
            return values, [], []
        
        if task != "clustering":
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
    except Exception:
        return values, [], []
    
    valid_values = []
    for v in values:
        p = dict(params)
        p[sweep_param] = v
        try:
            model = get_model(algo_name, p, task)
            if task == "clustering":
                labels = model.fit_predict(X)
                n_cl = len(set(labels)) - (1 if -1 in labels else 0)
                if n_cl >= 2:
                    from sklearn.metrics import silhouette_score
                    mask = labels != -1
                    if mask.sum() > n_cl:
                        s = silhouette_score(X[mask], labels[mask])
                        train_scores.append(s)
                        test_scores.append(s)
                    else:
                        train_scores.append(0)
                        test_scores.append(0)
                else:
                    train_scores.append(0)
                    test_scores.append(0)
            else:
                model.fit(X_train, y_train)
                train_scores.append(model.score(X_train, y_train))
                test_scores.append(model.score(X_test, y_test))
            valid_values.append(v)
        except Exception:
            continue
    
    return valid_values, train_scores, test_scores
