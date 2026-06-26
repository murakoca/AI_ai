"""
Data Analyzer — Genişletilmiş veri profillemesi
Yeni: duplicate, sabit sütun, yüksek cardinality, skewness, bool/datetime tespiti
"""
import numpy as np
import pandas as pd
from typing import Optional


def analyze_dataset(df: pd.DataFrame, target_col: Optional[str] = None) -> dict:
    info = {}
    info["n_rows"] = len(df)
    info["n_cols"] = len(df.columns)

    if target_col and target_col in df.columns:
        X = df.drop(columns=[target_col])
        y = df[target_col]
    else:
        X = df
        y = None

    info["n_features"] = len(X.columns)

    # ── Eksik değer ───────────────────────────────────────────────────────────
    missing_total = X.isnull().sum().sum()
    total_cells   = len(X) * len(X.columns) if len(X.columns) > 0 else 1
    info["missing_pct"]    = missing_total / total_cells * 100
    info["missing_by_col"] = X.isnull().sum().to_dict()

    # ── Sütun tipleri ─────────────────────────────────────────────────────────
    num_cols  = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols  = X.select_dtypes(include=["object", "category"]).columns.tolist()
    bool_cols = X.select_dtypes(include=["bool"]).columns.tolist()
    dt_cols   = X.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()
    info["num_cols"]      = num_cols
    info["cat_cols"]      = len(cat_cols)
    info["cat_col_names"] = cat_cols
    info["bool_cols"]     = bool_cols
    info["datetime_cols"] = dt_cols
    info["dtype_summary"] = {
        "numeric":   len(num_cols),
        "categorical": len(cat_cols),
        "boolean":   len(bool_cols),
        "datetime":  len(dt_cols),
        "total":     len(X.columns),
    }

    # ── Duplicate satırlar ────────────────────────────────────────────────────
    info["n_duplicates"]   = int(df.duplicated().sum())
    info["duplicate_pct"]  = round(info["n_duplicates"] / max(len(df), 1) * 100, 2)

    # ── Sabit (sıfır varyans) sütunlar ───────────────────────────────────────
    info["constant_cols"] = [c for c in X.columns if X[c].nunique(dropna=True) <= 1]

    # ── Yüksek cardinality ────────────────────────────────────────────────────
    info["high_cardinality_cols"] = [
        (c, int(X[c].nunique())) for c in cat_cols if X[c].nunique() > 50
    ]

    # ── Ölçek farkı ───────────────────────────────────────────────────────────
    if num_cols:
        stds       = X[num_cols].std()
        stds_clean = stds[stds > 0]
        info["feature_std_ratio"] = (
            float(stds_clean.max() / stds_clean.min()) if len(stds_clean) > 1 else 1.0
        )
        info["feature_stds"]  = stds.to_dict()
        info["feature_means"] = X[num_cols].mean().to_dict()
        info["feature_mins"]  = X[num_cols].min().to_dict()
        info["feature_maxs"]  = X[num_cols].max().to_dict()
        # ── Çarpıklık (skewness) ──────────────────────────────────────────────
        info["skewness"] = {
            c: round(float(X[c].skew()), 3)
            for c in num_cols if X[c].std() > 0
        }
        info["high_skew_cols"] = [
            (c, v) for c, v in info["skewness"].items() if abs(v) > 1.0
        ]
    else:
        info["feature_std_ratio"] = 1.0
        info["feature_stds"]      = {}
        info["feature_means"]     = {}
        info["skewness"]          = {}
        info["high_skew_cols"]    = []

    # ── Korelasyon ────────────────────────────────────────────────────────────
    if len(num_cols) > 1:
        corr_arr = X[num_cols].corr().abs().values.copy()
        np.fill_diagonal(corr_arr, 0)
        corr_m = pd.DataFrame(corr_arr, index=num_cols, columns=num_cols)
        info["max_corr"] = float(corr_m.max().max())
        pairs = []
        for i in range(len(corr_m)):
            for j in range(i + 1, len(corr_m)):
                v = corr_m.iloc[i, j]
                if v > 0.7:
                    pairs.append((corr_m.index[i], corr_m.columns[j], float(v)))
        pairs.sort(key=lambda x: -x[2])
        info["high_corr_pairs"] = pairs[:5]
    else:
        info["max_corr"]       = 0.0
        info["high_corr_pairs"] = []

    # ── Aykırı değer (IQR) ───────────────────────────────────────────────────
    if num_cols:
        out_counts = {}
        total_out  = 0
        for col in num_cols:
            q1, q3 = X[col].quantile(0.25), X[col].quantile(0.75)
            iqr = q3 - q1
            n = int(((X[col] < q1 - 1.5 * iqr) | (X[col] > q3 + 1.5 * iqr)).sum())
            out_counts[col] = n
            total_out += n
        info["outlier_by_col"] = out_counts
        info["outlier_pct"]    = total_out / (len(X) * len(num_cols)) * 100
    else:
        info["outlier_pct"]    = 0
        info["outlier_by_col"] = {}

    # ── Hedef analizi ─────────────────────────────────────────────────────────
    if y is not None:
        if pd.api.types.is_numeric_dtype(y):
            info["target_type"]  = "numeric"
            info["target_mean"]  = float(y.mean())
            info["target_std"]   = float(y.std())
            info["target_skew"]  = float(y.skew())
            info["class_imbalance"] = 1.0
        else:
            vc = y.value_counts()
            info["target_type"]    = "categorical"
            info["n_classes"]      = len(vc)
            info["class_counts"]   = vc.to_dict()
            info["class_imbalance"] = float(vc.iloc[0] / vc.iloc[-1]) if len(vc) >= 2 else 1.0
    else:
        info["target_type"]    = "unknown"
        info["class_imbalance"] = 1.0

    return info


def suggest_fixes(df: pd.DataFrame, target_col: Optional[str] = None):
    fixes    = []
    df_fixed = df.copy()

    if target_col and target_col in df_fixed.columns:
        X = df_fixed.drop(columns=[target_col])
        y = df_fixed[target_col]
    else:
        X = df_fixed
        y = None

    # 1) Duplicate satırlar
    n_dup = X.duplicated().sum()
    if n_dup > 0:
        X = X.drop_duplicates()
        fixes.append(f"🗑 {n_dup} duplicate satır silindi.")

    # 2) Tamamen boş sütunlar
    all_null = X.columns[X.isnull().all()].tolist()
    if all_null:
        X = X.drop(columns=all_null)
        fixes.append(f"🗑 Tamamen boş sütunlar silindi: {all_null}")

    # 3) Sabit sütunlar
    constant = [c for c in X.columns if X[c].nunique(dropna=True) <= 1]
    if constant:
        X = X.drop(columns=constant)
        fixes.append(f"🗑 Sabit (sıfır varyans) sütunlar silindi: {constant}")

    # 4) Sayısal eksik → medyan
    for col in X.select_dtypes(include=[np.number]).columns:
        n = X[col].isnull().sum()
        if n > 0:
            med = X[col].median()
            X[col] = X[col].fillna(med)
            fixes.append(f"🔧 '{col}': {n} eksik → medyan ({med:.3g})")

    # 5) Kategorik eksik → mod
    for col in X.select_dtypes(exclude=[np.number]).columns:
        n = X[col].isnull().sum()
        if n > 0:
            mode = X[col].mode()
            val  = mode.iloc[0] if len(mode) > 0 else "Unknown"
            X[col] = X[col].fillna(val)
            fixes.append(f"🔧 '{col}': {n} eksik → mod ('{val}')")

    # 6) Yüksek cardinality → Top-20 + Other
    for col in X.select_dtypes(include=["object", "category"]).columns:
        n_u = X[col].nunique()
        if n_u > 30:
            top = X[col].value_counts().head(20).index
            X[col] = X[col].apply(lambda v: v if v in top else "Other")
            fixes.append(f"🔄 '{col}': {n_u} benzersiz → Top-20+Other")

    if y is not None:
        # y'yi X ile hizala (duplicate silindiyse index farkı olabilir)
        df_fixed = pd.concat([X.reset_index(drop=True),
                               y.loc[X.index].reset_index(drop=True)], axis=1)
    else:
        df_fixed = X.reset_index(drop=True)

    return df_fixed, fixes


def get_data_quality_score(info: dict) -> dict:
    scores = {}
    scores["completeness"]       = max(0, 100 - info["missing_pct"] * 5)
    n = info["n_rows"]
    scores["volume"] = (
        min(100, (n / 100) * 30)      if n < 100   else
        min(100, 30 + (n / 500) * 40) if n < 500   else
        min(100, 70 + (n / 2000) * 30)
    )
    scores["scale_consistency"]  = max(0, 100 - min(90, (info.get("feature_std_ratio", 1) - 1) * 5))
    scores["collinearity"]       = max(0, 100 - info.get("max_corr", 0) * 100)
    scores["outlier_cleanliness"]= max(0, 100 - info.get("outlier_pct", 0) * 5)
    dup_pen = min(20, info.get("duplicate_pct", 0) * 2)
    scores["uniqueness"]         = max(0, 100 - dup_pen)
    scores["overall"]            = int(np.mean(list(scores.values())))
    return scores
