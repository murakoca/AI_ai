"""
Data Analyzer - Veri profillemesi ve tanı bilgisi üretimi
"""
import numpy as np
import pandas as pd
from typing import Optional


def analyze_dataset(df: pd.DataFrame, target_col: Optional[str] = None) -> dict:
    """
    Veri setini analiz et, tanı için gereken tüm metrikleri döndür.
    """
    info = {}
    
    # Temel boyutlar
    info["n_rows"] = len(df)
    info["n_cols"] = len(df.columns)
    
    # Hedef sütunu ayır
    if target_col and target_col in df.columns:
        X = df.drop(columns=[target_col])
        y = df[target_col]
    else:
        X = df
        y = None

    info["n_features"] = len(X.columns)
    
    # Eksik değer analizi
    missing_total = X.isnull().sum().sum()
    info["missing_pct"] = missing_total / (len(X) * len(X.columns)) * 100
    info["missing_by_col"] = X.isnull().sum().to_dict()
    
    # Sütun tipleri
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()
    info["num_cols"] = num_cols
    info["cat_cols"] = len(cat_cols)
    info["cat_col_names"] = cat_cols
    
    # Ölçek farkı
    if num_cols:
        stds = X[num_cols].std()
        stds_clean = stds[stds > 0]
        if len(stds_clean) > 1:
            info["feature_std_ratio"] = float(stds_clean.max() / stds_clean.min())
        else:
            info["feature_std_ratio"] = 1.0
        info["feature_stds"] = stds.to_dict()
        info["feature_means"] = X[num_cols].mean().to_dict()
        info["feature_mins"] = X[num_cols].min().to_dict()
        info["feature_maxs"] = X[num_cols].max().to_dict()
    else:
        info["feature_std_ratio"] = 1.0
        info["feature_stds"] = {}
        info["feature_means"] = {}
    
    # Korelasyon (çoklu bağlantı)
    if len(num_cols) > 1:
        corr_arr = X[num_cols].corr().abs().values.copy()
        np.fill_diagonal(corr_arr, 0)
        corr_matrix = pd.DataFrame(corr_arr, index=num_cols, columns=num_cols)
        info["max_corr"] = float(corr_matrix.max().max())
        # En yüksek korelasyonlu çift
        corr_pairs = []
        for i in range(len(corr_matrix)):
            for j in range(i+1, len(corr_matrix)):
                v = corr_matrix.iloc[i, j]
                if v > 0.7:
                    corr_pairs.append((corr_matrix.index[i], corr_matrix.columns[j], float(v)))
        corr_pairs.sort(key=lambda x: -x[2])
        info["high_corr_pairs"] = corr_pairs[:5]
    else:
        info["max_corr"] = 0.0
        info["high_corr_pairs"] = []
    
    # Aykırı değer tespiti (IQR)
    if num_cols:
        outlier_counts = {}
        total_outliers = 0
        for col in num_cols:
            Q1 = X[col].quantile(0.25)
            Q3 = X[col].quantile(0.75)
            IQR = Q3 - Q1
            n_out = int(((X[col] < Q1 - 1.5 * IQR) | (X[col] > Q3 + 1.5 * IQR)).sum())
            outlier_counts[col] = n_out
            total_outliers += n_out
        info["outlier_by_col"] = outlier_counts
        total_vals = len(X) * len(num_cols)
        info["outlier_pct"] = total_outliers / total_vals * 100 if total_vals > 0 else 0
    else:
        info["outlier_pct"] = 0
        info["outlier_by_col"] = {}
    
    # Hedef analizi
    if y is not None:
        if pd.api.types.is_numeric_dtype(y):
            # Regresyon hedefi
            info["target_type"] = "numeric"
            info["target_mean"] = float(y.mean())
            info["target_std"] = float(y.std())
            info["target_skew"] = float(y.skew())
            info["class_imbalance"] = 1.0
        else:
            # Sınıflandırma hedefi
            info["target_type"] = "categorical"
            vc = y.value_counts()
            info["n_classes"] = len(vc)
            info["class_counts"] = vc.to_dict()
            if len(vc) >= 2:
                info["class_imbalance"] = float(vc.iloc[0] / vc.iloc[-1])
            else:
                info["class_imbalance"] = 1.0
    else:
        info["target_type"] = "unknown"
        info["class_imbalance"] = 1.0
    
    # Veri tipi dağılımı özeti
    info["dtype_summary"] = {
        "numeric": len(num_cols),
        "categorical": len(cat_cols),
        "total": len(X.columns),
    }
    
    return info


def suggest_fixes(df: pd.DataFrame, target_col: Optional[str] = None) -> pd.DataFrame:
    """
    Veri setini otomatik düzelt ve düzeltilmiş versiyonu döndür.
    Düzeltme raporu da döndürülür.
    """
    fixes = []
    df_fixed = df.copy()
    
    if target_col and target_col in df_fixed.columns:
        X = df_fixed.drop(columns=[target_col])
        y = df_fixed[target_col]
    else:
        X = df_fixed
        y = None
    
    # 1) Tamamen boş sütunları sil
    all_null = X.columns[X.isnull().all()].tolist()
    if all_null:
        X = X.drop(columns=all_null)
        fixes.append(f"🗑 Tamamen boş sütunlar silindi: {all_null}")
    
    # 2) Sayısal sütunlarda eksik değer → medyan
    num_cols = X.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        n_miss = X[col].isnull().sum()
        if n_miss > 0:
            median_val = X[col].median()
            X[col] = X[col].fillna(median_val)
            fixes.append(f"🔧 '{col}': {n_miss} eksik değer → medyan ({median_val:.3g}) ile dolduruldu")
    
    # 3) Kategorik sütunlarda eksik → mod
    cat_cols = X.select_dtypes(exclude=[np.number]).columns
    for col in cat_cols:
        n_miss = X[col].isnull().sum()
        if n_miss > 0:
            mode_val = X[col].mode().iloc[0] if len(X[col].mode()) > 0 else "Unknown"
            X[col] = X[col].fillna(mode_val)
            fixes.append(f"🔧 '{col}': {n_miss} eksik değer → mod ('{mode_val}') ile dolduruldu")
    
    # 4) Tip dönüşümü (string → numeric denenebilir)
    for col in cat_cols:
        try:
            converted = pd.to_numeric(X[col], errors='coerce')
            if converted.isnull().sum() < X[col].isnull().sum() + 5:
                X[col] = converted
                fixes.append(f"🔄 '{col}': string → sayısal tipe dönüştürüldü")
        except Exception:
            pass
    
    # 5) Çok yüksek kardinalite kategorik → düşür (>50 unique → top-N + Other)
    cat_cols_new = X.select_dtypes(exclude=[np.number]).columns
    for col in cat_cols_new:
        n_unique = X[col].nunique()
        if n_unique > 30:
            top_vals = X[col].value_counts().head(20).index
            X[col] = X[col].apply(lambda v: v if v in top_vals else "Other")
            fixes.append(f"🔄 '{col}': {n_unique} benzersiz değer → Top-20 + 'Other' olarak azaltıldı")
    
    # Birleştir
    if y is not None:
        df_fixed = pd.concat([X, y], axis=1)
    else:
        df_fixed = X
    
    return df_fixed, fixes


def get_data_quality_score(info: dict) -> dict:
    """
    0-100 arası veri kalite puanı ve alt puanlar.
    """
    scores = {}
    
    # Eksiksizlik (completeness)
    scores["completeness"] = max(0, 100 - info["missing_pct"] * 5)
    
    # Boyut yeterliliği
    n = info["n_rows"]
    scores["volume"] = min(100, (n / 100) * 30) if n < 100 else min(100, 30 + (n / 500) * 40) if n < 500 else min(100, 70 + (n / 2000) * 30)
    
    # Ölçek tutarlılığı
    ratio = info.get("feature_std_ratio", 1)
    scores["scale_consistency"] = max(0, 100 - min(90, (ratio - 1) * 5))
    
    # Çoklu bağlantı
    max_corr = info.get("max_corr", 0)
    scores["collinearity"] = max(0, 100 - max_corr * 100)
    
    # Aykırı değer temizliği
    scores["outlier_cleanliness"] = max(0, 100 - info.get("outlier_pct", 0) * 5)
    
    # Genel
    scores["overall"] = int(np.mean(list(scores.values())))
    
    return scores
