"""
Algorithm Registry
Her algoritma için: parametreler, veri gereksinimleri, tanı kuralları, öneriler
"""

ALGORITHMS = {
    # ── REGRESSION ──────────────────────────────────────────────────────────
    "Linear Regression": {
        "group": "Regression",
        "task": "regression",
        "description": "En basit doğrusal model. Özellikler ile hedef arasında doğrusal ilişki varsayar.",
        "sklearn_class": "sklearn.linear_model.LinearRegression",
        "params": {
            "fit_intercept": {
                "type": "bool", "default": True,
                "label": "Intercept (Sabit Terim)",
                "help": "Modele sabit terim (b) ekler. Neredeyse her zaman True olmalı.",
            },
        },
        "data_requirements": {
            "min_rows": 20,
            "numeric_features": True,
            "handles_missing": False,
            "handles_categorical": False,
            "multicollinearity_sensitive": True,
            "outlier_sensitive": True,
            "scale_sensitive": False,
            "task": "regression",
        },
        "diagnostics": [
            {
                "id": "missing",
                "check": lambda info: info["missing_pct"] > 0,
                "severity": "error",
                "message": lambda info: f"⛔ {info['missing_pct']:.1f}% eksik değer var — Linear Regression eksik veri kabul etmez. Önce imputation uygulayın.",
                "fix": "Eksik değerleri ortalama/medyan ile doldurun ya da satırları silin.",
            },
            {
                "id": "categorical",
                "check": lambda info: info["cat_cols"] > 0,
                "severity": "error",
                "message": lambda info: f"⛔ {info['cat_cols']} kategorik sütun var — sayısala çevrilmeli (One-Hot Encoding).",
                "fix": "Kategorik sütunları One-Hot veya Label Encoding ile dönüştürün.",
            },
            {
                "id": "low_rows",
                "check": lambda info: info["n_rows"] < 50,
                "severity": "warning",
                "message": lambda info: f"⚠ Sadece {info['n_rows']} satır var — güvenilir model için en az 50 önerilir.",
                "fix": "Daha fazla veri toplayın veya regularization (Ridge/Lasso) kullanın.",
            },
            {
                "id": "multicollinearity",
                "check": lambda info: info.get("max_corr", 0) > 0.9,
                "severity": "warning",
                "message": lambda info: f"⚠ Özellikler arası yüksek korelasyon ({info.get('max_corr',0):.2f}) — çoklu bağlantı sorunu.",
                "fix": "Birbirine çok benzeyen özelliklerden birini çıkarın veya Ridge kullanın.",
            },
            {
                "id": "outliers",
                "check": lambda info: info.get("outlier_pct", 0) > 5,
                "severity": "warning",
                "message": lambda info: f"⚠ %{info.get('outlier_pct',0):.1f} aykırı değer — OLS aykırı değere çok duyarlı.",
                "fix": "Aykırı değerleri temizleyin veya Huber Regression kullanın.",
            },
        ],
        "param_effects": {
            "fit_intercept": "False yapılırsa model orijinden geçmek zorunda kalır → genellikle R² düşer.",
        },
    },

    "Ridge Regression": {
        "group": "Regression",
        "task": "regression",
        "description": "L2 regularizasyonlu lineer model. Katsayıları küçültür, çoklu bağlantıya dayanıklı.",
        "sklearn_class": "sklearn.linear_model.Ridge",
        "params": {
            "alpha": {
                "type": "float", "default": 1.0, "min": 0.001, "max": 100.0, "step": 0.5, "log": True,
                "label": "Alpha (Regularization Gücü)",
                "help": "Büyük alpha → katsayılar daha küçük → underfitting riski. Küçük alpha → Linear Regression'a yaklaşır.",
            },
            "fit_intercept": {
                "type": "bool", "default": True,
                "label": "Intercept",
                "help": "Sabit terim ekle.",
            },
        },
        "data_requirements": {
            "min_rows": 20, "numeric_features": True,
            "handles_missing": False, "handles_categorical": False,
            "multicollinearity_sensitive": False,
            "outlier_sensitive": True, "scale_sensitive": True, "task": "regression",
        },
        "diagnostics": [
            {"id": "missing", "check": lambda i: i["missing_pct"] > 0, "severity": "error",
             "message": lambda i: f"⛔ %{i['missing_pct']:.1f} eksik değer — imputation gerekli.",
             "fix": "Eksik değerleri doldurun."},
            {"id": "not_scaled", "check": lambda i: i.get("feature_std_ratio", 1) > 10, "severity": "warning",
             "message": lambda i: f"⚠ Özellikler farklı ölçekte (std oranı {i.get('feature_std_ratio',1):.1f}x) — Ridge ölçeğe duyarlı.",
             "fix": "StandardScaler veya MinMaxScaler uygulayın."},
            {"id": "categorical", "check": lambda i: i["cat_cols"] > 0, "severity": "error",
             "message": lambda i: f"⛔ {i['cat_cols']} kategorik sütun — encoding gerekli.",
             "fix": "One-Hot Encoding uygulayın."},
        ],
        "param_effects": {
            "alpha": "Artırılırsa: katsayılar küçülür, variance azalır, bias artar. "
                     "Azaltılırsa: Linear Regression'a yaklaşır, overfit riski döner.",
        },
    },

    "Lasso Regression": {
        "group": "Regression",
        "task": "regression",
        "description": "L1 regularizasyonlu model. Bazı katsayıları sıfırlar → otomatik feature selection.",
        "sklearn_class": "sklearn.linear_model.Lasso",
        "params": {
            "alpha": {
                "type": "float", "default": 1.0, "min": 0.0001, "max": 10.0, "step": 0.1, "log": True,
                "label": "Alpha (Sparsity Gücü)",
                "help": "Büyük alpha → daha fazla katsayı sıfırlanır (daha sparse model).",
            },
            "max_iter": {
                "type": "int", "default": 1000, "min": 100, "max": 5000, "step": 100,
                "label": "Max İterasyon",
                "help": "Convergence için yeterli iterasyon sayısı.",
            },
        },
        "data_requirements": {
            "min_rows": 20, "numeric_features": True,
            "handles_missing": False, "handles_categorical": False,
            "multicollinearity_sensitive": False,
            "outlier_sensitive": True, "scale_sensitive": True, "task": "regression",
        },
        "diagnostics": [
            {"id": "missing", "check": lambda i: i["missing_pct"] > 0, "severity": "error",
             "message": lambda i: f"⛔ %{i['missing_pct']:.1f} eksik değer.", "fix": "Imputation uygulayın."},
            {"id": "not_scaled", "check": lambda i: i.get("feature_std_ratio", 1) > 10, "severity": "warning",
             "message": lambda i: "⚠ Ölçek farkı büyük — Lasso ölçeğe çok duyarlı.",
             "fix": "StandardScaler uygulayın."},
            {"id": "high_features", "check": lambda i: i["n_features"] > i["n_rows"] * 0.5, "severity": "warning",
             "message": lambda i: f"⚠ Özellik/satır oranı yüksek ({i['n_features']}/{i['n_rows']}) — Lasso burada avantajlı.",
             "fix": "Bu durum Lasso için uygundur, alpha'yı artırın."},
        ],
        "param_effects": {
            "alpha": "Artırılırsa: daha fazla katsayı sıfırlanır, model basitleşir. "
                     "Çok büyük olursa: tüm katsayılar sıfır olabilir (boş model).",
        },
    },

    # ── CLASSIFICATION ───────────────────────────────────────────────────────
    "Logistic Regression": {
        "group": "Classification",
        "task": "classification",
        "description": "İkili/çoklu sınıflandırma için doğrusal model. Sigmoid ile olasılık üretir.",
        "sklearn_class": "sklearn.linear_model.LogisticRegression",
        "params": {
            "C": {
                "type": "float", "default": 1.0, "min": 0.001, "max": 100.0, "step": 0.5, "log": True,
                "label": "C (Regularization Tersi)",
                "help": "Küçük C → güçlü regularization (underfitting). Büyük C → zayıf regularization (overfit riski).",
            },
            "max_iter": {
                "type": "int", "default": 200, "min": 50, "max": 2000, "step": 50,
                "label": "Max İterasyon",
                "help": "Convergence için yeterli olmalı.",
            },
            "solver": {
                "type": "choice", "default": "lbfgs",
                "choices": ["lbfgs", "saga", "liblinear", "newton-cg"],
                "label": "Optimizasyon Algoritması (solver)",
                "help": "lbfgs: genel amaçlı. liblinear: küçük veri + L1. saga: L1/elasticnet + büyük veri.",
            },
            "penalty": {
                "type": "choice", "default": "l2",
                "choices": ["l2", "l1", "elasticnet", "none"],
                "label": "Regularization Türü (penalty)",
                "help": "l2: varsayılan (Ridge tipi). l1: sparse model, solver=liblinear/saga gerekir. none: yok.",
            },
            "class_weight": {
                "type": "choice", "default": "none",
                "choices": ["none", "balanced"],
                "label": "Sınıf Ağırlığı (class_weight)",
                "help": "balanced: azınlık sınıfını otomatik ağırlandırır. Dengesiz veride deneyin.",
            },
        },
        "data_requirements": {
            "min_rows": 30, "numeric_features": True,
            "handles_missing": False, "handles_categorical": False,
            "multicollinearity_sensitive": True,
            "outlier_sensitive": False, "scale_sensitive": True, "task": "classification",
        },
        "diagnostics": [
            {"id": "missing", "check": lambda i: i["missing_pct"] > 0, "severity": "error",
             "message": lambda i: f"⛔ %{i['missing_pct']:.1f} eksik değer.", "fix": "Imputation gerekli."},
            {"id": "imbalance", "check": lambda i: i.get("class_imbalance", 1) > 3, "severity": "warning",
             "message": lambda i: f"⚠ Sınıf dengesizliği (oran {i.get('class_imbalance',1):.1f}x) — accuracy yanıltıcı olabilir.",
             "fix": "class_weight='balanced' kullanın veya SMOTE uygulayın."},
            {"id": "not_scaled", "check": lambda i: i.get("feature_std_ratio", 1) > 10, "severity": "warning",
             "message": lambda i: "⚠ Özellikler farklı ölçekte — convergence yavaşlar.",
             "fix": "StandardScaler uygulayın."},
        ],
        "param_effects": {
            "C": "Artırılırsa: model daha esnek, train accuracy↑, overfit riski↑. "
                 "Azaltılırsa: daha güçlü regularization, genelleme↑.",
            "max_iter": "Çok küçük olursa convergence uyarısı alırsınız — artırın.",
        },
    },

    "Random Forest": {
        "group": "Classification / Regression",
        "task": "both",
        "description": "Çok sayıda karar ağacının oylama ile birleşimi. Güçlü, overfite dayanıklı.",
        "sklearn_class": "sklearn.ensemble.RandomForestClassifier",
        "params": {
            "criterion": {
                "type": "choice", "default": "gini",
                "choices": ["gini", "entropy", "log_loss"],
                "label": "Bölme Kriteri (criterion)",
                "help": "gini: hızlı. entropy: biraz daha yüksek bilgi kazanımı. Regresyon'da otomatik MSE kullanılır.",
            },
            "n_estimators": {
                "type": "int", "default": 100, "min": 10, "max": 500, "step": 10,
                "label": "Ağaç Sayısı (n_estimators)",
                "help": "Arttıkça model iyileşir ama yavaşlar. Genelde 100-300 yeterli.",
            },
            "max_depth": {
                "type": "int", "default": 0, "min": 0, "max": 30, "step": 1,
                "label": "Maksimum Derinlik (0=sınırsız)",
                "help": "Sınırsız → her ağaç eğitim verisini ezberler (overfit). Kısıtlamak genellemeyi artırır.",
            },
            "min_samples_split": {
                "type": "int", "default": 2, "min": 2, "max": 50, "step": 1,
                "label": "Min. Bölme Örnek Sayısı",
                "help": "Bir düğümü bölmek için gereken minimum örnek. Artırılırsa ağaç daha sığ → underfitting.",
            },
            "min_samples_leaf": {
                "type": "int", "default": 1, "min": 1, "max": 20, "step": 1,
                "label": "Min. Yaprak Örnek Sayısı",
                "help": "Her yaprakta en az bu kadar örnek olmalı. Artırılırsa smoother model.",
            },
            "max_features": {
                "type": "choice", "default": "sqrt",
                "choices": ["sqrt", "log2", "None"],
                "label": "Max. Özellik (her bölmede)",
                "help": "sqrt: sınıflandırma için standart. None: tüm özellikler → ağaçlar daha korele.",
            },
        },
        "data_requirements": {
            "min_rows": 50, "numeric_features": False,
            "handles_missing": False, "handles_categorical": False,
            "multicollinearity_sensitive": False,
            "outlier_sensitive": False, "scale_sensitive": False, "task": "both",
        },
        "diagnostics": [
            {"id": "missing", "check": lambda i: i["missing_pct"] > 0, "severity": "error",
             "message": lambda i: f"⛔ %{i['missing_pct']:.1f} eksik değer — sklearn RF eksik kabul etmez.",
             "fix": "Imputation uygulayın veya XGBoost kullanın (eksik veriyi destekler)."},
            {"id": "categorical", "check": lambda i: i["cat_cols"] > 0, "severity": "error",
             "message": lambda i: f"⛔ {i['cat_cols']} kategorik sütun — encoding gerekli.",
             "fix": "Label veya One-Hot Encoding uygulayın."},
            {"id": "imbalance", "check": lambda i: i.get("class_imbalance", 1) > 5, "severity": "warning",
             "message": lambda i: f"⚠ Yüksek sınıf dengesizliği ({i.get('class_imbalance',1):.1f}x).",
             "fix": "class_weight='balanced' ekleyin."},
            {"id": "low_rows", "check": lambda i: i["n_rows"] < 100, "severity": "warning",
             "message": lambda i: f"⚠ {i['n_rows']} satır az — RF için en az 100 önerilir.",
             "fix": "Daha fazla veri veya daha az ağaç kullanın."},
        ],
        "param_effects": {
            "n_estimators": "Artırılırsa: variance azalır, accuracy↑, eğitim süresi↑. 300+ üstünde getiri azalır.",
            "max_depth": "Artırılırsa: model karmaşıklaşır, train accuracy↑ ama overfit riski↑. "
                         "0 (sınırsız) → genellikle overfit. 5-15 arası genelde optimal.",
            "min_samples_split": "Artırılırsa: ağaçlar daha sığ → underfitting yönünde kayar.",
            "min_samples_leaf": "Artırılırsa: smoother karar sınırı → genelleme↑.",
            "max_features": "sqrt → ağaçlar birbirinden farklı → ensemble avantajı. "
                            "None → tüm özellikler → ağaçlar birbirine benzer → avantaj azalır.",
        },
    },

    "XGBoost": {
        "group": "Classification / Regression",
        "task": "both",
        "description": "Gerçek XGBoost — gradient boosting SOTA'sı. xgboost kütüphanesi (pip install xgboost). Kurulu değilse HistGradientBoosting'e düşer.",
        "sklearn_class": "xgboost.XGBClassifier",
        "params": {
            "n_estimators": {
                "type": "int", "default": 100, "min": 10, "max": 500, "step": 10,
                "label": "Boosting Rounds (n_estimators)",
                "help": "Düşük learning_rate ile artırın. 100-300 genelde iyi başlangıç.",
            },
            "learning_rate": {
                "type": "float", "default": 0.1, "min": 0.001, "max": 0.5, "step": 0.01, "log": True,
                "label": "Learning Rate (eta)",
                "help": "0.01-0.1 → daha iyi genelleme, daha fazla ağaç gerekir. 0.3 varsayılan.",
            },
            "max_depth": {
                "type": "int", "default": 6, "min": 1, "max": 15, "step": 1,
                "label": "Maksimum Derinlik",
                "help": "3-8 ideal. XGBoost varsayılanı 6. Arttıkça overfit riski↑.",
            },
            "subsample": {
                "type": "float", "default": 0.8, "min": 0.3, "max": 1.0, "step": 0.05,
                "label": "Row Subsample",
                "help": "Her ağaç için satır örnekleme oranı. 0.8 → variance azalır.",
            },
            "colsample_bytree": {
                "type": "float", "default": 0.8, "min": 0.3, "max": 1.0, "step": 0.05,
                "label": "Column Subsample (colsample_bytree)",
                "help": "Her ağaç için özellik örnekleme oranı. RF gibi rastgelelik katar.",
            },
            "reg_alpha": {
                "type": "float", "default": 0.0, "min": 0.0, "max": 10.0, "step": 0.1,
                "label": "L1 Regularization (reg_alpha)",
                "help": "Arttırılırsa sparse model → bazı özellikler sıfıra iter.",
            },
            "reg_lambda": {
                "type": "float", "default": 1.0, "min": 0.0, "max": 10.0, "step": 0.1,
                "label": "L2 Regularization (reg_lambda)",
                "help": "XGBoost varsayılanı 1. Arttırılırsa model smoothing artar.",
            },
        },
        "data_requirements": {
            "min_rows": 50, "numeric_features": False,
            "handles_missing": True, "handles_categorical": False,
            "multicollinearity_sensitive": False,
            "outlier_sensitive": False, "scale_sensitive": False, "task": "both",
        },
        "diagnostics": [
            {"id": "categorical", "check": lambda i: i["cat_cols"] > 0, "severity": "warning",
             "message": lambda i: f"⚠ {i['cat_cols']} kategorik sütun — XGBoost sayısal veri ister.",
             "fix": "Pipeline otomatik OHE uygular."},
            {"id": "overfit_risk", "check": lambda i: i["n_rows"] < 200 and i["n_features"] > 20, "severity": "warning",
             "message": lambda i: f"⚠ Az satır + çok özellik → overfit. reg_alpha, reg_lambda artırın.",
             "fix": "learning_rate=0.05, max_depth=3, subsample=0.8 başlangıç değerleri."},
        ],
        "param_effects": {
            "n_estimators":     "Artırılırsa: eğitim hatası düşer. learning_rate ile birlikte ayarlayın.",
            "learning_rate":    "Azaltılırsa: genelleme↑ ancak daha fazla ağaç gerekir.",
            "max_depth":        "3-6 XGBoost için ideal. 8+ → overfit sinyali.",
            "subsample":        "0.8 standart. Overfit varsa 0.6-0.7'ye düşürün.",
            "colsample_bytree": "0.8 başlangıç. Random Forest gibi ağaçlar arası çeşitlilik katar.",
            "reg_alpha":        "L1: sparse model. Overfit varsa 0.1-1.0 deneyin.",
            "reg_lambda":       "L2: genel düzenlileştirme. Varsayılan 1. Overfit varsa artırın.",
        },
    },

    "SVM": {
        "group": "Classification",
        "task": "classification",
        "description": "Maksimum margin ile sınıf ayıran hyperplane. Kernel ile non-linear sınırlar.",
        "sklearn_class": "sklearn.svm.SVC",
        "params": {
            "C": {
                "type": "float", "default": 1.0, "min": 0.01, "max": 100.0, "step": 0.5, "log": True,
                "label": "C (Margin vs. Hata Dengesi)",
                "help": "Büyük C → dar margin, az eğitim hatası, overfit riski. Küçük C → geniş margin, genelleme↑.",
            },
            "kernel": {
                "type": "choice", "default": "rbf",
                "choices": ["rbf", "linear", "poly", "sigmoid"],
                "label": "Kernel",
                "help": "rbf: genel amaçlı. linear: yüksek boyut. poly: polinom sınır.",
            },
            "gamma": {
                "type": "choice", "default": "scale",
                "choices": ["scale", "auto"],
                "label": "Gamma (RBF/Poly için)",
                "help": "scale: 1/(n_features*X.var()). auto: 1/n_features. Büyük gamma → küçük etki alanı → overfit.",
            },
        },
        "data_requirements": {
            "min_rows": 30, "numeric_features": True,
            "handles_missing": False, "handles_categorical": False,
            "multicollinearity_sensitive": False,
            "outlier_sensitive": True, "scale_sensitive": True, "task": "classification",
        },
        "diagnostics": [
            {"id": "large_data", "check": lambda i: i["n_rows"] > 10000, "severity": "warning",
             "message": lambda i: f"⚠ {i['n_rows']} satır — SVM büyük veride çok yavaş (O(n²-n³)).",
             "fix": "LinearSVC veya SGDClassifier kullanın."},
            {"id": "not_scaled", "check": lambda i: i.get("feature_std_ratio", 1) > 5, "severity": "error",
             "message": lambda i: "⛔ SVM ölçeğe çok duyarlı — mutlaka ölçeklendirin.",
             "fix": "StandardScaler zorunlu."},
            {"id": "missing", "check": lambda i: i["missing_pct"] > 0, "severity": "error",
             "message": lambda i: f"⛔ %{i['missing_pct']:.1f} eksik değer.", "fix": "Imputation gerekli."},
        ],
        "param_effects": {
            "C": "Artırılırsa: margin daralır, eğitim accuracy↑, overfit↑. Azaltılırsa: daha geniş margin.",
            "kernel": "linear → hızlı, yüksek boyut için. rbf → non-linear sınır, genel. poly → polinom sınır.",
            "gamma": "Büyük gamma → her noktanın etki alanı küçük → karmaşık sınır → overfit riski.",
        },
    },

    "KNN": {
        "group": "Classification / Regression",
        "task": "both",
        "description": "En yakın K komşunun oylama/ortalaması. Lazy learner, basit ama etkili.",
        "sklearn_class": "sklearn.neighbors.KNeighborsClassifier",
        "params": {
            "n_neighbors": {
                "type": "int", "default": 5, "min": 1, "max": 50, "step": 1,
                "label": "K (Komşu Sayısı)",
                "help": "K=1 → overfit. Büyük K → underfitting. Genellikle √n civarı başlangıç noktası.",
            },
            "weights": {
                "type": "choice", "default": "uniform",
                "choices": ["uniform", "distance"],
                "label": "Ağırlık",
                "help": "uniform: eşit oy. distance: yakın komşu daha etkili.",
            },
            "metric": {
                "type": "choice", "default": "minkowski",
                "choices": ["minkowski", "euclidean", "manhattan", "cosine"],
                "label": "Mesafe Metriği",
                "help": "Özellik türüne göre seçin. Euclidean: genel. Manhattan: aykırı değer dayanıklı.",
            },
            "algorithm": {
                "type": "choice", "default": "auto",
                "choices": ["auto", "kd_tree", "ball_tree", "brute"],
                "label": "Arama Algoritması (algorithm)",
                "help": "auto: sklearn en uygun seçer. kd_tree: düşük boyut (<20 özellik). ball_tree: yüksek boyut. brute: küçük veri.",
            },
        },
        "data_requirements": {
            "min_rows": 30, "numeric_features": True,
            "handles_missing": False, "handles_categorical": False,
            "multicollinearity_sensitive": False,
            "outlier_sensitive": True, "scale_sensitive": True, "task": "both",
        },
        "diagnostics": [
            {"id": "not_scaled", "check": lambda i: i.get("feature_std_ratio", 1) > 5, "severity": "error",
             "message": lambda i: "⛔ KNN mesafeye dayalı — ölçeklenmemiş özellikler büyük bozulma yaratır.",
             "fix": "StandardScaler veya MinMaxScaler zorunlu."},
            {"id": "high_dim", "check": lambda i: i["n_features"] > 20, "severity": "warning",
             "message": lambda i: f"⚠ {i['n_features']} özellik — yüksek boyutta mesafeler anlamsızlaşır (curse of dimensionality).",
             "fix": "PCA ile boyut azaltın, önce en önemli özellikleri seçin."},
            {"id": "large_data", "check": lambda i: i["n_rows"] > 5000, "severity": "warning",
             "message": lambda i: f"⚠ {i['n_rows']} satır — KNN predict zamanı O(n) → yavaş.",
             "fix": "Ball tree veya KD-tree algoritması seçin, ya da başka model kullanın."},
        ],
        "param_effects": {
            "n_neighbors": "K=1 → overfit (eğitim verisi ezber). K büyük → smooth sınır → underfitting. "
                           "Optimal K genellikle 3-15 arası.",
            "weights": "distance → yakın komşu daha etkili → gürültüye karşı daha dayanıklı.",
            "metric": "Manhattan → aykırı değere daha dayanıklı. Cosine → metin verisi için.",
        },
    },

    # ── CLUSTERING ───────────────────────────────────────────────────────────
    "K-Means": {
        "group": "Clustering",
        "task": "clustering",
        "description": "Veriyi K kümeye böler. Her noktayı en yakın merkeze atar.",
        "sklearn_class": "sklearn.cluster.KMeans",
        "params": {
            "n_clusters": {
                "type": "int", "default": 3, "min": 2, "max": 20, "step": 1,
                "label": "Küme Sayısı (K)",
                "help": "Doğru K bilinmiyorsa Elbow ve Silhouette metodunu kullanın.",
            },
            "init": {
                "type": "choice", "default": "k-means++",
                "choices": ["k-means++", "random"],
                "label": "Başlangıç Yöntemi",
                "help": "k-means++ → akıllı başlangıç, daha hızlı yakınsama. random → rastgele.",
            },
            "n_init": {
                "type": "int", "default": 10, "min": 1, "max": 50, "step": 1,
                "label": "Yeniden Başlatma Sayısı",
                "help": "Birden fazla başlangıç dener, en iyiyi seçer. Artırılırsa daha güvenilir.",
            },
            "max_iter": {
                "type": "int", "default": 300, "min": 50, "max": 1000, "step": 50,
                "label": "Max İterasyon",
                "help": "Yeterliyse convergence garantili. Düşük → yakınsayamayabilir.",
            },
        },
        "data_requirements": {
            "min_rows": 20, "numeric_features": True,
            "handles_missing": False, "handles_categorical": False,
            "multicollinearity_sensitive": False,
            "outlier_sensitive": True, "scale_sensitive": True, "task": "clustering",
        },
        "diagnostics": [
            {"id": "not_scaled", "check": lambda i: i.get("feature_std_ratio", 1) > 5, "severity": "error",
             "message": lambda i: "⛔ K-Means öklid mesafesi kullanır — farklı ölçekler büyük bozulma yaratır.",
             "fix": "StandardScaler zorunlu."},
            {"id": "missing", "check": lambda i: i["missing_pct"] > 0, "severity": "error",
             "message": lambda i: f"⛔ %{i['missing_pct']:.1f} eksik değer.", "fix": "Imputation gerekli."},
            {"id": "categorical", "check": lambda i: i["cat_cols"] > 0, "severity": "error",
             "message": lambda i: f"⛔ {i['cat_cols']} kategorik sütun — K-Means sayısal veri gerektirir.",
             "fix": "One-Hot Encoding veya K-Modes algoritması kullanın."},
            {"id": "high_dim", "check": lambda i: i["n_features"] > 15, "severity": "warning",
             "message": lambda i: f"⚠ {i['n_features']} özellik — yüksek boyutta küme kalitesi düşer.",
             "fix": "PCA ile 2-5 bileşene indirin, sonra K-Means uygulayın."},
        ],
        "param_effects": {
            "n_clusters": "Elbow grafiğinde inertia'nın dirsek yaptığı K optimal. Silhouette ile doğrulayın.",
            "init": "k-means++ her zaman tercih edin — random başlangıç kötü yerel minimuma sıkışabilir.",
            "n_init": "10-20 yeterli. Çok değişken sonuçlar → artırın.",
        },
    },

    "DBSCAN": {
        "group": "Clustering",
        "task": "clustering",
        "description": "Yoğunluk bazlı kümeleme. K belirtmeden arbitrary-shape kümeler + aykırı tespiti.",
        "sklearn_class": "sklearn.cluster.DBSCAN",
        "params": {
            "eps": {
                "type": "float", "default": 0.5, "min": 0.01, "max": 5.0, "step": 0.05,
                "label": "Eps (Komşuluk Yarıçapı)",
                "help": "Çok küçük → her şey gürültü. Çok büyük → tek küme. k-distance grafiği ile seçin.",
            },
            "min_samples": {
                "type": "int", "default": 5, "min": 2, "max": 50, "step": 1,
                "label": "Min. Örnek (Çekirdek için)",
                "help": "Bir noktanın çekirdek sayılması için eps içinde olması gereken komşu sayısı.",
            },
        },
        "data_requirements": {
            "min_rows": 30, "numeric_features": True,
            "handles_missing": False, "handles_categorical": False,
            "multicollinearity_sensitive": False,
            "outlier_sensitive": False, "scale_sensitive": True, "task": "clustering",
        },
        "diagnostics": [
            {"id": "not_scaled", "check": lambda i: i.get("feature_std_ratio", 1) > 5, "severity": "error",
             "message": lambda i: "⛔ DBSCAN mesafeye dayalı — StandardScaler zorunlu.",
             "fix": "StandardScaler uygulayın."},
            {"id": "high_dim", "check": lambda i: i["n_features"] > 10, "severity": "warning",
             "message": lambda i: f"⚠ {i['n_features']} özellik — yüksek boyutta eps seçimi zorlaşır.",
             "fix": "PCA uygulayın, sonra k-distance grafiği ile eps belirleyin."},
        ],
        "param_effects": {
            "eps": "Azaltılırsa: daha fazla gürültü noktası, daha küçük kümeler. "
                   "Artırılırsa: kümeler birleşir, aykırı azalır.",
            "min_samples": "Artırılırsa: çekirdek olmak zorlaşır, daha fazla gürültü. "
                           "Boyut sayısı * 2 iyi başlangıç.",
        },
    },
}

DEMO_DATASETS = {
    "Iris (Sınıflandırma)": {
        "loader": "sklearn.datasets.load_iris",
        "task": "classification",
        "description": "150 çiçek | 4 özellik | 3 sınıf. Klasik sınıflandırma benchmark.",
    },
    "Breast Cancer (Sınıflandırma)": {
        "loader": "sklearn.datasets.load_breast_cancer",
        "task": "classification",
        "description": "569 örnek | 30 özellik | 2 sınıf. Tıbbi tanı verisi.",
    },
    "California Housing (Regresyon)": {
        "loader": "sklearn.datasets.fetch_california_housing",
        "task": "regression",
        "description": "20640 örnek | 8 özellik. Ev fiyatı tahmini.",
    },
    "Diabetes (Regresyon)": {
        "loader": "sklearn.datasets.load_diabetes",
        "task": "regression",
        "description": "442 hasta | 10 özellik. Hastalık ilerleme tahmini.",
    },
    "Wine (Sınıflandırma)": {
        "loader": "sklearn.datasets.load_wine",
        "task": "classification",
        "description": "178 şarap | 13 kimyasal özellik | 3 sınıf.",
    },
}

# ── YENİ ALGORİTMALAR ────────────────────────────────────────────────────────
# algorithms.py'ye eklendi: Decision Tree, AdaBoost, ExtraTrees,
# HistGradientBoosting, Gaussian NB, Isolation Forest, LightGBM

_NEW_ALGORITHMS = {
    "Decision Tree": {
        "group": "Classification / Regression",
        "task": "both",
        "description": "Koşul-tabanlı ağaç yapısı. Yorumlanması en kolay modellerden biri.",
        "sklearn_class": "sklearn.tree.DecisionTreeClassifier",
        "params": {
            "criterion": {
                "type": "choice", "default": "gini",
                "choices": ["gini", "entropy", "log_loss"],
                "label": "Bölme Kriteri (criterion)",
                "help": "gini: hız için. entropy/log_loss: biraz daha iyi bölme ama yavaş. Regresyon için otomatik olarak MSE/MAE kullanılır.",
            },
            "max_depth": {
                "type": "int", "default": 5, "min": 1, "max": 30, "step": 1,
                "label": "Maksimum Derinlik",
                "help": "Sınırsız → eğitim verisini ezberler. 3-10 arası genelde iyi.",
            },
            "min_samples_split": {
                "type": "int", "default": 2, "min": 2, "max": 50, "step": 1,
                "label": "Min. Bölme Örneği",
                "help": "Artırılırsa daha az dal → underfitting yönünde.",
            },
            "min_samples_leaf": {
                "type": "int", "default": 1, "min": 1, "max": 20, "step": 1,
                "label": "Min. Yaprak Örneği",
                "help": "Artırılırsa smoother karar sınırı.",
            },
            "max_features": {
                "type": "choice", "default": "sqrt",
                "choices": ["sqrt", "log2", "None"],
                "label": "Max Özellik",
                "help": "None → tüm özellikler. sqrt → rassal alt küme.",
            },
        },
        "data_requirements": {
            "min_rows": 20, "handles_missing": False, "handles_categorical": False,
            "scale_sensitive": False, "outlier_sensitive": False,
            "multicollinearity_sensitive": False, "task": "both",
        },
        "diagnostics": [
            {"id": "overfit", "check": lambda i: True, "severity": "warning",
             "message": lambda i: "⚠ Decision Tree overfite çok eğilimli.",
             "fix": "max_depth=5-10, min_samples_leaf=5+ kullanın. Random Forest daha güçlü."},
        ],
        "param_effects": {
            "max_depth":          "En kritik parametre. Sınırsız → overfit. 5 genelde iyi başlangıç.",
            "min_samples_split":  "Artırılırsa daha küçük ağaç → genelleme↑.",
            "min_samples_leaf":   "Artırılırsa yapraklar daha sağlam → gürültüye dayanıklı.",
        },
    },

    "ExtraTrees": {
        "group": "Classification / Regression",
        "task": "both",
        "description": "Extremely Randomized Trees. Random Forest'tan daha hızlı, genellikle benzer veya daha iyi.",
        "sklearn_class": "sklearn.ensemble.ExtraTreesClassifier",
        "params": {
            "n_estimators": {
                "type": "int", "default": 100, "min": 10, "max": 500, "step": 10,
                "label": "Ağaç Sayısı",
                "help": "100-300 genelde yeterli. RF'den daha az ağaçla benzer sonuç.",
            },
            "max_depth": {
                "type": "int", "default": 0, "min": 0, "max": 30, "step": 1,
                "label": "Maksimum Derinlik (0=sınırsız)",
                "help": "ExtraTrees sınırsızda RF'den daha az overfit yapar.",
            },
            "min_samples_split": {
                "type": "int", "default": 2, "min": 2, "max": 50, "step": 1,
                "label": "Min. Bölme Örneği",
                "help": "Artırılırsa ağaçlar daha küçük → genelleme↑.",
            },
            "max_features": {
                "type": "choice", "default": "sqrt",
                "choices": ["sqrt", "log2", "None"],
                "label": "Max Özellik",
                "help": "sqrt: sınıflandırma için standart.",
            },
        },
        "data_requirements": {
            "min_rows": 50, "handles_missing": False, "handles_categorical": False,
            "scale_sensitive": False, "outlier_sensitive": False,
            "multicollinearity_sensitive": False, "task": "both",
        },
        "diagnostics": [
            {"id": "missing", "check": lambda i: i["missing_pct"] > 0, "severity": "error",
             "message": lambda i: f"⛔ %{i['missing_pct']:.1f} eksik değer.",
             "fix": "Pipeline otomatik imputation yapar."},
        ],
        "param_effects": {
            "n_estimators": "Artırılırsa: variance↓. RF'den daha hızlı eğitilir.",
            "max_depth":    "RF'den daha az overfit. Sınırsız bırakılabilir.",
        },
    },

    "AdaBoost": {
        "group": "Classification / Regression",
        "task": "both",
        "description": "Adaptive Boosting — zayıf öğrenicileri güçlendirir. Gürültüye karşı dikkatli olun.",
        "sklearn_class": "sklearn.ensemble.AdaBoostClassifier",
        "params": {
            "n_estimators": {
                "type": "int", "default": 50, "min": 10, "max": 300, "step": 10,
                "label": "Boosting Adımı",
                "help": "50-200 arası çoğu durumda yeterli.",
            },
            "learning_rate": {
                "type": "float", "default": 1.0, "min": 0.01, "max": 2.0, "step": 0.05,
                "label": "Learning Rate",
                "help": "1.0 varsayılan. Azaltılırsa n_estimators artırın.",
            },
        },
        "data_requirements": {
            "min_rows": 50, "handles_missing": False, "handles_categorical": False,
            "scale_sensitive": False, "outlier_sensitive": True,
            "multicollinearity_sensitive": False, "task": "both",
        },
        "diagnostics": [
            {"id": "outlier", "check": lambda i: i.get("outlier_pct", 0) > 5, "severity": "error",
             "message": lambda i: f"⛔ %{i.get('outlier_pct',0):.1f} aykırı değer — AdaBoost'u bozar.",
             "fix": "Aykırı değerleri temizleyin veya Random Forest kullanın."},
        ],
        "param_effects": {
            "n_estimators":  "Artırılırsa: bias↓ ama overfit riski↑. learning_rate ile dengeleyin.",
            "learning_rate": "Azaltılırsa: daha yavaş ama stabil. 0.1 ile başlayın.",
        },
    },

    "HistGradientBoosting": {
        "group": "Classification / Regression",
        "task": "both",
        "description": "Histogram tabanlı hızlı gradient boosting. Büyük veri ve eksik değer desteği.",
        "sklearn_class": "sklearn.ensemble.HistGradientBoostingClassifier",
        "params": {
            "max_iter": {
                "type": "int", "default": 100, "min": 10, "max": 500, "step": 10,
                "label": "Max İterasyon",
                "help": "n_estimators'a eşdeğer. 100-300 ideal.",
            },
            "learning_rate": {
                "type": "float", "default": 0.1, "min": 0.001, "max": 0.5, "step": 0.01, "log": True,
                "label": "Learning Rate",
                "help": "Küçük LR → max_iter artırın. 0.01-0.1 genelde iyi.",
            },
            "max_depth": {
                "type": "int", "default": 0, "min": 0, "max": 20, "step": 1,
                "label": "Maksimum Derinlik (0=sınırsız)",
                "help": "Sınırsız genelde iyi çalışır, özellikle eksik veriyle.",
            },
            "min_samples_leaf": {
                "type": "int", "default": 20, "min": 1, "max": 100, "step": 1,
                "label": "Min. Yaprak Örneği",
                "help": "Artırılırsa regularization↑. 20 iyi varsayılan.",
            },
        },
        "data_requirements": {
            "min_rows": 50, "handles_missing": True, "handles_categorical": False,
            "scale_sensitive": False, "outlier_sensitive": False,
            "multicollinearity_sensitive": False, "task": "both",
        },
        "diagnostics": [
            {"id": "small_data", "check": lambda i: i["n_rows"] < 1000, "severity": "warning",
             "message": lambda i: f"⚠ {i['n_rows']} satır — HistGB küçük veride XGBoost'tan geri kalabilir.",
             "fix": "XGBoost veya Random Forest deneyin."},
        ],
        "param_effects": {
            "max_iter":        "n_estimators eşdeğeri. learning_rate ile birlikte ayarlayın.",
            "learning_rate":   "Azaltılırsa max_iter artırın → daha iyi genelleme.",
            "min_samples_leaf":"Artırılırsa smoother model → overfit↓.",
        },
    },

    "Gaussian NB": {
        "group": "Classification",
        "task": "classification",
        "description": "Naive Bayes — Gaussian dağılım varsayımı. Alpha/Binarize BernoulliNB'ye aittir; burada var_smoothing ve fit_prior kullanılır.",
        "sklearn_class": "sklearn.naive_bayes.GaussianNB",
        "params": {
            "var_smoothing": {
                "type": "float", "default": 1e-9, "min": 1e-12, "max": 1e-1, "step": 1e-9, "log": True,
                "label": "Varyans Düzeltici (var_smoothing ≈ alpha)",
                "help": "Hesaplamalı kararlılık için tüm özelliklerin varyansına eklenen değer. Artırılırsa model daha smooth.",
            },
            "fit_prior": {
                "type": "bool", "default": True,
                "label": "Sınıf Önsel Olasılığı (fit_prior)",
                "help": "True → sınıf dağılımı veriden öğrenilir. False → uniform prior kullanılır.",
            },
        },
        "data_requirements": {
            "min_rows": 20, "handles_missing": False, "handles_categorical": False,
            "scale_sensitive": False, "outlier_sensitive": False,
            "multicollinearity_sensitive": False, "task": "classification",
        },
        "diagnostics": [
            {"id": "non_gaussian", "check": lambda i: any(
                abs(v) > 2 for v in i.get("skewness", {}).values()),
             "severity": "warning",
             "message": lambda i: "⚠ Bazı özellikler yüksek çarpık — Gaussian varsayımı kötü olabilir.",
             "fix": "Log transform veya PowerTransformer uygulayın."},
        ],
        "param_effects": {},
    },

    "Isolation Forest": {
        "group": "Anomaly Detection",
        "task": "anomaly",
        "description": "Anomali tespiti. Hedef sütuna gerek yok — etiket olmadan aykırı örnekleri bulur.",
        "sklearn_class": "sklearn.ensemble.IsolationForest",
        "params": {
            "n_estimators": {
                "type": "int", "default": 100, "min": 10, "max": 500, "step": 10,
                "label": "Ağaç Sayısı",
                "help": "100 genelde yeterli.",
            },
            "contamination": {
                "type": "float", "default": 0.1, "min": 0.01, "max": 0.5, "step": 0.01,
                "label": "Beklenen Anomali Oranı",
                "help": "Verideki anomali yüzdesi. Bilinmiyorsa 0.05-0.15 deneyin.",
            },
            "max_samples": {
                "type": "int", "default": 256, "min": 64, "max": 1024, "step": 64,
                "label": "Her Ağaç İçin Örnek",
                "help": "256 varsayılan. Büyük veride artırmak gerekebilir.",
            },
        },
        "data_requirements": {
            "min_rows": 50, "handles_missing": False, "handles_categorical": False,
            "scale_sensitive": False, "outlier_sensitive": False,
            "multicollinearity_sensitive": False, "task": "anomaly",
        },
        "diagnostics": [
            {"id": "categorical", "check": lambda i: i["cat_cols"] > 0, "severity": "warning",
             "message": lambda i: f"⚠ {i['cat_cols']} kategorik sütun — Pipeline OHE uygular.",
             "fix": "Otomatik olarak encode edilir."},
        ],
        "param_effects": {
            "contamination": "Tahmin ettiğiniz anomali oranı. Çok yüksek → normal örnekler de anomali sayılır.",
            "n_estimators":  "100 genelde yeterli. Arttırmak stable skor verir.",
        },
    },

    "LightGBM": {
        "group": "Classification / Regression",
        "task": "both",
        "description": "Microsoft LightGBM — büyük veri için XGBoost alternatifi. pip install lightgbm gerekir.",
        "sklearn_class": "lightgbm.LGBMClassifier",
        "params": {
            "n_estimators": {
                "type": "int", "default": 100, "min": 10, "max": 500, "step": 10,
                "label": "Boosting Rounds",
                "help": "100-300 genelde iyi.",
            },
            "learning_rate": {
                "type": "float", "default": 0.1, "min": 0.001, "max": 0.5, "step": 0.01, "log": True,
                "label": "Learning Rate",
                "help": "Küçük LR → n_estimators artırın.",
            },
            "max_depth": {
                "type": "int", "default": 0, "min": 0, "max": 20, "step": 1,
                "label": "Maksimum Derinlik (0=sınırsız)",
                "help": "LightGBM leaf-wise büyür, max_depth farklı davranır.",
            },
            "num_leaves": {
                "type": "int", "default": 31, "min": 5, "max": 200, "step": 5,
                "label": "Yaprak Sayısı (num_leaves)",
                "help": "LightGBM'in asıl karmaşıklık parametresi. 2^max_depth'ten az olmalı.",
            },
            "subsample": {
                "type": "float", "default": 0.8, "min": 0.3, "max": 1.0, "step": 0.05,
                "label": "Row Subsample",
                "help": "0.8 standart başlangıç.",
            },
        },
        "data_requirements": {
            "min_rows": 100, "handles_missing": True, "handles_categorical": True,
            "scale_sensitive": False, "outlier_sensitive": False,
            "multicollinearity_sensitive": False, "task": "both",
        },
        "diagnostics": [
            {"id": "not_installed", "check": lambda i: True, "severity": "warning",
             "message": lambda i: "⚠ LightGBM'in kurulu olması gerekir.",
             "fix": "pip install lightgbm"},
        ],
        "param_effects": {
            "num_leaves":    "Asıl karmaşıklık parametresi. 31 varsayılan. Overfit varsa azaltın.",
            "learning_rate": "Küçük LR + fazla ağaç → daha iyi genelleme.",
            "subsample":     "0.8 iyi başlangıç. Overfit varsa 0.6-0.7'ye düşürün.",
        },
    },
}

ALGORITHMS.update(_NEW_ALGORITHMS)

# ── PCA + MLP (Dense Neural Network) ─────────────────────────────────────────

_EXTRA_ALGORITHMS = {
    "PCA": {
        "group": "Dimensionality Reduction",
        "task": "unsupervised",
        "description": "Principal Component Analysis — boyut azaltma. Korelasyonlu özellikleri birbirine dik bileşenlere dönüştürür.",
        "sklearn_class": "sklearn.decomposition.PCA",
        "params": {
            "n_components": {
                "type": "int", "default": 2, "min": 1, "max": 50, "step": 1,
                "label": "Bileşen Sayısı (n_components)",
                "help": "Kaç boyuta indirgeneceği. 2-3 → görselleştirme. Explained variance'a bakarak belirleyin.",
            },
            "svd_solver": {
                "type": "choice", "default": "auto",
                "choices": ["auto", "full", "arpack", "randomized"],
                "label": "SVD Çözücü (svd_solver)",
                "help": "auto: sklearn en uygun seçer. randomized: büyük veri için hızlı. arpack: az bileşen için.",
            },
            "iterated_power": {
                "type": "int", "default": 4, "min": 0, "max": 20, "step": 1,
                "label": "İterasyon Sayısı (iterated_power)",
                "help": "Yalnızca svd_solver=randomized için geçerli. Artırılırsa daha doğru ama yavaş.",
            },
            "whiten": {
                "type": "bool", "default": False,
                "label": "Beyazlatma (whiten)",
                "help": "True → her bileşenin varyansı 1 olur. SVM ve KNN öncesinde faydalı.",
            },
        },
        "data_requirements": {
            "min_rows": 10, "numeric_features": True,
            "handles_missing": False, "handles_categorical": False,
            "scale_sensitive": True, "outlier_sensitive": True,
            "multicollinearity_sensitive": False, "task": "unsupervised",
        },
        "diagnostics": [
            {"id": "scale", "check": lambda i: i.get("feature_std_ratio", 1) > 5, "severity": "error",
             "message": lambda i: f"⛔ Özellikler farklı ölçekte (oran {i.get('feature_std_ratio',1):.1f}x) — PCA önce StandardScaler ister.",
             "fix": "Pipeline otomatik StandardScaler uygular."},
            {"id": "categorical", "check": lambda i: i["cat_cols"] > 0, "severity": "warning",
             "message": lambda i: f"⚠ {i['cat_cols']} kategorik sütun — PCA sayısal veri ister.",
             "fix": "Pipeline OHE uygular ama yorumlama zorlaşır."},
        ],
        "param_effects": {
            "n_components":    "Kritik parametre. Explained variance > %95 için kaç bileşen gerektiğini kontrol edin.",
            "svd_solver":      "randomized büyük matrisler için hızlı. full tam SVD yapar.",
            "iterated_power":  "randomized solver'da doğruluğu artırır. 4 genelde yeterli.",
            "whiten":          "True yapılırsa bileşenler normalize edilir — downstream modeller için faydalı.",
        },
    },

    "MLP": {
        "group": "Classification / Regression",
        "task": "both",
        "description": "Multi-Layer Perceptron (Dense Neural Network). Katmanlı tam bağlı sinir ağı. sklearn ile hızlı prototipleme.",
        "sklearn_class": "sklearn.neural_network.MLPClassifier",
        "params": {
            "hidden_layer_sizes": {
                "type": "choice", "default": "(100,)",
                "choices": ["(50,)", "(100,)", "(200,)", "(100, 50)", "(100, 100)", "(200, 100)", "(200, 100, 50)"],
                "label": "Gizli Katman Boyutları (hidden_layer_sizes)",
                "help": "(100,): 1 gizli katman 100 nöron. (100, 50): 2 katman. Derin ağ için veri çok olmalı.",
            },
            "activation": {
                "type": "choice", "default": "relu",
                "choices": ["relu", "tanh", "logistic", "identity"],
                "label": "Aktivasyon Fonksiyonu (activation)",
                "help": "relu: varsayılan, hızlı ve etkili. tanh: negatif değerler için. logistic: sigmoid. identity: lineer.",
            },
            "solver": {
                "type": "choice", "default": "adam",
                "choices": ["adam", "sgd", "lbfgs"],
                "label": "Optimizasyon Algoritması (solver)",
                "help": "adam: büyük veri için en iyi. sgd: momentum ile iyileştirilebilir. lbfgs: küçük veri.",
            },
            "alpha": {
                "type": "float", "default": 0.0001, "min": 1e-6, "max": 1.0, "step": 0.0001, "log": True,
                "label": "L2 Regularization (alpha)",
                "help": "Artırılırsa overfitting azalır. 0.0001 iyi başlangıç. Overfit varsa 0.01-0.1 deneyin.",
            },
            "learning_rate_init": {
                "type": "float", "default": 0.001, "min": 1e-5, "max": 0.1, "step": 0.001, "log": True,
                "label": "Başlangıç Learning Rate",
                "help": "adam için 0.001 standart. Çok büyük → diverge. Çok küçük → yavaş öğrenir.",
            },
            "max_iter": {
                "type": "int", "default": 200, "min": 50, "max": 1000, "step": 50,
                "label": "Max Epoch (max_iter)",
                "help": "200 başlangıç. Convergence uyarısı alırsanız artırın.",
            },
            "early_stopping": {
                "type": "bool", "default": True,
                "label": "Early Stopping",
                "help": "True → validation kaybı artmaya başlarsa eğitimi erken durdurur. Overfiti önler.",
            },
        },
        "data_requirements": {
            "min_rows": 100, "numeric_features": True,
            "handles_missing": False, "handles_categorical": False,
            "scale_sensitive": True, "outlier_sensitive": False,
            "multicollinearity_sensitive": False, "task": "both",
        },
        "diagnostics": [
            {"id": "scale", "check": lambda i: i.get("feature_std_ratio", 1) > 5, "severity": "error",
             "message": lambda i: "⛔ MLP ölçeğe çok duyarlı — StandardScaler zorunlu.",
             "fix": "Pipeline otomatik StandardScaler uygular."},
            {"id": "small_data", "check": lambda i: i["n_rows"] < 500, "severity": "warning",
             "message": lambda i: f"⚠ {i['n_rows']} satır — MLP büyük veriye daha uygun.",
             "fix": "Random Forest veya XGBoost genellikle küçük veride daha iyi."},
        ],
        "param_effects": {
            "hidden_layer_sizes":  "Ağ derinliği. Küçük başlayın: (100,). Overfit yoksa derinleştirin.",
            "activation":          "relu en hızlı ve genelde en iyi. Negatif çıktı gerekiyorsa tanh.",
            "solver":              "adam: büyük veri. lbfgs: küçük veri (<1000 satır).",
            "alpha":               "L2 regularization. Overfit varsa artırın (0.01, 0.1).",
            "learning_rate_init":  "adam ile 0.001 standart. Diverge ediyorsa azaltın.",
            "early_stopping":      "True önerilir — overfiti önler, optimal epoch'ta durur.",
        },
    },
}

ALGORITHMS.update(_EXTRA_ALGORITHMS)
