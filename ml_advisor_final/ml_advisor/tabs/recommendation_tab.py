"""
Tab 4 — Öneri Motoru
Veri + algoritma + model sonucuna göre ne değiştirilmeli → sonuç nasıl iyileşir
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QFrame, QScrollArea, QTextEdit, QSizePolicy
)
from PyQt5.QtCore import Qt

from core.algorithms import ALGORITHMS
from core.analyzer import analyze_dataset, get_data_quality_score


class RecommendationCard(QFrame):
    def __init__(self, title: str, items: list, color: str, parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(8)

        title_lbl = QLabel(title)
        title_lbl.setStyleSheet(f"color: {color}; font-size: 14px; font-weight: bold;")
        layout.addWidget(title_lbl)

        for item in items:
            if isinstance(item, tuple):
                label, detail = item
                item_frame = QFrame()
                item_frame.setStyleSheet(f"background: {color}11; border-left: 3px solid {color}; border-radius: 0 4px 4px 0;")
                il = QVBoxLayout(item_frame)
                il.setContentsMargins(10, 6, 10, 6)
                il.setSpacing(2)
                lbl = QLabel(label)
                lbl.setWordWrap(True)
                lbl.setStyleSheet(f"color: #e6edf3; font-size: 12px; font-weight: 500;")
                il.addWidget(lbl)
                if detail:
                    det_lbl = QLabel(detail)
                    det_lbl.setWordWrap(True)
                    det_lbl.setStyleSheet("color: #8b949e; font-size: 11px;")
                    il.addWidget(det_lbl)
                layout.addWidget(item_frame)
            else:
                lbl = QLabel(f"  • {item}")
                lbl.setWordWrap(True)
                lbl.setStyleSheet("color: #c9d1d9; font-size: 12px;")
                layout.addWidget(lbl)


class RecommendationTab(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.df = None
        self.target_col = None
        self.algo_name = None
        self.last_result = None
        self._build_ui()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        hdr = QHBoxLayout()
        t = QLabel("💡 Öneri & İyileştirme Rehberi")
        t.setObjectName("title")
        hdr.addWidget(t)
        hdr.addStretch()

        refresh_btn = QPushButton("🔄 Güncelle")
        refresh_btn.setObjectName("secondary")
        refresh_btn.clicked.connect(self._build_recommendations)
        hdr.addWidget(refresh_btn)
        layout.addLayout(hdr)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)

        self.content = QWidget()
        self.content_layout = QVBoxLayout(self.content)
        self.content_layout.setContentsMargins(0, 0, 10, 0)
        self.content_layout.setSpacing(12)
        self._build_placeholder()
        scroll.setWidget(self.content)
        layout.addWidget(scroll, 1)

    def _build_placeholder(self):
        ph = QLabel("💡 Veri ve algoritma seçildikten sonra\niyileştirme önerileri burada görünecek.")
        ph.setAlignment(Qt.AlignCenter)
        ph.setStyleSheet("color: #30363d; font-size: 15px; padding: 60px;")
        self.content_layout.addWidget(ph)
        self.content_layout.addStretch()

    def _clear(self):
        while self.content_layout.count():
            item = self.content_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

    def update_data(self, df, target_col):
        self.df = df
        self.target_col = target_col if target_col else None
        self._build_recommendations()

    def update_algo(self, algo_name):
        self.algo_name = algo_name
        self._build_recommendations()

    def update_result(self, result: dict):
        self.last_result = result
        self._build_recommendations()

    def _build_recommendations(self):
        if self.df is None:
            return
        self._clear()

        info = analyze_dataset(self.df, self.target_col)
        scores = get_data_quality_score(info)
        algo_info = ALGORITHMS.get(self.algo_name, {}) if self.algo_name else {}
        result = self.last_result or {}

        # ── 1. Veri Kalitesi Önerileri
        data_recs = []

        if info["missing_pct"] > 0:
            data_recs.append((
                f"⛔ %{info['missing_pct']:.1f} eksik değer var",
                "Strateji: Sayısal sütunlar için medyan, kategorik için mod imputation. "
                "Eksik oranı >%30 ise o sütunu silin. 'Otomatik Düzelt' butonunu kullanabilirsiniz."
            ))

        if info["cat_cols"] > 0:
            data_recs.append((
                f"🔤 {info['cat_cols']} kategorik sütun bulundu",
                "One-Hot Encoding: az kategorili (<15) nominaller için. "
                "Label Encoding: ordinal (sıralı) değerler için. "
                "Target Encoding: yüksek kardinalite için."
            ))

        if info.get("feature_std_ratio", 1) > 10:
            data_recs.append((
                f"📏 Özellikler farklı ölçekte (std oranı {info.get('feature_std_ratio',1):.1f}x)",
                "StandardScaler: ortalama=0, std=1 — distance-based ve gradient algoritmalar için zorunlu.\n"
                "MinMaxScaler: [0,1] aralığı — neural network ve görüntü için.\n"
                "Etkilenen algoritmalar: SVM, KNN, Logistic Regression, K-Means."
            ))

        if info.get("outlier_pct", 0) > 5:
            data_recs.append((
                f"📍 %{info.get('outlier_pct',0):.1f} aykırı değer",
                "IQR yöntemi ile temizleme, veya Winsorizing (clip). "
                "Alternatif: Huber loss / Robust Scaler kullanın. "
                "Tree modeller aykırı değere dayanıklıdır."
            ))

        if info.get("max_corr", 0) > 0.9:
            corr_pairs = info.get("high_corr_pairs", [])
            pairs_str = ", ".join([f"{a}↔{b}" for a, b, _ in corr_pairs[:3]])
            data_recs.append((
                f"🔗 Yüksek korelasyon ({info.get('max_corr',0):.2f}): {pairs_str}",
                "Birbirini tekrarlayan özelliklerden birini çıkarın veya PCA uygulayın. "
                "Ridge Regression çoklu bağlantıya daha dayanıklıdır."
            ))

        if info["n_rows"] < 100:
            data_recs.append((
                f"📐 Az veri ({info['n_rows']} satır)",
                "K-Fold Cross Validation kullanın (k=5 veya 10). "
                "Data augmentation deneyin. "
                "Basit modeller tercih edin (Logistic Regression, Ridge). "
                "Transfer learning düşünün."
            ))

        if info.get("class_imbalance", 1) > 3 and info.get("target_type") == "categorical":
            data_recs.append((
                f"⚖ Sınıf dengesizliği ({info.get('class_imbalance',1):.1f}x)",
                "class_weight='balanced' parametresi ekleyin. "
                "SMOTE ile azınlık sınıfını oversampling yapın. "
                "Accuracy yerine F1/AUC-ROC kullanın. "
                "Threshold'u optimize edin."
            ))

        if data_recs:
            card = RecommendationCard("🔧 Veri İyileştirme Önerileri", data_recs, "#d29922")
            self.content_layout.addWidget(card)

        # ── 1b. Veri Kalitesi Ek Uyarılar ────────────────────────────────────
        extra_recs = []

        n_dup = info.get("n_duplicates", 0)
        if n_dup > 0:
            extra_recs.append((
                f"🔁 {n_dup} duplicate satır tespit edildi (%{info.get('duplicate_pct',0):.1f})",
                "Otomatik Düzelt butonu ile silinebilir. Duplicate veriler modeli yanıltır."
            ))

        const = info.get("constant_cols", [])
        if const:
            extra_recs.append((
                f"📌 {len(const)} sabit sütun — hiç değişmiyor: {const[:3]}",
                "Bu sütunlar model için bilgi taşımaz, silinmeli. Otomatik Düzelt ile temizlenir."
            ))

        high_card = info.get("high_cardinality_cols", [])
        if high_card:
            cols_str = ", ".join([f"{c} ({n} unique)" for c, n in high_card[:3]])
            extra_recs.append((
                f"🃏 Yüksek kardinaliteli sütunlar: {cols_str}",
                "One-Hot Encoding bu sütunlarda binlerce sütun üretir.\n"
                "Target Encoding veya top-N + Other stratejisi kullanın."
            ))

        high_skew = info.get("high_skew_cols", [])
        if high_skew:
            sk_str = ", ".join([f"{c} (skew={v:.1f})" for c, v in high_skew[:3]])
            extra_recs.append((
                f"📐 Çarpık dağılım: {sk_str}",
                "Log transform veya Box-Cox ile normalize edin.\n"
                "Çarpık özellikler lineer modelleri etkiler, tree modeller daha dayanıklıdır."
            ))

        bool_cols = info.get("bool_cols", [])
        dt_cols   = info.get("datetime_cols", [])
        if bool_cols:
            extra_recs.append((f"☑ {len(bool_cols)} boolean sütun bulundu: {bool_cols[:3]}",
                               "int'e dönüştürüldüğünde model tarafından otomatik kullanılabilir."))
        if dt_cols:
            extra_recs.append((f"📅 {len(dt_cols)} datetime sütun: {dt_cols[:3]}",
                               "Year, month, day, weekday, hour gibi özellikler türetin (feature engineering)."))

        if extra_recs:
            card = RecommendationCard("🔎 Veri Kalitesi Detayları", extra_recs, "#2BCBBA")
            self.content_layout.addWidget(card)

        # ── 2. Model Performansı Önerileri
        if result.get("success"):
            model_recs = []
            status = result.get("overfit_status", "normal")
            gap = result.get("gap", 0)
            train = result.get("train_score", 0)
            test = result.get("test_score", 0)

            if status == "overfit":
                model_recs.append((
                    f"🔴 Overfitting tespit edildi (Train={train:.3f}, Test={test:.3f}, Gap={gap:.3f})",
                    "1. Regularization artırın (Ridge'de alpha↑, RF'de max_depth↓)\n"
                    "2. Daha fazla eğitim verisi ekleyin\n"
                    "3. Feature selection yapın (önemsiz sütunları çıkarın)\n"
                    "4. Early stopping kullanın\n"
                    "5. Dropout veya ensemble yöntemleri deneyin"
                ))
            elif status == "underfit":
                model_recs.append((
                    f"🟡 Underfitting tespit edildi (Test={test:.3f})",
                    "1. Model karmaşıklığını artırın (RF'de max_depth↑, n_estimators↑)\n"
                    "2. Regularization azaltın\n"
                    "3. Daha fazla özellik ekleyin veya polynomial features deneyin\n"
                    "4. Farklı/daha güçlü algoritma deneyin\n"
                    "5. Hiperparametre tuning yapın (GridSearchCV)"
                ))
            else:
                model_recs.append((
                    f"🟢 Model dengeli (Train={train:.3f}, Test={test:.3f})",
                    "Model şu an iyi durumda. Performansı daha da artırmak için:\n"
                    "1. Ensemble yöntemler deneyin (Stacking, Voting)\n"
                    "2. Feature engineering — yeni özellikler türetin\n"
                    "3. Hyperparameter optimization (Optuna, RandomizedSearchCV)\n"
                    "4. Daha fazla veri toplayın"
                ))

            cv = result.get("cv_mean", 0)
            cv_std = result.get("cv_std", 0)
            if cv_std > 0.1:
                model_recs.append((
                    f"📊 Cross-validation yüksek varyans (CV={cv:.3f} ± {cv_std:.3f})",
                    "Model kararsız: farklı fold'larda çok farklı skor alıyor.\n"
                    "Stratified K-Fold kullanın, regularization artırın, daha fazla veri ekleyin."
                ))

            if model_recs:
                card = RecommendationCard("🎯 Model Performansı Önerileri", model_recs, "#1f6feb")
                self.content_layout.addWidget(card)

        # ── 3. Algoritma Alternatifleri
        self._add_algo_alternatives(info, result)

        # ── 4. Özellik Önemi Grafiği
        if result.get("model") and hasattr(result["model"], "feature_importances_"):
            self._add_feature_importance(result)

        # ── 5. Veri Büyütme Önerisi
        self._add_data_growth_recs(info, result)

        # ── 6. Özet Skor
        self._add_summary_score(scores, result)

        self.content_layout.addStretch()

    def _add_algo_alternatives(self, info, result):
        task = None
        if self.target_col and self.df is not None and self.target_col in self.df.columns:
            col = self.df[self.target_col]
            task = "regression" if pd.api.types.is_numeric_dtype(col) else "classification"

        if not task:
            return

        alt_recs = []
        current = self.algo_name or ""
        n_rows = info["n_rows"]
        n_features = info["n_features"]

        if task == "regression":
            if current != "Ridge Regression" and info.get("max_corr", 0) > 0.8:
                alt_recs.append(("Ridge Regression", "Çoklu bağlantı varsa OLS'den çok daha iyi sonuç verir."))
            if current != "Lasso Regression" and n_features > 20:
                alt_recs.append(("Lasso Regression", "Çok sayıda özellikte otomatik feature selection yapar."))
            if current != "Random Forest" and n_rows > 100:
                alt_recs.append(("Random Forest", "Non-linear ilişkileri yakalar, outlier'a dayanıklı."))
            if current != "XGBoost" and n_rows > 200:
                alt_recs.append(("XGBoost", "Gerçek xgboost kütüphanesi — regresyon SOTA'sı."))
            if current != "LightGBM" and n_rows > 500:
                alt_recs.append(("LightGBM", "Büyük veri için XGBoost alternatifi, genellikle daha hızlı."))
            if current != "HistGradientBoosting":
                alt_recs.append(("HistGradientBoosting", "Eksik veri tolere eder, sklearn'in en iyi GB modeli."))
        else:
            if current != "Logistic Regression" and n_features < 50:
                alt_recs.append(("Logistic Regression", "Baseline olarak her zaman önce deneyin. Yorumlaması kolay."))
            if current != "Random Forest" and n_rows > 100:
                alt_recs.append(("Random Forest", "Güçlü, overfit'e dayanıklı, feature importance verir."))
            if current != "XGBoost" and n_rows > 200:
                alt_recs.append(("XGBoost", "Gerçek xgboost kütüphanesi — tablo verisi SOTA'sı."))
            if current != "LightGBM" and n_rows > 500:
                alt_recs.append(("LightGBM", "XGBoost'tan genellikle daha hızlı, büyük veri için ideal."))
            if current != "HistGradientBoosting" and n_rows > 300:
                alt_recs.append(("HistGradientBoosting", "Eksik veri desteği, hızlı ve güçlü sklearn modeli."))
            if current != "ExtraTrees" and n_rows > 100:
                alt_recs.append(("ExtraTrees", "Random Forest'tan genellikle daha hızlı, benzer performans."))
            if current != "SVM" and n_rows < 5000:
                alt_recs.append(("SVM", "Küçük/orta veri setlerinde mükemmel sonuç verebilir."))

        if alt_recs:
            items = [(f"✦ {name}", reason) for name, reason in alt_recs[:4]]
            card = RecommendationCard("🔄 Alternatif Algoritmalar", items, "#A55EEA")
            self.content_layout.addWidget(card)

    def _add_feature_importance(self, result):
        try:
            model = result["model"]
            importances = model.feature_importances_

            # Pipeline'dan gelen doğru feature isimlerini kullan
            feature_names = result.get("feature_names")
            if not feature_names:
                if self.df is not None and self.target_col:
                    X = self.df.drop(columns=[self.target_col]) if self.target_col in self.df.columns else self.df
                    feature_names = list(X.columns)
                else:
                    feature_names = [f"F{i}" for i in range(len(importances))]

            n = min(len(importances), len(feature_names))
            importances = importances[:n]
            feature_names = feature_names[:n]

            indices = np.argsort(importances)[::-1][:12]
            top_names = [feature_names[i][:18] for i in indices]
            top_vals = [importances[i] for i in indices]

            fig = Figure(figsize=(7, 3), facecolor="#161b22")
            ax = fig.add_subplot(111)
            ax.set_facecolor("#161b22")

            bars = ax.barh(range(len(top_names)), top_vals[::-1],
                           color="#1f6feb", alpha=0.8, edgecolor="none")
            ax.set_yticks(range(len(top_names)))
            ax.set_yticklabels(top_names[::-1], color="#8b949e", fontsize=9)
            ax.set_xlabel("Önem Skoru", color="#8b949e", fontsize=9)
            ax.set_title("Feature Importance (En Önemli 12)", color="#e6edf3", fontsize=11)
            ax.tick_params(colors="#8b949e")
            for spine in ax.spines.values():
                spine.set_color("#30363d")
            fig.tight_layout()

            canvas = FigureCanvas(fig)
            canvas.setFixedHeight(220)

            frame = QFrame()
            frame.setObjectName("card")
            fl = QVBoxLayout(frame)
            fl.setContentsMargins(12, 10, 12, 10)
            lbl = QLabel("🏆 Feature Importance — Hangi Özellik Ne Kadar Önemli?")
            lbl.setObjectName("section")
            fl.addWidget(lbl)
            hint = QLabel("Düşük önemli özellikler çıkarılabilir → model basitleşir, hız artar, bazen performans da iyileşir.")
            hint.setStyleSheet("color: #8b949e; font-size: 11px;")
            fl.addWidget(hint)
            fl.addWidget(canvas)
            self.content_layout.addWidget(frame)
        except Exception:
            pass

    def _add_data_growth_recs(self, info, result):
        recs = []
        n = info["n_rows"]

        if n < 50:
            recs.append(("Az veri (<50 satır)", "LOO-CV kullanın, basit model seçin, regularization zorunlu."))
        elif n < 200:
            recs.append(("Küçük veri (50-200 satır)", "K-Fold CV (k=10), regularization, basit model."))
        elif n < 1000:
            recs.append(("Orta veri (200-1000 satır)", "Çoğu algoritma çalışır. K-Fold CV=5 ideal."))
        elif n < 10000:
            recs.append(("Büyük veri (1K-10K satır)", "Gradient Boosting, RF güçlü. SVM yavaşlayabilir."))
        else:
            recs.append(("Çok büyük veri (>10K satır)", "SVM'den kaçının. LinearSVM, SGD, LightGBM tercih edin."))

        if result.get("success"):
            test_score = result.get("test_score", 0)
            if test_score < 0.7:
                recs.append((
                    "Daha fazla veri toplayın",
                    f"Test skoru {test_score:.3f} orta seviyede. "
                    "Veri 2-3 katına çıkarsa model önemli iyileşme gösterebilir."
                ))

        if recs:
            card = RecommendationCard("📐 Veri Boyutu Rehberi", recs, "#2BCBBA")
            self.content_layout.addWidget(card)

    def _add_summary_score(self, scores, result):
        frame = QFrame()
        frame.setObjectName("card")
        fl = QVBoxLayout(frame)
        fl.setContentsMargins(14, 12, 14, 12)
        fl.setSpacing(8)

        title = QLabel("🏁 Genel Durum Özeti")
        title.setObjectName("section")
        fl.addWidget(title)

        row = QHBoxLayout()
        row.setSpacing(10)

        items = [
            ("Veri Kalitesi", scores["overall"], "#1f6feb"),
            ("Eksiksizlik", scores["completeness"], "#3fb950"),
            ("Ölçek Tutarlılığı", scores["scale_consistency"], "#d29922"),
        ]

        if result.get("success"):
            test = result.get("test_score", 0)
            items.append(("Model Test Skoru", int(test * 100), "#A55EEA"))

        for name, val, color in items:
            card = QFrame()
            card.setObjectName("card")
            card.setFixedHeight(75)
            cl = QVBoxLayout(card)
            cl.setContentsMargins(10, 6, 10, 6)
            lbl_color = "#3fb950" if val >= 70 else "#d29922" if val >= 50 else "#f85149"
            v = QLabel(f"{val}")
            v.setStyleSheet(f"color: {lbl_color}; font-size: 20px; font-weight: bold;")
            v.setAlignment(Qt.AlignCenter)
            cl.addWidget(v)
            l = QLabel(name)
            l.setStyleSheet("color: #8b949e; font-size: 11px;")
            l.setAlignment(Qt.AlignCenter)
            cl.addWidget(l)
            row.addWidget(card)

        fl.addLayout(row)
        self.content_layout.addWidget(frame)
