# 🧠 ML Wizard — Modüler AutoML Studio

Adım adım, tam entegre bir makine öğrenmesi projesi oluşturmanızı sağlayan PyQt6 tabanlı masaüstü uygulaması.

## 🚀 Kurulum

```bash
pip install PyQt6 numpy pandas scikit-learn matplotlib seaborn torch optuna openpyxl
# TensorFlow isteğe bağlı:
pip install tensorflow
```

## ▶️ Çalıştırma

```bash
cd ml_wizard
python main.py
```

## 🗂️ Proje Yapısı

```
ml_wizard/
├── main.py                  # Giriş noktası
├── requirements.txt
├── core/
│   ├── state_manager.py     # Merkezi durum yönetimi (Singleton)
│   ├── code_generator.py    # Tüm framework/görev için kod üretici
│   └── step_explainer.py    # Adım açıklamaları ve özetleri
├── ui/
│   ├── widgets.py           # Yeniden kullanılabilir widget'lar
│   ├── step_panels.py       # Her adım için panel sınıfları
│   └── main_window.py       # Ana pencere (sidebar + stacked wizard)
└── modules/                 # Gelecek plugin'ler için
```

## 🧭 Wizard Adımları

| # | Adım | Açıklama |
|---|------|----------|
| 0 | Hoş Geldiniz | Proje adı |
| 1 | Görev Seçimi | Regression, Classification, Clustering vb. |
| 2 | Framework | scikit-learn, PyTorch, TensorFlow |
| 3 | Veri Yükleme | CSV/Excel/JSON, sütun seçimi, dtype analizi |
| 4 | Veri Bölme | Train/Val/Test sliderları, stratified split |
| 5 | Model Tasarımı | Mimari, hiperparametreler, regularization |
| 6 | Eğitim | Kod üretimi, early stopping, checkpointing |
| 7 | Değerlendirme | Göreve özel metrikler, manuel giriş |
| 8 | Fine-Tuning | Layer dondurma, per-layer LR çarpanları |
| 9 | HPO | Grid/Random/Bayesian, arama uzayı tasarımı |
| 10 | Dışa Aktarma | Tüm Python dosyaları + requirements + README |

## 📊 Desteklenen Görevler & Metrikler

| Görev | Metrikler |
|-------|-----------|
| Regression | MSE, RMSE, MAE, R², MAPE |
| Binary/Multiclass | Accuracy, Precision, Recall, F1, AUC-ROC |
| Clustering | Silhouette, Davies-Bouldin, Calinski-Harabasz |
| Image/NLP/TS | Accuracy, F1 (framework'e göre) |

## ⚙️ Desteklenen Framework'ler

- **scikit-learn**: Ridge, Lasso, ElasticNet, RandomForest, GradientBoosting, SVR/SVC, KMeans, DBSCAN
- **PyTorch**: MLP, özel katman yapısı, DataLoader, GPU desteği
- **TensorFlow/Keras**: Sequential API, callbacks, TensorBoard ready

## 🔧 Mimari Notlar

- **StateManager** Singleton: tüm durum tek yerden yönetilir
- **CodeGenerator**: durum nesnesinden tam çalışan Python kodu üretir
- Her panel `step_completed` sinyali yayar → ana pencere sıradaki adıma geçer
- Sliderların etkisi anlık olarak açıklanır (tooltip effect label)
- Birbirine bağlı metrikler (train+val+test = 1.0) otomatik sınırlanır
