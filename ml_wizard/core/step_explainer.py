"""
Step explanations and advisor messages for each ML pipeline step.
"""
from core.state_manager import ProjectStep, MLTask, Framework


STEP_TITLES = {
    ProjectStep.WELCOME:             "🏠 Hoş Geldiniz",
    ProjectStep.TASK_SELECTION:      "🎯 Görev Seçimi",
    ProjectStep.FRAMEWORK_SELECTION: "⚙️ Framework Seçimi",
    ProjectStep.DATA_LOADING:        "📂 Veri Yükleme",
    ProjectStep.DATA_SPLIT:          "✂️ Veri Bölme",
    ProjectStep.MODEL_DESIGN:        "🏗️ Model Tasarımı",
    ProjectStep.TRAINING:            "🚂 Eğitim",
    ProjectStep.EVALUATION:          "📊 Değerlendirme",
    ProjectStep.FINE_TUNING:         "🔧 Fine-Tuning",
    ProjectStep.HYPERPARAMETER_OPT:  "🔬 Hiperparametre Optimizasyonu",
    ProjectStep.EXPORT:              "💾 Dışa Aktarma",
}

STEP_DESCRIPTIONS = {
    ProjectStep.TASK_SELECTION: """
## 🎯 Görev Seçimi

İlk adımda **ne tür bir makine öğrenmesi problemi çözeceğinizi** belirliyoruz.

Bu seçim çok önemlidir çünkü:
- Kullanılacak **model mimarisini** belirler
- **Kayıp fonksiyonunu** etkiler
- **Değerlendirme metriklerini** (MSE, Accuracy, F1 vb.) seçer
- Veri ön işleme adımlarını yönlendirir

### Seçenekler ve Açıklamaları:
- **Regression**: Sürekli sayısal bir değer tahminlemek (fiyat, sıcaklık, yaş)
- **Binary Classification**: İki sınıf arasında karar vermek (spam/değil, hasta/sağlıklı)
- **Multiclass Classification**: Birden fazla kategori (el yazısı rakamları, türler)
- **Clustering**: Etiket olmadan gruplama (müşteri segmentasyonu)
- **Image Classification**: Görüntü sınıflandırma (PyTorch/TF önerilir)
- **NLP / Text Classification**: Metin analizi (duygu analizi vb.)
- **Time Series**: Zaman serisi tahmini
""",

    ProjectStep.FRAMEWORK_SELECTION: """
## ⚙️ Framework Seçimi

Projeniz için hangi kütüphaneyi kullanacağınızı seçin.

### scikit-learn
✅ **Ne zaman kullanılır**: Küçük-orta veri, klasik ML algoritmalar, hızlı prototip
- Ridge, Lasso, RandomForest, GradientBoosting, SVM
- Otomatik pipeline, GridSearchCV kolaylığı
- GPU gerekmez

### PyTorch
✅ **Ne zaman kullanılır**: Derin öğrenme, özel mimari, araştırma
- Dinamik hesap grafı → debug kolaylığı
- GPU/MPS desteği
- Görüntü, NLP için geniş ekosistem

### TensorFlow / Keras
✅ **Ne zaman kullanılır**: Üretim dağıtımı, mobil/edge, Keras API kolaylığı
- TensorBoard entegrasyonu
- TF Serving, TFLite dışa aktarım
- Keras ile hızlı prototip
""",

    ProjectStep.DATA_LOADING: """
## 📂 Veri Yükleme

Modelinizi eğiteceğiniz veriyi tanımlayın.

### Yapmanız Gerekenler:
1. **Veri klasörünü** seçin (CSV, Excel, JSON desteklenir)
2. **Hedef sütunu (label)** belirtin — tahmin etmek istediğiniz sütun
3. **Özellik sütunlarını** seçin (feature selection)
4. Veri tiplerini gözden geçirin — kategorik sütunlar için encoding gerekebilir

### Dikkat Edilecekler:
- Eksik değerler otomatik tespit edilir
- Kategorik sütunlar one-hot encoding veya label encoding önerilir
- Dengesiz veri seti (imbalanced) tespit edilirse uyarı verilir
- Çok yüksek korelasyonlu özellikler işaretlenir
""",

    ProjectStep.DATA_SPLIT: """
## ✂️ Veri Bölme (Train / Validation / Test)

Verinizi üç parçaya ayırmanız gerekir:

| Küme | Amaç |
|------|------|
| **Train** | Modelin öğrenmesi |
| **Validation** | Eğitim sırasında izleme, erken durdurma |
| **Test** | Nihai tarafsız değerlendirme |

### Önerilen Oranlar:
- **Küçük veri (<1000)**: 70 / 15 / 15
- **Orta veri (1K-100K)**: 80 / 10 / 10
- **Büyük veri (>100K)**: 90 / 5 / 5

⚠️ Test seti eğitim sırasında **asla** kullanılmamalıdır.
""",

    ProjectStep.MODEL_DESIGN: """
## 🏗️ Model Tasarımı

Modelinizin mimarisini ve hiperparametrelerini ayarlayın.

### Kritik Parametreler:
- **Katman sayısı/boyutu**: Çok büyük → overfitting, çok küçük → underfitting
- **Dropout**: Overfitting'i önler (önerilen: 0.2–0.5)
- **Learning Rate**: En önemli hiperparametre (başlangıç: 1e-3)
- **Batch Size**: Büyük batch → hızlı ama genelleme düşebilir
- **Regularization (L1/L2)**: Ağırlıkları sınırlar, aşırı öğrenmeyi önler

### Alternatif Mimariler:
scikit-learn'de algoritma seçimi, PyTorch/TF'de katman sayısı/tipi olarak sunulur.
""",

    ProjectStep.TRAINING: """
## 🚂 Eğitim

Modelinizi veriyle eğitin.

### Eğitim Kontrolleri:
- **Early Stopping**: Validation loss artmaya başlayınca dur
- **Checkpoint**: En iyi modeli kaydet
- **LR Scheduler**: Learning rate'i epoch ile azalt

### İzlenecek Sinyaller:
- Train loss düşüyor, val loss stabil → İyi öğreniyor
- Train loss düşüyor, val loss artıyor → **Overfitting** (dropout artır, veri artır)
- Her ikisi de düşmüyor → **Underfitting** (model kapasitesini artır, LR değiştir)
""",

    ProjectStep.EVALUATION: """
## 📊 Model Değerlendirme

Eğitilen modelinizi test seti üzerinde değerlendirin.

### Metrikler (Görev Tipine Göre):
**Regression**: MSE, RMSE, MAE, R², MAPE
**Classification**: Accuracy, Precision, Recall, F1, AUC-ROC, Confusion Matrix
**Clustering**: Silhouette Score, Davies-Bouldin Index, Calinski-Harabasz

### Grafikler:
- Loss/Accuracy eğrileri
- Actual vs Predicted scatter plot
- Confusion Matrix ısı haritası
- ROC Curve
""",

    ProjectStep.FINE_TUNING: """
## 🔧 Fine-Tuning

Mevcut bir modeli yeni veriye veya göreve uyarlamak için kullanılır.

### Ne Zaman Gerekli:
- Önceden eğitilmiş (pretrained) bir model var
- Yeni domain/veri tipine uyarlamak istiyorsunuz
- Sıfırdan eğitmek yerine zamandan/kaynaktan tasarruf

### Strateji:
1. **Freeze & Train**: Alt katmanları dondur, üstü eğit
2. **Gradual Unfreeze**: Katmanları yavaş yavaş çöz
3. **Discriminative LR**: Her katmana farklı öğrenme hızı

### Ağırlık Ayarı:
Her katmanın learning rate çarpanını sliderla ayarlayabilirsiniz.
""",

    ProjectStep.HYPERPARAMETER_OPT: """
## 🔬 Hiperparametre Optimizasyonu

En iyi model konfigürasyonunu otomatik bul.

### Yöntemler:
- **Grid Search**: Tüm kombinasyonları dene — küçük uzaylar için
- **Random Search**: Rastgele örnekleme — orta büyüklükte uzaylar
- **Bayesian (Optuna)**: Akıllı arama, önceki denemelerden öğren — en verimli

### Öneriler:
- Learning Rate: log-uniform [1e-5, 1e-1]
- Batch Size: [16, 32, 64, 128]
- Katman Sayısı: [1, 2, 3, 4]
- Dropout: uniform [0.0, 0.5]

⏱️ Grid Search O(n^k) maliyetlidir — parametre sayısını sınırlı tutun.
""",

    ProjectStep.EXPORT: """
## 💾 Proje Dışa Aktarma

Tüm adımları tamamladınız! Projenizi kaydedin.

### Oluşturulan Dosyalar:
- `data_loading.py` — Veri yükleme ve bölme
- `model.py` — Model mimarisi
- `train.py` — Tam eğitim scripti
- `fine_tune.py` — Fine-tuning scripti
- `hpo.py` — Hiperparametre optimizasyonu
- `requirements.txt` — Gerekli kütüphaneler
- `README.md` — Kullanım kılavuzu
""",
}


def get_step_explanation(step: ProjectStep) -> str:
    return STEP_DESCRIPTIONS.get(step, f"## {STEP_TITLES.get(step, str(step))}\n\nBu adım için açıklama hazırlanıyor...")


def get_step_summary(state) -> str:
    """Returns a summary of what has been done so far."""
    lines = ["### ✅ Şimdiye Kadar Yapılanlar\n"]
    if state.task:
        lines.append(f"- **Görev**: {state.task.value}")
    if state.framework:
        lines.append(f"- **Framework**: {state.framework.value}")
    if state.data_config.file_path:
        lines.append(f"- **Veri**: `{state.data_config.file_path}` ({state.data_config.n_samples} satır, {state.data_config.n_features} özellik)")
        lines.append(f"- **Bölme**: Train {state.data_config.train_ratio*100:.0f}% / Val {state.data_config.val_ratio*100:.0f}% / Test {state.data_config.test_ratio*100:.0f}%")
    if state.model_config.architecture:
        lines.append(f"- **Model**: {state.model_config.architecture}")
        lines.append(f"- **LR**: {state.model_config.learning_rate} | **Epochs**: {state.model_config.epochs} | **Batch**: {state.model_config.batch_size}")
    if state.evaluation_results:
        lines.append("- **Değerlendirme**:")
        for k, v in state.evaluation_results.items():
            lines.append(f"  - {k}: {v:.4f}" if isinstance(v, float) else f"  - {k}: {v}")
    return "\n".join(lines)
