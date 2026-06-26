"""
ML Interview Questions Database
230+ questions organized by section, difficulty, and type
"""

SECTIONS = {
    "foundations": {
        "title": "Foundations of Machine Learning",
        "icon": "🧠",
        "color": "#6C63FF",
        "topics": [
            {
                "id": "F01",
                "title": "Supervised, Unsupervised ve Reinforcement Learning",
                "difficulty": "Temel",
                "tags": ["paradigm", "core"],
                "theory": """**Supervised Learning:** Etiketli verilerle modeli eğitme. Her eğitim örneği için doğru çıktı verilir. Amaç: input→output mapping öğrenmek.\n\n**Unsupervised Learning:** Etiketsiz verilerden örüntü keşfi. Kümeleme, boyut indirgeme, yoğunluk tahmini.\n\n**Reinforcement Learning:** Ajan, çevreden ödül/ceza alarak optimal politikayı öğrenir. Markov Decision Process.\n\n**Temel Fark:** Veri etiketleme ve öğrenme sinyali. Supervised→label, Unsupervised→yapı, RL→reward.""",
                "questions": [
                    {"q": "Supervised ve unsupervised learning arasındaki temel fark nedir?", "a": "Etiketli vs etiketsiz veri kullanımı. Supervised: mapping f(x)→y öğrenir. Unsupervised: veri yapısını/örüntüsünü keşfeder.", "type": "conceptual"},
                    {"q": "Hangi durumlarda reinforcement learning tercih edilir?", "a": "Sequential decision-making problemlerinde: oyunlar, robotik, öneri sistemleri. Ortamla etkileşim gerektiğinde ve reward sinyali tanımlanabildiğinde.", "type": "applied"},
                    {"q": "Semi-supervised learning nedir ve nerede kullanılır?", "a": "Az etiketli + çok etiketsiz veriyi birleştirir. Tıbbi görüntüleme, NLP gibi etiketlemenin pahalı olduğu alanlarda kullanılır.", "type": "advanced"},
                ],
            },
            {
                "id": "F02",
                "title": "Bias-Variance Tradeoff",
                "difficulty": "Orta",
                "tags": ["overfitting", "generalization"],
                "theory": """**Bias (Önyargı):** Model varsayımlarından kaynaklanan hata. Yüksek bias = underfitting. Model gerçek ilişkiyi yakalayamıyor.\n\n**Variance (Varyans):** Eğitim verisi değişikliğine karşı duyarlılık. Yüksek varyans = overfitting. Model gürültüyü ezberliyor.\n\n**Total Error:** Bias² + Variance + Irreducible Noise\n\n**Tradeoff:** Model karmaşıklığı arttıkça bias↓ variance↑. Optimal nokta: ikisini dengeleyen nokta.""",
                "questions": [
                    {"q": "Bias-Variance tradeoff matematiksel olarak nasıl ifade edilir?", "a": "E[(y-ŷ)²] = Bias²(ŷ) + Var(ŷ) + σ²(irreducible). Her terimi minimize etmek farklı yönlere çeker.", "type": "mathematical"},
                    {"q": "Yüksek variance'ı nasıl azaltırsınız?", "a": "Regularization (L1/L2), daha fazla eğitim verisi, dropout, ensemble methods (bagging), model karmaşıklığını azaltma.", "type": "practical"},
                    {"q": "Learning curve'den bias/variance problemi nasıl teşhis edilir?", "a": "Train/val hataları yakınsa ama yüksekse: high bias. Train düşük val yüksekse ve aralarında büyük gap varsa: high variance.", "type": "diagnostic"},
                ],
            },
            {
                "id": "F03",
                "title": "Curse of Dimensionality",
                "difficulty": "Orta",
                "tags": ["dimensionality", "distance"],
                "theory": """**Tanım:** Boyut sayısı arttıkça veri uzayı üstel büyür, mevcut veri seyrekleşir.\n\n**Sonuçlar:**\n- Tüm noktalar birbirine eşit uzakta görünür\n- Hacim köşelere konsantre olur\n- Model eğitimi için üstel veri gerekir\n- kNN gibi mesafeye dayalı algoritmalar bozulur\n\n**Çözüm:** PCA, t-SNE, feature selection, autoencoder.""",
                "questions": [
                    {"q": "Curse of dimensionality kNN'i neden etkiler?", "a": "Yüksek boyutta tüm noktalar birbirine benzer uzaklıkta → komşuluk anlamını kaybeder. Kontrast ratio: (max-min)/min → 0.", "type": "conceptual"},
                    {"q": "d boyutlu küpte köşelerde veri neden konsantre olur?", "a": "d→∞ de, tüm veri köşe bölgelerinde yoğunlaşır. Merkezdeki kürenin hacmi d arttıkça sıfıra gider.", "type": "mathematical"},
                ],
            },
        ],
    },
    "regression": {
        "title": "Regression",
        "icon": "📈",
        "color": "#FF6B6B",
        "topics": [
            {
                "id": "R01",
                "title": "OLS ve BLUE (Gauss-Markov)",
                "difficulty": "Orta",
                "tags": ["OLS", "linear", "statistics"],
                "theory": """**OLS:** β = (X'X)⁻¹X'y — artıkların karesinin toplamını minimize eder.\n\n**BLUE (Best Linear Unbiased Estimator):** Gauss-Markov varsayımları:\n1. Doğrusallık\n2. Rastgele örnekleme\n3. Çoklu doğrusal bağlantı yok\n4. Sıfır koşullu ortalama E(ε|X)=0\n5. Homoskedastik: Var(ε|X)=σ²I\n\nBu koşullar altında OLS en iyi doğrusal tarafsız tahmincidir.""",
                "questions": [
                    {"q": "OLS varsayımları ihlal edildiğinde ne yaparsınız?", "a": "Heteroskedasticity→WLS/robust SE. Otokorelasyon→GLS/Newey-West. Çoklu bağlantı→Ridge/PCA. Normallik ihlali→bootstrap.", "type": "practical"},
                    {"q": "R² vs Adjusted R² farkı nedir?", "a": "R² her yeni değişkenle artar. Adjusted R²=(1-(1-R²)(n-1)/(n-p-1)) gereksiz değişkenleri cezalandırır.", "type": "statistical"},
                ],
            },
            {
                "id": "R02",
                "title": "Ridge, Lasso, Elastic Net",
                "difficulty": "Orta",
                "tags": ["regularization", "shrinkage"],
                "theory": """**Ridge (L2):** Loss + λΣβ² → katsayıları sıfıra yaklaştırır, sıfır yapmaz. Tüm değişkenleri tutar.\n\n**Lasso (L1):** Loss + λΣ|β| → sparse solution, bazı katsayıları tam sıfır yapar. Feature selection.\n\n**Elastic Net:** α*L1 + (1-α)*L2 — ikisinin kombinasyonu. Gruplu değişkenler için ideal.\n\n**Seçim:** p>>n → Lasso. Multicollinearity yoğun → Ridge. Grup değişken seçimi → Elastic Net.""",
                "questions": [
                    {"q": "Neden Lasso feature selection yapar, Ridge yapmaz?", "a": "L1'in köşe noktaları koordinat eksenlerinde → bazı katsayılar tam 0. L2'nin küre geometrisi → katsayılar 0'a yaklaşır ama 0 olmaz.", "type": "mathematical"},
                    {"q": "λ hiperparametresini nasıl seçersiniz?", "a": "Cross-validation ile farklı λ değerleri dener, validation hatasını minimize eden λ seçilir. sklearn: RidgeCV, LassoCV.", "type": "practical"},
                    {"q": "Lasso ne zaman Ridge'e tercih edilir?", "a": "Sparse gerçek model varsayımında, irrelevant feature çok olduğunda, model interpretability önemli olduğunda.", "type": "applied"},
                ],
            },
        ],
    },
    "classification": {
        "title": "Classification",
        "icon": "🎯",
        "color": "#4ECDC4",
        "topics": [
            {
                "id": "C01",
                "title": "Logistic Regression",
                "difficulty": "Temel",
                "tags": ["logistic", "sigmoid", "MLE"],
                "theory": """**Model:** P(y=1|x) = σ(w'x + b) = 1/(1+e^(-w'x-b))\n\n**Loss:** Cross-entropy = -[y log(p) + (1-y)log(1-p)]\n\n**Optimizasyon:** MLE ile türetilir → gradient descent.\n\n**Varsayımlar:** Linear decision boundary, bağımsız gözlemler, no multicollinearity.\n\n**Yorumlama:** Katsayılar log-odds değişimini gösterir. exp(β) = odds ratio.""",
                "questions": [
                    {"q": "Logistic Regression'da MSE yerine neden cross-entropy kullanılır?", "a": "MSE + sigmoid → non-convex loss. Cross-entropy convex → global minimum garantisi. MLE ile doğal türetim.", "type": "mathematical"},
                    {"q": "Multinomial logistic regression nasıl çalışır?", "a": "k sınıf için k-1 set katsayı öğrenir. Softmax ile probabilities: P(y=k|x) = exp(w_k'x)/Σexp(w_j'x).", "type": "conceptual"},
                    {"q": "Imbalanced class durumunda logistic regression nasıl düzeltilir?", "a": "class_weight='balanced', threshold tuning, SMOTE, cost-sensitive learning, prior adjustment.", "type": "practical"},
                ],
            },
            {
                "id": "C02",
                "title": "Random Forest vs XGBoost",
                "difficulty": "Orta",
                "tags": ["ensemble", "boosting", "bagging"],
                "theory": """**Random Forest (Bagging):**\n- Paralel ağaçlar, bootstrap sampling\n- Feature randomness: her split'te √p özellik\n- Voting/averaging ile tahmin\n- Overfitting'e dirençli, hızlı\n\n**XGBoost (Gradient Boosting):**\n- Sequential trees, residual öğrenme\n- 2nd order Taylor expansion\n- L1/L2 regularization built-in\n- Tree pruning (depth-first)\n- Cache-aware, parallel column sorting""",
                "questions": [
                    {"q": "Random Forest neden out-of-bag error hesaplayabilir?", "a": "Her ağaç ~%63 bootstrap veri görür. Kalan %37 (OOB) validation için kullanılır. Cross-validation'a gerek kalmaz.", "type": "conceptual"},
                    {"q": "XGBoost'un regularization terimleri nelerdir?", "a": "Objective = Loss + Ω(f) = L + γT + (λ/2)Σw². γ: yaprak sayısı cezası, λ: L2 yaprak ağırlık cezası, α: L1.", "type": "mathematical"},
                    {"q": "Hangisini ne zaman seçersiniz?", "a": "RF: hızlı baseline, az hyperparameter, robust. XGB: maksimum performans, dikkatli tuning, tabular data SOTA.", "type": "applied"},
                ],
            },
            {
                "id": "C03",
                "title": "Precision, Recall, F1, AUC-ROC",
                "difficulty": "Temel",
                "tags": ["evaluation", "metrics"],
                "theory": """**Precision:** TP/(TP+FP) — Pozitif dediklerimin kaçı gerçekten pozitif?\n**Recall (Sensitivity):** TP/(TP+FN) — Gerçek pozitiflerin kaçını yakaladım?\n**F1:** 2*P*R/(P+R) — Harmonik ortalama\n**F-beta:** (1+β²)*P*R / (β²*P+R) — β>1 recall'a ağırlık verir\n\n**AUC-ROC:** Threshold'dan bağımsız, tüm eşik değerlerinde model performansı. Random=0.5, Perfect=1.0\n\n**PR Curve:** Imbalanced data için daha informative.""",
                "questions": [
                    {"q": "Spam tespitinde precision mi recall mi daha önemlidir?", "a": "Depends: False positive (spam olmayan → spam) kritik → precision. False negative (spam → inbox) kritik → recall. Genelde precision.", "type": "applied"},
                    {"q": "AUC-ROC vs PR-AUC ne zaman kullanılır?", "a": "Balanced class → ROC-AUC. Imbalanced + positive class önemli → PR-AUC. PR-AUC class imbalance'a daha duyarlı.", "type": "comparative"},
                    {"q": "AUC'un probabilistic yorumu nedir?", "a": "Rastgele pozitif örneğin rastgele negatiften daha yüksek score alması olasılığı. P(score_pos > score_neg).", "type": "mathematical"},
                ],
            },
        ],
    },
    "trees_ensemble": {
        "title": "Decision Trees & Ensemble",
        "icon": "🌳",
        "color": "#45B7D1",
        "topics": [
            {
                "id": "T01",
                "title": "Decision Tree Split Seçimi",
                "difficulty": "Temel",
                "tags": ["gini", "entropy", "information gain"],
                "theory": """**Gini Impurity:** 1 - Σp_i² — Hesaplaması hızlı, CART kullanır.\n**Entropy:** -Σp_i*log(p_i) — Bilgi teorik temel, C4.5 kullanır.\n**Information Gain:** IG = H(parent) - Σ(n_child/n)*H(child)\n\n**Split Seçimi:** Her node'da her feature'ın her threshold'u dener, en yüksek IG'yi seçer.\n\n**Complexity:** O(n*p*log n) — n örnekler, p features.""",
                "questions": [
                    {"q": "Gini ve entropy split seçiminde pratik fark yapar mı?", "a": "Genellikle hayır. Gini hesaplaması daha hızlı (log yok). Entropy daha dengeli split tercih edebilir. Performans benzer.", "type": "practical"},
                    {"q": "Decision tree nasıl prune edilir?", "a": "Pre-pruning: max_depth, min_samples_split, min_samples_leaf. Post-pruning: cost-complexity pruning (α), reduced error pruning.", "type": "algorithmic"},
                ],
            },
            {
                "id": "T02",
                "title": "Gradient Boosting",
                "difficulty": "İleri",
                "tags": ["gradient", "boosting", "residual"],
                "theory": """**Temel Fikir:** Zayıf öğrenicileri sıralı ekle, her yeni ağaç önceki hataları düzelt.\n\n**Algoritma:**\n1. F₀(x) = sabit tahmin (ortalama)\n2. Her m için:\n   - Residual r_im = -(∂L/∂F(x_i)) hesapla\n   - h_m'yi residuals'a fit et\n   - F_m = F_{m-1} + ν*h_m\n\n**Özel durumlar:** MSE→gerçek residuals, Log-loss→probability residuals\n\n**Hyperparameters:** n_estimators, learning_rate, max_depth, subsample""",
                "questions": [
                    {"q": "Gradient boosting neden 'gradient' adını alır?", "a": "Her iterasyon fonksiyon uzayında gradient descent yapar. Residuals = negatif gradient of loss function.", "type": "mathematical"},
                    {"q": "Learning rate (ν) ile n_estimators arasındaki ilişki?", "a": "ν azalınca daha fazla ağaç gerekir. Düşük ν + yüksek n_estimators → daha iyi generalization ama yavaş.", "type": "hyperparameter"},
                    {"q": "Stochastic gradient boosting ne kazandırır?", "a": "Her ağaç için random subset (subsample<1) kullanır → variance azalır, hız artar, overfitting azalır.", "type": "technique"},
                ],
            },
        ],
    },
    "svm": {
        "title": "Support Vector Machines",
        "icon": "⚡",
        "color": "#F7B731",
        "topics": [
            {
                "id": "S01",
                "title": "SVM: Primal, Dual ve Kernel Trick",
                "difficulty": "İleri",
                "tags": ["SVM", "kernel", "margin"],
                "theory": """**Primal Problem:** min 1/2||w||² s.t. y_i(w'x_i+b)≥1\n\n**Soft Margin:** min 1/2||w||² + C*Σξ_i s.t. y_i(w'x_i+b)≥1-ξ_i\n\n**Dual Problem:** max Σα_i - 1/2*ΣΣα_i*α_j*y_i*y_j*(x_i'x_j)\n- Sadece dot product x_i'x_j kullanır\n\n**Kernel Trick:** x_i'x_j → K(x_i,x_j) = φ(x_i)'φ(x_j)\n- RBF: exp(-γ||x-x'||²)\n- Polynomial: (x'x'+c)^d\n- Sigmoid: tanh(αx'x'+c)""",
                "questions": [
                    {"q": "Neden dual forma geçiş yapılır?", "a": "Dual: sadece kernel matrix K hesaplanır, yüksek boyutlu φ(x) açık hesaplanmaz. Kernel trick mümkün olur.", "type": "mathematical"},
                    {"q": "C parametresi ne kontrol eder?", "a": "C küçük → geniş margin, daha fazla misclassification (underfitting risk). C büyük → dar margin, az hata (overfitting risk).", "type": "hyperparameter"},
                    {"q": "RBF kernel'in γ parametresi ne anlama gelir?", "a": "γ büyük → her örnek dar etki alanı → kompleks boundary (overfit). γ küçük → geniş etki → smooth boundary.", "type": "hyperparameter"},
                ],
            }
        ],
    },
    "deep_learning": {
        "title": "Neural Networks & Deep Learning",
        "icon": "🔮",
        "color": "#A55EEA",
        "topics": [
            {
                "id": "DL01",
                "title": "Backpropagation",
                "difficulty": "Orta",
                "tags": ["backprop", "chain rule", "gradient"],
                "theory": """**Forward Pass:** Input→hidden→output, her katmanda z=Wx+b, a=σ(z)\n\n**Backward Pass:** Chain rule ile gradients hesapla\n∂L/∂W = ∂L/∂a * ∂a/∂z * ∂z/∂W\n\n**Algoritma:**\n1. Forward pass — aktivasyonları sakla\n2. Output loss hesapla\n3. Geriye doğru δ değerlerini hesapla\n4. W, b gradientlarını hesapla\n5. Parametre güncelle\n\n**Verimlilik:** Dynamic programming — her gradient bir kez hesaplanır.""",
                "questions": [
                    {"q": "Vanishing gradient neden olur ve nasıl çözülür?", "a": "Sigmoid/tanh türevleri <0.25 → çarpım küçülür → deep layers güncellenmez. Çözüm: ReLU, batch norm, skip connections, LSTM.", "type": "problem-solving"},
                    {"q": "Computational graph nedir?", "a": "İşlemleri DAG olarak temsil eder. Düğümler: operasyonlar. Kenarlar: tensorlar. Otomatik türev almayı sağlar (autograd).", "type": "conceptual"},
                    {"q": "Mini-batch gradient descent neden full batch'ten iyi çalışır?", "a": "Daha sık güncelleme, gradient noise → regularization etkisi, saddle point'lerden kaçış, GPU'da paralel hesap.", "type": "optimization"},
                ],
            },
            {
                "id": "DL02",
                "title": "Optimizers: Adam, SGD, RMSProp",
                "difficulty": "Orta",
                "tags": ["optimizer", "adam", "learning rate"],
                "theory": """**SGD:** w = w - η*∇L — Basit, iyi generalization, yavaş.\n\n**Momentum:** v = βv + η*∇L; w = w - v — Oscillation azaltır.\n\n**RMSProp:** s = ρs + (1-ρ)∇L²; w = w - η/√(s+ε)*∇L — Adaptive LR.\n\n**Adam:** m = β₁m + (1-β₁)∇L; v = β₂v + (1-β₂)∇L²; m̂=m/(1-β₁ᵗ); v̂=v/(1-β₂ᵗ); w = w - η*m̂/√(v̂+ε)\n\n**Önerilen:** Adam default, SGD+Momentum for fine-tuning.""",
                "questions": [
                    {"q": "Adam neden bias correction (m̂, v̂) uygular?", "a": "İlk iterasyonlarda m,v sıfırdan başlar → küçük değerler. Bias correction: gerçek moment tahminini düzeltir.", "type": "mathematical"},
                    {"q": "Adam vs SGD generalization farkı?", "a": "SGD daha geniş/flatter minima bulur → daha iyi generalization. Adam hızlı converge eder ama sharp minima riski.", "type": "comparative"},
                    {"q": "Learning rate schedule nasıl seçilir?", "a": "Cosine annealing, warmup+decay, reduce on plateau. Warmup: başlangıçta büyük gradient var, küçük LR güvenli.", "type": "practical"},
                ],
            },
        ],
    },
    "cnn": {
        "title": "CNN (Convolutional Neural Networks)",
        "icon": "🖼️",
        "color": "#2BCBBA",
        "topics": [
            {
                "id": "CNN01",
                "title": "Convolution ve Parameter Sharing",
                "difficulty": "Orta",
                "tags": ["CNN", "convolution", "feature map"],
                "theory": """**Convolution:** (I*K)[i,j] = ΣΣI[i+m,j+n]*K[m,n]\n\n**Parameter Sharing:** Aynı filter tüm pozisyonlara uygulanır → parametreler azalır, translasyon invariance.\n\n**Katmanlar:**\n- Conv: feature extraction\n- Pooling: spatial downsampling (max, avg)\n- BN: normalization per channel\n- Activation: non-linearity\n\n**Output size:** (W-F+2P)/S + 1\n\n**Derin mimari:** AlexNet→VGG→ResNet→EfficientNet""",
                "questions": [
                    {"q": "Max pooling vs average pooling farkı?", "a": "Max pooling: en belirgin özelliği korur, translasyon invariance. Avg pooling: tüm özellikleri dengeler. Max → klasifikasyon, Avg → global pooling.", "type": "comparative"},
                    {"q": "1×1 convolution ne işe yarar?", "a": "Kanal boyutunu değiştirir (bottleneck). Çapraz kanal bilgi birleştirme. Parametresiz boyut azaltma. Inception/MobileNet'te kritik.", "type": "architectural"},
                    {"q": "ResNet'teki skip connection'ların avantajı?", "a": "Gradient doğrudan akabilir → vanishing gradient çözülür. Identity shortcut: F(x)+x → en kötü identity öğrenir.", "type": "architectural"},
                ],
            }
        ],
    },
    "rnn": {
        "title": "RNN & LSTM",
        "icon": "🔄",
        "color": "#FC5C65",
        "topics": [
            {
                "id": "RNN01",
                "title": "RNN, LSTM ve Vanishing Gradient",
                "difficulty": "İleri",
                "tags": ["RNN", "LSTM", "sequential"],
                "theory": """**Vanilla RNN:** h_t = tanh(W_h*h_{t-1} + W_x*x_t + b)\n- Gradient: ∂h_t/∂h_0 = Πᵢ(∂h_i/∂h_{i-1}) → vanish/explode\n\n**LSTM Gates:**\n- Forget: f_t = σ(W_f[h_{t-1},x_t]+b_f)\n- Input: i_t = σ(...), g_t = tanh(...)\n- Cell: C_t = f_t*C_{t-1} + i_t*g_t\n- Output: o_t = σ(...), h_t = o_t*tanh(C_t)\n\n**Avantaj:** Cell state highway → uzun bağımlılık. Additive gradient akışı.""",
                "questions": [
                    {"q": "LSTM neden vanishing gradient'i çözer?", "a": "Cell state C_t = f_t*C_{t-1} + i_t*g_t → additive update. Gradients: ∂C_t/∂C_{t-1} = f_t → çarpım değil toplam → kaybolmaz.", "type": "mathematical"},
                    {"q": "GRU vs LSTM farkı?", "a": "GRU: 2 gate (update, reset) vs LSTM 3 gate. GRU: daha az parametre, hızlı, kısa-orta bağımlılıkta benzer performans.", "type": "comparative"},
                    {"q": "Bidirectional RNN ne zaman kullanılır?", "a": "Tüm sequence mevcut olduğunda (NER, sentiment, BERT gibi). Real-time streaming'de kullanılamaz.", "type": "applied"},
                ],
            }
        ],
    },
    "transformers": {
        "title": "Transformers & Attention",
        "icon": "✨",
        "color": "#FD9644",
        "topics": [
            {
                "id": "TR01",
                "title": "Scaled Dot-Product Attention",
                "difficulty": "İleri",
                "tags": ["attention", "transformer", "BERT"],
                "theory": """**Attention:** Attention(Q,K,V) = softmax(QK'/√d_k)V\n\n**√d_k neden?** Dot product büyür → softmax saturates → gradient vanishes.\n\n**Multi-Head:** h head paralel attention → farklı representation subspaces.\n\n**Positional Encoding:** PE(pos,2i)=sin(pos/10000^(2i/d))\n\n**Self-Attention complexity:** O(n²d) — uzun sequence'de sorun → Longformer, Reformer, FlashAttention.\n\n**BERT:** Bidirectional encoder. GPT: Causal decoder.""",
                "questions": [
                    {"q": "Self-attention ve cross-attention farkı?", "a": "Self-attention: Q,K,V aynı sequence'den. Cross-attention (encoder-decoder): Q decoder'dan, K,V encoder output'undan.", "type": "architectural"},
                    {"q": "Transformer neden RNN'den iyi?", "a": "Paralel hesaplama (RNN sequential). O(1) layer uzun bağımlılık (RNN O(n)). Daha geniş context window.", "type": "comparative"},
                    {"q": "Flash Attention ne çözer?", "a": "Standard attention O(n²) memory. FlashAttention IO-aware tiling → O(n) memory, GPU SRAM optimizasyonu, hız++.", "type": "advanced"},
                ],
            }
        ],
    },
    "unsupervised": {
        "title": "Unsupervised Learning",
        "icon": "🔍",
        "color": "#26de81",
        "topics": [
            {
                "id": "U01",
                "title": "K-Means Clustering",
                "difficulty": "Temel",
                "tags": ["clustering", "k-means", "centroid"],
                "theory": """**Algoritma (Lloyd's):**\n1. K centroid rastgele seç\n2. Her örneği en yakın centroid'e ata\n3. Centroidleri cluster ortalamasına taşı\n4. Convergence'e kadar tekrarla\n\n**Objective:** Minimize Σᵢ Σₓ∈Cᵢ ||x-μᵢ||²\n\n**K seçimi:** Elbow method, Silhouette score, BIC/AIC\n\n**Limitler:** K bilmek gerekir, non-convex shape'ler, outlier duyarlılığı, farklı scale'ler.\n\n**Alternatif:** DBSCAN, GMM, Hierarchical.""",
                "questions": [
                    {"q": "K-means neden global optimum garantisi vermez?", "a": "NP-hard problem. Lloyd's algorithm local optimum'a converge eder. Çözüm: k-means++ initialization, multiple restarts.", "type": "theoretical"},
                    {"q": "Silhouette score nasıl yorumlanır?", "a": "s=(b-a)/max(a,b). a: kendi cluster içi ortalama mesafe, b: en yakın diğer cluster mesafesi. 1→mükemmel, 0→sınırda, -1→yanlış cluster.", "type": "metric"},
                    {"q": "K-means vs DBSCAN ne zaman?", "a": "K-means: küresel cluster, K biliniyor. DBSCAN: arbitrary shape, K bilinmiyor, outlier detection, dense region.", "type": "comparative"},
                ],
            }
        ],
    },
    "feature_engineering": {
        "title": "Feature Engineering",
        "icon": "⚙️",
        "color": "#0fb9b1",
        "topics": [
            {
                "id": "FE01",
                "title": "Missing Data Handling",
                "difficulty": "Orta",
                "tags": ["imputation", "missing", "MCAR"],
                "theory": """**Missing Mechanisms:**\n- MCAR: tamamen rastgele → simple imputation\n- MAR: diğer değişkenlere bağlı → model-based imputation\n- MNAR: kayıp değerin kendisine bağlı → özel yaklaşım gerekir\n\n**Yöntemler:**\n- Deletion: listwise, pairwise\n- Simple: mean/median/mode, sabit\n- Advanced: KNN, iterative (MICE), regression\n- Indicator variable: kayıp olduğunu bildir\n\n**Best Practice:** Imputation'ı CV fold içinde yapın (leakage)!""",
                "questions": [
                    {"q": "MICE (Multiple Imputation by Chained Equations) nasıl çalışır?", "a": "Her eksik değişkeni diğerleriyle tahmin et, iteratif olarak tekrarla. Belirsizliği yakalar, multiple imputation ile variance doğru.", "type": "algorithmic"},
                    {"q": "Tree-based model eksik veri ile nasıl başa çıkabilir?", "a": "XGBoost: missing → her split'te her iki yön dener, daha az loss'u seçer. Surrogate split. LightGBM benzer.", "type": "practical"},
                ],
            }
        ],
    },
    "evaluation": {
        "title": "Model Evaluation",
        "icon": "📊",
        "color": "#4b7bec",
        "topics": [
            {
                "id": "EV01",
                "title": "K-Fold Cross Validation",
                "difficulty": "Temel",
                "tags": ["cross-validation", "generalization"],
                "theory": """**K-Fold:** Veriyi K eşit parçaya böl. Her fold'u sırayla test, geri kalanı train.\n\n**Stratified K-Fold:** Class dağılımı her fold'da korunur → imbalanced data için şart.\n\n**Leave-One-Out (LOO):** K=n → düşük bias, yüksek variance, pahalı.\n\n**Nested CV:** Hyperparameter tuning + model evaluation → data leakage yok.\n\n**Time Series:** Walk-forward validation → future leakage önleme.""",
                "questions": [
                    {"q": "K=5 mi K=10 mu tercih edilir?", "a": "K=10: daha az bias, daha yüksek variance. K=5: daha hızlı, pratik. Küçük dataset → LOO. Büyük dataset → K=3 bile yeterli.", "type": "practical"},
                    {"q": "Data leakage cross-validation'da nasıl oluşur?", "a": "Test fold bilgisi train'e sızarsa: imputation, scaling, feature selection CV dışında yapılırsa. Pipeline kullanarak önleyin.", "type": "pitfall"},
                ],
            }
        ],
    },
    "bayesian": {
        "title": "Bayesian Methods",
        "icon": "📐",
        "color": "#8854d0",
        "topics": [
            {
                "id": "B01",
                "title": "Bayesian Inference",
                "difficulty": "İleri",
                "tags": ["bayesian", "prior", "posterior"],
                "theory": """**Bayes Theorem:** P(θ|X) = P(X|θ)*P(θ) / P(X)\n- Prior P(θ): önceki bilgi\n- Likelihood P(X|θ): veri olasılığı\n- Posterior P(θ|X): güncellenen inanç\n- Evidence P(X): normalizing constant\n\n**MLE vs MAP vs Full Bayes:**\n- MLE: max P(X|θ)\n- MAP: max P(X|θ)*P(θ) = Bayes + point estimate\n- Full: posterior dağılım\n\n**MCMC:** Posterior'dan örnekleme (Metropolis-Hastings, HMC).""",
                "questions": [
                    {"q": "MAP ve Ridge regression nasıl ilişkilidir?", "a": "Ridge = MAP with Gaussian prior on weights. L2 penalty = -log(N(0,σ²)) = λ||w||². Prior seçimi = regularization.", "type": "connection"},
                    {"q": "Bayesian Neural Networks ne avantaj sağlar?", "a": "Uncertainty quantification, overfitting'e direnç, veri az olduğunda robust. Dezavantaj: hesaplama pahalı.", "type": "applied"},
                ],
            }
        ],
    },
    "nlp": {
        "title": "NLP",
        "icon": "💬",
        "color": "#fd9644",
        "topics": [
            {
                "id": "NLP01",
                "title": "Word Embeddings: Word2Vec, GloVe, BERT",
                "difficulty": "Orta",
                "tags": ["embeddings", "NLP", "BERT"],
                "theory": """**Word2Vec:**\n- Skip-gram: kelimeden context tahmin et\n- CBOW: context'ten kelime tahmin et\n- Negative sampling, hierarchical softmax\n\n**GloVe:** Global co-occurrence matrix factorization. Log(X_ij) ≈ w_i'w_j + b_i + b_j\n\n**Fark:** W2V: local context window. GloVe: global statistics + local.\n\n**BERT:** Bidirectional transformer encoder. Dynamic embedding (contextualized).\n- MLM: masked token tahmin\n- NSP: next sentence prediction\n- Static (W2V) vs Dynamic (BERT): "bank" kelimesi context'e göre farklı.""",
                "questions": [
                    {"q": "Static vs contextualized embedding farkı ve önemi?", "a": "Static (W2V): tek anlam. Contextualized (BERT/GPT): polysemy, bağlam farklılaşması. 'Bank' (financial vs river) farklı vector.", "type": "conceptual"},
                    {"q": "Word2Vec neden king-man+woman=queen çalışır?", "a": "Analogical reasoning: distributional hypothesis → benzer context'te geçen kelimeler yakın. Linear algebra in semantic space.", "type": "mathematical"},
                    {"q": "BERT nasıl fine-tune edilir?", "a": "Task-specific head ekle. İlk birkaç epoch düşük LR. Tüm katmanlar veya sadece head. Genelde 3-5 epoch yeterli.", "type": "practical"},
                ],
            }
        ],
    },
    "reinforcement": {
        "title": "Reinforcement Learning",
        "icon": "🎮",
        "color": "#45aaf2",
        "topics": [
            {
                "id": "RL01",
                "title": "Bellman Equation ve Q-Learning",
                "difficulty": "İleri",
                "tags": ["RL", "Q-learning", "Bellman"],
                "theory": """**Bellman Equation:** V*(s) = max_a Σ P(s'|s,a)[R(s,a,s') + γV*(s')]\n\n**Q-Function:** Q*(s,a) = Σ P(s'|s,a)[R + γ*max_a' Q*(s',a')]\n\n**Q-Learning Update:** Q(s,a) ← Q(s,a) + α[R + γ*max Q(s',a') - Q(s,a)]\n\n**DQN:** Q-function → neural network. Experience replay, target network.\n\n**Policy Gradient:** REINFORCE, Actor-Critic, PPO.""",
                "questions": [
                    {"q": "Q-Learning on-policy mi off-policy mi?", "a": "Off-policy: behavior policy (ε-greedy explore) ile target policy (greedy) farklı. SARSA on-policy'dir.", "type": "conceptual"},
                    {"q": "Experience replay neden gerekli?", "a": "Temporal correlation'ı kırar (IID örnekleme). Geçmiş deneyimleri tekrar kullanır. Training stabilitesi↑.", "type": "technical"},
                    {"q": "Exploration-exploitation dilemma nedir?", "a": "Bilinen en iyiyi exploit et mi, yeni keşfet mi? ε-greedy, UCB, Thompson sampling stratejileri. Multi-armed bandit problemi.", "type": "fundamental"},
                ],
            }
        ],
    },
    "mlops": {
        "title": "MLOps",
        "icon": "🚀",
        "color": "#20bf6b",
        "topics": [
            {
                "id": "MLO01",
                "title": "Data Drift ve Concept Drift",
                "difficulty": "Orta",
                "tags": ["drift", "production", "monitoring"],
                "theory": """**Data Drift (Covariate Shift):** P(X) değişir, P(Y|X) sabit. Input distribution değişimi.\n\n**Concept Drift:** P(Y|X) değişir. İlişki kendisi değişir.\n\n**Label Drift:** P(Y) değişir (class distribution).\n\n**Tespit:**\n- Statistical tests: KS test, PSI, Chi-square\n- Model performance monitoring\n- Distribution statistics (mean, std, quartiles)\n\n**Aksiyon:** Model retrain, data collection, feature revision.""",
                "questions": [
                    {"q": "Production'da data drift nasıl monitor edilir?", "a": "Feature distribution istatistikleri (PSI, KL divergence). Prediction distribution. Statistical tests. Evidently, WhyLogs, Great Expectations.", "type": "tooling"},
                    {"q": "PSI (Population Stability Index) nasıl hesaplanır?", "a": "PSI=Σ(actual%-expected%)*ln(actual%/expected%). <0.1: stabil, 0.1-0.2: küçük değişim, >0.2: büyük drift.", "type": "metric"},
                ],
            },
            {
                "id": "MLO02",
                "title": "Production ML Architecture",
                "difficulty": "İleri",
                "tags": ["serving", "deployment", "inference"],
                "theory": """**Serving Patterns:**\n- Online/Real-time: low latency (<100ms), REST/gRPC\n- Batch: high throughput, scheduled\n- Streaming: Kafka+Flink, near real-time\n\n**Infrastructure:**\n- Feature Store: Feast, Tecton\n- Model Registry: MLflow, W&B\n- Serving: TorchServe, TF Serving, Triton, Seldon\n- Monitoring: Prometheus, Evidently\n\n**Patterns:** Blue-green, Canary, Shadow deployment.""",
                "questions": [
                    {"q": "Feature store neden gereklidir?", "a": "Train-serve skew önler. Feature reuse (farklı modeller). Point-in-time correctness. Consistency online/offline.", "type": "architectural"},
                    {"q": "Model versioning best practice?", "a": "Model artifact + metadata + metrics + data lineage. MLflow/W&B. Semantic versioning. A/B test ile deployment.", "type": "practical"},
                ],
            },
        ],
    },
    "explainability": {
        "title": "Explainability & Ethics",
        "icon": "🔬",
        "color": "#eb3b5a",
        "topics": [
            {
                "id": "EX01",
                "title": "SHAP Values",
                "difficulty": "İleri",
                "tags": ["SHAP", "interpretability", "XAI"],
                "theory": """**Shapley Value:** Kooperatif oyun teorisinden. Her feature'ın tahmine katkısı.\n\nφᵢ = Σ |S|!(|F|-|S|-1)!/|F|! * [v(S∪{i}) - v(S)]\n\n**Özellikler:** Efficiency (toplam=prediction-baseline), Symmetry, Dummy, Additivity.\n\n**Türler:**\n- TreeSHAP: tree modeller için O(TL²) hızlı\n- DeepSHAP: deep learning\n- KernelSHAP: model-agnostic, yavaş\n\n**Plot türleri:** Summary, Dependence, Force, Waterfall""",
                "questions": [
                    {"q": "SHAP vs LIME farkı?", "a": "SHAP: global+local, teorik garantiler, tutarlı. LIME: sadece local, basit surrogate, hızlı. SHAP tercih edilir, LIME daha hızlı.", "type": "comparative"},
                    {"q": "SHAP değerleri nasıl yorumlanır?", "a": "Pozitif SHAP: feature tahmine pozitif katkı (class lehine). Negatif: tahmine negatif katkı. Toplam SHAP = prediction - E[prediction].", "type": "interpretation"},
                    {"q": "Modeli yorumlanamaz yapan nedir?", "a": "Çok sayıda parametre, non-linear interactions, feature engineering karmaşıklığı. XAI: SHAP, LIME, saliency maps, attention visualization.", "type": "conceptual"},
                ],
            }
        ],
    },
}

QUICK_QUESTIONS = [
    # Foundations
    {"id": "Q1", "cat": "Foundations", "q": "Supervised Learning nedir?", "a": "Etiketli verilerden f(x)→y mapping öğrenir. Örnekler: regresyon, sınıflandırma."},
    {"id": "Q2", "cat": "Foundations", "q": "Unsupervised Learning nedir?", "a": "Etiketsiz veriden örüntü keşfeder. Kümeleme, boyut azaltma, yoğunluk tahmini."},
    {"id": "Q3", "cat": "Foundations", "q": "Overfitting nedir?", "a": "Model eğitim verisini ezberlemiş, genelleme yapamuyor. Train<<Validation error."},
    {"id": "Q11", "cat": "Foundations", "q": "Regularization nedir?", "a": "Modeli basitleştirerek overfit'i önler. L1(Lasso), L2(Ridge), Dropout, Early Stopping."},
    {"id": "Q12", "cat": "Foundations", "q": "Bias-Variance tradeoff özeti?", "a": "Toplam hata = Bias² + Variance + Noise. Karmaşıklık↑ → bias↓ variance↑."},
    {"id": "Q15", "cat": "Foundations", "q": "Feature Selection nedir?", "a": "Alakasız/redundant özellikleri çıkar. Filter, Wrapper, Embedded yöntemler. LASSO, RFE."},
    {"id": "Q17", "cat": "Foundations", "q": "Random Forest nasıl çalışır?", "a": "Bootstrap ağaçlar + feature randomness + voting. Bagging ensemble. OOB error."},
    {"id": "Q18", "cat": "Foundations", "q": "SVM'in temel fikri nedir?", "a": "En geniş margin ile sınıf ayıran hyperplane. Support vector'lar boundary'yi belirler."},
    {"id": "Q21", "cat": "Foundations", "q": "Neural network neden non-linear?", "a": "Aktivasyon fonksiyonları (ReLU, sigmoid) non-linearity ekler. Olmasa: doğrusal model."},
    {"id": "Q23", "cat": "Foundations", "q": "Dropout nedir?", "a": "Eğitimde rastgele nöronları sıfırla (p olasılığıyla). Ensemble etkisi. Test: scale."},
    {"id": "Q29", "cat": "Foundations", "q": "Early stopping nedir?", "a": "Validation loss artmaya başlayınca eğitimi durdur. Implicit regularization."},
    {"id": "Q40", "cat": "Foundations", "q": "Tree pruning nedir?", "a": "Overfitlenmiş ağacı küçült. Pre-pruning (max_depth) veya post-pruning (cost-complexity)."},
    {"id": "Q52", "cat": "Foundations", "q": "Transfer Learning nedir?", "a": "Önceden eğitilmiş modeli yeni göreve adapt et. Feature extraction veya fine-tuning."},
    {"id": "Q53", "cat": "Foundations", "q": "Autoencoder nedir?", "a": "Encoder→bottleneck→Decoder. Reconstruction loss. Boyut azaltma, anomaly detection."},
    {"id": "Q110", "cat": "Foundations", "q": "Supervised vs Unsupervised fark?", "a": "Supervised: etiketli veri, prediction hedefi. Unsupervised: etiketsiz, yapı keşfi."},
    {"id": "Q111", "cat": "Foundations", "q": "Feature drift nedir?", "a": "Input özelliklerin dağılımı değişir (P(X) değişir). Covariate shift olarak da bilinir."},
    {"id": "Q112", "cat": "Foundations", "q": "Concept drift nedir?", "a": "Y|X ilişkisi değişir. Model yanlış kalmaya başlar. Retrain veya adaptive model gerekir."},
    {"id": "Q113", "cat": "Foundations", "q": "Semi-supervised learning nedir?", "a": "Az etiketli + çok etiketsiz veri. Pseudo-labeling, consistency regularization, label propagation."},
    {"id": "Q114", "cat": "Foundations", "q": "Active learning nedir?", "a": "Model hangi örnekleri etiketletmeli seçer. Belirsizlik sampling, query by committee."},
    {"id": "Q118", "cat": "Foundations", "q": "Label smoothing nedir?", "a": "Hard labels [0,1] yerine soft [0.1, 0.9]. Overconfidence'ı önler. KL divergence ile loss."},
    {"id": "Q135", "cat": "Foundations", "q": "XGBoost avantajları?", "a": "2nd order gradient, regularization, tree pruning, missing handling, paralel column sort."},
    {"id": "Q136", "cat": "Foundations", "q": "L1 vs L2 regularization farkı?", "a": "L1: sparse (bazı katsayı=0), feature selection. L2: shrinkage, sıfır yapmaz, smooth."},
    # Data
    {"id": "Q6", "cat": "Data", "q": "Feature scaling neden önemli?", "a": "Distance-based (kNN, SVM, KMeans) ve gradient descent için. Tree modellerinde gereksiz."},
    {"id": "Q13", "cat": "Data", "q": "One-hot encoding nedir?", "a": "Kategorik değeri binary vector. k kategori → k-1 sütun (dummy trap). Nominal data için."},
    {"id": "Q25", "cat": "Data", "q": "Normalization vs Standardization farkı?", "a": "Norm: [0,1] skalaya getir. Std: z-score (mean=0, std=1). Std outlier'a dayanıklı değil."},
    {"id": "Q26", "cat": "Data", "q": "Missing değerleri nasıl doldurursunuz?", "a": "Mean/median/mode, KNN imputation, MICE (iterative), model-based. Mechanism önemli (MCAR/MAR/MNAR)."},
    {"id": "Q41", "cat": "Data", "q": "Feature engineering nedir?", "a": "Ham veriden model için anlamlı özellik üretme. Domain knowledge + creativity."},
    {"id": "Q43", "cat": "Data", "q": "Label encoding vs One-hot?", "a": "Label: ordinal data, tree modeller. One-hot: nominal, linear/distance modeller."},
    {"id": "Q76", "cat": "Data", "q": "Batch normalization ne yapar?", "a": "Her mini-batch'te aktivasyonları normalize (mean=0, std=1). Training stabilite, yüksek LR, regularization."},
    {"id": "Q84", "cat": "Data", "q": "Data augmentation nedir?", "a": "Eğitim verisi çoğaltma: flip, rotate, crop, jitter. Overfitting azaltır, robustness artar."},
    {"id": "Q106", "cat": "Data", "q": "Outlier detection yöntemleri?", "a": "IQR, Z-score, Isolation Forest, LOF, DBSCAN. Robust statistics: median, MAD."},
    {"id": "Q129", "cat": "Data", "q": "Feature hashing nedir?", "a": "Yüksek kardinalite kategorik veriyi fixed-size vector'a hash. Bellek verimli, collision riski."},
    {"id": "Q193", "cat": "Data", "q": "Feature importance nasıl hesaplanır?", "a": "Tree: impurity decrease. Permutation importance: shuffle feature, performans düşüşü. SHAP."},
    # Evaluation
    {"id": "Q7", "cat": "Evaluation", "q": "Sınıflandırma metrikleri hangileri?", "a": "Accuracy, Precision, Recall, F1, AUC-ROC, PR-AUC, Log-loss, Brier score."},
    {"id": "Q8", "cat": "Evaluation", "q": "Cross validation amacı nedir?", "a": "Model genelleme performansını tarafsız tahmin et. Test set'i korur. Hyperparameter tuning."},
    {"id": "Q9", "cat": "Evaluation", "q": "Hyperparameter tuning yöntemleri?", "a": "Grid search, Random search, Bayesian optimization (TPE), Hyperband, optuna."},
    {"id": "Q10", "cat": "Evaluation", "q": "Confusion matrix nedir?", "a": "TP, FP, TN, FN 2×2 matrix. Tüm classification metrikler buradan türetilir."},
    {"id": "Q19", "cat": "Evaluation", "q": "ROC curve nasıl çizilir?", "a": "Threshold değiştirerek TPR vs FPR çiz. AUC = eğri altı alan. Sınıf dengeli varsayar."},
    {"id": "Q20", "cat": "Evaluation", "q": "Precision ve Recall tanımı?", "a": "Precision=TP/(TP+FP), Recall=TP/(TP+FN). Trade-off: birini artırınca diğeri düşer."},
    {"id": "Q47", "cat": "Evaluation", "q": "TP, FP, TN, FN nedir?", "a": "True Positive: doğru pozitif. False Positive: yanlış alarm. True Negative: doğru red. False Negative: kaçırılan."},
    {"id": "Q48", "cat": "Evaluation", "q": "F1 score ne zaman kullanılır?", "a": "İmbalanced class + precision ve recall ikisi de önemli. Harmonic mean → ikisi düşükse F1 düşük."},
    {"id": "Q60", "cat": "Evaluation", "q": "Silhouette score nedir?", "a": "Cluster kalitesi: (b-a)/max(a,b). 1: iyi, 0: overlap, -1: yanlış cluster."},
    {"id": "Q62", "cat": "Evaluation", "q": "AUC 0.5 ne anlama gelir?", "a": "Random classifier. Model ayrım yapamıyor. 1.0: mükemmel. <0.5: tersine çevrilmiş model."},
    {"id": "Q66", "cat": "Evaluation", "q": "Precision-Recall tradeoff nasıl yönetilir?", "a": "Classification threshold değiştir. Düşük threshold → yüksek recall, düşük precision ve tersi."},
    {"id": "Q103", "cat": "Evaluation", "q": "Data leakage nedir?", "a": "Test bilgisi train'e sızması. Imputation/scaling CV dışında, future data kullanımı. Model test'te başarısız olur."},
    {"id": "Q117", "cat": "Evaluation", "q": "Model calibration nedir?", "a": "P(y=1|score=0.7) ≈ 0.7 olması. Isotonic regression, Platt scaling. Reliability diagram."},
    {"id": "Q133", "cat": "Evaluation", "q": "Stratified K-Fold neden?", "a": "Her fold'da class dağılımı orijinalle aynı. Imbalanced data için şart."},
    {"id": "Q156", "cat": "Evaluation", "q": "Out-of-bag error nedir?", "a": "Random Forest'ta her ağaç görmediği %37 örnekte test edilir. CV'e gerek kalmaz."},
    {"id": "Q205", "cat": "Evaluation", "q": "Bootstrapping nedir?", "a": "Yerine koyarak tekrar örnekleme. Confidence interval, bias estimation, ensemble (bagging)."},
    # Deep Learning
    {"id": "Q24", "cat": "Deep Learning", "q": "Batch, Mini-batch, SGD farkı?", "a": "Batch: tüm veri. Mini-batch: subset (32-512). SGD: tek örnek. Mini-batch en yaygın."},
    {"id": "Q28", "cat": "Deep Learning", "q": "Learning rate etkisi?", "a": "Yüksek: diverge, salınım. Düşük: yavaş, local minimum. Warmup+decay stratejisi."},
    {"id": "Q55", "cat": "Deep Learning", "q": "RNN neden uzun bağımlılıkta zorlanır?", "a": "Gradient çarpımı → vanishing. h_t = tanh(Wh_{t-1}+...) → uzak bağımlılık kaybolur."},
    {"id": "Q72", "cat": "Deep Learning", "q": "Aktivasyon fonksiyonu neden gerekli?", "a": "Non-linearity. Olmasa: stacked linear layers = single linear. Universal approximation."},
    {"id": "Q73", "cat": "Deep Learning", "q": "ReLU'nun avantajları?", "a": "Vanishing gradient yok (z>0), sparse activation, hesaplaması hızlı. Dying ReLU → LeakyReLU."},
    {"id": "Q75", "cat": "Deep Learning", "q": "Xavier initialization nedir?", "a": "W ~ U(-√(6/(n_in+n_out)), √(6/(n_in+n_out))). Sigmoid/tanh için. ReLU için He init."},
    {"id": "Q77", "cat": "Deep Learning", "q": "Exploding gradient çözümü?", "a": "Gradient clipping: ||g|| > threshold ise g = g*threshold/||g||. RNN'de kritik."},
    {"id": "Q78", "cat": "Deep Learning", "q": "Epoch nedir?", "a": "Tüm eğitim verisinin bir kez görülmesi. İterasyon: bir mini-batch güncellemesi."},
    {"id": "Q80", "cat": "Deep Learning", "q": "Loss function türleri?", "a": "MSE (regresyon), Cross-entropy (sınıflandırma), Huber (robust), Focal loss (imbalanced)."},
    {"id": "Q82", "cat": "Deep Learning", "q": "GAN nasıl çalışır?", "a": "Generator (sahte üret) vs Discriminator (gerçek/sahte ayırt) min-max oyun. Nash equilibrium."},
    {"id": "Q83", "cat": "Deep Learning", "q": "LSTM'in cell state'i ne işe yarar?", "a": "Uzun dönem bellek highway. Additive update: C_t = f*C_{t-1} + i*g. Gradient akışı kolay."},
    {"id": "Q88", "cat": "Deep Learning", "q": "Learning rate scheduler nedir?", "a": "Eğitim süresince LR değiştirir. Cosine annealing, step decay, warmup, reduce on plateau."},
    {"id": "Q91", "cat": "Deep Learning", "q": "Attention mechanism özeti?", "a": "Query, Key, Value. Attention(Q,K,V)=softmax(QK'/√d)V. Her pozisyon herkese bakabilir."},
    {"id": "Q101", "cat": "Deep Learning", "q": "Exploding gradient neden olur?", "a": "Büyük W matrisleri veya aktivasyonlar → çarpım büyür → NaN. Clipping veya batch norm."},
    {"id": "Q128", "cat": "Deep Learning", "q": "Vanishing gradient nedeni?", "a": "Sigmoid/tanh türevleri <0.25 → chain rule çarpımı → sıfıra yaklaşır. ReLU çözer."},
    {"id": "Q138", "cat": "Deep Learning", "q": "Learning rate annealing nedir?", "a": "LR'yi zamanla azalt. Step, exponential, cosine schedule. Fine region'da küçük adım."},
    {"id": "Q146", "cat": "Deep Learning", "q": "Residual connection avantajı?", "a": "F(x)+x → gradient doğrudan akabilir. Derin ağaç eğitimi mümkün. Identity shortcut."},
    {"id": "Q194", "cat": "Deep Learning", "q": "Batch normalization avantajları?", "a": "Gradient flow iyileşir, yüksek LR mümkün, regularization etkisi, covariate shift azalır."},
    # NLP
    {"id": "Q68", "cat": "NLP", "q": "Word embedding nedir?", "a": "Kelimeyi dense vector'a dönüştürme. Anlamsal ilişkiler yakalanır. Word2Vec, GloVe, BERT."},
    {"id": "Q86", "cat": "NLP", "q": "Word2Vec Skip-gram vs CBOW?", "a": "Skip-gram: kelimeden context tahmin, az veriyle iyi. CBOW: context'ten kelime, hızlı."},
    {"id": "Q87", "cat": "NLP", "q": "BoW vs TF-IDF farkı?", "a": "BoW: word count. TF-IDF: tf*log(N/df) → sık ama ayırt edici kelimeler ağırlıklı."},
    {"id": "Q93", "cat": "NLP", "q": "BERT'in pretraining görevleri nedir?", "a": "MLM (Masked Language Model: token gizle, tahmin et) + NSP (Next Sentence Prediction)."},
    {"id": "Q130", "cat": "NLP", "q": "Word2Vec'te Negative Sampling nedir?", "a": "True pair + k random negative pair. Softmax yerine binary classification → hızlı."},
    {"id": "Q141", "cat": "NLP", "q": "Multi-head attention neden?", "a": "Farklı representation subspaces. Her head farklı ilişkilere odaklanır. h head paralel."},
    {"id": "Q142", "cat": "NLP", "q": "Positional encoding neden?", "a": "Attention order-invariant. PE: sin/cos patterns sıraya bilgi ekler. Modele position bildir."},
    {"id": "Q143", "cat": "NLP", "q": "Attention masking nedir?", "a": "Causal mask: gelecek token'ları maskele (GPT). Padding mask: padding token'ları ignore et."},
    {"id": "Q145", "cat": "NLP", "q": "BoW vs embedding fark?", "a": "BoW: sparse, anlam yok, high-dim. Embedding: dense, semantik, low-dim, transfer possible."},
    # ML Algorithms
    {"id": "Q4", "cat": "Algorithms", "q": "Classification vs Regression farkı?", "a": "Classification: discrete output (sınıf). Regression: continuous output (sayı). Loss function farklı."},
    {"id": "Q5", "cat": "Algorithms", "q": "kNN nasıl çalışır?", "a": "K en yakın komşunun label'ını kullan (voting/avg). Lazy learner. Curse of dimensionality."},
    {"id": "Q14", "cat": "Algorithms", "q": "PCA nedir?", "a": "Varyansı maksimize eden yönler (principal components). Covariance matrix eigendecomposition."},
    {"id": "Q16", "cat": "Algorithms", "q": "Bagging vs Boosting farkı?", "a": "Bagging: paralel, high variance azaltır (RF). Boosting: sequential, high bias azaltır (XGB)."},
    {"id": "Q22", "cat": "Algorithms", "q": "Perceptron nedir?", "a": "En basit neural network. y=sign(w'x+b). Linearly separable data. Binary classification."},
    {"id": "Q27", "cat": "Algorithms", "q": "Cross-entropy loss nedir?", "a": "L=-Σy*log(p). MLE'den türetilir. Sınıflandırma için. Differentiable, convex with sigmoid."},
    {"id": "Q32", "cat": "Algorithms", "q": "Popüler ensemble algoritmaları?", "a": "Random Forest, Gradient Boosting (XGB, LightGBM, CatBoost), Stacking, Voting."},
    {"id": "Q33", "cat": "Algorithms", "q": "Stacking nedir?", "a": "Base modeller tahmin üretir → meta-model bu tahminleri birleştirir. CV ile yapılır."},
    {"id": "Q34", "cat": "Algorithms", "q": "Bagging nedir?", "a": "Bootstrap + parallel training + aggregation. Variance azaltır. RF canonical example."},
    {"id": "Q35", "cat": "Algorithms", "q": "Boosting nedir?", "a": "Sequential zayıf öğreniciler. Her adım önceki hataları düzelt. Bias azaltır. AdaBoost, GB."},
    {"id": "Q36", "cat": "Algorithms", "q": "Gradient Boosting özeti?", "a": "Residuals'a tree fit et, öğrenme oranıyla ekle. Loss function gradient descent."},
    {"id": "Q37", "cat": "Algorithms", "q": "Decision tree avantaj/dezavantaj?", "a": "Avantaj: interpret edilebilir, feature selection, herhangi veri. Dezavantaj: overfit, instabil."},
    {"id": "Q38", "cat": "Algorithms", "q": "Gini impurity vs Entropy?", "a": "Gini=1-Σp². Entropy=-Σp*log(p). Gini daha hızlı. Split seçimde benzer sonuç."},
    {"id": "Q39", "cat": "Algorithms", "q": "Entropy ne ölçer?", "a": "Belirsizlik/bilgi miktarı. Pure node=0, tam karma=max. Information gain: parent-child."},
    {"id": "Q44", "cat": "Algorithms", "q": "Parametrik vs Non-parametrik model?", "a": "Parametrik: sabit sayıda parametre (linear, logistic). Non-par: veri büyür, model büyür (kNN, GP)."},
    {"id": "Q50", "cat": "Algorithms", "q": "Imbalanced dataset teknikleri?", "a": "Oversampling (SMOTE), Undersampling, class_weight, threshold tuning, cost-sensitive learning."},
    {"id": "Q57", "cat": "Algorithms", "q": "K-means algoritması adımları?", "a": "1.K centroid seç 2.En yakın assign 3.Centroid güncelle 4.Convergence'a tekrar."},
    {"id": "Q58", "cat": "Algorithms", "q": "Hierarchical clustering nedir?", "a": "Dendrogram. Agglomerative (bottom-up) veya divisive (top-down). Linkage: single, complete, average."},
    {"id": "Q63", "cat": "Algorithms", "q": "Boyut azaltma teknikleri?", "a": "PCA (linear), t-SNE (viz), UMAP, Autoencoder (non-linear), Feature Selection."},
    {"id": "Q64", "cat": "Algorithms", "q": "t-SNE nedir?", "a": "Visualization için non-linear boyut azaltma. High-dim komşuluğu low-dim'de korur. Interpretable."},
    {"id": "Q67", "cat": "Algorithms", "q": "Anomaly detection yöntemleri?", "a": "Isolation Forest, One-class SVM, Autoencoder reconstruction, LOF, Statistical methods."},
    {"id": "Q70", "cat": "Algorithms", "q": "K-means'te K seçimi?", "a": "Elbow method (inertia vs K). Silhouette score. BIC/AIC (GMM). Domain knowledge."},
    {"id": "Q71", "cat": "Algorithms", "q": "Softmax nedir?", "a": "exp(z_i)/Σexp(z_j). Logitleri probabilities'e çevirir. Multinomial classification output."},
    {"id": "Q89", "cat": "Algorithms", "q": "Bagging vs Boosting tek cümle?", "a": "Bagging paralel, variance azaltır; Boosting sequential, bias azaltır."},
    {"id": "Q95", "cat": "Algorithms", "q": "Multi-class classification stratejileri?", "a": "One-vs-All (OvR), One-vs-One (OvO), Softmax (multinomial). Tree modeller doğal multi-class."},
    {"id": "Q96", "cat": "Algorithms", "q": "Multi-label classification nedir?", "a": "Bir örnek birden fazla sınıfa ait. Problem transformation (binary relevance, chain) veya adapted."},
    {"id": "Q107", "cat": "Algorithms", "q": "Zaman serisi tahmini yöntemleri?", "a": "ARIMA, Prophet, LSTM, Transformer, XGBoost (lag features). Stationarity önemli."},
    {"id": "Q108", "cat": "Algorithms", "q": "ARIMA nedir?", "a": "AutoRegressive Integrated Moving Average. p: AR order, d: differencing, q: MA order."},
    {"id": "Q115", "cat": "Algorithms", "q": "SMOTE nedir?", "a": "Synthetic Minority Oversampling. Minority class örnekler arasında interpolasyon. Yeni sentetik örnek."},
    {"id": "Q127", "cat": "Algorithms", "q": "Silhouette coefficient formülü?", "a": "(b-a)/max(a,b). a: intra-cluster, b: nearest cluster distance. [-1,1]. 1 en iyi."},
    {"id": "Q131", "cat": "Algorithms", "q": "Ensemble stacking nasıl yapılır?", "a": "L1: base modeller fold'da train, tahmin üret. L2: meta-model bu tahminleri birleştirir."},
    {"id": "Q153", "cat": "Algorithms", "q": "CatBoost nedir?", "a": "Kategorik veri için özel GB. Ordered boosting, target encoding. Önceden encoding gereksiz."},
    {"id": "Q157", "cat": "Algorithms", "q": "Bagging vs Boosting ne zaman?", "a": "Bagging: unstable model, high variance. Boosting: weak learner, high bias. RF vs XGB."},
    # RL
    {"id": "Q98", "cat": "RL", "q": "Reinforcement learning elementi?", "a": "Agent, Environment, State, Action, Reward, Policy, Value function."},
    {"id": "Q99", "cat": "RL", "q": "Q-learning update kuralı?", "a": "Q(s,a) ← Q(s,a) + α[R + γ*maxQ(s',a') - Q(s,a)]. Off-policy, model-free."},
    {"id": "Q100", "cat": "RL", "q": "Markov Decision Process nedir?", "a": "Tuple (S,A,P,R,γ). Markov property: gelecek sadece şimdiki state'e bağlı."},
    {"id": "Q164", "cat": "RL", "q": "Reward shaping nedir?", "a": "Orijinal reward'a potansiyel bazlı terim ekle. Öğrenmeyi hızlandır. Optimal policy korur."},
    {"id": "Q183", "cat": "RL", "q": "Exploration vs exploitation?", "a": "ε-greedy: ε olasılıkla rastgele. UCB: belirsizliği ödüllendir. Thompson sampling: Bayesian."},
    # MLOps
    {"id": "Q30", "cat": "MLOps", "q": "Model deployment adımları?", "a": "Train→Evaluate→Package→Serve (REST/gRPC)→Monitor→Retrain. CI/CD for ML."},
    {"id": "Q61", "cat": "MLOps", "q": "Model serialization nedir?", "a": "Model kaydet: pickle, joblib, ONNX, TorchScript. ONNX: framework-agnostic, production."},
    {"id": "Q65", "cat": "MLOps", "q": "Model deployment araçları?", "a": "TF Serving, TorchServe, Triton, FastAPI+Docker, Seldon, BentoML, Ray Serve."},
    {"id": "Q158", "cat": "MLOps", "q": "MLOps pipeline bileşenleri?", "a": "Data validation, Feature engineering, Training, Evaluation, Serving, Monitoring. TFX, Kubeflow."},
    {"id": "Q198", "cat": "MLOps", "q": "Model interpretability neden önemli?", "a": "Debug, trust, regulatory (GDPR right to explanation), bias detection, domain knowledge."},
    # XAI
    {"id": "Q45", "cat": "XAI", "q": "Model interpretability nedir?", "a": "İnsan anlamlı açıklama. Intrinsic (linear, tree) veya post-hoc (SHAP, LIME). Local vs global."},
    {"id": "Q46", "cat": "XAI", "q": "Interpretability teknikleri?", "a": "SHAP, LIME, Permutation importance, PDP, ICE plots, Attention visualization, Saliency."},
    {"id": "Q104", "cat": "XAI", "q": "Explainable AI (XAI) nedir?", "a": "AI kararlarını anlaşılır kılma. DARPA projesi. Model-agnostic post-hoc vs interpretable model."},
    {"id": "Q105", "cat": "XAI", "q": "Feature importance yorumu?", "a": "Hangi özellik tahmine ne kadar katkı sağlar. Tree: impurity. Permutation. SHAP. Relative değerler."},
    {"id": "Q155", "cat": "XAI", "q": "SHAP vs LIME hangisi tercih edilir?", "a": "SHAP: tutarlı, teorik garantiler, global. LIME: daha hızlı, sadece local, model-agnostic."},
    {"id": "Q159", "cat": "XAI", "q": "Explainability vs Interpretability farkı?", "a": "Interpretability: model mekanizması anlaşılır. Explainability: belirli karar açıklanır. İkisi overlap."},
    {"id": "Q161", "cat": "XAI", "q": "Adversarial training nedir?", "a": "Adversarial örneklerle eğit → robustness artar. Min-max optimization. PGD attack."},
    {"id": "Q169", "cat": "XAI", "q": "Federated learning nedir?", "a": "Merkezi veri toplamadan dağıtık eğitim. Model ağırlıkları paylaşılır. Privacy-preserving."},
    {"id": "Q202", "cat": "XAI", "q": "SHAP değerleri bir cümlede?", "a": "Her feature'ın tahmine marjinal katkısı (Shapley value). Şeffaf, teorik garantili attribution."},
    # Advanced
    {"id": "Q94", "cat": "Advanced", "q": "Fine-tuning nedir?", "a": "Pretrained modelin tüm/son katmanlarını yeni task için eğit. Küçük LR. Catastrophic forgetting riski."},
    {"id": "Q97", "cat": "Advanced", "q": "Zero-shot learning nedir?", "a": "Görmemiş sınıfları tahmin et. Semantic attributes veya textual description kullanır. CLIP, GPT."},
    {"id": "Q150", "cat": "Advanced", "q": "Knowledge distillation nedir?", "a": "Büyük teacher → küçük student. Soft labels (temperature scaling) ile train. Model compression."},
    {"id": "Q151", "cat": "Advanced", "q": "Domain adaptation nedir?", "a": "Source domain → Target domain. Covariate shift. Fine-tuning, CORAL, DANN adversarial."},
    {"id": "Q152", "cat": "Advanced", "q": "Meta-learning nedir?", "a": "Öğrenmeyi öğren. MAML: hızlı adaptation için iyi initialization. Few-shot learning."},
    {"id": "Q163", "cat": "Advanced", "q": "Self-supervised learning nedir?", "a": "Veri kendi supervision'ını sağlar. SimCLR, BYOL (contrastive), BERT (MLM), GPT. Label free."},
    {"id": "Q173", "cat": "Advanced", "q": "Graph Neural Networks nedir?", "a": "Graph yapısındaki veri için. Message passing: komşu bilgisi topla, güncelle. GCN, GAT, GraphSAGE."},
    {"id": "Q175", "cat": "Advanced", "q": "SVD nedir ve kullanımı?", "a": "M=UΣV'. Dimensionality reduction, recommendation (collaborative filtering), PCA'nın geneli."},
    {"id": "Q184", "cat": "Advanced", "q": "Curse of dimensionality özeti?", "a": "Boyut↑ → veri seyrek, mesafe anlamsız, exponential sample gerekir. PCA/feature selection çözer."},
    {"id": "Q187", "cat": "Advanced", "q": "Continual learning nedir?", "a": "Yeni task öğrenirken öncekini unutmama. Catastrophic forgetting sorunu. EWC, replay, ProgressiveNet."},
    {"id": "Q190", "cat": "Advanced", "q": "Polynomial regression nedir?", "a": "x, x², x³ ekleyerek non-linear ilişki. Hala linear model (parametrelerde). Overfitting riski."},
    {"id": "Q195", "cat": "Advanced", "q": "Kaggle ensemble stratejileri?", "a": "Stacking (meta-learner), Blending (holdout), Voting, Model diversity maksimize et."},
    {"id": "Q199", "cat": "Advanced", "q": "Class imbalance teknikleri?", "a": "SMOTE, class_weight, focal loss, threshold tuning, collect more minority data."},
    {"id": "Q200", "cat": "Advanced", "q": "İmbalanced'ı nasıl handle edersiniz?", "a": "Önce: veriyi anla. Sonra: resampling/class weight/metric seçimi (PR-AUC). Model-spesifik."},
]
