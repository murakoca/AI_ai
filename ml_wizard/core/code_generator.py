
"""
Code generator module.
Generates complete, runnable Python code for each step and framework.
"""
from typing import Dict, List, Optional
from core.state_manager import MLTask, Framework, ProjectState


class CodeGenerator:

    @staticmethod
    def get_imports(framework: Framework, task: MLTask) -> str:
        base = "import numpy as np\nimport pandas as pd\nimport os\nimport json\n"
        if framework == Framework.SKLEARN:
            return base + _sklearn_imports(task)
        elif framework == Framework.PYTORCH:
            return base + _pytorch_imports(task)
        elif framework == Framework.TENSORFLOW:
            return base + _tf_imports(task)
        return base

    @staticmethod
    def generate_data_loading(state: ProjectState) -> str:
        dc = state.data_config
        if getattr(dc, 'is_image_dataset', False):
            return _image_data_loading_code(state)
        elif getattr(dc, 'is_text_dataset', False):
            return _text_data_loading_code(state)
        else:
            return _tabular_data_loading_code(state)

    @staticmethod
    def generate_model(state: ProjectState) -> str:
        fw = state.framework
        task = state.task
        mc = state.model_config
        if fw == Framework.SKLEARN:
            return _sklearn_model(task, mc)
        elif fw == Framework.PYTORCH:
            return _pytorch_model(task, mc)
        elif fw == Framework.TENSORFLOW:
            return _tf_model(task, mc)
        return ""

    @staticmethod
    def generate_training(state: ProjectState) -> str:
        fw = state.framework
        task = state.task
        mc = state.model_config
        tc = state.training_config
        if fw == Framework.SKLEARN:
            return _sklearn_train(task, mc, tc)
        elif fw == Framework.PYTORCH:
            return _pytorch_train(task, mc, tc)
        elif fw == Framework.TENSORFLOW:
            return _tf_train(task, mc, tc)
        return ""

    @staticmethod
    def generate_evaluation(state: ProjectState) -> str:
        task = state.task
        fw = state.framework
        return _evaluation_code(task, fw)

    @staticmethod
    def generate_fine_tuning(state: ProjectState) -> str:
        fw = state.framework
        ftc = state.fine_tune_config
        mc = state.model_config
        return _fine_tune_code(fw, ftc, mc)

    @staticmethod
    def generate_hpo(state: ProjectState) -> str:
        fw = state.framework
        task = state.task
        mc = state.model_config
        hpo = state.hpo_config
        return _hpo_code(fw, task, mc, hpo)

    @staticmethod
    def generate_full_project(state: ProjectState) -> Dict[str, str]:
        files = {}
        files["imports.py"] = CodeGenerator.get_imports(state.framework, state.task)
        files["data_loading.py"] = files["imports.py"] + "\n\n" + CodeGenerator.generate_data_loading(state)
        files["model.py"] = files["imports.py"] + "\n\n" + CodeGenerator.generate_model(state)
        files["train.py"] = (files["imports.py"] + "\n\n"
                             + CodeGenerator.generate_data_loading(state) + "\n\n"
                             + CodeGenerator.generate_model(state) + "\n\n"
                             + CodeGenerator.generate_training(state) + "\n\n"
                             + CodeGenerator.generate_evaluation(state))
        files["fine_tune.py"] = files["imports.py"] + "\n\n" + CodeGenerator.generate_fine_tuning(state)
        files["hpo.py"] = files["imports.py"] + "\n\n" + CodeGenerator.generate_hpo(state)
        return files


# ── helpers ───────────────────────────────────────────────────────────────────

def _split_code(dc) -> List[str]:
    return [
        "from sklearn.model_selection import train_test_split",
        "",
        "# First split off test set",
        f"X_temp, X_test, y_temp, y_test = train_test_split(",
        f"    X, y, test_size={dc.test_ratio:.2f}, random_state=42, shuffle=True)",
        "",
        f"val_frac = {dc.val_ratio:.4f} / (1 - {dc.test_ratio:.2f})",
        "X_train, X_val, y_train, y_val = train_test_split(",
        "    X_temp, y_temp, test_size=val_frac, random_state=42)",
        "",
        "print(f'Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}')",
        "",
        "# Feature scaling",
        "from sklearn.preprocessing import StandardScaler",
        "scaler = StandardScaler()",
        "X_train = scaler.fit_transform(X_train)",
        "X_val   = scaler.transform(X_val)",
        "X_test  = scaler.transform(X_test)",
    ]


def _tabular_data_loading_code(state: ProjectState) -> str:
    dc = state.data_config
    lines = [
        "# ── DATA LOADING (TABULAR) ──────────────────────",
        f"DATA_PATH = r'{dc.file_path}'",
        f"LABEL_COL = '{dc.label_column}'",
        f"TRAIN_RATIO = {dc.train_ratio}",
        f"VAL_RATIO   = {dc.val_ratio}",
        f"TEST_RATIO  = {dc.test_ratio}",
        "",
        "df = pd.read_csv(DATA_PATH)",
        "print(f'Loaded {len(df)} rows, {df.shape[1]} columns')",
        "print(df.describe())",
        "",
        f"feature_cols = {dc.feature_columns if dc.feature_columns else 'list(df.columns.drop(LABEL_COL))'}",
        "X = df[feature_cols].values",
        "y = df[LABEL_COL].values",
        "",
    ]
    if state.task in (MLTask.BINARY_CLASSIFICATION, MLTask.MULTICLASS_CLASSIFICATION):
        lines += [
            "from sklearn.preprocessing import LabelEncoder",
            "le = LabelEncoder()",
            "y = le.fit_transform(y)",
            "print('Classes:', le.classes_)",
            "",
        ]
    lines += _split_code(dc)
    return "\n".join(lines)


def _image_data_loading_code(state: ProjectState) -> str:
    dc = state.data_config
    img_size = getattr(dc, 'img_size', 224)
    batch_size = getattr(dc, 'batch_size', 32)
    train_dir = dc.file_path
    val_dir = getattr(dc, 'val_path', '')
    label_file = getattr(dc, 'label_file', None)
    class_names = getattr(dc, 'class_names', [])

    if label_file:
        return f"""# ── DATA LOADING (IMAGE WITH CSV LABELS) ───
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, io
import os

class ImageDataset(Dataset):
    def __init__(self, img_dir, label_df, transform=None):
        self.img_dir = img_dir
        self.labels = label_df
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        row = self.labels.iloc[idx]
        img_path = os.path.join(self.img_dir, row['filename'])
        image = io.read_image(img_path).float() / 255.0
        label = row['label']
        if self.transform:
            image = self.transform(image)
        return image, label

label_df = pd.read_csv(r'{label_file}')
train_df = label_df[label_df['split'] == 'train'] if 'split' in label_df.columns else label_df
val_df = label_df[label_df['split'] == 'val'] if 'split' in label_df.columns else label_df

train_transform = transforms.Compose([
    transforms.Resize(({img_size}, {img_size})),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])
val_transform = transforms.Compose([
    transforms.Resize(({img_size}, {img_size})),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])

train_ds = ImageDataset(r'{train_dir}', train_df, transform=train_transform)
val_ds = ImageDataset(r'{val_dir}', val_df, transform=val_transform) if '{val_dir}' else None

train_loader = DataLoader(train_ds, batch_size={batch_size}, shuffle=True)
val_loader = DataLoader(val_ds, batch_size={batch_size}) if val_ds else None

print(f"Train samples: {{len(train_ds)}}, Val samples: {{len(val_ds) if val_ds else 0}}")
"""
    else:
        class_str = f"class_names = {class_names}" if class_names else "# Sınıflar alt klasör adlarından otomatik alınır"
        return f"""# ── DATA LOADING (IMAGE FOLDER) ────────────
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

data_dir = r'{train_dir}'
val_dir = r'{val_dir}' if '{val_dir}' else None

train_transform = transforms.Compose([
    transforms.Resize(({img_size}, {img_size})),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])

val_transform = transforms.Compose([
    transforms.Resize(({img_size}, {img_size})),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])

train_dataset = datasets.ImageFolder(data_dir, transform=train_transform)
val_dataset = datasets.ImageFolder(val_dir, transform=val_transform) if val_dir else None

{class_str}
if val_dataset:
    print(f"Classes: {{train_dataset.classes}}")
    print(f"Train: {{len(train_dataset)}}, Val: {{len(val_dataset)}}")
else:
    print(f"Train: {{len(train_dataset)}}")

train_loader = DataLoader(train_dataset, batch_size={batch_size}, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size={batch_size}) if val_dataset else None
"""


def _text_data_loading_code(state: ProjectState) -> str:
    dc = state.data_config
    file_path = dc.file_path
    text_col = getattr(dc, 'text_column', 'text')
    label_col = dc.label_column
    return f"""# ── DATA LOADING (TEXT CLASSIFICATION) ─────
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

df = pd.read_csv(r'{file_path}')
print(f"Loaded {{len(df)}} rows")

X = df['{text_col}'].values
y = df['{label_col}'].values

# Encode labels if needed
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
y = le.fit_transform(y)
print(f"Classes: {{le.classes_}}")

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.25, random_state=42, stratify=y_train
)

# TF-IDF vectorization
vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train)
X_val_vec = vectorizer.transform(X_val)
X_test_vec = vectorizer.transform(X_test)

print(f"Train: {{X_train_vec.shape}}, Val: {{X_val_vec.shape}}, Test: {{X_test_vec.shape}}")
"""


def _sklearn_imports(task: MLTask) -> str:
    lines = [
        "from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV",
        "from sklearn.preprocessing import StandardScaler, LabelEncoder",
        "from sklearn.pipeline import Pipeline",
        "import joblib",
        "import matplotlib.pyplot as plt",
        "import seaborn as sns",
        "import warnings; warnings.filterwarnings('ignore')",
    ]
    if task == MLTask.REGRESSION:
        lines += [
            "from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score",
            "from sklearn.linear_model import Ridge, Lasso, ElasticNet, LinearRegression",
            "from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor",
            "from sklearn.svm import SVR",
            "try:\n    import xgboost as xgb\nexcept ImportError: pass",
            "try:\n    import lightgbm as lgb\nexcept ImportError: pass",
            "try:\n    from catboost import CatBoostRegressor\nexcept ImportError: pass",
        ]
    elif task in (MLTask.BINARY_CLASSIFICATION, MLTask.MULTICLASS_CLASSIFICATION, MLTask.NLP_TEXT_CLASSIFICATION):
        lines += [
            "from sklearn.metrics import (accuracy_score, precision_score, recall_score,",
            "    f1_score, roc_auc_score, confusion_matrix, classification_report)",
            "from sklearn.linear_model import LogisticRegression",
            "from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier",
            "from sklearn.svm import SVC",
            "try:\n    import xgboost as xgb\nexcept ImportError: pass",
            "try:\n    import lightgbm as lgb\nexcept ImportError: pass",
            "try:\n    from catboost import CatBoostClassifier\nexcept ImportError: pass",
        ]
    elif task == MLTask.CLUSTERING:
        lines += [
            "from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering",
            "from sklearn.metrics import silhouette_score, davies_bouldin_score",
        ]
    return "\n".join(lines)


def _pytorch_imports(task: MLTask) -> str:
    return "\n".join([
        "import torch",
        "import torch.nn as nn",
        "import torch.optim as optim",
        "from torch.utils.data import DataLoader, TensorDataset",
        "from sklearn.preprocessing import StandardScaler, LabelEncoder",
        "from sklearn.model_selection import train_test_split",
        "import matplotlib.pyplot as plt",
        "import warnings; warnings.filterwarnings('ignore')",
        "",
        "DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')",
        "print(f'Using device: {DEVICE}')",
    ])


def _tf_imports(task: MLTask) -> str:
    return "\n".join([
        "import tensorflow as tf",
        "from tensorflow import keras",
        "from tensorflow.keras import layers, callbacks",
        "from sklearn.preprocessing import StandardScaler, LabelEncoder",
        "from sklearn.model_selection import train_test_split",
        "import matplotlib.pyplot as plt",
        "import warnings; warnings.filterwarnings('ignore')",
        "",
        "print('TF version:', tf.__version__)",
        "print('GPUs:', tf.config.list_physical_devices('GPU'))",
    ])


def _sklearn_model(task: MLTask, mc) -> str:
    arch = mc.architecture or "RandomForest"
    hp = mc.hyperparams

    if task == MLTask.REGRESSION:
        models = {
            "LinearRegression": "model = LinearRegression()",
            "Ridge": f"model = Ridge(alpha={hp.get('alpha', 1.0)})",
            "Lasso": f"model = Lasso(alpha={hp.get('alpha', 0.01)})",
            "ElasticNet": f"model = ElasticNet(alpha={hp.get('alpha', 0.01)}, l1_ratio={hp.get('l1_ratio', 0.5)})",
            "RandomForest": (f"model = RandomForestRegressor(\n"
                             f"    n_estimators={hp.get('n_estimators', 100)},\n"
                             f"    max_depth={hp.get('max_depth', 'None')},\n"
                             f"    random_state=42)"),
            "GradientBoosting": (f"model = GradientBoostingRegressor(\n"
                                 f"    n_estimators={hp.get('n_estimators', 100)},\n"
                                 f"    learning_rate={hp.get('learning_rate', 0.1)},\n"
                                 f"    max_depth={hp.get('max_depth', 3)},\n"
                                 f"    random_state=42)"),
            "SVR": f"model = SVR(kernel='{hp.get('kernel', 'rbf')}', C={hp.get('C', 1.0)}, epsilon={hp.get('epsilon', 0.1)})",
            "XGBoost": (f"model = xgb.XGBRegressor(\n"
                        f"    n_estimators={hp.get('n_estimators', 300)},\n"
                        f"    learning_rate={hp.get('learning_rate', 0.05)},\n"
                        f"    max_depth={hp.get('max_depth', 6)},\n"
                        f"    subsample={hp.get('subsample', 0.8)},\n"
                        f"    colsample_bytree={hp.get('colsample_bytree', 0.8)},\n"
                        f"    reg_alpha={hp.get('reg_alpha', 0.0)},\n"
                        f"    reg_lambda={hp.get('reg_lambda', 1.0)},\n"
                        f"    random_state=42, n_jobs=-1)"),
            "LightGBM": (f"model = lgb.LGBMRegressor(\n"
                         f"    n_estimators={hp.get('n_estimators', 300)},\n"
                         f"    learning_rate={hp.get('learning_rate', 0.05)},\n"
                         f"    max_depth={hp.get('max_depth', -1)},\n"
                         f"    num_leaves={hp.get('num_leaves', 31)},\n"
                         f"    min_child_samples={hp.get('min_child_samples', 20)},\n"
                         f"    subsample={hp.get('subsample', 0.8)},\n"
                         f"    colsample_bytree={hp.get('colsample_bytree', 0.8)},\n"
                         f"    random_state=42, n_jobs=-1, verbose=-1)"),
            "CatBoost": (f"model = CatBoostRegressor(\n"
                         f"    iterations={hp.get('iterations', 300)},\n"
                         f"    learning_rate={hp.get('learning_rate', 0.05)},\n"
                         f"    depth={hp.get('depth', 6)},\n"
                         f"    l2_leaf_reg={hp.get('l2_leaf_reg', 3.0)},\n"
                         f"    random_seed=42, verbose=0)"),
            "TabNet": (f"# pip install pytorch-tabnet\n"
                       f"from pytorch_tabnet.tab_model import TabNetRegressor\n\n"
                       f"model = TabNetRegressor(\n"
                       f"    n_d={hp.get('n_d', 32)}, n_a={hp.get('n_a', 32)},\n"
                       f"    n_steps={hp.get('n_steps', 3)},\n"
                       f"    gamma={hp.get('gamma', 1.3)},\n"
                       f"    optimizer_fn=torch.optim.Adam,\n"
                       f"    optimizer_params=dict(lr=2e-2),\n"
                       f"    verbose=0, seed=42)"),
        }
    else:
        models = {
            "LogisticRegression": f"model = LogisticRegression(C={hp.get('C', 1.0)}, max_iter=1000)",
            "RandomForest": (f"model = RandomForestClassifier(\n"
                             f"    n_estimators={hp.get('n_estimators', 100)},\n"
                             f"    max_depth={hp.get('max_depth', 'None')},\n"
                             f"    random_state=42)"),
            "GradientBoosting": (f"model = GradientBoostingClassifier(\n"
                                 f"    n_estimators={hp.get('n_estimators', 100)},\n"
                                 f"    learning_rate={hp.get('learning_rate', 0.1)},\n"
                                 f"    random_state=42)"),
            "SVC": f"model = SVC(kernel='{hp.get('kernel', 'rbf')}', C={hp.get('C', 1.0)}, probability=True)",
            "XGBoost": (f"model = xgb.XGBClassifier(\n"
                        f"    n_estimators={hp.get('n_estimators', 300)},\n"
                        f"    learning_rate={hp.get('learning_rate', 0.05)},\n"
                        f"    max_depth={hp.get('max_depth', 6)},\n"
                        f"    subsample={hp.get('subsample', 0.8)},\n"
                        f"    colsample_bytree={hp.get('colsample_bytree', 0.8)},\n"
                        f"    use_label_encoder=False, eval_metric='logloss',\n"
                        f"    random_state=42, n_jobs=-1)"),
            "LightGBM": (f"model = lgb.LGBMClassifier(\n"
                         f"    n_estimators={hp.get('n_estimators', 300)},\n"
                         f"    learning_rate={hp.get('learning_rate', 0.05)},\n"
                         f"    max_depth={hp.get('max_depth', -1)},\n"
                         f"    num_leaves={hp.get('num_leaves', 31)},\n"
                         f"    subsample={hp.get('subsample', 0.8)},\n"
                         f"    colsample_bytree={hp.get('colsample_bytree', 0.8)},\n"
                         f"    random_state=42, n_jobs=-1, verbose=-1)"),
            "CatBoost": (f"model = CatBoostClassifier(\n"
                         f"    iterations={hp.get('iterations', 300)},\n"
                         f"    learning_rate={hp.get('learning_rate', 0.05)},\n"
                         f"    depth={hp.get('depth', 6)},\n"
                         f"    l2_leaf_reg={hp.get('l2_leaf_reg', 3.0)},\n"
                         f"    random_seed=42, verbose=0)"),
            "TabNet": (f"# pip install pytorch-tabnet\n"
                       f"from pytorch_tabnet.tab_model import TabNetClassifier\n\n"
                       f"model = TabNetClassifier(\n"
                       f"    n_d={hp.get('n_d', 32)}, n_a={hp.get('n_a', 32)},\n"
                       f"    n_steps={hp.get('n_steps', 3)},\n"
                       f"    gamma={hp.get('gamma', 1.3)},\n"
                       f"    optimizer_fn=torch.optim.Adam,\n"
                       f"    optimizer_params=dict(lr=2e-2),\n"
                       f"    verbose=0, seed=42)"),
        }
    code = models.get(arch, list(models.values())[0])
    return f"# ── MODEL DEFINITION ─────────────────────────\n{code}\nprint(model)"


def _pytorch_model(task: MLTask, mc) -> str:
    mc_layers = mc.layers or [{"type": "linear", "units": 128}, {"type": "linear", "units": 64}]
    lr = mc.learning_rate
    opt = mc.optimizer
    loss_fn = mc.loss

    layer_strs = []
    for i, l in enumerate(mc_layers):
        units = l.get("units", 64)
        prev_units = mc_layers[i-1].get("units", 64) if i > 0 else "input_size"
        layer_strs.append(f"            nn.Linear({prev_units}, {units}),")
        layer_strs.append(f"            nn.ReLU(),")
        if mc.dropout_rate > 0:
            layer_strs.append(f"            nn.Dropout({mc.dropout_rate}),")
    out_act = ""
    if task == MLTask.BINARY_CLASSIFICATION:
        out_act = "            nn.Sigmoid(),"
    elif task == MLTask.MULTICLASS_CLASSIFICATION:
        out_act = "            # Softmax applied inside CrossEntropyLoss"

    last_units = mc_layers[-1].get("units", 64) if mc_layers else 64
    out_size = "num_classes" if task == MLTask.MULTICLASS_CLASSIFICATION else "1"

    opt_map = {"adam": "optim.Adam", "sgd": "optim.SGD", "rmsprop": "optim.RMSprop", "adamw": "optim.AdamW"}
    loss_map = {
        "mse": "nn.MSELoss()", "mae": "nn.L1Loss()",
        "bce": "nn.BCELoss()", "cross_entropy": "nn.CrossEntropyLoss()",
        "huber": "nn.HuberLoss()",
    }

    return f"""# ── PYTORCH MODEL ─────────────────────────────
input_size = X_train.shape[1]
num_classes = len(np.unique(y_train)) if hasattr(y_train[0], '__len__') or y_train.dtype in [int, 'int64'] else 1

class MLModel(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.net = nn.Sequential(
{chr(10).join(layer_strs)}
            nn.Linear({last_units}, {out_size}),
{out_act}
        )

    def forward(self, x):
        return self.net(x)

model = MLModel(input_size, {out_size}).to(DEVICE)
print(model)
print(f'Parameters: {{sum(p.numel() for p in model.parameters()):,}}')

criterion = {loss_map.get(loss_fn, 'nn.MSELoss()')}
optimizer = {opt_map.get(opt, 'optim.Adam')}(model.parameters(), lr={lr},
    weight_decay={mc.reg_lambda if mc.regularization != 'none' else 0.0})

# DataLoaders
X_tr = torch.FloatTensor(X_train)
y_tr = torch.FloatTensor(y_train).unsqueeze(1) if {out_size}==1 else torch.LongTensor(y_train)
X_v  = torch.FloatTensor(X_val)
y_v  = torch.FloatTensor(y_val).unsqueeze(1) if {out_size}==1 else torch.LongTensor(y_val)

train_ds = TensorDataset(X_tr, y_tr)
val_ds   = TensorDataset(X_v, y_v)
train_loader = DataLoader(train_ds, batch_size={mc.batch_size}, shuffle=True)
val_loader   = DataLoader(val_ds,   batch_size={mc.batch_size})
"""


def _tf_model(task: MLTask, mc) -> str:
    layers_code = []
    for i, l in enumerate(mc.layers or [{"type": "dense", "units": 128}, {"type": "dense", "units": 64}]):
        units = l.get("units", 64)
        act = l.get("activation", "relu")
        reg = f", kernel_regularizer=keras.regularizers.l2({mc.reg_lambda})" if mc.regularization == "l2" else ""
        layers_code.append(f"    layers.Dense({units}, activation='{act}'{reg}),")
        if mc.dropout_rate > 0:
            layers_code.append(f"    layers.Dropout({mc.dropout_rate}),")

    if task == MLTask.REGRESSION:
        out_layer = "    layers.Dense(1),"
        loss = "'mse'"
        metrics = "['mae']"
    elif task == MLTask.BINARY_CLASSIFICATION:
        out_layer = "    layers.Dense(1, activation='sigmoid'),"
        loss = "'binary_crossentropy'"
        metrics = "['accuracy', tf.keras.metrics.AUC(name='auc')]"
    else:
        out_layer = "    layers.Dense(num_classes, activation='softmax'),"
        loss = "'sparse_categorical_crossentropy'"
        metrics = "['accuracy']"

    opt_map = {"adam": f"keras.optimizers.Adam(lr={mc.learning_rate})",
               "sgd": f"keras.optimizers.SGD(lr={mc.learning_rate})",
               "rmsprop": f"keras.optimizers.RMSprop(lr={mc.learning_rate})",
               "adamw": f"keras.optimizers.AdamW(lr={mc.learning_rate})"}

    return f"""# ── TENSORFLOW/KERAS MODEL ────────────────────
num_classes = len(np.unique(y_train))
input_size = X_train.shape[1]

model = keras.Sequential([
    layers.Input(shape=(input_size,)),
{chr(10).join(layers_code)}
{out_layer}
])

model.compile(
    optimizer={opt_map.get(mc.optimizer, f"keras.optimizers.Adam(lr={mc.learning_rate})")},
    loss={loss},
    metrics={metrics}
)
model.summary()
"""


def _sklearn_train(task, mc, tc) -> str:
    return f"""# ── TRAINING (scikit-learn) ───────────────────
model.fit(X_train, y_train)
print("Training complete.")

# Validation
y_val_pred = model.predict(X_val)
print("\\nValidation Results:")
"""


def _pytorch_train(task, mc, tc) -> str:
    return f"""# ── TRAINING (PyTorch) ────────────────────────
history = {{'train_loss': [], 'val_loss': []}}
best_val_loss = float('inf')
patience_counter = 0

for epoch in range({mc.epochs}):
    model.train()
    train_loss = 0
    for xb, yb in train_loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        optimizer.zero_grad()
        pred = model(xb)
        loss = criterion(pred, yb)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

    model.eval()
    val_loss = 0
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            pred = model(xb)
            val_loss += criterion(pred, yb).item()

    train_loss /= len(train_loader)
    val_loss   /= len(val_loader)
    history['train_loss'].append(train_loss)
    history['val_loss'].append(val_loss)

    if epoch % 10 == 0:
        print(f'Epoch {{epoch:3d}} | Train: {{train_loss:.4f}} | Val: {{val_loss:.4f}}')

    # Early stopping
    if {tc.early_stopping}:
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), 'best_model.pt')
        else:
            patience_counter += 1
            if patience_counter >= {tc.patience}:
                print(f'Early stopping at epoch {{epoch}}')
                break

model.load_state_dict(torch.load('best_model.pt'))
print("Training complete. Best val loss:", best_val_loss)
"""


def _tf_train(task, mc, tc) -> str:
    cbs = []
    if tc.early_stopping:
        cbs.append(f"    callbacks.EarlyStopping(patience={tc.patience}, restore_best_weights=True),")
    if tc.save_best:
        cbs.append("    callbacks.ModelCheckpoint('best_model.h5', save_best_only=True),")
    if tc.use_lr_scheduler:
        cbs.append("    callbacks.ReduceLROnPlateau(patience=5, factor=0.5),")

    return f"""# ── TRAINING (TensorFlow) ─────────────────────
cb_list = [
{chr(10).join(cbs)}
]

history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs={mc.epochs},
    batch_size={mc.batch_size},
    callbacks=cb_list,
    verbose=1
)

# Plot training curves
plt.figure(figsize=(12, 4))
plt.subplot(1,2,1)
plt.plot(history.history['loss'], label='Train')
plt.plot(history.history['val_loss'], label='Val')
plt.title('Loss'); plt.legend()
plt.subplot(1,2,2)
if 'accuracy' in history.history:
    plt.plot(history.history['accuracy'], label='Train Acc')
    plt.plot(history.history['val_accuracy'], label='Val Acc')
    plt.title('Accuracy'); plt.legend()
plt.tight_layout(); plt.show()
"""


def _evaluation_code(task: MLTask, fw: Framework) -> str:
    if task == MLTask.REGRESSION:
        return """# ── EVALUATION: REGRESSION ────────────────────
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np

y_pred = model.predict(X_test)

mse  = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae  = mean_absolute_error(y_test, y_pred)
r2   = r2_score(y_test, y_pred)
mape = np.mean(np.abs((y_test - y_pred) / (y_test + 1e-8))) * 100

print(f"MSE  : {mse:.4f}")
print(f"RMSE : {rmse:.4f}")
print(f"MAE  : {mae:.4f}")
print(f"R²   : {r2:.4f}")
print(f"MAPE : {mape:.2f}%")

# Residual plot
plt.figure(figsize=(10,4))
plt.subplot(1,2,1)
plt.scatter(y_test, y_pred, alpha=0.5)
plt.plot([y_test.min(), y_test.max()],[y_test.min(), y_test.max()],'r--')
plt.xlabel('Actual'); plt.ylabel('Predicted'); plt.title('Actual vs Predicted')
plt.subplot(1,2,2)
residuals = y_test - y_pred
plt.hist(residuals, bins=30)
plt.xlabel('Residual'); plt.title('Residual Distribution')
plt.tight_layout(); plt.show()
"""
    elif task in (MLTask.BINARY_CLASSIFICATION, MLTask.MULTICLASS_CLASSIFICATION, MLTask.NLP_TEXT_CLASSIFICATION):
        return """# ── EVALUATION: CLASSIFICATION ────────────────
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, classification_report, roc_curve)
import numpy as np

y_pred = model.predict(X_test)
if hasattr(model, 'predict_proba'):
    y_prob = model.predict_proba(X_test)
else:
    y_prob = y_pred

acc  = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
rec  = recall_score(y_test, y_pred, average='weighted', zero_division=0)
f1   = f1_score(y_test, y_pred, average='weighted', zero_division=0)

print(f"Accuracy  : {acc:.4f}")
print(f"Precision : {prec:.4f}")
print(f"Recall    : {rec:.4f}")
print(f"F1-Score  : {f1:.4f}")
print("\\nClassification Report:\\n", classification_report(y_test, y_pred))

# Confusion matrix
plt.figure(figsize=(8,6))
cm = confusion_matrix(y_test, y_pred)
import seaborn as sns
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted'); plt.ylabel('Actual')
plt.title('Confusion Matrix'); plt.show()
"""
    elif task == MLTask.CLUSTERING:
        return """# ── EVALUATION: CLUSTERING ────────────────────
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

labels = model.fit_predict(X_test)
sil  = silhouette_score(X_test, labels)
dbi  = davies_bouldin_score(X_test, labels)
chi  = calinski_harabasz_score(X_test, labels)

print(f"Silhouette Score      : {sil:.4f}  (higher=better)")
print(f"Davies-Bouldin Index  : {dbi:.4f}  (lower=better)")
print(f"Calinski-Harabasz     : {chi:.4f}  (higher=better)")
"""
    return "# Evaluation not configured for this task type"


def _fine_tune_code(fw: Framework, ftc, mc) -> str:
    if fw == Framework.PYTORCH:
        return f"""# ── FINE-TUNING (PyTorch) ─────────────────────
import torch, torch.nn as nn, torch.optim as optim

base_model = torch.load(r'{ftc.base_model_path}')
base_model.to(DEVICE)

frozen = {ftc.freeze_layers}
for name, param in base_model.named_parameters():
    if any(f in name for f in frozen):
        param.requires_grad = False
        print(f"Frozen: {{name}}")

param_groups = []
for name, param in base_model.named_parameters():
    if not param.requires_grad:
        continue
    lr_mult = {ftc.layer_lr_multipliers}.get(name.split('.')[0], 1.0)
    param_groups.append({{'params': [param], 'lr': {ftc.fine_tune_lr} * lr_mult}})

ft_optimizer = optim.Adam(param_groups, lr={ftc.fine_tune_lr})
print(f"Fine-tuning with {{len([p for p in base_model.parameters() if p.requires_grad])}} trainable params")

UNFREEZE_AFTER = {ftc.unfreeze_after_epochs}

for epoch in range({mc.epochs}):
    if epoch == UNFREEZE_AFTER:
        for param in base_model.parameters():
            param.requires_grad = True
        print(f"Epoch {{epoch}}: All layers unfrozen for full fine-tuning")
    # ... (same training loop as main training)
"""
    elif fw == Framework.TENSORFLOW:
        return f"""# ── FINE-TUNING (TensorFlow) ──────────────────
import tensorflow as tf
from tensorflow import keras

base_model = keras.models.load_model(r'{ftc.base_model_path}')
base_model.summary()

frozen = {ftc.freeze_layers}
for layer in base_model.layers:
    if layer.name in frozen:
        layer.trainable = False
        print(f"Frozen: {{layer.name}}")

base_model.compile(
    optimizer=keras.optimizers.Adam(lr={ftc.fine_tune_lr}),
    loss=base_model.loss,
    metrics=base_model.metrics_names[1:]
)

history_ft = base_model.fit(X_train, y_train, validation_data=(X_val, y_val),
    epochs={ftc.unfreeze_after_epochs}, batch_size={mc.batch_size})

for layer in base_model.layers:
    layer.trainable = True
base_model.compile(optimizer=keras.optimizers.Adam(lr={ftc.fine_tune_lr}/10),
    loss=base_model.loss, metrics=base_model.metrics_names[1:])
history_ft2 = base_model.fit(X_train, y_train, validation_data=(X_val, y_val),
    epochs={mc.epochs}, batch_size={mc.batch_size})
"""
    return "# Fine-tuning not available for scikit-learn (use warm_start or incremental learning)"


def _hpo_code(fw: Framework, task: MLTask, mc, hpo) -> str:
    if hpo.method == "grid" and fw == Framework.SKLEARN:
        return f"""# ── HYPERPARAMETER OPTIMIZATION: Grid Search ──
from sklearn.model_selection import GridSearchCV
import numpy as np

param_grid = {hpo.param_grid if hpo.param_grid else "{'n_estimators': [50,100,200], 'max_depth': [None,5,10]}"}

grid_search = GridSearchCV(
    model,
    param_grid,
    cv=5,
    scoring='neg_mean_squared_error' if '{task}' == 'regression' else 'f1_weighted',
    n_jobs=-1,
    verbose=2
)
grid_search.fit(X_train, y_train)

print("Best params :", grid_search.best_params_)
print("Best CV score:", -grid_search.best_score_ if 'neg' in grid_search.scoring else grid_search.best_score_)
best_model = grid_search.best_estimator_
"""
    elif hpo.method == "bayesian":
        return f"""# ── HYPERPARAMETER OPTIMIZATION: Optuna (Bayesian) ──
# Install: pip install optuna
import optuna

def objective(trial):
    lr  = trial.suggest_float('lr', 1e-5, 1e-1, log=True)
    bs  = trial.suggest_categorical('batch_size', [16, 32, 64, 128])
    do  = trial.suggest_float('dropout', 0.0, 0.5)
    # Rebuild and train model with these params
    # Return validation metric
    return val_loss

study = optuna.create_study(direction='{hpo.direction}')
study.optimize(objective, n_trials={hpo.n_trials})

print("Best params:", study.best_params)
print("Best value :", study.best_value)
optuna.visualization.plot_optimization_history(study).show()
optuna.visualization.plot_param_importances(study).show()
"""
    else:
        return f"""# ── HYPERPARAMETER OPTIMIZATION: Random Search ──
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import randint, uniform

param_dist = {hpo.param_grid if hpo.param_grid else "{'n_estimators': randint(50,500), 'max_depth': [None,3,5,10,20]}"}

rand_search = RandomizedSearchCV(
    model,
    param_dist,
    n_iter={hpo.n_trials},
    cv=5,
    scoring='neg_mean_squared_error' if '{task}' == 'regression' else 'f1_weighted',
    n_jobs=-1,
    random_state=42,
    verbose=2
)
rand_search.fit(X_train, y_train)
print("Best params:", rand_search.best_params_)
best_model = rand_search.best_estimator_
"""