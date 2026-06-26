"""
Central state manager for ML Wizard project.
Holds all project state and notifies observers on changes.
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Callable
from enum import Enum


class ProjectStep(Enum):
    WELCOME = 0
    TASK_SELECTION = 1
    FRAMEWORK_SELECTION = 2
    DATA_LOADING = 3
    DATA_SPLIT = 4
    MODEL_DESIGN = 5
    TRAINING = 6
    EVALUATION = 7
    FINE_TUNING = 8
    HYPERPARAMETER_OPT = 9
    EXPORT = 10


class MLTask(Enum):
    REGRESSION = "Regression"
    BINARY_CLASSIFICATION = "Binary Classification"
    MULTICLASS_CLASSIFICATION = "Multiclass Classification"
    CLUSTERING = "Clustering"
    IMAGE_CLASSIFICATION = "Image Classification"
    NLP_TEXT_CLASSIFICATION = "NLP / Text Classification"
    TIME_SERIES = "Time Series Forecasting"


class Framework(Enum):
    SKLEARN = "scikit-learn"
    PYTORCH = "PyTorch"
    TENSORFLOW = "TensorFlow / Keras"


@dataclass
class DataConfig:
    data_folder: str = ""
    label_column: str = ""
    feature_columns: List[str] = field(default_factory=list)
    file_path: str = ""
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    test_ratio: float = 0.1
    has_header: bool = True
    delimiter: str = ","
    detected_dtypes: Dict[str, str] = field(default_factory=dict)
    n_samples: int = 0
    n_features: int = 0
    class_names: List[str] = field(default_factory=list)


@dataclass
class ModelConfig:
    architecture: str = ""
    layers: List[Dict] = field(default_factory=list)
    hyperparams: Dict[str, Any] = field(default_factory=dict)
    optimizer: str = "adam"
    loss: str = "mse"
    learning_rate: float = 0.001
    batch_size: int = 32
    epochs: int = 50
    dropout_rate: float = 0.2
    regularization: str = "none"
    reg_lambda: float = 0.001


@dataclass
class TrainingConfig:
    early_stopping: bool = True
    patience: int = 10
    save_best: bool = True
    checkpoint_dir: str = "./checkpoints"
    verbose: bool = True
    use_lr_scheduler: bool = False
    lr_scheduler: str = "step"
    class_weights: bool = False


@dataclass
class FineTuneConfig:
    base_model_path: str = ""
    freeze_layers: List[str] = field(default_factory=list)
    layer_lr_multipliers: Dict[str, float] = field(default_factory=dict)
    unfreeze_after_epochs: int = 5
    fine_tune_lr: float = 0.0001


@dataclass
class HPOConfig:
    method: str = "grid"  # grid, random, bayesian
    n_trials: int = 20
    param_grid: Dict[str, Any] = field(default_factory=dict)
    metric: str = "val_loss"
    direction: str = "minimize"


@dataclass
class ProjectState:
    current_step: ProjectStep = ProjectStep.WELCOME
    task: Optional[MLTask] = None
    framework: Optional[Framework] = None
    data_config: DataConfig = field(default_factory=DataConfig)
    model_config: ModelConfig = field(default_factory=ModelConfig)
    training_config: TrainingConfig = field(default_factory=TrainingConfig)
    fine_tune_config: FineTuneConfig = field(default_factory=FineTuneConfig)
    hpo_config: HPOConfig = field(default_factory=HPOConfig)
    generated_code: Dict[str, str] = field(default_factory=dict)
    training_history: Dict[str, List] = field(default_factory=dict)
    evaluation_results: Dict[str, Any] = field(default_factory=dict)
    project_name: str = "ml_project"
    output_dir: str = "./output"


class StateManager:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._state = ProjectState()
        self._observers: List[Callable] = []
        self._initialized = True

    @property
    def state(self) -> ProjectState:
        return self._state

    def update(self, **kwargs):
        for key, value in kwargs.items():
            if hasattr(self._state, key):
                setattr(self._state, key, value)
        self._notify()

    def subscribe(self, callback: Callable):
        self._observers.append(callback)

    def unsubscribe(self, callback: Callable):
        self._observers.remove(callback)

    def _notify(self):
        for obs in self._observers:
            try:
                obs(self._state)
            except Exception:
                pass

    def reset(self):
        self._state = ProjectState()
        self._notify()
