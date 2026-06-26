"""
Main application window — hybrid sidebar + stacked wizard design.
"""
from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
    QStackedWidget, QPushButton, QLabel, QFrame, QScrollArea,
    QSizePolicy, QApplication
)
from PyQt6.QtCore import Qt, QSize
from PyQt6.QtGui import QFont, QIcon

from core.state_manager import StateManager, ProjectStep
from core.step_explainer import STEP_TITLES
from ui.widgets import COLORS, STYLESHEET
from ui.step_panels import (
    WelcomePanel, TaskSelectionPanel, FrameworkSelectionPanel,
    DataLoadingPanel, DataSplitPanel, ModelDesignPanel,
    TrainingPanel, EvaluationPanel, FineTuningPanel,
    HPOPanel, ExportPanel
)


STEP_ORDER = [
    ProjectStep.WELCOME,
    ProjectStep.TASK_SELECTION,
    ProjectStep.FRAMEWORK_SELECTION,
    ProjectStep.DATA_LOADING,
    ProjectStep.DATA_SPLIT,
    ProjectStep.MODEL_DESIGN,
    ProjectStep.TRAINING,
    ProjectStep.EVALUATION,
    ProjectStep.FINE_TUNING,
    ProjectStep.HYPERPARAMETER_OPT,
    ProjectStep.EXPORT,
]


class SidebarButton(QPushButton):
    def __init__(self, step: ProjectStep, index: int, parent=None):
        super().__init__(parent)
        self.step = step
        self.index = index
        self.setCheckable(True)
        self.setMinimumHeight(52)
        self.setMinimumWidth(210)
        title = STEP_TITLES.get(step, str(step))
        self.setText(f"  {index}  {title}")
        self.setFont(QFont("Segoe UI", 11))
        self._apply_style(False, False)

    def _apply_style(self, active: bool, done: bool):
        if active:
            self.setStyleSheet(f"""
                QPushButton {{
                    background: {COLORS['accent']};
                    border: none;
                    border-left: 4px solid white;
                    color: white;
                    text-align: left;
                    padding-left: 12px;
                    font-weight: bold;
                    border-radius: 0;
                }}
            """)
        elif done:
            self.setStyleSheet(f"""
                QPushButton {{
                    background: {COLORS['surface2']};
                    border: none;
                    border-left: 4px solid {COLORS['green']};
                    color: {COLORS['text']};
                    text-align: left;
                    padding-left: 12px;
                    border-radius: 0;
                }}
                QPushButton:hover {{
                    background: {COLORS['surface']};
                    border-left: 4px solid {COLORS['accent']};
                }}
            """)
        else:
            self.setStyleSheet(f"""
                QPushButton {{
                    background: transparent;
                    border: none;
                    border-left: 4px solid transparent;
                    color: {COLORS['text_muted']};
                    text-align: left;
                    padding-left: 12px;
                    border-radius: 0;
                }}
                QPushButton:hover {{
                    background: {COLORS['surface2']};
                    color: {COLORS['text']};
                }}
                QPushButton:disabled {{
                    color: {COLORS['border']};
                    background: transparent;
                }}
            """)

    def set_active(self, active: bool, done: bool = False):
        self._apply_style(active, done)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.sm = StateManager()
        self.setWindowTitle("ML Wizard — Modüler AutoML Studio")
        self.setMinimumSize(1280, 760)
        self.resize(1440, 860)
        self.setStyleSheet(STYLESHEET)

        self._current_index = 0
        self._completed = set()

        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ── Sidebar ──────────────────────────────────────────
        sidebar_frame = QFrame()
        sidebar_frame.setFixedWidth(225)
        sidebar_frame.setStyleSheet(f"""
            QFrame {{
                background: {COLORS['surface']};
                border-right: 1px solid {COLORS['border']};
            }}
        """)
        sidebar_layout = QVBoxLayout(sidebar_frame)
        sidebar_layout.setContentsMargins(0, 0, 0, 0)
        sidebar_layout.setSpacing(0)

        # Logo area
        logo_frame = QFrame()
        logo_frame.setFixedHeight(64)
        logo_frame.setStyleSheet(f"background: {COLORS['surface2']}; border-bottom: 1px solid {COLORS['border']};")
        logo_lay = QHBoxLayout(logo_frame)
        logo_lbl = QLabel("🧠 ML Wizard")
        logo_lbl.setStyleSheet(f"color: {COLORS['accent']}; font-size: 15px; font-weight: bold; border: none; background: transparent;")
        logo_lay.addWidget(logo_lbl)
        sidebar_layout.addWidget(logo_frame)

        # Step buttons
        self._step_buttons = {}
        for i, step in enumerate(STEP_ORDER):
            btn = SidebarButton(step, i)
            btn.clicked.connect(lambda checked, s=step: self._go_to_step(s))
            if i > 0:
                btn.setEnabled(False)
            self._step_buttons[step] = btn
            sidebar_layout.addWidget(btn)

        sidebar_layout.addStretch()

        # Reset button
        reset_btn = QPushButton("🔄 Sıfırla")
        reset_btn.setStyleSheet(f"""
            QPushButton {{
                background: {COLORS['surface2']};
                border: 1px solid {COLORS['border']};
                border-radius: 4px;
                color: {COLORS['text_muted']};
                padding: 6px;
                margin: 8px;
            }}
            QPushButton:hover {{
                color: {COLORS['red']};
                border-color: {COLORS['red']};
            }}
        """)
        reset_btn.clicked.connect(self._reset)
        sidebar_layout.addWidget(reset_btn)

        root.addWidget(sidebar_frame)

        # ── Stacked panels ────────────────────────────────────
        self._stack = QStackedWidget()
        self._panels = {}

        panel_classes = {
            ProjectStep.WELCOME:             WelcomePanel,
            ProjectStep.TASK_SELECTION:      TaskSelectionPanel,
            ProjectStep.FRAMEWORK_SELECTION: FrameworkSelectionPanel,
            ProjectStep.DATA_LOADING:        DataLoadingPanel,
            ProjectStep.DATA_SPLIT:          DataSplitPanel,
            ProjectStep.MODEL_DESIGN:        ModelDesignPanel,
            ProjectStep.TRAINING:            TrainingPanel,
            ProjectStep.EVALUATION:          EvaluationPanel,
            ProjectStep.FINE_TUNING:         FineTuningPanel,
            ProjectStep.HYPERPARAMETER_OPT:  HPOPanel,
            ProjectStep.EXPORT:              ExportPanel,
        }

        for step in STEP_ORDER:
            panel = panel_classes[step](step)
            panel.step_completed.connect(self._on_step_completed)
            if hasattr(panel, 'request_next'):
                panel.request_next.connect(self._on_step_completed)

            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(panel)
            scroll.setStyleSheet(f"background: {COLORS['bg']}; border: none;")

            self._stack.addWidget(scroll)
            self._panels[step] = (panel, scroll)

        root.addWidget(self._stack)

        # Activate first step
        self._go_to_step(ProjectStep.WELCOME)

    def _go_to_step(self, step: ProjectStep):
        if step not in self._panels:
            return
        idx = STEP_ORDER.index(step)
        panel, scroll = self._panels[step]

        self._current_index = idx
        self._stack.setCurrentWidget(scroll)

        # Update sidebar
        for s, btn in self._step_buttons.items():
            si = STEP_ORDER.index(s)
            btn.set_active(s == step, s in self._completed)

        # Refresh panel
        panel.refresh()

        self.sm.update(current_step=step)

    def _on_step_completed(self):
        current_step = STEP_ORDER[self._current_index]
        self._completed.add(current_step)

        # Mark current done
        self._step_buttons[current_step].set_active(False, True)

        # Advance
        next_idx = self._current_index + 1
        if next_idx < len(STEP_ORDER):
            next_step = STEP_ORDER[next_idx]
            # Enable next button
            self._step_buttons[next_step].setEnabled(True)
            self._go_to_step(next_step)

    def _reset(self):
        self.sm.reset()
        self._completed.clear()
        self._current_index = 0
        for i, (step, btn) in enumerate(self._step_buttons.items()):
            btn.set_active(False, False)
            btn.setEnabled(i == 0)
        self._go_to_step(ProjectStep.WELCOME)
