"""
Main application window.
Sidebar: wizard steps + plugin toggle drawer.
Plugins are discovered automatically, user enables/disables with one click.
When enabled, plugin panel is injected into the stack and sidebar instantly.
"""
from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QHBoxLayout, QVBoxLayout,
    QStackedWidget, QPushButton, QLabel, QFrame, QScrollArea,
    QDialog, QGridLayout, QSizePolicy
)
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QFont

from core.state_manager import StateManager, ProjectStep
from core.step_explainer import STEP_TITLES
from ui.widgets import COLORS, STYLESHEET
from ui.step_panels import (
    WelcomePanel, TaskSelectionPanel, FrameworkSelectionPanel,
    DataLoadingPanel, DataSplitPanel, ModelDesignPanel,
    TrainingPanel, EvaluationPanel, FineTuningPanel,
    HPOPanel, ExportPanel,
)
from plugins.plugin_manager import PluginManager


CORE_STEPS = [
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

CORE_PANEL_CLASSES = {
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


# ── Sidebar step button ────────────────────────────────────────────────────────

class SidebarButton(QPushButton):
    def __init__(self, label: str, index: str, parent=None):
        super().__init__(parent)
        self.setCheckable(True)
        self.setMinimumHeight(50)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._label = label
        self._index = index
        self._plugin = False
        self._set_style(False, False)
        self._update_text()

    def _update_text(self):
        prefix = "  🔌" if self._plugin else f"  {self._index} "
        self.setText(f"{prefix}  {self._label}")

    def _set_style(self, active: bool, done: bool):
        accent = COLORS["accent"]
        green  = COLORS["green"]
        surf2  = COLORS["surface2"]
        surf   = COLORS["surface"]
        text   = COLORS["text"]
        muted  = COLORS["text_muted"]
        border = COLORS["border"]
        purple = "#9b59b6"

        if active:
            border_c = "white"
            bg       = accent if not self._plugin else purple
            color    = "white"
            weight   = "bold"
        elif done:
            border_c = green
            bg       = surf2
            color    = text
            weight   = "normal"
        else:
            border_c = "transparent"
            bg       = "transparent"
            color    = muted if not self._plugin else "#c39bd3"
            weight   = "normal"

        self.setStyleSheet(f"""
            QPushButton {{
                background: {bg};
                border: none;
                border-left: 4px solid {border_c};
                color: {color};
                text-align: left;
                padding-left: 10px;
                font-weight: {weight};
                font-size: 12px;
                border-radius: 0;
            }}
            QPushButton:hover {{
                background: {surf2};
                border-left: 4px solid {accent};
                color: {text};
            }}
            QPushButton:disabled {{
                color: {border};
                background: transparent;
                border-left: 4px solid transparent;
            }}
        """)

    def set_active(self, active: bool, done: bool = False):
        self._set_style(active, done)

    def mark_plugin(self):
        self._plugin = True
        self._update_text()
        self._set_style(False, False)


# ── Plugin toggle card (shown in the plugin dialog) ───────────────────────────

class PluginCard(QFrame):
    toggled = pyqtSignal(str, bool)

    def __init__(self, meta, active: bool, parent=None):
        super().__init__(parent)
        self._id = meta.id
        self._active = active
        self.setFixedHeight(90)
        self.setStyleSheet(f"""
            QFrame {{
                background: {COLORS['surface2']};
                border: 1px solid {COLORS['border']};
                border-radius: 8px;
            }}
        """)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 8, 12, 8)

        icon = QLabel(meta.icon)
        icon.setStyleSheet("font-size: 26px; border: none; background: transparent;")
        icon.setFixedWidth(36)
        lay.addWidget(icon)

        info = QVBoxLayout()
        name = QLabel(f"<b>{meta.name}</b>")
        name.setStyleSheet(f"color: {COLORS['text']}; font-size: 13px; border: none; background: transparent;")
        desc = QLabel(meta.description)
        desc.setStyleSheet(f"color: {COLORS['text_muted']}; font-size: 11px; border: none; background: transparent;")
        desc.setWordWrap(True)
        info.addWidget(name)
        info.addWidget(desc)
        lay.addLayout(info, stretch=1)

        self._btn = QPushButton()
        self._btn.setFixedSize(80, 32)
        self._btn.clicked.connect(self._on_click)
        lay.addWidget(self._btn)
        self._refresh_btn()

    def _refresh_btn(self):
        if self._active:
            self._btn.setText("✓ Açık")
            self._btn.setStyleSheet(f"""
                QPushButton {{
                    background: {COLORS['green']};
                    border: none; border-radius: 6px;
                    color: #0f1117; font-weight: bold;
                }}
                QPushButton:hover {{
                    background: #36c96a;
                }}
            """)
        else:
            self._btn.setText("+ Ekle")
            self._btn.setStyleSheet(f"""
                QPushButton {{
                    background: {COLORS['surface']};
                    border: 1px solid {COLORS['border']};
                    border-radius: 6px; color: {COLORS['text_muted']};
                }}
                QPushButton:hover {{
                    border-color: {COLORS['accent']};
                    color: {COLORS['accent']};
                }}
            """)

    def _on_click(self):
        self._active = not self._active
        self._refresh_btn()
        self.toggled.emit(self._id, self._active)


# ── Plugin store dialog ────────────────────────────────────────────────────────

class PluginStoreDialog(QDialog):
    plugins_changed = pyqtSignal()

    def __init__(self, pm: PluginManager, state, parent=None):
        super().__init__(parent)
        self._pm = pm
        self._state = state
        self.setWindowTitle("🔌 Plugin Mağazası")
        self.setMinimumSize(700, 520)
        self.setStyleSheet(STYLESHEET)

        lay = QVBoxLayout(self)
        lay.setSpacing(8)

        title = QLabel("🔌 Plugin Mağazası")
        title.setStyleSheet(f"font-size: 18px; font-weight: bold; color: {COLORS['accent']};")
        lay.addWidget(title)

        sub = QLabel("Projenize eklemek istediğiniz modülleri açın. Açık pluginler sidebar'a otomatik eklenir.")
        sub.setStyleSheet(f"color: {COLORS['text_muted']}; font-size: 12px;")
        sub.setWordWrap(True)
        lay.addWidget(sub)

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet(f"background: {COLORS['border']}; max-height: 1px;")
        lay.addWidget(sep)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("border: none;")
        container = QWidget()
        grid = QGridLayout(container)
        grid.setSpacing(10)

        plugins = pm.all_plugins()
        for i, meta in enumerate(plugins):
            card = PluginCard(meta, pm.is_active(meta.id))
            card.toggled.connect(self._on_toggle)
            grid.addWidget(card, i // 2, i % 2)

        scroll.setWidget(container)
        lay.addWidget(scroll)

        close_btn = QPushButton("Kapat")
        close_btn.setObjectName("primary")
        close_btn.clicked.connect(self.accept)
        lay.addWidget(close_btn, alignment=Qt.AlignmentFlag.AlignRight)

    def _on_toggle(self, plugin_id: str, enable: bool):
        if enable:
            self._pm.activate(plugin_id, self._state)
        else:
            self._pm.deactivate(plugin_id)
        self.plugins_changed.emit()


# ── Main window ────────────────────────────────────────────────────────────────

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.sm  = StateManager()
        self.pm  = PluginManager()
        self.pm.discover()

        self.setWindowTitle("ML Wizard — Modüler AutoML Studio")
        self.setMinimumSize(1280, 760)
        self.resize(1440, 860)
        self.setStyleSheet(STYLESHEET)

        self._current_index = 0
        self._completed     = set()
        self._order         = list(CORE_STEPS)
        self._sidebar_btns  = {}
        self._stack_widgets = {}

        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Sidebar
        self._sidebar_frame = QFrame()
        self._sidebar_frame.setFixedWidth(230)
        self._sidebar_frame.setStyleSheet(f"""
            QFrame {{
                background: {COLORS['surface']};
                border-right: 1px solid {COLORS['border']};
            }}
        """)
        self._sidebar_layout = QVBoxLayout(self._sidebar_frame)
        self._sidebar_layout.setContentsMargins(0, 0, 0, 0)
        self._sidebar_layout.setSpacing(0)

        logo_frame = QFrame()
        logo_frame.setFixedHeight(64)
        logo_frame.setStyleSheet(
            f"background: {COLORS['surface2']}; border-bottom: 1px solid {COLORS['border']};")
        logo_lay = QHBoxLayout(logo_frame)
        logo_lbl = QLabel("🧠 ML Wizard")
        logo_lbl.setStyleSheet(
            f"color: {COLORS['accent']}; font-size: 15px; font-weight: bold; "
            f"border: none; background: transparent;")
        logo_lay.addWidget(logo_lbl)
        self._sidebar_layout.addWidget(logo_frame)

        for i, step in enumerate(CORE_STEPS):
            title = STEP_TITLES.get(step, str(step))
            btn = SidebarButton(title, str(i))
            btn.clicked.connect(lambda _, k=step: self._go_to_key(k))
            btn.setEnabled(i == 0)
            self._sidebar_btns[step] = btn
            self._sidebar_layout.addWidget(btn)

        self._plugin_sep = QFrame()
        self._plugin_sep.setFrameShape(QFrame.Shape.HLine)
        self._plugin_sep.setStyleSheet(
            f"background: {COLORS['border']}; max-height: 1px; margin: 4px 8px;")
        self._plugin_sep.setVisible(False)
        self._sidebar_layout.addWidget(self._plugin_sep)

        self._sidebar_layout.addStretch()

        plugin_btn = QPushButton("🔌  Plugin Mağazası")
        plugin_btn.setStyleSheet(f"""
            QPushButton {{
                background: {COLORS['surface2']};
                border: 1px solid {COLORS['border']};
                border-radius: 6px;
                color: {COLORS['text_muted']};
                padding: 8px;
                margin: 6px 8px 2px 8px;
                font-size: 12px;
            }}
            QPushButton:hover {{
                border-color: #9b59b6;
                color: #c39bd3;
                background: #1e1a2e;
            }}
        """)
        plugin_btn.clicked.connect(self._open_plugin_store)
        self._sidebar_layout.addWidget(plugin_btn)

        reset_btn = QPushButton("🔄  Sıfırla")
        reset_btn.setStyleSheet(f"""
            QPushButton {{
                background: {COLORS['surface2']};
                border: 1px solid {COLORS['border']};
                border-radius: 6px;
                color: {COLORS['text_muted']};
                padding: 6px;
                margin: 2px 8px 8px 8px;
                font-size: 12px;
            }}
            QPushButton:hover {{
                color: {COLORS['red']};
                border-color: {COLORS['red']};
            }}
        """)
        reset_btn.clicked.connect(self._reset)
        self._sidebar_layout.addWidget(reset_btn)

        root.addWidget(self._sidebar_frame)

        self._stack = QStackedWidget()
        root.addWidget(self._stack)

        for step in CORE_STEPS:
            self._add_core_panel(step)

        self._go_to_key(ProjectStep.WELCOME)

    # ── Panel builders ─────────────────────────────────────────────────────────

    def _add_core_panel(self, step: ProjectStep):
        panel = CORE_PANEL_CLASSES[step](step)
        panel.step_completed.connect(self._on_step_completed)
        if hasattr(panel, "request_next"):
            panel.request_next.connect(self._on_step_completed)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(panel)
        scroll.setStyleSheet(f"background: {COLORS['bg']}; border: none;")
        self._stack.addWidget(scroll)
        self._stack_widgets[step] = scroll

    def _add_plugin_panel(self, plugin_id: str):
        plugin = self.pm.get(plugin_id)
        if not plugin:
            return
        meta = plugin.meta

        panel_widget = self.pm.get_panel(plugin_id)
        plugin.on_step_enter(self.sm.state)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(panel_widget)
        scroll.setStyleSheet(f"background: {COLORS['bg']}; border: none;")
        self._stack.addWidget(scroll)
        self._stack_widgets[plugin_id] = scroll

        insert_at = len(self._order) - 1
        self._order.insert(insert_at, plugin_id)

        stretch_idx = None
        for i in range(self._sidebar_layout.count()):
            item = self._sidebar_layout.itemAt(i)
            if item and item.spacerItem():
                stretch_idx = i
                break

        btn = SidebarButton(meta.name, "")
        btn.mark_plugin()
        btn.clicked.connect(lambda _, k=plugin_id: self._go_to_key(k))
        btn.setEnabled(True)
        self._sidebar_btns[plugin_id] = btn

        if stretch_idx is not None:
            self._sidebar_layout.insertWidget(stretch_idx, btn)
        else:
            self._sidebar_layout.addWidget(btn)

        self._plugin_sep.setVisible(True)
        self._refresh_sidebar_styles()

    def _remove_plugin_panel(self, plugin_id: str):
        if plugin_id not in self._stack_widgets:
            return

        scroll = self._stack_widgets.pop(plugin_id)
        self._stack.removeWidget(scroll)
        scroll.deleteLater()

        if plugin_id in self._order:
            self._order.remove(plugin_id)

        if plugin_id in self._sidebar_btns:
            btn = self._sidebar_btns.pop(plugin_id)
            self._sidebar_layout.removeWidget(btn)
            btn.deleteLater()

        if not self.pm.active_plugins():
            self._plugin_sep.setVisible(False)

        self._refresh_sidebar_styles()

        if self._current_key() == plugin_id:
            self._go_to_key(ProjectStep.EVALUATION)

    # ── Navigation ─────────────────────────────────────────────────────────────

    def _current_key(self):
        if 0 <= self._current_index < len(self._order):
            return self._order[self._current_index]
        return ProjectStep.WELCOME

    def _go_to_key(self, key):
        if key not in self._stack_widgets:
            return
        self._current_index = self._order.index(key) if key in self._order else 0

        self._stack.setCurrentWidget(self._stack_widgets[key])
        self._refresh_sidebar_styles()

        scroll = self._stack_widgets[key]
        inner = scroll.widget()
        if hasattr(inner, "refresh"):
            inner.refresh()
        elif hasattr(inner, "on_step_enter"):
            inner.on_step_enter(self.sm.state)

        if isinstance(key, ProjectStep):
            self.sm.update(current_step=key)

    def _on_step_completed(self):
        key = self._current_key()
        self._completed.add(key)
        self._refresh_sidebar_styles()

        next_idx = self._current_index + 1
        if next_idx < len(self._order):
            next_key = self._order[next_idx]
            if next_key in self._sidebar_btns:
                self._sidebar_btns[next_key].setEnabled(True)
            self._go_to_key(next_key)

    def _refresh_sidebar_styles(self):
        current_key = self._current_key()
        for key, btn in self._sidebar_btns.items():
            btn.set_active(key == current_key, key in self._completed)

    # ── Plugin store ───────────────────────────────────────────────────────────

    def _open_plugin_store(self):
        dlg = PluginStoreDialog(self.pm, self.sm.state, self)
        dlg.plugins_changed.connect(self._sync_plugins)
        dlg.exec()

    def _sync_plugins(self):
        active = set(self.pm.active_plugins())
        in_sidebar = {k for k in self._sidebar_btns if isinstance(k, str) and not isinstance(k, ProjectStep)}

        for pid in active - in_sidebar:
            self._add_plugin_panel(pid)

        for pid in in_sidebar - active:
            self._remove_plugin_panel(pid)

    # ── Reset ──────────────────────────────────────────────────────────────────

    def _reset(self):
        for pid in list(self.pm.active_plugins()):
            self.pm.deactivate(pid)
            self._remove_plugin_panel(pid)

        self.sm.reset()
        self._completed.clear()
        self._current_index = 0
        self._order = list(CORE_STEPS)

        for i, (key, btn) in enumerate(self._sidebar_btns.items()):
            btn.setEnabled(i == 0)
            btn.set_active(False, False)

        self._go_to_key(ProjectStep.WELCOME)