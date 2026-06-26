"""
Plugin base class.
Every plugin must subclass MLPlugin and implement all abstract methods.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, List, TYPE_CHECKING

if TYPE_CHECKING:
    from PyQt6.QtWidgets import QWidget
    from core.state_manager import ProjectState


@dataclass
class PluginMeta:
    id: str                          # unique slug, e.g. "anomaly_detection"
    name: str                        # display name
    description: str
    icon: str                        # emoji or unicode
    version: str = "1.0.0"
    author: str = "ML Wizard"
    requires_framework: List[str] = field(default_factory=list)   # [] = any
    requires_task: List[str] = field(default_factory=list)        # [] = any
    adds_wizard_step: bool = False    # True → inserts a sidebar step
    adds_sidebar_tool: bool = False   # True → adds icon to tool strip
    adds_menu: bool = False           # True → adds top-menu entry


class MLPlugin(ABC):
    """
    Base class for all ML Wizard plugins.

    Lifecycle:
        1. __init__()          – called once at app start
        2. activate(state)     – called when user enables the plugin
        3. build_panel()       – returns QWidget shown in the wizard/sidebar
        4. on_step_enter(state)– called every time the panel becomes active
        5. on_step_leave(state)– called when leaving the panel
        6. deactivate()        – called when user disables the plugin
    """

    @property
    @abstractmethod
    def meta(self) -> PluginMeta:
        ...

    @abstractmethod
    def activate(self, state: "ProjectState") -> None:
        """Set up resources, connect to state."""

    @abstractmethod
    def build_panel(self) -> "QWidget":
        """Return the main UI widget for this plugin."""

    def on_step_enter(self, state: "ProjectState") -> None:
        """Optional: refresh UI when this step becomes active."""

    def on_step_leave(self, state: "ProjectState") -> None:
        """Optional: save/validate before leaving."""

    def deactivate(self) -> None:
        """Optional: clean up resources."""

    def generate_code(self, state: "ProjectState") -> Optional[str]:
        """Optional: return Python code snippet to include in project export."""
        return None
