"""
PluginManager — discovers, loads, activates and deactivates plugins.

Discovery order:
  1. Built-in plugins in plugins/builtin/
  2. User plugins in plugins/user/   (created at runtime)

Usage:
    pm = PluginManager()
    pm.discover()
    pm.activate("anomaly_detection", state)
    panel = pm.get_panel("anomaly_detection")
"""
import importlib
import importlib.util
import os
import sys
from typing import Dict, List, Optional, Type

from plugins.base import MLPlugin, PluginMeta


class PluginManager:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._registry: Dict[str, MLPlugin] = {}      # id → instance
        self._active: Dict[str, bool] = {}
        self._panels = {}
        self._initialized = True

    # ── Discovery ─────────────────────────────────────────────────────────────

    def discover(self):
        """Scan builtin + user plugin folders and register all plugins."""
        base_dir = os.path.dirname(os.path.abspath(__file__))
        for folder in ["builtin", "user"]:
            folder_path = os.path.join(base_dir, folder)
            if not os.path.isdir(folder_path):
                continue
            for fname in sorted(os.listdir(folder_path)):
                if fname.startswith("_") or not fname.endswith(".py"):
                    continue
                module_path = os.path.join(folder_path, fname)
                self._load_module(module_path, folder)

    def _load_module(self, path: str, namespace: str):
        module_name = f"plugins.{namespace}.{os.path.splitext(os.path.basename(path))[0]}"
        try:
            spec = importlib.util.spec_from_file_location(module_name, path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = mod
            spec.loader.exec_module(mod)
            # Find MLPlugin subclasses
            for attr_name in dir(mod):
                obj = getattr(mod, attr_name)
                if (isinstance(obj, type)
                        and issubclass(obj, MLPlugin)
                        and obj is not MLPlugin):
                    instance = obj()
                    pid = instance.meta.id
                    self._registry[pid] = instance
                    self._active[pid] = False
        except Exception as e:
            print(f"[PluginManager] Failed to load {path}: {e}")

    # ── Activation ────────────────────────────────────────────────────────────

    def activate(self, plugin_id: str, state) -> bool:
        if plugin_id not in self._registry:
            return False
        plugin = self._registry[plugin_id]
        try:
            plugin.activate(state)
            self._active[plugin_id] = True
            return True
        except Exception as e:
            print(f"[PluginManager] activate({plugin_id}) failed: {e}")
            return False

    def deactivate(self, plugin_id: str):
        if plugin_id in self._registry and self._active.get(plugin_id):
            try:
                self._registry[plugin_id].deactivate()
            except Exception:
                pass
            self._active[plugin_id] = False

    # ── Panel access ──────────────────────────────────────────────────────────

    def get_panel(self, plugin_id: str):
        if plugin_id not in self._registry:
            return None
        if plugin_id not in self._panels:
            self._panels[plugin_id] = self._registry[plugin_id].build_panel()
        return self._panels[plugin_id]

    # ── Queries ───────────────────────────────────────────────────────────────

    def all_plugins(self) -> List[PluginMeta]:
        return [p.meta for p in self._registry.values()]

    def active_plugins(self) -> List[str]:
        return [pid for pid, active in self._active.items() if active]

    def is_active(self, plugin_id: str) -> bool:
        return self._active.get(plugin_id, False)

    def get(self, plugin_id: str) -> Optional[MLPlugin]:
        return self._registry.get(plugin_id)

    def generate_all_code(self, state) -> Dict[str, str]:
        """Collect code snippets from all active plugins."""
        out = {}
        for pid in self.active_plugins():
            plugin = self._registry[pid]
            code = plugin.generate_code(state)
            if code:
                out[pid] = code
        return out
