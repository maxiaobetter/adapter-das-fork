# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import contextvars
import importlib.util
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "provider_startup_under_test", ROOT / "hcu_adapter/slimquant_provider.py"
)
provider = importlib.util.module_from_spec(spec)
spec.loader.exec_module(provider)


class ProviderStartupTests(unittest.TestCase):
    def test_official_plugin_load_failures_cannot_silently_disable_the_provider(self):
        upstream = os.environ.get("SGLANG_SOURCE_ROOT")
        if not upstream:
            self.skipTest("SGLANG_SOURCE_ROOT is required for the official startup entry")
        source = Path(upstream) / "python/sglang/srt/plugins/__init__.py"
        for failure in ("import", "register", "success_without_provider", "success"):
            with self.subTest(failure=failure):
                original_calls = []

                class ModelConfig:
                    quantization = "slimquant_w4a8"
                    hf_config = SimpleNamespace(quantization_config={})

                    def _verify_quantization(self):
                        original_calls.append(self.quantization)

                config_module = ModuleType("sglang.srt.configs.model_config")
                config_module.ModelConfig = ModelConfig
                plugin_module = ModuleType("hcu_sglang")
                quant_module = ModuleType("sglang.srt.layers.quantization")
                quant_module.QUANTIZATION_METHODS = {}
                env_module = ModuleType("sglang.srt.environ")
                env_module.envs = SimpleNamespace(
                    SGLANG_PLUGINS=SimpleNamespace(get=lambda: "hcu"),
                    SGLANG_PLATFORM=SimpleNamespace(get=lambda: ""),
                )
                hook_module = ModuleType("sglang.srt.plugins.hook_registry")
                hook_module._current_plugin_source = contextvars.ContextVar("source", default=None)
                hook_module.HookSource = lambda **kwargs: kwargs
                hook_module.HookRegistry = SimpleNamespace(apply_hooks=lambda: None)
                modules = {m.__name__: m for m in (
                    config_module, plugin_module, quant_module, env_module, hook_module
                )}

                def register():
                    plugin_module._slimquant_provider_ready = False
                    if failure == "register":
                        raise RuntimeError("registration failed")
                    if failure == "success":
                        config = type("OwnedConfig", (), {})
                        config.__module__ = "hcu_sglang.layers.quantization.registry"
                        quant_module.QUANTIZATION_METHODS["slimquant_w4a8"] = config
                        plugin_module._slimquant_provider_ready = True

                def load():
                    if failure == "import":
                        raise ImportError("missing plugin dependency")
                    return register

                entry = SimpleNamespace(name="hcu", value="hcu_sglang:register", dist=None, load=load)
                with patch.dict(sys.modules, modules), patch.object(
                    provider, "plugin_owns_slimquant", return_value=True
                ):
                    self.assertFalse(provider.activate_legacy_slimquant())
                    namespace = {"__name__": "official_plugin_startup"}
                    exec(compile(source.read_text(encoding="utf-8"), str(source), "exec"), namespace)
                    namespace["entry_points"] = lambda **kwargs: [entry]
                    namespace["load_plugins"]()
                    if failure == "success":
                        ModelConfig()._verify_quantization()
                        self.assertEqual(original_calls, ["slimquant_w4a8"])
                    else:
                        with self.assertRaisesRegex(RuntimeError, "provider is not ready"):
                            ModelConfig()._verify_quantization()
                        self.assertEqual(original_calls, [])
                    other = ModelConfig()
                    other.quantization = "fp8"
                    other._verify_quantization()
                    self.assertEqual(original_calls[-1], "fp8")

    def test_readiness_is_checked_after_quantization_is_inferred(self):
        class ModelConfig:
            quantization = None
            hf_config = SimpleNamespace(quantization_config={})

            def _verify_quantization(self):
                self.quantization = "slimquant_w4a8"

        module = ModuleType("sglang.srt.configs.model_config")
        module.ModelConfig = ModelConfig
        with patch.dict(sys.modules, {module.__name__: module, "hcu_sglang": ModuleType("hcu_sglang")}):
            provider.install_provider_guard()
            with self.assertRaisesRegex(RuntimeError, "provider is not ready"):
                ModelConfig()._verify_quantization()


if __name__ == "__main__":
    unittest.main()
