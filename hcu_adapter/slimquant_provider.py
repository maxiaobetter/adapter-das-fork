# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import os
import sys
from functools import wraps
from importlib.metadata import entry_points


def plugin_owns_slimquant():
    allowed = os.environ.get("SGLANG_PLUGINS", "")
    if allowed and "hcu" not in {name.strip() for name in allowed.split(",")}:
        return False
    selected_platform = os.environ.get("SGLANG_PLATFORM", "")
    excluded = set()
    if selected_platform:
        excluded = {
            ep.dist.name
            for ep in entry_points(group="sglang.srt.platforms")
            if ep.dist and ep.name != selected_platform
        }
    return any(
        ep.name == "hcu" and ep.value == "hcu_sglang:register"
        and (not ep.dist or ep.dist.name not in excluded)
        for ep in entry_points(group="sglang.srt.plugins")
    )


def activate_legacy_slimquant():
    if plugin_owns_slimquant():
        install_provider_guard()
        return False
    from hcu_adapter import slimquant

    slimquant.activate()
    return True


def install_provider_guard():
    from sglang.srt.configs.model_config import ModelConfig

    original = ModelConfig._verify_quantization
    if getattr(original, "_hcu_slimquant_provider_guard", False):
        return

    def check_ready(model_config):
        raw = getattr(model_config, "hf_quant_config", None)
        if raw is None:
            hf_config = getattr(model_config, "hf_config", None)
            raw = getattr(hf_config, "quantization_config", None) or {}
        if hasattr(raw, "to_dict"):
            raw = raw.to_dict()
        selected = getattr(model_config, "quantization", None)
        checkpoint_method = raw.get("quant_method") or raw.get("format")
        if any(
            isinstance(name, str) and name.lower() == "slimquant_w4a8"
            for name in (selected, checkpoint_method)
        ):
            plugin = sys.modules.get("hcu_sglang")
            quantization = sys.modules.get("sglang.srt.layers.quantization")
            methods = getattr(quantization, "QUANTIZATION_METHODS", {})
            provider = methods.get("slimquant_w4a8")
            ready = getattr(plugin, "_slimquant_provider_ready", False)
            owned = getattr(provider, "__module__", "").startswith(
                "hcu_sglang.layers.quantization."
            )
            if not ready or not owned:
                raise RuntimeError(
                    "HCU SlimQuant plugin provider is not ready; legacy adapter "
                    "activation was deferred. Check plugin load/registration errors "
                    "and install the matching adapter/plugin revisions."
                )

    @wraps(original)
    def verify(model_config, *args, **kwargs):
        check_ready(model_config)
        result = original(model_config, *args, **kwargs)
        check_ready(model_config)
        return result

    verify._hcu_slimquant_provider_guard = True
    ModelConfig._verify_quantization = verify
