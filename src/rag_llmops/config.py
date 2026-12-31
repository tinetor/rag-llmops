"""Configuration loading.

configs/config.yaml holds the defaults (local development, Colab). An
environment can override part of it with an overlay file, named by the
RAG_CONFIG_OVERLAY environment variable, that contains only what differs
(for Docker: backends and service URLs).

RAG_LLM_MODEL, when set, overrides generation.model_name. Compose passes the
same value to the model server and to the app, so the model is chosen in one
place and the name sent with each request matches the model being served.

RAG_WHOLE_ARTICLE (true/false), when set, overrides retrieval.whole_article.
scripts/deploy.sh sets it to false on CPU hosts: whole articles make prompts
2-3 times longer, which a small model on CPU answers slowly and barely uses.
"""

import os

import yaml


def _deep_merge(base: dict, override: dict) -> dict:
    """Return base updated with override, merging nested sections."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _read_yaml(path: str) -> dict:
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def load_config(config_path="configs/config.yaml") -> dict:
    """Load the base config and apply the overlay, if one is set."""
    config = _read_yaml(config_path)

    overlay_path = os.getenv("RAG_CONFIG_OVERLAY")
    if overlay_path:
        config = _deep_merge(config, _read_yaml(overlay_path))

    model_name = os.getenv("RAG_LLM_MODEL")
    if model_name:
        config = _deep_merge(config, {"generation": {"model_name": model_name}})

    whole = os.getenv("RAG_WHOLE_ARTICLE", "").strip().lower()
    if whole in ("true", "1", "yes", "false", "0", "no"):
        config = _deep_merge(
            config, {"retrieval": {"whole_article": whole in ("true", "1", "yes")}}
        )

    return config
