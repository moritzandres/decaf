"""Lightweight YAML configuration loader with inheritance and dot-key overrides."""

from __future__ import annotations

import ast
import copy
from pathlib import Path
from typing import Any

import yaml


class AttrDict(dict):
    """Dictionary with attribute access and recursive ``get`` support."""

    def __getattr__(self, name: str) -> Any:  # noqa: ANN401
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name: str, value: Any) -> None:  # noqa: ANN401
        self[name] = value

    def __delattr__(self, name: str) -> None:
        try:
            del self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


def to_attr_dict(obj: Any) -> Any:  # noqa: ANN401
    """Recursively wrap dictionaries in :class:`AttrDict`."""
    if isinstance(obj, dict):
        return AttrDict({k: to_attr_dict(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [to_attr_dict(v) for v in obj]
    return obj


def to_plain_dict(obj: Any) -> Any:  # noqa: ANN401
    """Recursively unwrap :class:`AttrDict` into standard ``dict`` / ``list``."""
    if isinstance(obj, dict):
        return {k: to_plain_dict(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_plain_dict(v) for v in obj]
    return obj


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Deep-merge ``override`` onto a copy of ``base``."""
    out = copy.deepcopy(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def _parse_scalar(raw: str) -> Any:  # noqa: ANN401
    lower = raw.lower()
    if lower in {"null", "none", "~"}:
        return None
    if lower == "true":
        return True
    if lower == "false":
        return False
    try:
        return ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return raw


def set_by_dotted_key(cfg: dict[str, Any], dotted_key: str, value: Any) -> None:  # noqa: ANN401
    """Assign ``cfg[k1][k2]... = value`` creating intermediate dicts if needed."""
    parts = dotted_key.split(".")
    cur = cfg
    for part in parts[:-1]:
        nxt = cur.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[part] = nxt
        cur = nxt
    cur[parts[-1]] = value


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file resolving an optional ``base:`` relative path."""
    cfg_path = Path(path).expanduser().resolve()
    with cfg_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if not isinstance(raw, dict):
        raise TypeError(f"Expected a mapping in {cfg_path}, got {type(raw).__name__}")
    base_ref = raw.pop("base", None)
    if base_ref is not None:
        base_path = (cfg_path.parent / str(base_ref)).resolve()
        base_cfg = load_yaml(base_path)
        return deep_merge(base_cfg, raw)
    return raw


def load_config(path: str | Path, overrides: list[str] | None = None) -> AttrDict:
    """Load a YAML config and apply ``key.subkey=value`` CLI overrides."""
    cfg = load_yaml(path)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must use key=value syntax, got {item!r}")
        key, val = item.split("=", 1)
        set_by_dotted_key(cfg, key.strip(), _parse_scalar(val.strip()))
    return to_attr_dict(cfg)


def save_yaml(cfg: dict[str, Any], path: str | Path) -> None:
    """Write a config dict cleanly to YAML."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(to_plain_dict(cfg), handle, sort_keys=False)
