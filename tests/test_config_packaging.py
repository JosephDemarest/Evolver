"""Packaged-wheel config: default.toml must ship inside the installed package.

(a) pyproject must force-include config/default.toml into the wheel as evolver/config/default.toml.
(b) load_config must prefer that in-package copy (so an installed wheel doesn't silently fall back
    to the hand-maintained _FALLBACK dict and drift from the real defaults).
"""
from __future__ import annotations

import tomllib
from pathlib import Path

import evolver.config as config


def _pyproject_path() -> Path:
    # repo root = two parents up from src/evolver/config.py
    return Path(config.__file__).resolve().parents[2] / "pyproject.toml"


def test_wheel_force_include_ships_default_toml():
    data = tomllib.loads(_pyproject_path().read_text(encoding="utf-8"))
    force = (data["tool"]["hatch"]["build"]["targets"]["wheel"]["force-include"])
    assert force.get("config/default.toml") == "evolver/config/default.toml", force


def test_load_config_prefers_in_package_default(tmp_path, monkeypatch):
    """Simulate an installed wheel: an in-package config/default.toml beside config.py wins.

    We point the in-package lookup at a temp file with a sentinel value and confirm load_config
    reads it (and NOT the _FALLBACK dict / repo copy)."""
    pkg_default = tmp_path / "config" / "default.toml"
    pkg_default.parent.mkdir(parents=True)
    pkg_default.write_text('[globals]\nglobal_cap_usd = 99.5\n', encoding="utf-8")

    # Repo-dev path must NOT win when the in-package copy exists.
    monkeypatch.setattr(config, "_IN_PACKAGE_DEFAULT", pkg_default)
    monkeypatch.setattr(config, "_REPO_DEFAULT", tmp_path / "does-not-exist.toml")

    cfg = config.load_config(str(tmp_path / "noproject"))
    assert cfg["globals"]["global_cap_usd"] == 99.5


def test_load_config_falls_back_to_repo_then_dict(tmp_path, monkeypatch):
    """No in-package copy, no repo copy → the _FALLBACK dict supplies defaults."""
    monkeypatch.setattr(config, "_IN_PACKAGE_DEFAULT", tmp_path / "nope-pkg.toml")
    monkeypatch.setattr(config, "_REPO_DEFAULT", tmp_path / "nope-repo.toml")
    cfg = config.load_config(str(tmp_path / "noproject"))
    # _FALLBACK has these keys; just confirm we got a usable config, not an empty/crash.
    assert "globals" in cfg and "backends" in cfg and "swarm" in cfg
    assert cfg["backends"]["stub"]["enabled"] is True
