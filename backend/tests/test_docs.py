"""docs/backend.md and .env.example must list every endpoint and setting the code has."""

from __future__ import annotations

import json
import re

from app.config import BACKEND_DIR, Settings
from app.main import create_app

from .conftest import FakeDetector, make_settings

DOC = (BACKEND_DIR.parent / "docs" / "backend.md").read_text(encoding="utf-8")


def test_every_endpoint_documented(tmp_path):
    s = make_settings(tmp_path)
    spec = create_app(s, detector=FakeDetector()).openapi()
    code = {(m.upper(), p.removeprefix(s.api_prefix)) for p, ops in spec["paths"].items() for m in ops}
    doc = set(re.findall(r"^\| (GET|POST|PATCH|DELETE|PUT) \| `([^`]+)` \|", DOC, re.M))
    assert code == doc


def test_every_setting_documented_and_in_env_example():
    keys = {k.upper() for k in Settings.model_fields}
    env = set(re.findall(r"^#?\s*([A-Z][A-Z0-9_]+)=", (BACKEND_DIR / ".env.example").read_text(encoding="utf-8"), re.M))
    assert keys - set(re.findall(r"`([A-Z][A-Z0-9_]+)`", DOC)) == set()
    assert keys - env == set()


def test_raspberry_pi_settings_are_valid_and_name_a_downloadable_model():
    lines = (BACKEND_DIR / "raspberry-pi.env").read_text(encoding="utf-8").splitlines()
    env = dict(line.split("=", 1) for line in lines if line and not line.startswith("#"))
    model = env.pop("MODEL_FILES")
    assert set(env) <= {k.upper() for k in Settings.model_fields}  # a typo would be ignored silently
    s = Settings(_env_file=BACKEND_DIR / "raspberry-pi.env")
    manifest = json.loads((BACKEND_DIR.parent / "models" / "manifest.json").read_text(encoding="utf-8"))
    assert s.model_path.name == model and model in {c["file"] for c in manifest["checkpoints"]}


def test_openapi_file_matches_the_code():
    from scripts.export_openapi import OUT, spec

    assert OUT.read_text(encoding="utf-8") == spec(), "docs/openapi.json is stale: run python scripts/export_openapi.py"


def test_every_module_in_the_code_map():
    """So a coding agent reading docs/backend.md finds every file of the service."""
    missing = [p.name for p in (BACKEND_DIR / "app").rglob("*.py") if p.name != "__init__.py" and p.name not in DOC]
    assert missing == [], f"add these to the code map in docs/backend.md: {missing}"
