"""docs/backend.md and .env.example must list every endpoint and setting the code has."""

from __future__ import annotations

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
