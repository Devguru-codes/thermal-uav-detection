"""Write the API contract to docs/openapi.json (OpenAPI 3), for frontend code generation and AI coding agents.

    python scripts/export_openapi.py          # rewrite the file
    python scripts/export_openapi.py --check  # exit 1 if the file is out of date (tests/test_docs.py does this)

Built from the code with default settings, so it does not depend on your .env.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import BACKEND_DIR, Settings  # noqa: E402
from app.main import create_app  # noqa: E402

OUT = BACKEND_DIR.parent / "docs" / "openapi.json"


def spec() -> str:
    app = create_app(Settings(_env_file=None, docs_enabled=True, frontend_enabled=False), detector=object())
    return json.dumps(app.openapi(), indent=2, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    text = spec()
    if "--check" in sys.argv:
        sys.exit(0 if OUT.is_file() and OUT.read_text(encoding="utf-8") == text else 1)
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT} ({len(text) // 1024} KB)")
