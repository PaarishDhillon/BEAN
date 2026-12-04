"""Vercel Python serverless entrypoint for Bean's public website & online studio."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from bean.site.app import create_site_app

app = create_site_app(root_dir=ROOT_DIR)
