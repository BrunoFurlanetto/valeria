"""Isolation for the Valeria smoke tests: no real config dir, no real keys.

OPENJARVIS_HOME is resolved at import time by ultron.core.config, so it is
pointed at a throwaway folder before any test module imports ultron.
"""

from __future__ import annotations

import atexit
import os
import shutil
import tempfile
from pathlib import Path

_HOME = Path(tempfile.mkdtemp(prefix="valeria-test-home-"))
os.environ["OPENJARVIS_HOME"] = str(_HOME)
os.environ.pop("OPENJARVIS_CONFIG", None)
atexit.register(shutil.rmtree, _HOME, ignore_errors=True)
