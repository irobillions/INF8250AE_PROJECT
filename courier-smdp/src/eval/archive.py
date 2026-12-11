"""Archive of an experiment run: directory, CSV tables, configuration and metadata.

Every run writes to results/<kind>/<timestamp>/: the configuration, meta.json (git hash,
dirty flag, library versions) and git_diff.patch when the tree differs from the commit
(code-rule section 5, decision D37).
"""

import csv
import json
import platform
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import numba
import numpy as np
import scipy
import yaml

ROOT = Path(__file__).resolve().parents[2]
CODE_PATHS = ("src", "tests", "experiments", "pyproject.toml")


def git(*args: str) -> str:
    """Output of a git command run in courier-smdp/."""
    result = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True)
    return result.stdout.strip()


def new_run_dir(kind: str, config_path: Path) -> Path:
    """Create results/<kind>/<timestamp>/ and copy the configuration into it."""
    out = ROOT / "results" / kind / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    shutil.copy(config_path, out / "config.yaml")
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    """Write rows (dicts with the same keys) to a CSV file."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_meta(out: Path, extra: dict) -> None:
    """Write meta.json (git hash, dirty flag, versions, extra) and git_diff.patch if dirty."""
    diff = git("diff", "HEAD", "--", *CODE_PATHS)
    if diff:
        (out / "git_diff.patch").write_text(diff + "\n", encoding="utf-8")
    meta = {
        "timestamp": out.name,
        "git_hash": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain", "--", *CODE_PATHS)),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "numba": numba.__version__,
        "pyyaml": yaml.__version__,
        **extra,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
