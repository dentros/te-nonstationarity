"""Record what produced a result, and keep the raw data behind it.

A reported figure is only as good as the record behind it. Two ways of losing that record recur
in computational work: the value exists only in a terminal that has scrolled away, or a summary
keeps the aggregate and discards what it was computed from, so the number cannot be re-derived
without re-running the experiment.

Two functions prevent both.

`write_summary` stamps every result file with enough context to reconstruct the run: when it
happened, which script and which exact contents of that script, which commit of the GameBrains
platform was on disk, and which versions of the numerical libraries were imported. A summary
written through it can always be tied to a specific state of the code.

`write_raw` stores the per-unit observations next to the summary, in JSONL so that a long sweep
can append as it goes and survive an interrupted run. Aggregates answer the question you thought
to ask; the raw rows answer the one a reviewer asks eighteen months later.

Usage in a sweep script:

    from provenance import write_summary, write_raw

    write_raw(OUT / "myexperiment_pairs.jsonl", rows)          # one dict per pair
    write_summary(OUT / "myexperiment_summary.json", payload)  # the aggregate
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

_GAMEBRAINS = Path(__file__).resolve().parents[3] / "gametheoretic platform" / "gamebrains"


def _script_fingerprint() -> dict[str, str]:
    """Name and SHA-256 of the script that is running, so a result names its own source."""
    try:
        path = Path(sys.argv[0]).resolve()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        return {"script": path.name, "script_sha256_16": digest}
    except OSError:
        return {"script": Path(sys.argv[0]).name, "script_sha256_16": "unavailable"}


def _platform_commit() -> str:
    """The GameBrains commit on disk. The platform is a dependency, so its state is part of ours."""
    try:
        out = subprocess.run(["git", "-C", str(_GAMEBRAINS), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        if out.returncode != 0:
            return "unavailable"
        commit = out.stdout.strip()
        dirty = subprocess.run(["git", "-C", str(_GAMEBRAINS), "status", "--porcelain"],
                               capture_output=True, text=True, timeout=10)
        return commit + ("-dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.SubprocessError):
        return "unavailable"


def _library_versions() -> dict[str, str]:
    """Versions of the libraries that do the arithmetic. Estimator output can move between them."""
    versions: dict[str, str] = {"python": platform.python_version()}
    for name in ("numpy", "scipy", "statsmodels", "sklearn", "torch", "pyinform"):
        try:
            versions[name] = __import__(name).__version__
        except Exception:
            pass
    return versions


def stamp() -> dict[str, Any]:
    """The provenance block on its own, for callers that assemble their own payload."""
    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **_script_fingerprint(),
        "gamebrains_commit": _platform_commit(),
        "libraries": _library_versions(),
    }


def write_summary(path: str | Path, payload: Mapping[str, Any], *,
                  raw_file: str | Path | None = None) -> Path:
    """Write a result file with a provenance block attached.

    `raw_file` records, inside the summary, which raw file the aggregate was computed from, so the
    two never drift apart in someone's memory.
    """
    path = Path(path)
    out: dict[str, Any] = {"provenance": stamp()}
    if raw_file is not None:
        out["provenance"]["raw_data"] = Path(raw_file).name
    out.update(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return path


def write_raw(path: str | Path, rows: Iterable[Mapping[str, Any]], *, append: bool = False) -> Path:
    """Write per-unit observations as JSONL, one object per line.

    JSONL rather than JSON so a sweep can append each unit as it completes. An interrupted run then
    leaves a usable partial record instead of nothing, which is the failure mode that lost the
    epsilon-binning result.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a" if append else "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    return path
