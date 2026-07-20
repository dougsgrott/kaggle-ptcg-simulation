"""Assembles a `main.py` + `deck.csv` + `cg/` tarball in the exact shape Kaggle
expects: all three at the top level of the archive (see docs/engine-notes.md
and docs/issues/02-submission-pipeline.md for why each one is needed).

Only the Linux `libcg.so` build is bundled -- Kaggle's runtime is Linux
(see the Docker image linked from the competition FAQ) -- to keep the
tarball small given the submission size limit is an unresolved unknown
(see docs/engine-notes.md).
"""

from __future__ import annotations

import shutil
import tarfile
import tempfile
from pathlib import Path

from .. import paths

AGENT_BUNDLE_DIR = Path(__file__).resolve().parent / "agent_bundle"

# What actually gets shipped from cg/: the ctypes/dataclass wrapper plus the
# one compiled binary Kaggle's runtime needs. Deliberately excludes
# libcg-arm64.so / libcg.dylib / cg.dll.
CG_FILES = ["__init__.py", "api.py", "game.py", "sim.py", "utils.py", "libcg.so"]


def build_submission(
    out_path: Path | str,
    main_py: Path | str = AGENT_BUNDLE_DIR / "main.py",
    deck_csv: Path | str = AGENT_BUNDLE_DIR / "deck.csv",
    cg_source_dir: Path | str | None = None,
) -> Path:
    main_py = Path(main_py)
    deck_csv = Path(deck_csv)
    cg_source_dir = Path(cg_source_dir) if cg_source_dir else paths.sample_submission_dir() / "cg"
    out_path = Path(out_path)

    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        shutil.copy(main_py, stage / "main.py")
        shutil.copy(deck_csv, stage / "deck.csv")
        cg_stage = stage / "cg"
        cg_stage.mkdir()
        for name in CG_FILES:
            src = cg_source_dir / name
            if not src.exists():
                raise FileNotFoundError(f"missing expected cg engine file: {src}")
            shutil.copy(src, cg_stage / name)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(out_path, "w:gz") as tar:
            tar.add(stage / "main.py", arcname="main.py")
            tar.add(stage / "deck.csv", arcname="deck.csv")
            tar.add(cg_stage, arcname="cg")

    return out_path
