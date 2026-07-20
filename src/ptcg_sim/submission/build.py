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
    extra_package_dir: Path | str | None = None,
    extra_package_arcname: str | None = None,
) -> Path:
    """extra_package_dir, if given, is bundled as a subpackage (arcname
    extra_package_arcname) alongside cg/ -- every .py file in it except
    main.py (main.py itself goes to the tarball's top level separately, e.g.
    src/ptcg_sim/agent/main.py -> tarball's main.py, the rest of
    src/ptcg_sim/agent/ -> tarball's agent/, so main.py can
    `from agent.policy import ...`).
    """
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

        extra_stage = None
        if extra_package_dir is not None:
            extra_package_dir = Path(extra_package_dir)
            extra_stage = stage / extra_package_arcname
            extra_stage.mkdir()
            for src in extra_package_dir.glob("*.py"):
                if src.resolve() == main_py.resolve():
                    continue
                shutil.copy(src, extra_stage / src.name)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(out_path, "w:gz") as tar:
            tar.add(stage / "main.py", arcname="main.py")
            tar.add(stage / "deck.csv", arcname="deck.csv")
            tar.add(cg_stage, arcname="cg")
            if extra_stage is not None:
                tar.add(extra_stage, arcname=extra_package_arcname)

    return out_path
