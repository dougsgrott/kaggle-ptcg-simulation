"""Deck database (issue #04): normalized deck.csv files + provenance manifest
under data/decks/.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import paths
from .submission.preflight import check_deck_legal

DECKS_DIR = paths.REPO_ROOT / "data" / "decks"
MANIFEST_PATH = DECKS_DIR / "manifest.json"


@dataclass
class DeckRecord:
    slug: str
    archetype: str
    cards: list[int]
    source_notebook: str
    source_author: str
    notes: str = ""
    field_weight: float | None = None  # fraction of ladder field, if known (docs/ROADMAP.md meta snapshot)
    date_retrieved: str = "2026-07-20"


def deck_csv_path(slug: str) -> Path:
    return DECKS_DIR / f"{slug}.csv"


def write_deck(record: DeckRecord) -> None:
    if len(record.cards) != 60:
        raise ValueError(f"{record.slug}: {len(record.cards)} cards, expected 60")
    check = check_deck_legal(record.cards)
    if not check.ok:
        raise ValueError(f"{record.slug}: engine rejected this deck -- {check.detail}")

    DECKS_DIR.mkdir(parents=True, exist_ok=True)
    deck_csv_path(record.slug).write_text("\n".join(str(c) for c in record.cards) + "\n")

    manifest = _read_manifest()
    manifest = [m for m in manifest if m["slug"] != record.slug]
    manifest.append({k: v for k, v in asdict(record).items() if k != "cards"})
    manifest.sort(key=lambda m: m["slug"])
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n")


def _read_manifest() -> list[dict]:
    if not MANIFEST_PATH.exists():
        return []
    return json.loads(MANIFEST_PATH.read_text())


def load_all() -> list[DeckRecord]:
    records = []
    for entry in _read_manifest():
        cards = [int(line) for line in deck_csv_path(entry["slug"]).read_text().split("\n") if line.strip()]
        records.append(DeckRecord(cards=cards, **entry))
    return records


def load_one(slug: str) -> DeckRecord:
    for r in load_all():
        if r.slug == slug:
            return r
    raise KeyError(slug)
