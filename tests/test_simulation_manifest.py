"""Scientific provenance tests for experiment manifests."""

from __future__ import annotations

from pathlib import Path
from datetime import date
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ku_weak_moment.simulation import start_manifest


def test_manifest_records_canonical_config_and_input_hashes(tmp_path: Path):
    data = tmp_path / "data.csv"
    data.write_text("engel\n")

    manifest = start_manifest(
        "example",
        {"b": 2, "a": 1},
        str(Path(__file__).resolve().parents[1]),
        input_paths={"data": data},
    ).to_dict()

    assert manifest["schema_version"] == 2
    assert manifest["config_sha256"] == (
        "43258cff783fe7036d8a43033f830adfc60ec037382473548ac742b888292777"
    )
    assert manifest["input_sha256"] == {
        "data": "f2c015bb5953000f5996b7c73a5ed96815805b7886cdc8c13ec582293e1ecdd7"
    }
    assert isinstance(manifest["git_dirty"], bool)


def test_manifest_normalizes_yaml_dates_to_iso_strings():
    manifest = start_manifest(
        "dated",
        {"end_date": date(2026, 6, 30)},
        str(Path(__file__).resolve().parents[1]),
    ).to_dict()

    assert manifest["config"] == {"end_date": "2026-06-30"}
