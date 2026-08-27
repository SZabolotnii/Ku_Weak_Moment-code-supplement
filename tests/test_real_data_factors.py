"""Protocol guards for the ordered Fama--French application."""

from __future__ import annotations

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def load_module(name: str, path: Path):
    spec = spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


fetch = load_module("real_data_factors_fetch", ROOT / "experiments/real_data_factors/fetch_data.py")
run = load_module("real_data_factors_run", ROOT / "experiments/real_data_factors/run.py")


def test_french_table_parser_stops_before_second_table():
    text = """metadata\n,Mkt-RF,SMB,HML,RF\n20200102,1,2,3,0.01\n20200103,4,5,6,0.01\n\nAnnual Factors\n,foo\n2020,1\n"""
    frame = fetch.parse_daily_table(text, ",Mkt-RF")

    assert list(frame.columns) == ["date", "Mkt-RF", "SMB", "HML", "RF"]
    assert frame.date.dt.strftime("%Y%m%d").tolist() == ["20200102", "20200103"]


def test_expanding_splits_are_time_ordered_and_score_each_test_year_once():
    dates = pd.date_range("2016-01-01", "2024-12-31", freq="B")
    splits = run.expanding_year_splits(dates, initial_train_years=5)

    test_years = []
    for train_index, test_index, test_year in splits:
        assert dates[train_index].max() < dates[test_index].min()
        assert set(dates[test_index].year) == {test_year}
        test_years.append(test_year)

    assert test_years == [2021, 2022, 2023, 2024]


def test_gate_uses_predeclared_primary_and_solver_success():
    outcome = run.decide_gate(
        primary="wpmm3_gaussian",
        mae={"wpmm3_gaussian": 1.02, "wpmm1_gaussian": 0.90, "huber": 1.0},
        success={"wpmm3_gaussian": 0.97, "wpmm1_gaussian": 1.0, "huber": 1.0},
        baseline_names=["huber"],
        max_ratio=1.10,
        min_success=0.99,
    )

    assert outcome[0] == "KILL_CONVERGENCE"
