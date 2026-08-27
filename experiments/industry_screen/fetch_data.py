"""Download and freeze the whole 49-portfolio Fama--French universe.

Differs from ``real_data_factors/fetch_data.py`` in one respect only: every
industry column is kept, not just the one the manuscript reports. The archives
are the same two files, and the parser is deliberately the same code path, so a
column extracted here and a column extracted there cannot disagree.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from io import BytesIO, StringIO
import json
from pathlib import Path
import re
from urllib.request import Request, urlopen
from zipfile import ZipFile

import pandas as pd
import yaml


def parse_daily_table(text: str, header_prefix: str) -> pd.DataFrame:
    """Parse the first eight-digit-date table beginning with ``header_prefix``."""
    lines = text.splitlines()
    try:
        header_index = next(
            index for index, line in enumerate(lines) if line.strip().startswith(header_prefix)
        )
    except StopIteration as exc:
        raise ValueError(f"daily table header {header_prefix!r} not found") from exc
    rows = [lines[header_index].strip()]
    for line in lines[header_index + 1 :]:
        if not re.match(r"^\s*\d{8}\s*,", line):
            break
        rows.append(line.strip())
    if len(rows) < 2:
        raise ValueError("daily table contains no observations")
    frame = pd.read_csv(StringIO("\n".join(rows)))
    frame.columns = ["date", *[str(column).strip() for column in frame.columns[1:]]]
    frame["date"] = pd.to_datetime(frame["date"].astype(str), format="%Y%m%d")
    return frame


def download_archive(url: str) -> tuple[bytes, dict[str, str | int | None]]:
    request = Request(url, headers={"User-Agent": "Ku-Weak-Moment/1.0 research replication"})
    with urlopen(request, timeout=120) as response:
        payload = response.read()
        headers = response.headers
    return payload, {
        "url": url,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "bytes": len(payload),
        "last_modified": headers.get("Last-Modified"),
        "etag": headers.get("ETag"),
    }


def csv_text_from_zip(payload: bytes) -> str:
    with ZipFile(BytesIO(payload)) as archive:
        csv_names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if len(csv_names) != 1:
            raise ValueError("expected exactly one CSV file in source archive")
        return archive.read(csv_names[0]).decode("cp1252")


def main(output_dir: Path) -> None:
    config = yaml.safe_load(Path(__file__).with_name("config.yaml").read_text())
    factor_zip, factor_source = download_archive(config["source_urls"]["factors"])
    industry_zip, industry_source = download_archive(config["source_urls"]["industries"])

    factors = parse_daily_table(csv_text_from_zip(factor_zip), ",Mkt-RF")
    industries = parse_daily_table(csv_text_from_zip(industry_zip), ",Agric")
    industry_names = [column for column in industries.columns if column != "date"]
    if config["published_industry"] not in industry_names:
        raise ValueError(f"industry {config['published_industry']!r} not found")

    merged = factors[["date", *config["factors"], "RF"]].merge(
        industries, on="date", how="inner", validate="one_to_one"
    )
    start = pd.Timestamp(config["start_date"])
    end = pd.Timestamp(config["end_date"])
    merged = merged[(merged.date >= start) & (merged.date <= end)].copy()
    merged = merged[(merged[[*config["factors"], "RF"]] > -99.0).all(axis=1)]

    # Excess returns, one column per industry. A -99.99 entry marks a month with
    # no constituents; it is left as NaN so that a portfolio with gaps drops
    # those dates rather than the whole universe losing them.
    excess = pd.DataFrame({"date": merged.date})
    for name in industry_names:
        column = merged[name].astype(float)
        excess[name] = (column - merged["RF"]).where(column > -99.0)
    frame = merged[["date", *config["factors"]]].merge(excess, on="date", validate="one_to_one")
    frame = frame.sort_values("date").reset_index(drop=True)
    if frame.empty or not frame.date.is_monotonic_increasing:
        raise ValueError("filtered universe is empty or unordered")

    output_dir.mkdir(parents=True, exist_ok=True)
    data_path = output_dir / config["data_file"]
    frame.to_csv(data_path, index=False, date_format="%Y-%m-%d")
    provenance = {
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "factor_archive": factor_source,
        "industry_archive": industry_source,
        "data_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "n_observations": int(len(frame)),
        "n_industries": len(industry_names),
        "industries": industry_names,
        "first_date": frame.date.min().date().isoformat(),
        "last_date": frame.date.max().date().isoformat(),
        "units": "daily percent returns",
        "construction": "each industry value-weighted return minus RF on matched dates",
    }
    (output_dir / config["source_file"]).write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n"
    )
    print(f"wrote {len(frame)} dates x {len(industry_names)} industries to {data_path}")


if __name__ == "__main__":
    main(Path(__file__).parent)
