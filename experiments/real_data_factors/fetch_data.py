"""Download and freeze the official Kenneth French daily factor application."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from io import StringIO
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
    from io import BytesIO

    with ZipFile(BytesIO(payload)) as archive:
        csv_names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if len(csv_names) != 1:
            raise ValueError("expected exactly one CSV file in source archive")
        return archive.read(csv_names[0]).decode("cp1252")


def main(output_dir: Path) -> None:
    config_path = Path(__file__).with_name("config.yaml")
    config = yaml.safe_load(config_path.read_text())
    factor_zip, factor_source = download_archive(config["source_urls"]["factors"])
    industry_zip, industry_source = download_archive(config["source_urls"]["industries"])

    factors = parse_daily_table(csv_text_from_zip(factor_zip), ",Mkt-RF")
    industries = parse_daily_table(csv_text_from_zip(industry_zip), ",Agric")
    industry = config["industry"]
    required_factor_columns = ["date", *config["factors"], "RF"]
    if industry not in industries.columns:
        raise ValueError(f"industry {industry!r} not found")

    merged = factors[required_factor_columns].merge(
        industries[["date", industry]], on="date", how="inner", validate="one_to_one"
    )
    start = pd.Timestamp(config["start_date"])
    end = pd.Timestamp(config["end_date"])
    merged = merged[(merged.date >= start) & (merged.date <= end)].copy()
    numeric_columns = [*config["factors"], "RF", industry]
    merged = merged[(merged[numeric_columns] > -99.0).all(axis=1)]
    merged["industry_excess"] = merged[industry] - merged["RF"]
    merged = merged[["date", "industry_excess", *config["factors"]]].sort_values("date")
    if merged.empty or not merged.date.is_monotonic_increasing:
        raise ValueError("filtered factor dataset is empty or unordered")

    output_dir.mkdir(parents=True, exist_ok=True)
    data_path = output_dir / config["data_file"]
    merged.to_csv(data_path, index=False, date_format="%Y-%m-%d")
    provenance = {
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "factor_archive": factor_source,
        "industry_archive": industry_source,
        "data_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "n_observations": int(len(merged)),
        "first_date": merged.date.min().date().isoformat(),
        "last_date": merged.date.max().date().isoformat(),
        "units": "daily percent returns",
        "construction": f"{industry} value-weighted return minus RF on matched dates",
    }
    (output_dir / config["source_file"]).write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n"
    )
    print(f"wrote {len(merged)} ordered observations to {data_path}")


if __name__ == "__main__":
    main(Path(__file__).parent)
