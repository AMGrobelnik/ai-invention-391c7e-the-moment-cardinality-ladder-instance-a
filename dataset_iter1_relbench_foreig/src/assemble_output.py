#!/usr/bin/env python3
"""Assemble FK cardinality results from temp JSON files into final data_out.json.

Reads per-dataset JSON files from temp/datasets/, merges them, formats into
the schema-compliant grouped format, and writes data_out.json.
"""

import json
import sys
from collections import OrderedDict
from pathlib import Path

from loguru import logger

LOG_DIR = Path(__file__).parent / "logs"
LOG_DIR.mkdir(exist_ok=True)
logger.remove()
logger.add(sys.stdout, level="INFO", format="{time:HH:mm:ss}|{level:<7}|{message}")
logger.add(str(LOG_DIR / "assemble.log"), rotation="30 MB", level="DEBUG")

WORK_DIR = Path(__file__).parent
TEMP_DIR = WORK_DIR / "temp" / "datasets"
OUTPUT_PATH = WORK_DIR / "data_out.json"


def format_output_row(stats: dict) -> dict:
    """Format one FK join stats dict into the schema-compliant format."""
    ds = stats["dataset"]
    child = stats["child_table"]
    parent = stats["parent_table"]
    fk = stats["fk_column"]

    return {
        "input": f"{ds}/{child}.{fk} -> {parent}",
        "output": json.dumps(stats, default=str),
        "metadata_fold": "full",
        "metadata_dataset": ds,
        "metadata_child_table": child,
        "metadata_parent_table": parent,
        "metadata_fk_column": fk,
    }


def group_by_dataset(rows: list[dict]) -> dict:
    """Group output rows by dataset into schema-compliant format."""
    grouped: OrderedDict[str, list] = OrderedDict()
    for row in rows:
        ds = row["metadata_dataset"]
        if ds not in grouped:
            grouped[ds] = []
        grouped[ds].append(row)

    return {
        "metadata": {
            "description": "RelBench Foreign-Key Join Cardinality Distribution Dataset",
            "source": "RelBench v2.1.1 (relbench.stanford.edu)",
            "extraction_date": "2026-03-08",
            "statistics_per_join": [
                "min", "max", "mean", "median", "std", "skewness", "kurtosis",
                "cv", "max_min_ratio", "p1", "p5", "p25", "p75", "p95", "p99",
                "frac_K_lt_30", "frac_K_30_50", "frac_K_50_150",
                "frac_K_150_300", "frac_K_gte_300", "spans_2_orders_of_magnitude"
            ],
        },
        "datasets": [
            {"dataset": ds_name, "examples": examples}
            for ds_name, examples in grouped.items()
        ]
    }


@logger.catch
def main():
    logger.info("Assembling output from temp dataset files")

    # Load all temp JSON files
    all_stats: list[dict] = []
    temp_files = sorted(TEMP_DIR.glob("*.json"))
    logger.info(f"Found {len(temp_files)} temp files: {[f.name for f in temp_files]}")

    for f in temp_files:
        try:
            data = json.loads(f.read_text())
            if data:
                all_stats.extend(data)
                logger.info(f"  {f.name}: {len(data)} FK joins")
        except Exception:
            logger.exception(f"  Failed to load {f.name}")

    logger.info(f"Total: {len(all_stats)} FK joins")

    if not all_stats:
        logger.error("No FK join data found!")
        sys.exit(1)

    # Format rows
    output_rows = [format_output_row(s) for s in all_stats]

    # Group by dataset
    output_grouped = group_by_dataset(output_rows)

    # Write output
    OUTPUT_PATH.write_text(json.dumps(output_grouped, indent=2, default=str))
    file_size = OUTPUT_PATH.stat().st_size
    logger.info(f"Wrote {len(output_rows)} rows across "
                f"{len(output_grouped['datasets'])} datasets to {OUTPUT_PATH} "
                f"({file_size/1024:.1f} KB)")

    # Summary
    datasets_in_output = set(r["metadata_dataset"] for r in output_rows)
    logger.info(f"Datasets: {sorted(datasets_in_output)}")

    spans_2oom = sum(1 for s in all_stats if s.get("spans_2_orders_of_magnitude"))
    logger.info(f"FK joins spanning 2+ orders of magnitude: "
                f"{spans_2oom}/{len(output_rows)}")

    # Validate: check for NaN values
    nan_count = 0
    for s in all_stats:
        for k, v in s.items():
            if isinstance(v, float) and (v != v):  # NaN check
                nan_count += 1
                logger.warning(f"  NaN in {s['dataset']}/{s['child_table']}.{s['fk_column']} -> {k}")
    if nan_count:
        logger.warning(f"Found {nan_count} NaN values!")
    else:
        logger.info("No NaN values found - all statistics valid")


if __name__ == "__main__":
    main()
