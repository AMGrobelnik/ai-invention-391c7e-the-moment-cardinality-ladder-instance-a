#!/usr/bin/env python3
"""Standardize RelBench FK cardinality data into exp_sel_data_out schema.

Reads per-dataset JSON files from temp/datasets/, converts each FK join into
one example row with input/output as strings, groups by dataset, and writes
full_data_out.json in the exp_sel_data_out.json schema format.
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
logger.add(str(LOG_DIR / "data.log"), rotation="30 MB", level="DEBUG")

WORK_DIR = Path(__file__).parent
TEMP_DIR = WORK_DIR / "temp" / "datasets"
OUTPUT_PATH = WORK_DIR / "full_data_out.json"


def build_input_string(stats: dict) -> str:
    """Build a descriptive input string for one FK join."""
    return (
        f"FK join: {stats['child_table']}.{stats['fk_column']} -> "
        f"{stats['parent_table']} in {stats['dataset']}. "
        f"Child table has {stats['total_children']} rows referencing "
        f"{stats['num_parents_with_children']} distinct parents "
        f"(of {stats['num_parents_total']} total). "
        f"Compute the cardinality distribution statistics."
    )


def build_output_string(stats: dict) -> str:
    """Build a JSON-encoded output string with all cardinality statistics."""
    output_fields = {
        "min": stats["min"],
        "max": stats["max"],
        "mean": stats["mean"],
        "median": stats["median"],
        "std": stats["std"],
        "skewness": stats["skewness"],
        "kurtosis": stats["kurtosis"],
        "cv": stats["cv"],
        "max_min_ratio": stats["max_min_ratio"],
        "p1": stats["p1"],
        "p5": stats["p5"],
        "p25": stats["p25"],
        "p75": stats["p75"],
        "p95": stats["p95"],
        "p99": stats["p99"],
        "frac_K_lt_30": stats["frac_K_lt_30"],
        "frac_K_30_50": stats["frac_K_30_50"],
        "frac_K_50_150": stats["frac_K_50_150"],
        "frac_K_150_300": stats["frac_K_150_300"],
        "frac_K_gte_300": stats["frac_K_gte_300"],
        "spans_2_orders_of_magnitude": stats["spans_2_orders_of_magnitude"],
        "num_parents_with_children": stats["num_parents_with_children"],
        "num_parents_without_children": stats["num_parents_without_children"],
        "num_parents_total": stats["num_parents_total"],
        "total_children": stats["total_children"],
    }
    return json.dumps(output_fields)


def convert_to_example(stats: dict, row_index: int) -> dict:
    """Convert one FK join stats dict into a schema-compliant example."""
    return {
        "input": build_input_string(stats),
        "output": build_output_string(stats),
        "metadata_fold": 0,
        "metadata_dataset": stats["dataset"],
        "metadata_child_table": stats["child_table"],
        "metadata_parent_table": stats["parent_table"],
        "metadata_fk_column": stats["fk_column"],
        "metadata_pk_column": stats["pk_column"],
        "metadata_row_index": row_index,
        "metadata_task_type": "cardinality_distribution",
        "metadata_spans_2oom": stats["spans_2_orders_of_magnitude"],
    }


@logger.catch
def main():
    logger.info("=" * 60)
    logger.info("Standardizing FK cardinality data to exp_sel_data_out schema")
    logger.info("=" * 60)

    # Load all temp files
    temp_files = sorted(TEMP_DIR.glob("*.json"))
    logger.info(f"Found {len(temp_files)} dataset files: {[f.name for f in temp_files]}")

    # Group by dataset
    grouped: OrderedDict[str, list] = OrderedDict()
    row_index = 0

    for f in temp_files:
        try:
            raw_stats = json.loads(f.read_text())
            if not raw_stats:
                logger.warning(f"  {f.name}: empty, skipping")
                continue

            ds_name = raw_stats[0]["dataset"]
            examples = []
            for stats in raw_stats:
                example = convert_to_example(stats, row_index)
                examples.append(example)
                row_index += 1

            grouped[ds_name] = examples
            logger.info(f"  {f.name}: {len(examples)} examples from {ds_name}")

        except Exception:
            logger.exception(f"  Failed to process {f.name}")

    # Build output structure
    output = {
        "metadata": {
            "description": "RelBench Foreign-Key Join Cardinality Distribution Dataset",
            "source": "RelBench v2.1.1 (relbench.stanford.edu)",
            "extraction_date": "2026-03-08",
            "total_examples": row_index,
            "total_datasets": len(grouped),
            "domains": {
                "rel-f1": "Formula 1 motorsport",
                "rel-event": "Event/social recommendations",
                "rel-trial": "Clinical trials",
                "rel-stack": "Stack Exchange Q&A",
                "rel-salt": "Enterprise resource planning",
            },
            "statistics_computed": [
                "min", "max", "mean", "median", "std", "skewness", "kurtosis",
                "cv", "max_min_ratio", "p1", "p5", "p25", "p75", "p95", "p99",
                "frac_K_lt_30", "frac_K_30_50", "frac_K_50_150",
                "frac_K_150_300", "frac_K_gte_300", "spans_2_orders_of_magnitude",
            ],
        },
        "datasets": [
            {"dataset": ds_name, "examples": examples}
            for ds_name, examples in grouped.items()
        ],
    }

    # Write output
    OUTPUT_PATH.write_text(json.dumps(output, indent=2, default=str))
    file_size = OUTPUT_PATH.stat().st_size
    logger.info(f"Wrote {row_index} examples across {len(grouped)} datasets "
                f"to {OUTPUT_PATH} ({file_size / 1024:.1f} KB)")

    # Summary
    for ds in output["datasets"]:
        spans = sum(1 for e in ds["examples"]
                    if e.get("metadata_spans_2oom"))
        logger.info(f"  {ds['dataset']}: {len(ds['examples'])} examples, "
                    f"{spans} spanning 2+ orders of magnitude")


if __name__ == "__main__":
    main()
