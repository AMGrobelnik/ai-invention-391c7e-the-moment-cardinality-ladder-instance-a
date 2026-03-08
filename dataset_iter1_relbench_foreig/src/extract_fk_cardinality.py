#!/usr/bin/env python3
"""Extract FK join cardinality distributions from RelBench databases.

For each foreign-key relationship in each RelBench database, compute detailed
cardinality distribution statistics (min/max/mean/median/std/skew/kurtosis/
percentiles), moment-cardinality ladder bucket fractions, and order-of-magnitude
spread flags.

Uses subprocess isolation so each dataset's memory is fully freed after processing.
"""

import gc
import json
import math
import multiprocessing as mp
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import psutil
from loguru import logger

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
LOG_DIR = Path(__file__).parent / "logs"
LOG_DIR.mkdir(exist_ok=True)
logger.remove()
logger.add(sys.stdout, level="INFO", format="{time:HH:mm:ss}|{level:<7}|{message}")
logger.add(str(LOG_DIR / "run.log"), rotation="30 MB", level="DEBUG")

# ---------------------------------------------------------------------------
# Hardware detection (container-safe)
# ---------------------------------------------------------------------------

def _detect_cpus() -> int:
    try:
        parts = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if parts[0] != "max":
            return math.ceil(int(parts[0]) / int(parts[1]))
    except (FileNotFoundError, ValueError):
        pass
    try:
        q = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
        p = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
        if q > 0:
            return math.ceil(q / p)
    except (FileNotFoundError, ValueError):
        pass
    try:
        return len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        pass
    return os.cpu_count() or 1


def _container_ram_gb() -> float | None:
    for p in ["/sys/fs/cgroup/memory.max",
              "/sys/fs/cgroup/memory/memory.limit_in_bytes"]:
        try:
            v = Path(p).read_text().strip()
            if v != "max" and int(v) < 1_000_000_000_000:
                return int(v) / 1e9
        except (FileNotFoundError, ValueError):
            pass
    return None


NUM_CPUS = _detect_cpus()
TOTAL_RAM_GB = _container_ram_gb() or psutil.virtual_memory().total / 1e9

# Set memory limit: 80% of container RAM
RAM_BUDGET_BYTES = int(TOTAL_RAM_GB * 0.80 * 1e9)
_avail = psutil.virtual_memory().available
assert RAM_BUDGET_BYTES < _avail, (
    f"Budget {RAM_BUDGET_BYTES/1e9:.1f}GB > available {_avail/1e9:.1f}GB"
)
resource.setrlimit(resource.RLIMIT_AS,
                   (RAM_BUDGET_BYTES * 3, RAM_BUDGET_BYTES * 3))

logger.info(f"Hardware: {NUM_CPUS} CPUs, {TOTAL_RAM_GB:.1f} GB RAM, "
            f"budget {RAM_BUDGET_BYTES/1e9:.1f} GB")

# ---------------------------------------------------------------------------
# Output paths
# ---------------------------------------------------------------------------
WORK_DIR = Path(__file__).parent
OUTPUT_PATH = WORK_DIR / "data_out.json"
TEMP_DIR = WORK_DIR / "temp" / "datasets"
TEMP_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Datasets to process, ordered small→large
# ---------------------------------------------------------------------------
DATASET_NAMES = [
    "rel-f1",          # ~74K entities, smallest
    "rel-event",       # moderate
    "rel-trial",       # moderate
    "rel-stack",       # ~5.3M rows
    "rel-amazon",      # ~24M rows - large
    "rel-avito",       # large
    "rel-hm",          # ~41M entities - largest
    "rel-salt",
    "rel-ratebeer",
    "rel-arxiv",
    "dbinfer-diginetica",
    "dbinfer-retailrocket",
    "dbinfer-avs",
    "dbinfer-seznam",
]

MAX_DATASETS = int(os.environ.get("MAX_DATASETS", "14"))
MIN_DATASETS = 3
# Max time per dataset (seconds) — skip if exceeded
MAX_TIME_PER_DATASET = int(os.environ.get("MAX_TIME_PER_DATASET", "600"))


def get_memory_usage_gb() -> float:
    for p in ["/sys/fs/cgroup/memory.current",
              "/sys/fs/cgroup/memory/memory.usage_in_bytes"]:
        try:
            return int(Path(p).read_text().strip()) / 1e9
        except (FileNotFoundError, ValueError):
            pass
    return psutil.Process().memory_info().rss / 1e9


def _process_single_dataset(args: tuple) -> str:
    """Process one dataset in a subprocess. Returns path to temp JSON file.

    This function runs in a child process so all memory is freed on return.
    """
    dataset_name, temp_dir = args
    import numpy as np
    import pandas as pd
    from scipy import stats as scipy_stats

    results = []
    t0 = time.time()

    try:
        from relbench.datasets import get_dataset
        dataset = get_dataset(dataset_name, download=True)
        t_download = time.time() - t0
        print(f"  [{dataset_name}] Downloaded in {t_download:.1f}s", flush=True)

        db = dataset.get_db()
        t_db = time.time() - t0
        print(f"  [{dataset_name}] Got DB in {t_db:.1f}s", flush=True)

        table_dict = db.table_dict
        print(f"  [{dataset_name}] Tables: {list(table_dict.keys())}", flush=True)

        # Build pkey map
        pkey_map = {}
        for tname, table in table_dict.items():
            pkey_map[tname] = table.pkey_col
            n_rows = len(table.df)
            print(f"    [{dataset_name}] {tname}: {n_rows:,} rows, "
                  f"pkey={table.pkey_col}, "
                  f"fkeys={table.fkey_col_to_pkey_table}", flush=True)

        # Extract FK stats
        fk_count = 0
        for child_name, child_table in table_dict.items():
            fk_mappings = child_table.fkey_col_to_pkey_table
            if not fk_mappings:
                continue

            for fk_col, parent_name in fk_mappings.items():
                fk_count += 1

                parent_table = table_dict.get(parent_name)
                parent_df = parent_table.df if parent_table is not None else None
                pk_col = pkey_map.get(parent_name)

                try:
                    child_df = child_table.df
                    fk_series = child_df[fk_col].dropna()
                    cardinality = fk_series.groupby(fk_series).size()

                    if len(cardinality) == 0:
                        continue

                    card_arr = cardinality.values.astype(np.float64)

                    c_min = int(cardinality.min())
                    c_max = int(cardinality.max())
                    c_mean = float(cardinality.mean())
                    c_median = float(np.median(card_arr))
                    c_std = float(np.std(card_arr, ddof=1)) if len(card_arr) > 1 else 0.0

                    if len(card_arr) > 2:
                        c_skewness = float(scipy_stats.skew(card_arr, bias=False))
                        c_kurtosis = float(scipy_stats.kurtosis(card_arr, bias=False))
                    else:
                        c_skewness = 0.0
                        c_kurtosis = 0.0

                    c_cv = float(c_std / c_mean) if c_mean > 0 else 0.0
                    max_min_ratio = float(c_max / max(c_min, 1))

                    percentiles = np.percentile(card_arr, [1, 5, 25, 75, 95, 99])

                    frac_lt_30 = float((card_arr < 30).mean())
                    frac_30_50 = float(((card_arr >= 30) & (card_arr < 50)).mean())
                    frac_50_150 = float(((card_arr >= 50) & (card_arr < 150)).mean())
                    frac_150_300 = float(((card_arr >= 150) & (card_arr < 300)).mean())
                    frac_gte_300 = float((card_arr >= 300).mean())

                    # Parent counts
                    num_parents_with_children = int(len(cardinality))
                    total_children = int(cardinality.sum())
                    num_parents_total = num_parents_with_children
                    num_parents_without_children = 0

                    if parent_df is not None and pk_col is not None:
                        try:
                            parent_pkeys = set(parent_df[pk_col].dropna())
                            child_fkeys = set(fk_series)
                            orphan_parents = parent_pkeys - child_fkeys
                            num_parents_total = len(parent_pkeys)
                            num_parents_without_children = len(orphan_parents)
                        except Exception:
                            pass

                    stats = {
                        "dataset": dataset_name,
                        "child_table": child_name,
                        "parent_table": parent_name,
                        "fk_column": fk_col,
                        "pk_column": pk_col or "unknown",
                        "num_parents_with_children": num_parents_with_children,
                        "num_parents_without_children": num_parents_without_children,
                        "num_parents_total": num_parents_total,
                        "total_children": total_children,
                        "min": c_min,
                        "max": c_max,
                        "mean": round(c_mean, 4),
                        "median": round(c_median, 4),
                        "std": round(c_std, 4),
                        "skewness": round(c_skewness, 4),
                        "kurtosis": round(c_kurtosis, 4),
                        "cv": round(c_cv, 4),
                        "max_min_ratio": round(max_min_ratio, 4),
                        "p1": round(float(percentiles[0]), 4),
                        "p5": round(float(percentiles[1]), 4),
                        "p25": round(float(percentiles[2]), 4),
                        "p75": round(float(percentiles[3]), 4),
                        "p95": round(float(percentiles[4]), 4),
                        "p99": round(float(percentiles[5]), 4),
                        "frac_K_lt_30": round(frac_lt_30, 6),
                        "frac_K_30_50": round(frac_30_50, 6),
                        "frac_K_50_150": round(frac_50_150, 6),
                        "frac_K_150_300": round(frac_150_300, 6),
                        "frac_K_gte_300": round(frac_gte_300, 6),
                        "spans_2_orders_of_magnitude": bool(max_min_ratio >= 100),
                    }
                    results.append(stats)
                    print(f"    [{dataset_name}] FK #{fk_count}: "
                          f"{child_name}.{fk_col} -> {parent_name} "
                          f"[{c_min}, {c_max}] mean={c_mean:.1f} "
                          f"spans_2oom={stats['spans_2_orders_of_magnitude']}",
                          flush=True)

                except Exception as e:
                    print(f"    [{dataset_name}] FK #{fk_count} "
                          f"{child_name}.{fk_col} ERROR: {e}", flush=True)

        t_total = time.time() - t0
        print(f"  [{dataset_name}] Done: {len(results)} FK joins in "
              f"{t_total:.1f}s", flush=True)

    except Exception as e:
        print(f"  [{dataset_name}] FAILED: {e}", flush=True)

    # Write results to temp file
    out_path = os.path.join(temp_dir, f"{dataset_name.replace('-', '_')}.json")
    Path(out_path).write_text(json.dumps(results, indent=2, default=str))
    return out_path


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
    from collections import OrderedDict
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
    logger.info("=" * 60)
    logger.info("RelBench FK Join Cardinality Distribution Extraction")
    logger.info("=" * 60)

    dataset_list = DATASET_NAMES[:MAX_DATASETS]
    logger.info(f"Will attempt {len(dataset_list)} datasets: {dataset_list}")

    all_results: list[dict] = []
    datasets_processed = 0

    # Process each dataset sequentially in a subprocess
    # This ensures full memory cleanup after each dataset
    for i, ds_name in enumerate(dataset_list):
        logger.info(f"\n{'='*40}")
        logger.info(f"Dataset {i+1}/{len(dataset_list)}: {ds_name}")
        mem = get_memory_usage_gb()
        logger.info(f"Memory usage: {mem:.2f} GB / {TOTAL_RAM_GB:.1f} GB")

        t0 = time.time()
        temp_path = str(TEMP_DIR)

        # Run in subprocess with timeout
        try:
            with mp.Pool(1) as pool:
                result = pool.apply_async(
                    _process_single_dataset,
                    ((ds_name, temp_path),)
                )
                out_path = result.get(timeout=MAX_TIME_PER_DATASET)

            # Load results from temp file
            if out_path and Path(out_path).exists():
                ds_results = json.loads(Path(out_path).read_text())
                if ds_results:
                    all_results.extend(ds_results)
                    datasets_processed += 1
                    elapsed = time.time() - t0
                    logger.info(f"  Added {len(ds_results)} FK joins from "
                                f"{ds_name} in {elapsed:.1f}s "
                                f"(total: {len(all_results)})")
                else:
                    logger.warning(f"  No FK joins found in {ds_name}")

        except mp.TimeoutError:
            logger.warning(f"  {ds_name} timed out after {MAX_TIME_PER_DATASET}s")
        except Exception:
            logger.exception(f"  Failed to process {ds_name}")

        gc.collect()

    logger.info(f"\n{'='*60}")
    logger.info(f"Total: {len(all_results)} FK joins from "
                f"{datasets_processed} datasets")

    if datasets_processed < MIN_DATASETS:
        logger.warning(f"Only {datasets_processed} datasets processed, "
                       f"need at least {MIN_DATASETS}")

    # Format output rows
    output_rows = [format_output_row(s) for s in all_results]

    # Group by dataset for schema compliance
    output_grouped = group_by_dataset(output_rows)

    # Write grouped output (schema-compliant)
    OUTPUT_PATH.write_text(json.dumps(output_grouped, indent=2, default=str))
    file_size = OUTPUT_PATH.stat().st_size
    logger.info(f"Wrote {len(output_rows)} rows across "
                f"{len(output_grouped['datasets'])} datasets to {OUTPUT_PATH} "
                f"({file_size/1024:.1f} KB)")

    # Summary statistics
    datasets_in_output = set(r["metadata_dataset"] for r in output_rows)
    logger.info(f"Datasets in output: {sorted(datasets_in_output)}")

    spans_2oom = sum(1 for s in all_results
                     if s["spans_2_orders_of_magnitude"])
    logger.info(f"FK joins spanning 2+ orders of magnitude: "
                f"{spans_2oom}/{len(output_rows)}")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
