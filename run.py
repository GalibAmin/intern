#!/usr/bin/env python3
"""
MLOps Batch Job: Rolling Mean Signal Pipeline
Loads OHLCV data, computes rolling mean on close, generates binary signal, outputs metrics.
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def setup_logging(log_file: str) -> logging.Logger:
    """Configure logging to both file and stdout."""
    logger = logging.getLogger("mlops_pipeline")
    logger.setLevel(logging.DEBUG)
    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S"
    )

    # File handler
    fh = logging.FileHandler(log_file, mode="w")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    return logger


def write_metrics(output_path: str, payload: dict, logger: logging.Logger) -> None:
    """Write metrics JSON to disk."""
    try:
        with open(output_path, "w") as f:
            json.dump(payload, f, indent=2)
        logger.info(f"Metrics written to {output_path}")
    except Exception as e:
        logger.error(f"Failed to write metrics file: {e}")


def load_config(config_path: str, logger: logging.Logger) -> dict:
    """Load and validate YAML config. Raises ValueError on missing/invalid fields."""
    logger.info(f"Loading config from: {config_path}")

    if not Path(config_path).exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    if config is None or not isinstance(config, dict):
        raise ValueError("Config file is empty or not a valid YAML mapping.")

    required_fields = {"seed": int, "window": int, "version": str}
    for field, expected_type in required_fields.items():
        if field not in config:
            raise ValueError(f"Missing required config field: '{field}'")
        if not isinstance(config[field], expected_type):
            raise ValueError(
                f"Config field '{field}' must be {expected_type.__name__}, "
                f"got {type(config[field]).__name__}"
            )

    if config["window"] < 1:
        raise ValueError(f"Config 'window' must be >= 1, got {config['window']}")

    logger.info(
        f"Config validated — seed={config['seed']}, "
        f"window={config['window']}, version={config['version']}"
    )
    return config


def load_dataset(input_path: str, logger: logging.Logger) -> pd.DataFrame:
    """Load and validate the input CSV. Raises on any data issue."""
    logger.info(f"Loading dataset from: {input_path}")

    if not Path(input_path).exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    if Path(input_path).stat().st_size == 0:
        raise ValueError(f"Input file is empty: {input_path}")

    try:
        df = pd.read_csv(input_path)
    except Exception as e:
        raise ValueError(f"Failed to parse CSV: {e}")

    if df.empty:
        raise ValueError("Dataset has no rows after parsing.")

    if "close" not in df.columns:
        raise ValueError(
            f"Required column 'close' not found. "
            f"Available columns: {list(df.columns)}"
        )

    if df["close"].isnull().all():
        raise ValueError("Column 'close' contains only null values.")

    logger.info(f"Dataset loaded: {len(df)} rows, columns={list(df.columns)}")
    return df


def compute_rolling_mean(df: pd.DataFrame, window: int, logger: logging.Logger) -> pd.Series:
    """
    Compute rolling mean on 'close' using the given window.
    The first (window - 1) rows will be NaN — these rows are excluded from signal computation.
    """
    logger.info(f"Computing rolling mean with window={window}")
    rolling_mean = df["close"].rolling(window=window, min_periods=window).mean()
    valid_count = rolling_mean.notna().sum()
    logger.info(
        f"Rolling mean computed — {valid_count} valid rows "
        f"({window - 1} leading NaN rows excluded from signal)"
    )
    return rolling_mean


def compute_signal(close: pd.Series, rolling_mean: pd.Series, logger: logging.Logger) -> pd.Series:
    """
    Generate binary signal: 1 if close > rolling_mean, else 0.
    Rows where rolling_mean is NaN are excluded (signal left as NaN, then dropped).
    """
    logger.info("Generating binary signal (close > rolling_mean → 1, else 0)")
    valid_mask = rolling_mean.notna()
    signal = pd.Series(np.nan, index=close.index)
    signal[valid_mask] = (close[valid_mask] > rolling_mean[valid_mask]).astype(int)
    ones = int(signal.sum())
    zeros = int(valid_mask.sum()) - ones
    logger.info(f"Signal generated — 1s: {ones}, 0s: {zeros}")
    return signal


def parse_args():
    parser = argparse.ArgumentParser(description="MLOps Rolling Mean Signal Pipeline")
    parser.add_argument("--input",   required=True, help="Path to input CSV file")
    parser.add_argument("--config",  required=True, help="Path to YAML config file")
    parser.add_argument("--output",  required=True, help="Path to output metrics JSON file")
    parser.add_argument("--log-file", required=True, dest="log_file", help="Path to log file")
    return parser.parse_args()


def main():
    args = parse_args()
    start_time = time.time()

    logger = setup_logging(args.log_file)
    logger.info("=" * 60)
    logger.info("MLOps Pipeline — Job Start")
    logger.info(f"  input   : {args.input}")
    logger.info(f"  config  : {args.config}")
    logger.info(f"  output  : {args.output}")
    logger.info(f"  log-file: {args.log_file}")
    logger.info("=" * 60)

    version = "unknown"

    try:
        # ── 1. Load + validate config ────────────────────────────────────────
        config = load_config(args.config, logger)
        version = config["version"]
        seed    = config["seed"]
        window  = config["window"]

        # Set global random seed for reproducibility
        np.random.seed(seed)
        logger.info(f"Random seed set: numpy.random.seed({seed})")

        # ── 2. Load + validate dataset ───────────────────────────────────────
        df = load_dataset(args.input, logger)

        # ── 3. Rolling mean ──────────────────────────────────────────────────
        rolling_mean = compute_rolling_mean(df, window, logger)

        # ── 4. Signal ────────────────────────────────────────────────────────
        signal = compute_signal(df["close"], rolling_mean, logger)

        # Compute metrics only on rows with a valid signal
        valid_signal = signal.dropna()
        rows_processed = len(valid_signal)
        signal_rate    = float(round(valid_signal.mean(), 4))

        # ── 5. Metrics + timing ──────────────────────────────────────────────
        latency_ms = int(round((time.time() - start_time) * 1000))

        metrics = {
            "version":        version,
            "rows_processed": rows_processed,
            "metric":         "signal_rate",
            "value":          signal_rate,
            "latency_ms":     latency_ms,
            "seed":           seed,
            "status":         "success",
        }

        logger.info("── Metrics Summary ──────────────────────────────────")
        for k, v in metrics.items():
            logger.info(f"  {k}: {v}")
        logger.info("─────────────────────────────────────────────────────")

        write_metrics(args.output, metrics, logger)
        logger.info("Job completed successfully.")
        logger.info("=" * 60)

        # Print final metrics to stdout for Docker visibility
        print(json.dumps(metrics, indent=2))
        sys.exit(0)

    except Exception as exc:
        latency_ms = int(round((time.time() - start_time) * 1000))
        error_msg  = str(exc)
        logger.error(f"Pipeline failed: {error_msg}", exc_info=True)

        error_metrics = {
            "version":       version,
            "status":        "error",
            "error_message": error_msg,
            "latency_ms":    latency_ms,
        }
        write_metrics(args.output, error_metrics, logger)
        logger.info("Job ended with errors.")
        logger.info("=" * 60)

        print(json.dumps(error_metrics, indent=2))
        sys.exit(1)


if __name__ == "__main__":
    main()
