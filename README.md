# MLOps Rolling Mean Signal Pipeline

A minimal MLOps-style batch job demonstrating **reproducibility**, **observability**, and **deployment readiness**.

---

## What it does

1. Loads OHLCV data from `data.csv`
2. Validates config (`seed`, `window`, `version`) from `config.yaml`
3. Sets `numpy.random.seed` for deterministic runs
4. Computes a rolling mean on the `close` column (window = 5 by default)
5. Generates a binary signal: `1` if `close > rolling_mean`, else `0`
   - The first `window - 1` rows (4 rows) produce NaN rolling mean values and are **excluded** from signal computation
6. Writes structured metrics to `metrics.json` and detailed logs to `run.log`

---

## Requirements

- Python 3.9+
- pip packages: `numpy`, `pandas`, `PyYAML`

---

## Local Run

```bash
# Install dependencies
pip install -r requirements.txt

# Run the pipeline
python run.py \
  --input    data.csv \
  --config   config.yaml \
  --output   metrics.json \
  --log-file run.log
```

Outputs:
- `metrics.json` — machine-readable result metrics
- `run.log` — detailed execution log

---

## Docker Build & Run

```bash
# Build the image
docker build -t mlops-task .

# Run the container (prints metrics JSON to stdout)
docker run --rm mlops-task
```

Exit code `0` = success, non-zero = failure.

---

## Configuration (`config.yaml`)

| Field     | Type   | Description                        |
|-----------|--------|------------------------------------|
| `seed`    | int    | NumPy random seed for reproducibility |
| `window`  | int    | Rolling mean window size           |
| `version` | string | Pipeline version tag               |

---

## Example `metrics.json` (success)

```json
{
  "version": "v1",
  "rows_processed": 9996,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 50,
  "seed": 42,
  "status": "success"
}
```

> **Note on `rows_processed`:** With `window=5`, the first 4 rows have no valid rolling mean and are excluded from signal computation, giving 9996 signal rows out of 10000 total rows.

## Example `metrics.json` (error)

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Required column 'close' not found. Available columns: ['open', 'high']",
  "latency_ms": 12
}
```

---

## Project Structure

```
.
├── run.py           # Main pipeline script
├── config.yaml      # Pipeline configuration
├── data.csv         # Input OHLCV dataset (10,000 rows)
├── requirements.txt # Python dependencies
├── Dockerfile       # Container definition
├── metrics.json     # Sample output from successful run
├── run.log          # Sample log from successful run
└── README.md        # This file
```

---

## Error Handling

The pipeline handles and logs:
- Missing input file or config file
- Empty file
- Invalid CSV format
- Missing required `close` column
- Invalid or missing config fields (`seed`, `window`, `version`)

In all error cases, `metrics.json` is still written with `"status": "error"` and a descriptive `"error_message"`.
