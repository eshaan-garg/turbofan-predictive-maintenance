# Turbofan Predictive Maintenance Engine

Predicts Remaining Useful Life (RUL) for turbofan jet engines from NASA
C-MAPSS sensor telemetry (`FD001` subset: single operating condition, one
fault mode, 100 train / 100 test engine trajectories).

- `train.py` — trains the baseline XGBoost regressor and saves it to `models/`.
- `app.py` — Streamlit dashboard that loads the trained XGBoost model and
  explains a single engine's prediction with SHAP.
- `lstm_model.py` / `compare_models.py` — PyTorch LSTM baseline and
  side-by-side comparison against XGBoost (see below).
- `train_ddp.py` — Transformer trained on 1 or 2 GPUs with PyTorch
  DistributedDataParallel (see [Multi-GPU training](#multi-gpu-training)).
- `serving/` — inference server that groups requests into batches, plus its
  load test and profiler (see [Batched inference server](#batched-inference-server)).

## Setup

```bash
pip install -r requirements.txt
```

## Running the existing XGBoost pipeline

```bash
python train.py        # trains + saves models/xgboost_rul_model.pkl
streamlit run app.py    # interactive RUL dashboard for a selected engine
```

`train.py` fits on the full `CMaps/train_FD001.txt` set and reports RMSE/MAE/R²
on that same training data (it does not hold out a test split). Sensor
readings are turned into features by computing rolling mean/std over 5/10/20
-cycle windows per sensor, per engine, and flattening everything into one row
per (engine, cycle).

---

## LSTM baseline vs. XGBoost

`lstm_model.py` adds a PyTorch LSTM baseline trained on the same data and
target definition as XGBoost, so the two models can be compared fairly. See
the docstring at the top of `lstm_model.py` for the full rationale; the short
version:

- **Same source data, sensors, and target**: `CMaps/train_FD001.txt`, the
  same 7 near-constant sensors dropped, the same `RUL = max_cycle − cycle`
  target clipped at 125 cycles.
- **Different input shape, on purpose**: XGBoost consumes one flattened row
  per cycle (raw readings + rolling mean/std features). The LSTM instead
  consumes the trailing 30-cycle window of raw (standardized) sensor/op-setting
  readings as an actual sequence — same "look at the recent history" idea,
  just not collapsed into summary statistics first.
- **Two RMSE numbers, for both models, because the original `train.py` never
  holds out data**:
  - *In-sample*: scored on the same rows/windows used for training —
    comparable to the number `train.py` itself prints.
  - *Held-out*: scored on the official `CMaps/test_FD001.txt` set against the
    ground-truth `CMaps/RUL_FD001.txt` labels, using the standard C-MAPSS
    protocol (predict RUL from each test engine's last observed cycle). This
    is the genuine generalization number. `compare_models.py` computes this
    for XGBoost too (loading the already-saved model — `train.py` is not
    modified) so both models are judged on the same held-out engines.

### Architecture

A small 2-layer LSTM — deliberately not over-built for a ~20k-row dataset:

| | |
|---|---|
| Input | 30-cycle sliding window × 17 sensor/op-setting features (standardized) |
| LSTM  | 2 layers, hidden size 64, dropout 0.2 |
| Head  | Linear(64→32) → ReLU → Linear(32→1) |
| Params | 56,641 |
| Optimizer | Adam, lr=1e-3, batch size 256, 30 epochs |

### Results (this run, CPU, reproduced end-to-end)

| Metric | XGBoost | LSTM |
|---|---|---|
| In-sample RMSE | 9.87 cycles | 7.27 cycles |
| In-sample MAE | 7.15 cycles | 4.81 cycles |
| **Held-out RMSE (test_FD001)** | **18.60 cycles** | **19.43 cycles** |
| Held-out MAE (test_FD001) | 13.58 cycles | 14.86 cycles |
| Training time | 1.2 s | 112.3 s (CPU) |
| Inference latency | 2.35 ms/sample | 0.30 ms/sample |

**XGBoost generalizes slightly better here** (18.60 vs 19.43 RMSE on the
held-out test set), despite the LSTM fitting the training data more tightly
(lower in-sample RMSE — a sign it's using its extra capacity to fit training-
set idiosyncrasies rather than degradation signal that transfers to unseen
engines). This tracks with the data: XGBoost's rolling mean/std features
already hand it a compact, denoised summary of each engine's degradation
trend, which is a strong prior for a tree ensemble on ~20k rows across only
100 units. The LSTM has to learn that temporal structure itself from raw
sequences, which usually needs more data/tuning than FD001's single operating
condition and single fault mode provide. XGBoost also trains ~90x faster on
CPU; the LSTM has the faster *inference* latency per sample once trained.
Exact numbers will vary slightly run-to-run (weight init, no fixed torch seed)
but the ordering has been consistent.

Re-run `python compare_models.py` any time to regenerate this table from a
fresh evaluation — it writes `models/comparison_results.json`.

### Running it locally (CPU)

```bash
python lstm_model.py       # trains the LSTM, saves models/lstm_rul_model.pt + models/lstm_results.json
python compare_models.py   # loads both models, prints the side-by-side table + analysis
```

Takes ~2 minutes end-to-end on a modern laptop CPU. `lstm_model.py` caps
PyTorch's CPU thread count (`torch.set_num_threads`) — this tiny LSTM has many
small sequential per-timestep matmuls, and letting PyTorch default to
one-thread-per-core causes thread-launch overhead to dominate and makes
training pathologically slow (observed: what should take ~2 minutes hung for
20+ minutes without this).

### Running it on Google Colab (free GPU)

Open `lstm_model_colab.ipynb` in Colab. It runs the *same* `lstm_model.py`
unchanged (it already auto-selects `cuda` when available) — the notebook just
handles getting the GPU turned on and the code/data onto Colab's filesystem:

1. `Runtime → Change runtime type → T4 GPU`.
2. Either `git clone` your pushed repo, or zip the project locally
   (`train.py`, `lstm_model.py`, `compare_models.py`, `CMaps/`,
   `requirements.txt`) and upload it via the notebook's upload cell.
3. Run the cells top to bottom — installs `xgboost`/`joblib` (Colab already
   has torch/pandas/numpy/sklearn), verifies the GPU is visible, then runs
   `train.py`, `lstm_model.py`, and `compare_models.py` in sequence.

No path or code edits are required: both scripts resolve `CMaps/` and
`models/` relative to their own file location, so keeping the same folder
layout under `/content/` is all that's needed.

**Not verified from this environment:** the Colab notebook's cells mirror
exactly what was run and verified locally, but actually executing it on
Colab's GPU (confirming the free-tier GPU is available, the upload step
works, timing) requires you to run it there yourself — that's flagged
explicitly in the notebook too.

## Multi-GPU training

`train_ddp.py` trains a small Transformer on the same data, 30-cycle windows
and target as the LSTM. Each GPU runs its own process with a full copy of the
model and its own share of the data. PyTorch averages the gradients across
GPUs (over NCCL) after every backward pass, so the copies stay identical.

Training speed on Kaggle, 2x Tesla T4, from `models/ddp_results.json`:

| Setup | 1 GPU | 2 GPUs | Speedup | Efficiency |
|---|---|---|---|---|
| Full precision (fp32) | 4,412 samples/s | 8,439 samples/s | 1.91x | 96% |
| Mixed precision (fp16) | 11,132 samples/s | 21,584 samples/s | 1.94x | 97% |

Mixed precision was 2.5x faster on one GPU and cut peak memory from 2,643 MB
to 1,644 MB. Efficiency is the 2 GPU speed divided by twice the 1 GPU speed.

Accuracy on the 100 held-out test engines, lower is better:

| Model | RMSE | MAE |
|---|---|---|
| XGBoost | **18.60** | **13.58** |
| Transformer (2 GPUs, 30 epochs, 32 s) | 18.76 | 13.91 |
| LSTM | 19.43 | 14.86 |

How to read these:

- The speed test uses a wider model (3.2M parameters, batch of 1,024 per GPU)
  than the trained model (0.8M parameters), so the GPUs have enough work.
- The speed test repeats one batch that is already in GPU memory. It measures
  compute and gradient syncing, not data loading.
- Each speed and accuracy number is a single run. The gap between XGBoost and
  the Transformer is small and could change with a different random seed.

To reproduce, import `kaggle_ddp.ipynb` into Kaggle, choose GPU T4 x2, turn on
Internet, and run every cell.

## Batched inference server

Running the model once per request wastes time. `serving/batcher.py` waits up
to 2 ms for more requests, runs them through the model together, and returns
each caller its own answer. If too many requests are waiting, the server
answers with a 503 instead of letting the queue grow forever.

```bash
pip install -r requirements-serving.txt
python -m serving.server --model transformer        # http://localhost:8001/docs
python -m serving.load_test --model transformer     # writes serving/results.json
python -m serving.profile_model --model transformer
```

Transformer over real HTTP with 128 clients, on a 16-thread Intel laptop CPU,
from `serving/results.json`:

| Max batch size | Requests/s | p50 | p95 | p99 | Errors |
|---|---|---|---|---|---|
| 1 (no batching) | 208.5 | 568.7 ms | 690.8 ms | 743.9 ms | 0 |
| 8 | 849.0 | 115.2 ms | 298.8 ms | 348.1 ms | 0 |
| 32 | 976.0 | 111.5 ms | 255.6 ms | 271.5 ms | 0 |
| 64 | **1,194.8** | **87.9 ms** | **220.5 ms** | **226.4 ms** | 0 |

Batches of up to 64 gave 5.7x the throughput and 70% lower p99 latency. Each
number is the median of three 8 second runs. The load test ran on the same
laptop as the server, so they shared the CPU. Every client sends its next
request as soon as it gets an answer, so latency here is latency at full load.

## API & Docker

A FastAPI inference service (`api.py`) serves the XGBoost model alongside the
Streamlit app (which is unchanged).

```bash
pip install -r requirements.txt
uvicorn api:app --port 8000        # docs at http://localhost:8000/docs
pytest                             # runs every test in tests/
```

- `GET /health` — liveness + whether the model loaded.
- `POST /predict` — body `{"readings": [ {op_setting_1..3, sensor_2, ...}, ... ]}`:
  the engine's chronological cycle history (last item = current cycle; send
  20+ cycles since the model uses rolling 5/10/20-cycle features). Strictly
  validated (missing/extra/non-numeric fields → 422). Returns `predicted_rul`,
  the `top_drivers` (SHAP), and `warnings` when any sensor falls outside the
  FD001 training range (±10%).

Docker (uses the slimmer `requirements-api.txt`, no torch/streamlit):

```bash
docker build -t turbofan-api .
docker run -p 8000:8000 turbofan-api
```
