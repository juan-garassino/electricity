# electricity

Energy price forecasting reference project (Victoria, Australia).

## Commands
- `uv venv && uv pip install -e ".[rl,dev]"` (add `nn` for the TensorFlow pipeline)
- `pytest` (15 tests; `-m "not slow"` skips the PPO mini training run)
- `python -m electricity.backtest [--out runs/backtest]`
- `python -m electricity.aemo --start 2015-01 --end 2020-12` (caches to `data/aemo/`, gitignored)
- `python -m electricity.battery.train --steps 400000` (writes `runs/battery/`, gitignored)
- Set `OMP_NUM_THREADS=1` when the machine is busy; scikit-learn's gradient boosting stalls under oversubscription.

## Layout
- `electricity/features.py`, `backtest.py`: leakage-safe daily features, walk-forward backtest, conformal intervals.
- `electricity/aemo.py`: half-hourly AEMO downloader.
- `electricity/battery/`: `env.py` (Gymnasium), `forecast.py`, `baselines.py` (LP optimum, threshold, MPC), `train.py` (PPO).
- `electricity/preprocessing.py`, `data.py`, `model.py`, `main.py`, `helpers.py`, `darts.py`, `api.py`: the original student pipeline. These use flat imports (`from preprocessing import ...`) and run as scripts from inside `electricity/`.

## Conventions
- New modules use package imports (`electricity.x`) and run with `python -m`.
- Every learning component has a mini training test.
- AEMO settlement times mark the END of each half-hour.
