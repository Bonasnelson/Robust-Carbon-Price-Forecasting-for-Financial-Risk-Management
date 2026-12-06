# Robust Carbon Price Forecasting for Financial Risk Management

COMP5116F course project. It tests whether EDAIN adaptive normalization, recurrent models, climate-policy news and multimodal fusion improve EU carbon allowance (EUA) forecasts, and the risk estimates built on them, compared with strong statistical baselines.

**Status:** Phases 1–6 complete (planning, research, data, architecture, experiment plan, implementation). Reports are in [reports/](reports/); every methodological decision is in [reports/decision_log.md](reports/decision_log.md).

## Setup (Windows)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# no API keys needed: news comes from GDELT (keyless), prices from EEX/Yahoo/FRED
```

## Layout

| Path | Contents |
|---|---|
| `configs/` | YAML configs for data, models and experiments (no settings hard-coded in source) |
| `src/` | Code, one subpackage per stage: data, preprocessing, normalization, models, nlp, fusion, baselines, training, evaluation, risk |
| `experiments/runs/` | Logs for every run, only ever appended (config, seed, git commit, metrics, predictions) |
| `reports/` | Phase reports, decision log, final report |
| `tests/` | Unit, integration, end-to-end and leakage tests (`pytest -q`) |

Raw data is not committed. Its hashes are recorded in `data/processed/manifest.json`.

## Reproduce (in order)

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py -m src.data.market                       # drivers (Yahoo, FRED) -> data/raw/market
#   EEX auction files: see configs/data/sources.yaml (archive zip + current-year xlsx) -> data/raw/eex
& $py -m src.data.build                        # -> data/processed/panel.parquet
& $py -m src.data.gdelt                        # news headlines (slow: rate-limited) -> data/raw/gdelt
& $py -m src.nlp.news --daily                  # encode headlines (cached) -> data/processed/news_daily.parquet
& $py -m notebooks.eda.eda                     # EDA figures and statistics
& $py -m src.training.run_baselines            # E0 point baselines (dev folds)
& $py -m src.training.run_prob_baselines       # E0q probabilistic baselines
& $py -m src.training.run_neural --config configs/experiments/E1_E4_E6.yaml   # neural arms (--smoke for a quick check)
& $py -m pytest                                # all tests
```

The test period (2023 onward) can only be run with `--mode test`, after `python -m src.training.protocol freeze`.
