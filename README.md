# Robust Carbon Price Forecasting for Financial Risk Management

COMP5116F course project. It tests whether EDAIN adaptive normalization, recurrent models, climate-policy news and multimodal fusion improve EU carbon allowance (EUA) forecasts, and the risk estimates built on them, compared with strong statistical baselines.

**Status:** Phase 1 (planning) complete. See [reports/01_project_charter.md](reports/01_project_charter.md) and [reports/decision_log.md](reports/decision_log.md).

## Setup (Windows)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env   # then add your GUARDIAN_API_KEY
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
