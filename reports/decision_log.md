# Research Decision Log

Append-only. Each entry has an ID, date, owning workstream, decision, rationale, the evidence available at the time, and status. Entries marked **provisional** must be confirmed or revised at the stated gate.

| ID | Date | Owner | Decision | Rationale / evidence | Status |
|---|---|---|---|---|---|
| D-001 | 2026-12-05 | A1 | The five agents are run one after another, as labeled workstreams done by one assistant. | Chosen by the student (cost and consistency). Stated openly in the charter and the report. | Final |
| D-002 | 2026-12-05 | A1 | Course-sized scope: one market, h ∈ {1, 5}, about 3 weeks. | Chosen by the student; course timeline. | Final |
| D-003 | 2026-12-05 | A1/A2 | Primary market: EU ETS (EUA). | It has the most liquidity, the longest free history and the most literature. | Provisional — confirm at M2 once a data source is verified |
| D-004 | 2026-12-05 | A2/A4 | Target: daily log return; price level forecasts derived from it. | Returns are close to stationary; DM and MASE behave well on them; they map directly to VaR. | Provisional — confirm after the stationarity analysis in the EDA |
| D-005 | 2026-12-05 | A2 | Free public data only; Guardian Open Platform API as the primary news source, GDELT as fallback. | Chosen by the student. The Guardian API has full history and a free key. | Provisional — needs the student's Guardian API key |
| D-006 | 2026-12-05 | A5 | Python 3.12 venv in the project (`.venv`), PyTorch CUDA 12.6 wheel. | System Python 3.15 has no reliable torch wheels; the 3.12 interpreter is already installed. | Final |
| D-007 | 2026-12-05 | A3 | Text encoders are frozen (no fine-tuning). | 4 GB GPU, few labels, and a high risk of overfitting. | Provisional — revisit only if the frozen features show signal on the development folds |
| D-008 | 2026-12-05 | A4 | Development period: start to 2022-12-31 (walk-forward folds 2019–2022). Test period: 2023-01-01 onward, used once. | The folds cover the MSR reform, COVID and the 2022 energy crisis; the test period is a different regime (falling prices). | Provisional — may change only before any test evaluation, and only with an entry here |
| D-009 | 2026-12-05 | A5 | The pip self-upgrade in the venv failed with WinError 32 (a file lock from another process), so pip 25.0.1 is kept as is. A stray `.venv/Lib/site-packages/~ip` folder is left behind and does no harm. | Seen during the environment setup. | Noted |
