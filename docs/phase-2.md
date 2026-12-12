# Phase 2 smoke test

The December 12, 2026 run used the existing synthetic splits, Python 3.12, seed
42, and a temporary SQLite MLflow store. The test split contained 79 frauds
across 2,000 transactions. Validation PR-AUC for the dummy baseline was 0.0400.

| Model | Validation PR-AUC | Threshold | Test precision | Test recall (95% CI) | Test PR-AUC (95% CI) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random Forest | 0.2509 | 0.6098 | 0.3043 | 0.3544 (0.2468–0.4592) | 0.1868 (0.1342–0.2818) |
| Logistic Regression | 0.2544 | 0.9054 | 0.3871 | 0.3038 (0.2027–0.4085) | 0.3030 (0.2166–0.4052) |

Random Forest became champion v1 on the first run
(`d7b1b76ae6f44a0f959d6ef7903c54b6`). The Logistic Regression run
(`5020814a86b24456958eea42b3498a5d`) rescored v1 at 0.2509 on the current
validation split and promoted v2 with a 0.0035 gain at the configured zero
margin. The difference determined the alias assignment. The model results
from this split leave comparative performance uncertain.

The trainer chooses the highest threshold among validation F1 ties. Test
intervals use 1,000 seeded resamples of the test rows with the selected
threshold held fixed. PR-AUC skips single-class resamples and recall skips
resamples without fraud. MLflow records the usable resample counts and
omits interval bounds when there are no usable resamples. All 1,000
resamples were usable for both metrics in these runs.

FastAPI started on v1 and switched to v2 in the same process after an
authorized `POST /reload`. Both a missing token and an incorrect token
received HTTP 401. `GET /ready`, `GET /model-info`, and `POST /predict`
returned HTTP 200. The sample transaction scored 0.8530 on v1 and 0.9998
on v2, above each version's threshold.

Set `RELOAD_TOKEN` and send its value as `X-Reload-Token` to authenticate
manual reloads. The API uses `FRAUD_THRESHOLD` (default 0.5) for versions
without a usable threshold tag.
