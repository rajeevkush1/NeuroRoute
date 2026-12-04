# NeuroRoute Per-Bucket & Component Report

## Reproducibility
- `config_hash`: `108c94fb2053aa80`
- `seed`: `42`
- `git_commit`: `unknown`
- `summary.classifier_loaded`: `not recorded`
- `summary.calibrator_loaded`: `not recorded`
- Runs with `classifier_available=true`: `0/200 (not recorded in legacy records.json)`
- Runs with `calibrated=true`: `0/200 (not recorded in legacy records.json)`

## Per-System, Per-Bucket Results
| Split | System | Bucket | Graded N | Accuracy | p50 (ms) | Budget Target (ms) | Budget | p95 (ms) | Avg Cost (units) | Escalation Rate |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| test | always_large_rag | trivial | 7/7 | 100.00% | 1508.94 | 800 | missed | 3754.19 | 0.0224 | 0.00% |
| test | always_large_rag | retrieval | 6/7 | 100.00% | 1901.63 | 2500 | met | 4227.36 | 0.0278 | 0.00% |
| test | always_large_rag | tool | 7/7 | 100.00% | 1437.47 | 800 | missed | 1682.75 | 0.0325 | 0.00% |
| test | always_large_rag | high_risk | 6/7 | 83.33% | 1403.06 | 6000 | met | 6940.62 | 0.0297 | 0.00% |
| test | always_small | trivial | 7/7 | 100.00% | 5536.77 | 800 | missed | 10927.10 | 0.0020 | 0.00% |
| test | always_small | retrieval | 7/7 | 0.00% | 7346.93 | 2500 | missed | 16580.77 | 0.0026 | 0.00% |
| test | always_small | tool | 7/7 | 100.00% | 9218.72 | 800 | missed | 14339.74 | 0.0028 | 0.00% |
| test | always_small | high_risk | 7/7 | 71.43% | 10762.39 | 6000 | missed | 22888.25 | 0.0032 | 0.00% |
| test | neuroroute | trivial | 7/7 | 100.00% | 7972.96 | 800 | missed | 18881.80 | 0.0040 | 0.00% |
| test | neuroroute | retrieval | 7/7 | 100.00% | 1715.33 | 2500 | met | 2211.69 | 0.0278 | 0.00% |
| test | neuroroute | tool | 7/7 | 100.00% | 9354.95 | 800 | missed | 11170.73 | 0.0056 | 0.00% |
| test | neuroroute | high_risk | 7/7 | 85.71% | 23295.40 | 6000 | missed | 36124.35 | 0.0377 | 0.00% |
| test | neuroroute_no_escalation | trivial | 7/7 | 100.00% | 4872.02 | 800 | missed | 7004.70 | 0.0040 | 0.00% |
| test | neuroroute_no_escalation | retrieval | 7/7 | 100.00% | 1109.99 | 2500 | met | 1340.20 | 0.0277 | 0.00% |
| test | neuroroute_no_escalation | tool | 7/7 | 100.00% | 6818.12 | 800 | missed | 9273.59 | 0.0057 | 0.00% |
| test | neuroroute_no_escalation | high_risk | 7/7 | 85.71% | 8217.22 | 6000 | missed | 18749.91 | 0.0373 | 0.00% |
| test | neuroroute_no_estimator | trivial | 7/7 | 100.00% | 4831.56 | 800 | missed | 7794.38 | 0.0040 | 0.00% |
| test | neuroroute_no_estimator | retrieval | 7/7 | 100.00% | 39906.39 | 2500 | missed | 111120.71 | 0.0302 | 100.00% |
| test | neuroroute_no_estimator | tool | 7/7 | 100.00% | 15935.36 | 800 | missed | 26483.61 | 0.0053 | 0.00% |
| test | neuroroute_no_estimator | high_risk | 7/7 | 71.43% | 16860.63 | 6000 | missed | 37681.52 | 0.0093 | 14.29% |
| validation | always_large_rag | trivial | 3/3 | 100.00% | 1474.84 | 800 | missed | 1588.19 | 0.0226 | 0.00% |
| validation | always_large_rag | retrieval | 3/3 | 100.00% | 1411.34 | 2500 | met | 1556.01 | 0.0322 | 0.00% |
| validation | always_large_rag | tool | 3/3 | 100.00% | 1189.55 | 800 | missed | 1464.09 | 0.0310 | 0.00% |
| validation | always_large_rag | high_risk | 3/3 | 100.00% | 1661.07 | 6000 | met | 2066.24 | 0.0267 | 0.00% |
| validation | always_small | trivial | 3/3 | 100.00% | 5308.24 | 800 | missed | 10091.58 | 0.0021 | 0.00% |
| validation | always_small | retrieval | 3/3 | 0.00% | 12080.73 | 2500 | missed | 15816.81 | 0.0027 | 0.00% |
| validation | always_small | tool | 3/3 | 66.67% | 9721.83 | 800 | missed | 10869.11 | 0.0027 | 0.00% |
| validation | always_small | high_risk | 3/3 | 33.33% | 9440.00 | 6000 | missed | 19702.38 | 0.0033 | 0.00% |
| validation | neuroroute | trivial | 3/3 | 100.00% | 7733.52 | 800 | missed | 14158.91 | 0.0042 | 0.00% |
| validation | neuroroute | retrieval | 3/3 | 100.00% | 1476.39 | 2500 | met | 1761.09 | 0.0322 | 0.00% |
| validation | neuroroute | tool | 3/3 | 100.00% | 10757.20 | 800 | missed | 19598.88 | 0.0058 | 0.00% |
| validation | neuroroute | high_risk | 3/3 | 100.00% | 21203.22 | 6000 | missed | 23138.20 | 0.0337 | 0.00% |
| validation | neuroroute_no_escalation | trivial | 3/3 | 100.00% | 8072.84 | 800 | missed | 10290.58 | 0.0042 | 0.00% |
| validation | neuroroute_no_escalation | retrieval | 3/3 | 100.00% | 1043.26 | 2500 | met | 1056.37 | 0.0322 | 0.00% |
| validation | neuroroute_no_escalation | tool | 3/3 | 100.00% | 8344.84 | 800 | missed | 10615.25 | 0.0058 | 0.00% |
| validation | neuroroute_no_escalation | high_risk | 2/3 | 100.00% | 9677.30 | 6000 | missed | 20118.08 | 0.0334 | 0.00% |
| validation | neuroroute_no_estimator | trivial | 3/3 | 100.00% | 7828.41 | 800 | missed | 12339.23 | 0.0042 | 0.00% |
| validation | neuroroute_no_estimator | retrieval | 3/3 | 100.00% | 55192.35 | 2500 | missed | 57240.70 | 0.0506 | 100.00% |
| validation | neuroroute_no_estimator | tool | 3/3 | 66.67% | 13048.48 | 800 | missed | 16975.40 | 0.0052 | 0.00% |
| validation | neuroroute_no_estimator | high_risk | 2/3 | 100.00% | 49867.52 | 6000 | missed | 61903.94 | 0.0223 | 66.67% |

## Component Usage
| Component (`node_type`) | Runs Used |
| --- | ---: |
| `small_llm` | 0 |
| `large_llm` | 0 |
| `retriever` | 0 |
| `calculator` | 0 |
| `verifier` | 0 |
| `vision` | 0 |

*Note: `node_types` was not recorded in these legacy `records.json` entries.*
