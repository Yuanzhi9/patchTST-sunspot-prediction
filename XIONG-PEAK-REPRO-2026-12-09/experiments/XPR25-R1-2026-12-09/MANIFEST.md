# 实验清单

运行前在此追加实际文件和 SHA256。不得用本文件替代运行目录中的原始清单。

## 冻结状态

```text
config.json       当前实验记录
model code        train_patchtst_sc25.py
causal input      PASS
leakage preflight PASS
training          paper + causal, 5 seeds each
truth evaluation  matched Gaussian through 2025-07
```

当前预检：

```text
result  results/patchtst_leakage_preflight.json
status  PASS
blocker none
```

当前哈希：

```text
config.json
  cf4a266ec3f39a48eedc460a5437543e51cd94076501f04c5480363a85e3c63c
data/xiong_2021_sc25_causal_input.csv
  034be30587c1eb31d9a29f36e5bd2846cc2eebcc048edb43333e4d9c731d7efa
scripts/build_causal_sc25_input.py
  e1e120afcd60746a35fa27a0240ef3ed21c59d71d70dae261b24c4b920f823d0
scripts/audit_patchtst_leakage.py
  62e00e7cae46298fa274b79bbe1d6642da9fdd7a1949ef09cfa0d454c1c5a827
results/patchtst_leakage_preflight.json
  a0e1128442bade3d354072c7dfed6cf9671b50ff859afcd5e006d93c19d01e5a
results/xiong_2021_sc25_causal_input_audit.json
  e47ada73ede4aebf90853bf202a3acf489b87535ca91251ce591f5c662355747
data/silso_gaussian_s36_truth_2019-11_2025-07.csv
  d8c6a1dc208e9577e8b609ecfcba1b75c4205dc23b32ab7bb9153b1e7d302358
results/silso_truth_audit.json
  ce39fb3d744d4ad03f1ff00bcddd70b4b9ec58f766fe8a53ab79dea5066c58b8
results/patchtst_sc25_metrics.csv
  c01d05709696713b1a1ac30d3a0eefa5b36dfcc5ee4375a70a871cd144b86d53
results/patchtst_sc25_paper_vs_causal.png
  deleted_2026-12-09_during_cleanup
results/patchtst_sc25_paper_vs_causal.pdf
  deleted_2026-12-09_during_cleanup
```

## 运行记录

| run_id | arm | seed | status | artifact directory |
|---|---|---:|---|---|
| `20261209T114436Z_paper_full` | paper | 11/22/33/44/55 | PASS | `runs/20261209T114436Z_paper_full/` |
| `20261209T114436Z_causal_full` | causal | 11/22/33/44/55 | PASS | `runs/20261209T114436Z_causal_full/` |

## 修正记录

预注册后如需修改，只能在运行结束后追加记录，并新建实验 run。
