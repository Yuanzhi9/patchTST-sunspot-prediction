# 运行清单

## 正式五种子

| arm | seed | run 目录 |
|---|---:|---|
| `r3_0_ssn` | 11 | `runs/20261209T141652Z_r3_0_ssn_seed11_full` |
| `r3_0_ssn` | 22 | `runs/20261209T141652Z_r3_0_ssn_seed22_full` |
| `r3_0_ssn` | 33 | `runs/20261209T141652Z_r3_0_ssn_seed33_full` |
| `r3_0_ssn` | 44 | `runs/20261209T141651Z_r3_0_ssn_seed44_full` |
| `r3_0_ssn` | 55 | `runs/20261209T141652Z_r3_0_ssn_seed55_full` |
| `r3_1_ssn_slope` | 11 | `runs/20261209T141652Z_r3_1_ssn_slope_seed11_full` |
| `r3_1_ssn_slope` | 22 | `runs/20261209T141652Z_r3_1_ssn_slope_seed22_full` |
| `r3_1_ssn_slope` | 33 | `runs/20261209T141652Z_r3_1_ssn_slope_seed33_full` |
| `r3_1_ssn_slope` | 44 | `runs/20261209T141652Z_r3_1_ssn_slope_seed44_full` |
| `r3_1_ssn_slope` | 55 | `runs/20261209T141651Z_r3_1_ssn_slope_seed55_full` |

每个 run 保存配置、代码/数据哈希、环境、命令、训练日志、五项指标、
逐月预测、预测哈希和模型状态。

## 聚合结果

- `aggregate/ensemble_r3_0_ssn.csv`
- `aggregate/ensemble_r3_1_ssn_slope.csv`
- `results/route3_sc25_slope_comparison.csv`
- `results/route3_sc25_slope_comparison.json`
- `results/route3_sc25_slope_comparison.png`
- `results/route3_sc25_slope_comparison.pdf`

## GPU

- GPU：NVIDIA GeForce RTX 5090，32 GB
- CUDA：12.8，cuDNN：9.10.2
- 并行：10 个独立 `arm × seed` 进程
- 采集：`logs/gpu_monitor_full.csv`
- 汇总：`logs/gpu_summary_full.json`
- 利用率：最高 100%，活跃段平均 66.4%
- 显存：最高 6620 MiB
