# 实验留档规范

## 1. 原则

实验档案先于实验建立。运行结束后不覆盖原目录，不挑选性保留，不把证据留在
`/tmp` 或终端历史里。

## 2. 登记顺序

1. 在 `experiments/registry.csv` 增加实验行。
2. 建立 `experiments/<experiment_id>/`。
3. 写入 `README.md` 和 `config.json`。
4. smoke run 前生成代码与数据哈希。
5. 每个 arm/seed 建立独立 `runs/<run_id>/`。
6. 运行结束后补写 `run_summary.md`，不得改写运行时的原始 `config.json`。

## 3. run id

格式：

```text
YYYYMMDDTHHMMSSZ_<arm>_seed<seed>
```

例如：

```text
20261209T120000Z_D0_seq_only_seed11
```

## 4. 每次运行必须保存

```text
config.json
code_manifest.sha256
data_manifest.sha256
environment.txt
command.txt
train.log
stdout.log
stderr.log
metrics.json
predictions.csv
predictions.sha256
run_summary.md
```

有模型产物时额外保存 checkpoint；有图像时保存生成脚本或绘图数据。失败运行
同样保存日志，并在 `run_summary.md` 记录失败原因。

## 5. 代码与数据复核

项目当前不是 Git 仓库，因此每次正式运行必须：

- 对全部实际导入的项目代码计算 SHA256；
- 对全部输入数据计算 SHA256；
- 在运行目录保存代码快照或可恢复的源码压缩包；
- 记录 Python、PyTorch、CUDA、cuDNN 和 GPU 型号。

只写“代码没变”不算留档。

## 6. 不可变记录

- 已完成运行的 `config.json`、原始日志和预测文件不得手改。
- 发现问题时追加 `AMENDMENT_*.md`，说明发现时间、原因和影响。
- 修复代码后必须创建新 run；不能覆盖旧结果。
- 汇总分析可以新增，但不能删除不利结果。

## 7. 汇总

同一实验的最终汇总至少包含：

- 所有 arm 和 seed；
- 缺失、失败或中断的运行；
- 每个运行的状态和产物哈希；
- 参数总数、训练时长和峰值显存；
- SC25 预测曲线、峰值、峰时和评价状态；
- 与论文模型、D0 和 D1 的对照；
- 预尸检中的风险是否实际发生。
