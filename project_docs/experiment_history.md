# 实验历史记录 — PatchTST 太阳黑子预测项目

> 创建日期：2026-08-09
> 版本 v1.0
>
> 记录项目从 2026.04 到 2026.11 的实验阶段，包括数据、配置、代码路径、训练命令、结果及出处。
> 每个数值标注可查证性：✓ 服务器可查 / ⚠️ 用户本机存档 / ✗ 缺失 / ? 待确认。
>
> 每阶段末尾留有「探索目标」「收获」「不足」三个空位，由用户自行填写。

---

## 总览时间线

```
2026.04.08 ─── 04.16   Stage 0: MinMax + 1749+ 时代
2026.04.xx ─── 05.13   (EXP-01 ~ EXP-12, 各方向初步探索，穿插于 Stage 0-2)
2026.05.06 ─── 05.07   Stage 1: 1867+ Baseline B 确立
2026.05.07 ─── 05.15   Stage 2: H1/H2 诊断 + A-H 清单
2026.05.18 ─── 06.14   Stage 3: 配置变更 + M4引入 + 单变量对照（EXP-13~15）
2026.07.13              Stage 4: Level 3 残差预测
2026.07.17              Stage 5: 天花板探测
2026.07.23 ─── 08.09   Stage 6: Phase 0 文献奠基
```

---

## 快速索引

> 用法：Ctrl+F 搜实验 ID，跳转到对应行号看详情。
> 新增实验后，在本表中追加一行 + 在 Stage 末尾追加一节记录。
> 记录模板：`project_docs/experiment_template.md`
>
> ⚠️ 2026-12-02 纠错：表中 `B26M-26YUCE` 的 raw 峰谷摘要为旧平滑口径，
> 原值保留；有效 raw A/B 结果见 `B26M-SC26-AB`。

| ID | 日期 | 阶段 | 一句话改动 | 数据/配置 | 物理 MAE 全步 | step0 | R² | 结论 | 行号 | 有config? |
|----|------|------|-----------|----------|--------------|-------|-----|------|------|-----------|
| **B26M-SEED-ENVELOPE-GATE** | 12.09 | Stage 10 | 周期级 seed-envelope 门控 + 新 5 seed 重训与论文图件 | new=2024–2028；old=2019–2023；SC24/25/26；raw/13m；60 new runs | — | — | — | SC24 0/5、SC25/26 5/5；SC25 raw/13m MAE 降至22.946/11.756；figure audit PASS | `EXPERIMENT_B26M-SEED-ENVELOPE-GATE_2026-12-09.md` | ✅ |
| **B26M-SC2425-SC26-FREEZE** | 12.08 | Stage 10 | VALFREEZE 40 + DEPLOYFREEZE 20 隔离重训；基线/V0/固定配置统一出图与手算审计 | raw/13m；SC24/SC25 各5 seed；SC26 raw 2026-10、13m 2026-04；50ep | — | — | — | VAL与旧证据最大差4.55e-13；raw SC25峰幅平均绝对误差5.391；SC26 A-hat 212.585/165.237；SC26主配置无门控5/5 | `project_docs/REPORT_2026-12-08_SC2425_SC26_freeze_60run.md` | ✅ |
| **B26M-SC26-AB** | 12.02 | Stage 10 | raw V0 五 seed 重训；R1B 平滑下降 A 与 raw 下降 B 对照 | raw 至 2026-10；seeds2019–2023；Ridge alpha10；168 月；block24；无 raw 后处理平滑 | — | — | — | A：SC25 210.61、SC26 212.59；B：SC25 232.92、SC26 219.02；目标遮蔽 6/6、截断 6/6 PASS；SC26 待真值 | `EXPERIMENT_B26M-SC26-AB_2026-12-02.md` | ✅ |
| **B26M-26YUCE** | 12.01 | Stage 10 | 修正 Stage1 四头标签后重训 SC26，输出 Ridge gated 主模型与 free 对照 | raw 至 2026-10；13m 至 2026-04；V0+Stage1 各10 runs；seeds2019–2023；block24/168 | — | — | — | gated raw 1/5、97.48；smooth13 0/5、120.07；free raw 202.82（曲线峰212.59）、smooth13 165.24 | `EXPERIMENT_B26M-26YUCE_2026-12-01.md` | ✅ |
| **TEACHER-TWO-STEP** | 12.01 | Stage 10 | 精确周期切分比较 base/V0/V3，再比较独立 R1A 与 R1A+R1B | raw/13m 分轨；SC24 完整、SC25 已观测；五 seed；60 整曲线 | raw SC24 23.189/V0；13m 11.137/V0 | — | — | V0 选为整曲线主模型；独立 R1A 仅机制上界；R1A+R1B 需门控 | `project_docs/REPORT_2026-12-01_teacher_two_step_validation.md` | ✅ |
| **PR24-MT-FUTURE** | 11.27 | Stage 10 | raw/13m 独立全历史五 seed 真实预测 + R1A/R1B 峰值修正 | raw origin 2026-10；13m origin 2026-04；horizon168 | — | — | — | raw 峰值137.2@2035-01；13m 峰值153.9@2034-02；R1A H12/24/36 分离试验 | `EXPERIMENT_B26M-PR24-MULTITASK-FUTURE_2026-11-27.md` | ✅ |
| **PR24-MULTITASK** | 11.27 | Stage 10 | PR24 曲线 + 峰幅/峰时/谷时辅助头，含单头、全量、权重和 chrono | CV5 五 seed；SC20/21/24 chrono 五 seed；V2 唯一 ID | CV5 26.988 / block 26.797 | — | — | 未稳定改善；峰时 3/3 改善，但曲线 2/3 和峰幅 2/3 恶化；不采纳 | `EXPERIMENT_B26M-PR24-MULTITASK_2026-11-27.md` | ✅ |
| **PR24-MULTITASK-V0** | 11.28 | Stage 10 | 补齐周期长度头；raw/13m 独立 CV5 + target-cycle chrono | 四辅助输出；固定 w=0.1；seeds2019–2023；新 `target_SC21/22/24` 命名 | raw 26.789 / block 26.478；13m 16.309 / 17.612 | — | — | 曲线无稳定净增益；raw 峰时有弱信号；周期长度头未超训练折中位数 | `EXPERIMENT_B26M-PR24-MULTITASK-V0_2026-11-28.md` | ✅ |
| **PR24-MTV0-FUTURE** | 11.28 | Stage 10 | base/all4 双轨全历史重训、真实未来预测与 SC24 图 | raw origin 2026-10；13m origin 2026-04；168 月；block24；五 seed | raw base/all4 峰 128.21/125.91；13m 146.07/135.22 | — | — | **BASE 推理状态错误**：未来曲线在 Dropout 开启时生成；checkpoint 与训练有效，未来数值由 EVALMODE-FUTURE 重放替代 | `EXPERIMENT_B26M-PR24-MULTITASK-FUTURE-V0_2026-11-28.md` | ✅ |
| **PR24-MTV1A** | 11.28 | Stage 10 | R1B/all4 事件模板 + 固定门控残差零训练筛选 | base/all4；raw/13m；SC21/22/24；五 seed；H12/24/36；gate0–1 | 3660 detail；80 完整候选；通过 0 | — | — | 峰幅可改善但峰时不稳定；停止 V1-B 训练 | `EXPERIMENT_B26M-PR24-MULTITASK-V1A_2026-11-28.md` | 无训练 |
| **PR24-MTV2-SCREEN** | 11.28 | Stage 10 | 曲线—事件可微一致性内层筛选 | raw；seed2021；folds1–4；cw0.05/0.10 | Full 27.190/27.199；Block24 26.724/26.723 | — | — | 曲线微改善但峰幅/周期长度退化；不扩五 seed | `EXPERIMENT_B26M-PR24-MULTITASK-V2-SCREEN_2026-11-28.md` | ✅ |
| **PR24-MTV3-TOPO** | 11.28 | Stage 10 | 辅助头 linear→MLP128/256 拓扑筛选 | raw；seed2021；fold1–4；13m MLP256 同门确认 | MLP256 raw Full/Block +0.57/+0.02%；峰时-3.77%、谷时-12.61% | — | — | raw 通过、13m 周期长度恶化10.91%；不跨轨扩五 seed | `EXPERIMENT_B26M-PR24-MULTITASK-V3-TOPOLOGY_2026-11-28.md` | ✅ |
| **PR24-MTV3-FULL** | 11.28 | Stage 10 | MLP256 五 seed + chrono exploratory expansion | raw/13m；seeds2019–2023；CV5 50 + chrono 30 | CV5 raw 27.003 / block 26.849；13m 16.413 / 17.669 | — | — | CV5 变差；chrono 混合；13m SC24 recursive +7.52%；主配置未选 | `EXPERIMENT_B26M-PR24-MULTITASK-V3-FULL_2026-11-28.md` | ✅ |
| **PR24-MTV1B** | 11.28 | Stage 10 | 学习型残差门控 LOCO | V1-A 模板；RandomForest gate；240 detail / 48 groups | 27/48 groups 改善；oracle 43/48 | — | — | raw SC21 改善最明显；不是端到端残差头 | `EXPERIMENT_B26M-PR24-MULTITASK-V1B_2026-11-28.md` | 无 PatchTST 训练 |
| **PR24-MTV2-FULL** | 11.28 | Stage 10 | consistency w=0.05 双轨五 seed + chrono | raw/13m；CV5 50 + chrono 30 | raw 26.864 / block 26.604；13m 16.325 / 17.641 | — | — | 无稳定改善；仅 raw SC21 一致 | `EXPERIMENT_B26M-PR24-MULTITASK-V2-FULL_2026-11-28.md` | ✅ |
| **PR24-MTV4** | 11.28 | Stage 10 | PR132 base/all4 双轨五 seed + chrono | pred_len132；CV5 100 + chrono 60 | raw base/all4 44.064/45.584；13m 44.512/46.111 | — | — | all4 无稳定胜出；chrono 混合 | `EXPERIMENT_B26M-PR24-MULTITASK-V4_2026-11-28.md` | ✅ |
| **PR24-MTV5** | 11.28 | Stage 10 | 选择性部署门 | V1-A；双峰/R1B支持/事件对齐/模板误差 | enabled rate 15.83%；仅 SC21 启用 | — | — | SC22/24 stable-double 全部回退 baseline；收益有限 | `EXPERIMENT_B26M-PR24-MULTITASK-V5-SELECTIVE_2026-11-28.md` | 无训练 |
| **PR24-MTV3-GRAD** | 11.28 | Stage 10 | PCGrad 与 GradNorm-style 代理筛选 | raw；seed2021；fold1–4；all4+四辅助任务 | PCGrad Full/Block -0.24/-0.90%；GradNorm proxy +2.50/+0.27% | — | — | 两者周期长度均过界；不扩五 seed | `EXPERIMENT_B26M-PR24-MULTITASK-V3-GRAD_2026-11-28.md` | ✅ |
| **PR24-MTV-SERIES-IMPROVE** | 11.29 | Stage 10 | 汇总 V 系列代表性局部改善并出独立曲线图 | 11 个配对候选；12 张 PNG/PDF | V4 13m SC24 -19.85%；V1B raw SC21 -18.84%；V3 raw SC22 -11.10% | — | — | 均为局部机制证据，不是全局模型排名 | `ANALYSIS_2026-11-29_vseries_improvement_curves.md` | 无训练 |
| **PR24-MTV3-FUTURE** | 11.29 | Stage 10 | V3 MLP-256 raw/13m 全历史重训与真实未来预测 | raw origin 2026-10；13m origin 2026-04；168 月；五 seed；10 runs | raw 谷4.94@2030-09、峰137.27@2034-11；13m 谷1.97@2030-08、峰165.51@2034-02 | — | — | 条件未来情景；无 SC26 真值，不据此选主配置 | `EXPERIMENT_B26M-PR24-MULTITASK-V3-FUTURE_2026-11-29.md` | ✅ |
| **EVENT2STAGE-STAGE1** | 11.29 | Stage 10 | 两步走 Stage 1 纯事件模型完整 CV5 + chrono | 四项事件头；无曲线头；raw/13m；五 seed；50 CV5 + 30 chrono | 峰时较中位数 -26.1%/-26.6%；谷时 -38.6%/-40.3% | — | — | 峰时/谷时最稳；峰幅跨周期不稳定；谷幅周期依赖 | `EXPERIMENT_B26M-EVENT2STAGE-STAGE1_2026-11-29.md` | ✅ |
| **EVENT2STAGE-STAGE2** | 11.29 | Stage 10 | 预测事件条件化曲线修正 + 低维学习残差 screen | OOF 预测事件；raw/13m；五 seed；CV5 folds1–5 + SC21/22/24 | S2 time+soft amp：raw/13m CV5 Full -0.22%/-0.89%；chrono -0.52%/-1.65% | — | — | 峰区条件性改善；学习残差谷区退化；不设默认配置 | `EXPERIMENT_B26M-EVENT2STAGE-STAGE2_2026-11-29.md` | ✅ |
| **EVENT2STAGE-FUTURE** | 11.29 | Stage 10 | 全历史 Stage 1 五 seed 重训 + Stage 2 真实未来 | raw origin 2026-10；13m origin 2026-04；block24 ×7=168；10 runs | base→两步走峰：raw 128.21→142.07；13m 146.07→154.96 | — | — | **BASE 与 Stage 1 推理状态错误**；checkpoint 有效，未来数值由 EVALMODE-FUTURE 重放替代 | `EXPERIMENT_B26M-EVENT2STAGE-FUTURE_2026-11-29.md` | ✅ |
| **FUTURE-FAMILY-COMPARISON** | 11.29 | Stage 10 | baseline/V 系列/R 系列/两步走未来中位曲线并列 | raw origin 2026-10；13m origin 2026-04；168 月 | raw 峰：base127.1、V3 128.2、R Ridge194.1、两步走140.1；13m 峰：base146.1、V3 159.6、R Ridge139.8、两步走153.8 | — | — | **旧图受 train-mode Dropout 影响**；由 EVALMODE-FUTURE 图件替代 | `ANALYSIS_2026-11-29_future_family_comparison.md` | 无训练 |
| **EVALMODE-FUTURE** | 11.29 | Stage 10 | 保留 checkpoint，仅用 `model.eval()` 重放未来与 Stage 1，并重建学术图 | 40 条模型未来 + 10 条事件；raw/13m；5 seeds；block24×7 | 正式 base：raw 104.82@2035-06；13m 128.39@2035-02 | — | — | 两步走逐 seed 峰中位：raw 118.90@2034-11；13m 134.89@2034-11；无训练、无未来真值 | `EXPERIMENT_B26M-PR24-EVALMODE-FUTURE-REBUILD_2026-11-29.md` | 无训练 |
| **PLAN-RMSE-BLIND** | 11.29 | Stage 10 | 计划统一 RMSE、R 系列对照和严格固定快照盲测 | 候选清单；逐周期/分 horizon；R1A/R1B/Stage1/Stage2；文献口径表 | — | — | — | 后续执行，不作为已完成的“更优”证据 | `project_docs/PLAN_2026-11-29_rmse_blindtest_rseries.md` | 无训练 |
| **CLAIM-EVIDENCE-SURVEY** | 11.29 | Stage 10 | 使用 deep-research 整理“效果更好”的文献依据与审稿材料 | 20 篇核验文献；项目 V0–V3、Stage 1、未来预测证据审计 | — | — | — | 当前可写条件性机制改善，不能写相对文献全面领先 | `project_docs/ANALYSIS_2026-11-29_claiming_improvement_evidence_plan.md` | 无训练 |
| **R1B-NEXT** | 11.24 | Stage 10 | 防泄漏审计 + W0 Ridge/RF 对称对照 | raw/13m；SC19–24；log/raw/ratio；seeds2019–2023 | raw 最低 38.72；13m 最低 34.45 | — | — | 审计待定性；不设主口径；平均改善与单周期崩坏并存 | `EXPERIMENT_B26M-R1B-NEXT_2026-11-24.md` | 无训练 |
| **R1B-MULTI** | 11.23 | Stage 10 | 周期级峰幅 raw/13m 双轨扩周期 | 24 周期 LOOCV；目标 19–24 顺序扩测；W0/W1/W1-AA-control/W2-AA | raw W0-RF 44.70；13m 38.63 | — | — | W0 优于中位数；W1/aa 无稳定增量；RF 保留候选 | `EXPERIMENT_B26M-R1B-MULTICYCLE_2026-11-23.md` | 无训练 |
| **DOUBLE-PEAK-AUDIT** | 11.23 | Stage 10 | 双峰标签稳定性审计 | 24 周期；raw/13/17/21m × prominence 3/5/10 | — | — | — | 9 stable double、1 single、14 ambiguous；禁止硬分类 | `EXPERIMENT_B26M-DOUBLE-PEAK-AUDIT_2026-11-23.md` | 无训练 |
| **R1B-RAW** | 11.23 | Stage 10 | 以 raw 月均峰值为目标做局部重构 | PR24+raw-peak Ridge/RF；SC20/21/24；五seed | Oracle 30.31/32.86/17.91；Ridge 32.38/27.39/27.16 | — | — | Oracle可命中raw峰但改变轮廓；Ridge/RF SC24严重高估 | `EXPERIMENT_B26M-R1B-RAW_2026-11-23.md` | 无训练 |
| **T1V2-SCHEDULED** | 11.23 | Stage 10 | block-level scheduled sampling vs teacher forcing | SC20/21/24；两连续24月块；seed2021；checkpoint≥ep25 | SC20 38.22→38.80；SC21 34.67→31.50；SC24 13.16→12.90 | — | — | 仅SC21改善≥5%；不扩五seed、不跑T2 | `EXPERIMENT_B26M-SCHEDULED-SAMPLING_2026-11-23.md` | ✅ |
| **R1B-PRED-PEAK** | 11.23 | Stage 10 | Ridge/RF预测峰幅驱动局部重构 | PR24+周期上下文LOOCV；SC20/21/24；五seed | ridge 39.04/28.18/17.95；RF 41.76/27.77/20.13 | — | — | 13m口径SC24高估；raw Ridge接近但峰时错；RF保留候选 | `EXPERIMENT_B26M-CONSTRAINED-PEAK-PREDICTED_2026-11-23.md` | 复用已有 |
| **R1A-ORACLE-PEAK** | 11.23 | Stage 10 | 峰局部 raised-cosine 修正，谷区不动 | PR24 recursive；H=24主设定；SC20/21/24；五seed | 30.18/26.78/14.44 | — | — | 强/中周期改善，谷区不变；仅Oracle上界 | `EXPERIMENT_B26M-CONSTRAINED-PEAK_2026-11-23.md` | 无训练 |
| **SMOOTH-CMP** | 11.23 | Stage 10 | raw/13m平滑尺度对照 | R1-A 五seed + 未来PR24五seed | R1-A 13m MAE 24.37/20.59/11.02 | — | — | SC20/21平滑收益保留，SC24无实质变化 | `project_docs/ANALYSIS_2026-11-23_smoothed_prediction_comparison.md` | 无训练 |
| **E1B-ORACLE-FUSION** | 11.23 | Stage 10 | FiLM 接入 Oracle 峰幅/峰时，seed2021 筛选 | SC20/21/24；cond none/amp/time/both | amp：SC20 40.49→36.66、SC21 30.59→28.49、SC24 13.40→19.97 | — | — | SC24 恶化49%，最差周期安全门槛失败；不扩五 seed、不进E3 | `EXPERIMENT_B26M-ORACLE-FUSION_2026-11-23.md` | ✅ |
| **E1A-ORACLE-AMP** | 11.23 | Stage 10 | 零训练 Oracle 峰幅缩放上界 | PR24 recursive block24；SC20/21/24；五 seed | 30.54/24.48/14.50 | — | — | 平均改善13.61%；峰时有价值、谷值未解决；仅可作上界 | `EXPERIMENT_B26M-ORACLE-AMP_2026-11-23.md` | 无训练 |
| **B26M-A0** | 11.23 | Stage 10 | 同日期对照 raw 与官方 13m 平滑 SSN | 1749-07–2026-04；SL132/PL24/P36/S18/D128/E2/F2048；五 seed | raw 26.913±0.122；13m 16.439±0.251 | — | — | 平滑目标更易学但仍属回顾口径；raw 继续作主数据 | `EXPERIMENT_B26M-A0-raw-vs-smoothed_2026-11-23.md` | ✅ |
| **CYCLE-SCREEN** | 11.23 | Stage 10 | SSN 周期上下文 + F10.7/WSO 数据初筛 | 24 个完整周期；leave-one-cycle-out | 峰幅 raw RF 55.73 对中位 59.24 | — | — | 峰幅弱信号；峰时/谷时未过中位数；硬波动分组无效 | `project_docs/RESEARCH_2026-11-23_cycle_amplitude_regimes.md` | — |
| **PR24-BASELINE-ACCEPT** | 11.23 | Stage 10 | 景修验收 D128 为 reference baseline；完成文献三联图与长时距方案审查 | PR24 recursive24；SC20/21/24；raw/clip0 | — | — | — | 可作改进对照；不可宣称 SC26 峰幅已校准；下一步验证周期级极值与 fusion | `project_docs/PR24_BASELINE_ACCEPTANCE_2026-11-23.md` | — |
| **FINAL-PR24-2026-10** | 11.21 | Stage 10 | 全历史固定 50ep、五 seed、block24 递归未来预测 | raw 1749-2026-10；clip0；origin 2026-10；horizon168 | — | — | — | SC25谷中位2030-10；SC26峰中位2035-06；13m峰值104.82（101.68–108.58） | `EXPERIMENT_B26M-pr24-future-2026-10.md` | ✅ |
| **B26M-CAPR五seed** | 11.21 | Stage 10 | D112/D144/D160 中间容量补五 seed | CV5, seq132,p36/s18,E2,F2048,50ep | D112 26.896；D144 26.933；D160 26.871 | — | — | 均未稳定超过 D128（26.83）；保留 D128 | `EXPERIMENT_B26M-capacity-refine_2026-11-21.md` | ✅ |
| **B26M-PR24-NONNEG** | 11.21 | Stage 10 | raw→clip0 正式非负门禁 + 三周期五 seed 丰富统计 | PR24 recursive24, SC20/21/24, seeds2019-2023 | 42.39/28.20/14.45 | — | 0.562/0.806/0.784 | 非负成立；谷时 SC21/24 稳定，峰时仅 SC20 3/5 命中 ±6 月；`analysis/pr24_nonnegative_holdout/` | `EXPERIMENT_B26M-pr24-nonnegative-holdout_2026-11-21.md` | 复用已有 |
| **B26M-GAUSS36-CAUSAL** | 11.21 | Stage 10 | raw→causal Gaussian σ=3.6 同参重训 | PR24, SC20/21/24, seeds2019-2023 | 37.36/22.34/13.58（配对平滑真值） | — | 0.658/0.871/0.807 | 负值减少但未全消；强周期峰幅仍压低；centered 暂停 | `EXPERIMENT_B26M-gaussian-s36_2026-11-21.md` | ✅ |
| **B26M-LV2** | 11.20 | Stage 10 | 完成 P36 lr×batch 第四格 | seq132,p36/s18,lr1e-3,bs32,CV5,seeds2019-2021 | 26.82/27.36/27.90 | — | — | 三 seed Full=27.36；四格中仍以 lr3e-4/bs32 最好 | `EXPERIMENT_B26M-dual-baseline_2026-11-20.md` | ✅ |
| **B26M-F5** | 11.20 | Stage 10 | P36 最佳候选补 seed2022/2023 | seq132,p36/s18,lr3e-4,bs32,CV5 | **五 seed 26.83±0.10** | — | — | Block24=26.48±0.25；候选稳定性通过 | 同上 | ✅ |
| **B26M-G3** | 11.19 | Stage 10 | 短上下文诊断 patch=1/1 | seq 1/12/24/132,CV5,dataset=2026-10 | 38.88/34.85/32.76/30.86 | — | — | 短上下文落后；G1 seq132+16/8 仍最佳 | `EXPERIMENT_B26M-G3_short_context.md` | ✅ |
| **B26M-tuning** | 11.19 | Stage 10 | lr/batch/dropout/heads/seed 批量调参 | seq132,P36/P24,lr3e-4,bs32,do0.2,seeds2019-2021 | **P36 三 seed 26.83±0.14** | — | — | 暂定候选 P36；Block 三 seed 26.46±0.35 | `EXPERIMENT_B26M-tuning_rounds.md` | ✅ |
| **B26M-LV** | 11.19 | Stage 10 | P36 lr 3e-4 vs 1e-3 补 seed2019/2020 | seq132,P36,lr3e-4/1e-3,bs16,三 seed | **3e-4 三 seed 27.03** | — | — | 1e-3 为 27.30；Block 方向不完全一致 | `EXPERIMENT_B26M-followup_validation_2026-11-19.md` | ✅ |
| **B26M-B2** | 11.19 | Stage 10 | P36 batch 128/256 补测 | seq132,P36,lr3e-4,BS128/256 | 28.01 / 28.98 | — | — | 均五折劣于 BS32；限于当前 50 epoch 配方 | 同上 | ✅ |
| **B26M-SEQCTL** | 11.19 | Stage 10 | seq132 等训练窗口数控制 | sl132,p16/8,703/704 windows,lr1e-4,bs16 | 28.36 | — | — | 仍胜 seq336，但比完整 seq132 差 0.54 | 同上 | ✅ |
| **B26M-G2-P24** | 11.19 | Stage 10 | patch/stride 16/8→24/12（seq336） | sl336,p24/s12,MS,50ep,CV5,dataset=2026-10 | 32.87 ± 3.86 | — | — | Full −2.44%，Block −3.45%；未达 3% 主门槛，无稳定胜出 | `EXPERIMENT_B26M-G2_patch_scale.md` | ✅ |
| **B26M-G2-P36** | 11.19 | Stage 10 | patch/stride 16/8→36/18（seq336） | sl336,p36/s18,MS,50ep,CV5,dataset=2026-10 | 32.78 ± 3.76 | — | — | Full −2.69%；Block 最差折 +5.74%，无稳定胜出 | 同上 | ✅ |
| **B26M-G1-SL132** | 11.19 | Stage 10 | 历史长度 seq_len 336→132 | sl132,p16/s8,MS,50ep,CV5,dataset=2026-10 | **27.82 ± 3.17** | — | — | 五折全胜 E00；Full −16.94%，Block24 −20.18%；注意训练窗口数混杂 | `EXPERIMENT_B26M-G1-SL132.md` | ✅ |
| **B26M-E00** | 11.19 | Stage 10 | 2026-10 新数据 CV5 基线锚点（无参数改动） | sl336,do0.2,MS,50ep,顺序连续块5折,dataset=2026-10 | 33.62 ± 3.11 | — | — | 五折管线跑通；Block24 MAE=35.05 ± 3.92；下一步 G1 seq_len=132 | `EXPERIMENT_B26M-E00.md` | ✅ |
| **EXP-25** | 10.10 | Stage 7 | ❌**作废**：新环境基线锚点（沿用 Round 5 之前的 do0.05 旧配置） | sl336,do0.05,MS,50ep,W1(1996-08~2008-11),nt2838 | 23.37 | 11.41 | 0.777 | **不构成基线**（误用旧 ARGS，坑 34）；保留为"新环境 × do0.05"对照点。滚动 41.63（148 月，10-11 重跑） | `GPU-exp25` 分支 `EXPERIMENT_EXP-25.md` | 无 |
| **EXP-26** | 10.10 | Stage 7 | 同环境 dropout 0.05→0.2 对照（W1） | sl336,do0.2,MS,50ep,W1,nt2838 | **22.87** | 11.78 | 0.785 | 同环境 do0.2 优于 do0.05（+2.1%）；**滚动 50.29 复现记录 50.41（差 0.24%）→ "30.32 vs 50.41" 是段长差异**。**同配置跨环境对照 = EXP-18-5b（旧环境 22.62 / 滚动 50.41）** | `GPU-exp26` 分支 `EXPERIMENT_EXP-26.md` | ✅ |
| **EXP-27** | 10.10 | Stage 7 | dropout 口径验证 W2/do0.05 | sl336,do0.05,MS,50ep,W2(2008-12~2019-11),nt2986 | 21.80 | 51.62 | 0.505 | 滚动 109.62（132 月，**从头即崩**）；E_r +23.4；滚动峰 −67.8 | `GPU-dropout-abl` 分支 `EXPERIMENT_EXP-27-30_dropout_ablation.md` | ✅ |
| **EXP-28** | 10.10 | Stage 7 | dropout 口径验证 W2/do0.2 | sl336,do0.2,MS,50ep,W2,nt2986 | **20.69** | 42.98 | 0.553 | 滚动 47.95；**W2 四项指标全胜 → 口径分裂的反例** | 同上 | ✅ |
| **EXP-29** | 10.10 | Stage 7 | dropout 口径验证 W3/do0.05 | sl336,do0.05,MS,50ep,W3(2019-12~2025-10),nt3118 | 20.99 | 11.36 | 0.681 | 滚动 23.28（71 月）；E_r −72.4；滚动峰 −114.7 | 同上 | ✅ |
| **EXP-30** | 10.10 | Stage 7 | dropout 口径验证 W3/do0.2 | sl336,do0.2,MS,50ep,W3,nt3118 | **20.25** | 9.09 | 0.706 | 滚动 43.65；全步胜但滚动/E_r/滚动峰负 → 口径分裂 | 同上 | ✅ |
| **EXP-23-R2** | 10.11 | Stage 7 | block24 跨环境复跑（**评估复跑，无训练**） | 六 checkpoint（EXP-25~30）×block=24 无重叠，num_val132，段长 148/132/71 | block MAE：W1 21.95/23.55 · W2 33.54/28.44 · W3 22.86/22.17（do0.05/do0.2） | — | — | block 优于滚动在新环境复现（−47~69%，W3 do0.05 除外）；跨环境差 ≤10.6%（全步≤4% ＜ block ≤10.6% ＜ 滚动≤28%）→ block 可作跨环境辅证 | `GPU-dropout-abl`:`EXPERIMENT_block-crosenv_2026-10-11.md` §结果 | 无（评估） |
| **EXP-23-R3** | 10.11 | Stage 7 | block_size 扫描 + 轨迹集成（**评估复跑，无训练**） | 六组（3 窗口 × do0.05/0.2）× block_size ∈ {1,2,3,6,12,24}，段长 148/132/71 | 逐块长见记录；minimax（do0.2 三窗口最坏值）：bs1 50.29 ＞ bs6 40.35 ＞ bs3 36.31 ＞ bs2 34.96 ＞ bs12 31.49 ＞ **bs24 28.44** | — | — | **修正旧判断**："回填频率是主因"被推翻（block=2/3 在 4 组里优于 24）→ 正解=稳/失控双分支；**维持 block24（最不易翻车）**；多块长中位数无效（失控相关）；多起点不可部署 | `GPU-dropout-abl`:`EXPERIMENT_block-sweep_2026-10-11.md` §P2-a 结果 | 无（评估） |
| **S0 基线** | 04.08-16 | Stage 0 | MinMax基线 | 1749+,512,sl132 | — | 25.80 | — | 上限144<<216，极值压缩 | Stage 0 §0.3 | ❌ 无 |
| S0 ReLU | 04.09 | Stage 0 | Linear→ReLU | 同上 | — | ≈25.8 | — | 负值率5.56%→0% | Stage 0 §0.3 | ❌ 无 |
| S0 Huber | 04.09 | Stage 0 | MSE→Huber | 同上 | — | 27.36 | — | 无贡献（MinMax配置下） | Stage 0 §0.3 | ❌ 无 |
| S0 Softplus | 04.xx | Stage 0 | ReLU→Softplus | 同上 | — | 28.12 | — | 更差，系统性高估 | Stage 0 §0.3 | ❌ 无 |
| **实验A** | 05.06 | Stage 1 | buggy基线(drop_last) | 1867+,dm128,sl132,n16,e3 | — | 11.15 | — | 32样本，不可用 | Stage 1 §1.3 | ❌ 无 |
| **Baseline B** | 05.07 | Stage 1 | bug修复后基线 | 1867+,dm128,sl132,n16,e3,50ep | — | 13.02 | — | 峰值低估18% | Stage 1 §1.4 | ❌ 无 |
| H2 多步长 | 05.07 | Stage 2 | step 0/6/12/18/23 | 同Baseline B checkpoint | 23.91 | — | — | ⚠️ [2026-08-10提出] 口径待确认 | Stage 2 §2.1 | ❌ 无 |
| H1 滚动 | 05.07 | Stage 2 | 逐月H1滚动预测 | 同Baseline B checkpoint | — | — | — | MAE=33.13，峰顶≈54 | Stage 2 §2.2 | ❌ 无 |
| EXP-01 | 04.xx-05.13 | Stage 3 | Weather基准验证 | Weather数据集 | — | — | — | 代码环境OK | Stage 3 §3.3 | ❌ 无 |
| 分阶段 | 04.xx-05.13 | Stage 3 | 四模型阶段训练 | dm512,~200样本/阶段 | — | — | — | 过拟合，已暂停 | Stage 3 §3.3 | ❌ 无 |
| EXP-02 | 04.xx-05.13 | Stage 3 | Cycle23留出 | M mode,3特征 | — | — | — | RSE=0.196(z-score) | Stage 3 §3.3 | ❌ 无 |
| EXP-03 | 04.xx-05.13 | Stage 3 | 特征4→3 | M mode | — | — | — | year_norm无贡献 | Stage 3 §3.3 | ❌ 无 |
| EXP-04 | 04.xx-05.13 | Stage 3 | pred_len 96→132 | M mode | — | — | — | RSE=0.166-0.193 | Stage 3 §3.3 | ❌ 无 |
| **EXP-05** | 04.xx-05.13 | Stage 3 | M→MS+sl96→132+RevIN1→0 | MS mode,sl132 | — | — | — | ❌ 3变量同改，退化 | Stage 3 §3.3 | ❌ 无 |
| EXP-06 | 04.xx-05.13 | Stage 3 | 关EarlyStopping | MS mode | — | — | — | RSE=0.521，无改善 | Stage 3 §3.3 | ❌ 无 |
| EXP-07 | 04.xx-05.13 | Stage 3 | StandardScaler→MinMax | MS mode | — | — | — | RSE=0.397 | Stage 3 §3.3 | ❌ 无 |
| EXP-08 | 04.xx-05.13 | Stage 3 | GELU→ReLU | MS mode | — | — | — | RSE=0.389 ⚠️ MS下 | Stage 3 §3.3 | ❌ 无 |
| EXP-09 | 04.xx-05.13 | Stage 3 | MSE→Huber | MS mode | — | — | — | RSE=0.389=MSE ⚠️ M下未测 | Stage 3 §3.3 | ❌ 无 |
| EXP-10 | 04.xx-05.13 | Stage 3 | 回到MSE基线 | MS mode | — | — | — | RSE=0.389 | Stage 3 §3.3 | ❌ 无 |
| EXP-11 | 04.xx-05.13 | Stage 3 | Softplus+Huber | MS mode | — | — | — | RSE=0.474，更差 | Stage 3 §3.3 | ❌ 无 |
| EXP-12 | 04.xx-05.13 | Stage 3 | 1867+截断+4参数 | dm128,n16,e3,df256 | — | — | — | ❌ 5变量同改 | Stage 3 §3.3 | ❌ 无 |
| EXP-13 | 06.14 | Stage 3 | dm512基线 | 1749+,sl96,dm512,e2,n8 | 25.27 | — | 0.539 | 与EXP-14成对对照 | Stage 3 §3.3 | ❌ 无 |
| **EXP-14** | 06.14 | Stage 3 | **dm512→128（唯一干净对照）** | 1749+,sl96,dm128,e2,n8,10ep | **23.87** | **9.08** | **0.568** | 降参有泛化提升；峰值仍68.8 | Stage 3 §3.3 | ❌ 无 |
| EXP-15 | 06.14 | Stage 3 | dm128 dry run | df? ⚠️ [2026-08-10提出] 待确认 | — | — | — | RSE=0.813，无效 | Stage 3 §3.3 | ❌ 无 |
| **Level 3** | 07.13 | Stage 4 | M4+PatchTST残差预测 | dm128,sl96 | — | — | — | 退化（3.32→4.48），不可行 | Stage 4 | ❌ 无 |
| **A-sl96** | 07.17 | Stage 5 | PatchTST sl96基线 | RevIN=1,lr=0.0001,10ep | 23.87 | 9.08 | 0.568 | 复用EXP-14 | Stage 5 | ❌ 无 |
| B-sl192 | 07.17 | Stage 5 | seq_len 96→192 | RevIN=1,lr=0.0001,30ep | 22.02 | 12.30 | 0.625 | 更多上下文有边际帮助 | Stage 5 | ❌ 无 |
| C-sl336 | 07.17 | Stage 5 | seq_len 192→336 | RevIN=1,lr=0.0001,30ep | 20.54 | 10.87 | 0.692 | 信息量边际递减 | Stage 5 | ❌ 无 |
| D1-DLinear | 07.17 | Stage 5 | DLinear(ind=0) | RevIN=0,lr=0.005,30ep | 20.31 | 19.04 | 0.722 | ⚠️ 与PatchTST不可跨组比 | Stage 5 | ❌ 无 |
| D2-DLinear-I | 07.17 | Stage 5 | DLinear(ind=1) | RevIN=0,lr=0.005,30ep | **19.30** | 19.36 | **0.751** | 组内最优 ⚠️ 不可跨组比 | Stage 5 | ❌ 无 |
| **EXP-16** | 08.10 | Stage 7 | ~~Baseline B参数×1749+~~ | sl132,... | 24.02 | 18.07 | 0.553 | ❌ 无效：误用run_sunspot_fixed.py | Stage 7 | — |
| **EXP-16b** | 08.10 | Stage 7 | ~~patience 3→20~~ | 同上,pat=20 | 24.85 | 13.90 | 0.524 | ❌ 无效：同上 | Stage 7 | — |
| **EXP-16c** | 08.10 | Stage 7 | **Baseline B参数×1749+（run_longExp.py原管线）** | sl132,dm128,nh16,el3,df256,pl12,str6,MS,bs32,50ep(ES@38) | **24.54** | **11.21** | **0.532** | step0优于B(13.02)，滚动36.37差于B(33.13)，峰值-85.5。1749+宽range瓶颈 | Stage 7 | — |
| **EXP-17-0a** | 08.12 | Stage 8 | **Round 0 sl96 MS 50ep W1** | sl96,dm128,MS,50ep,W1(Cycle23) | 25.24 | 8.81 | 0.736 | 滚动43.51，E_r=-36.2 ⚠️ 最佳ckpt口径+并行，已被-r2取代 | Stage 8 | ✓ |
| **EXP-17-0b** | 08.12 | Stage 8 | **Round 0 sl336 MS 50ep W1** | sl336,dm128,MS,50ep,W1(Cycle23) | **23.87** | 11.39 | **0.769** | 滚动71.79但全步+峰值优于0a ⚠️ 最佳ckpt口径+并行，已被-r2取代 | Stage 8 | ✓ |
| **EXP-17-0a-r2** | 08.13 | Stage 8 | **Round 0 口径修正重跑 sl96 串行** | sl96,dm128,MS,50ep,W1,串行 | 24.27 | 18.21 | 0.757 | 最终模型口径。step0从8.81→18.21证实口径影响巨大 | Stage 8 | ✓ |
| **EXP-17-0b-r2** | 08.13 | Stage 8 | **Round 0 口径修正重跑 sl336 串行** | sl336,dm128,MS,50ep,W1,串行 | 26.53 | 12.87 | 0.704 | 🛑 最终模型口径。过拟合(val epoch4后恶化46轮)。门禁11.1%触发，结论反转待重审 | Stage 8 | ✓ |
| **EXP-18-1a** | 08.12 | Stage 8 | **Round 1 patch_len 16→12 (stride 8→6)** | sl336,pl12,str6,MS,50ep,W1 | 25.54 | 16.40 | 0.739 | ❌ 差基线6.9%淘汰 ⚠️ 08.14补测最佳模型口径 | Stage 8 | ✓ |
| **EXP-18-1c** | 08.12 | Stage 8 | **Round 1 patch_len 16→24 (stride 8→12)** | sl336,pl24,str12,MS,50ep,W1 | 23.53 | 13.30 | 0.775 | 优于基线1.4%<3%=无差异，维持(16,8) ⚠️ 08.14补测最佳模型口径 | Stage 8 | ✓ |
| **EXP-18-2b** | 08.14 | Stage 8 | **Round 2 e_layers 2→3** | sl336,el3,MS,50ep,W1 | 23.43 | 10.00 | 0.777 | 改善1.8%<3%无差异，维持el=2 | Stage 8 | ✓ |
| **EXP-18-2c** | 08.14 | Stage 8 | **Round 2 e_layers 2→4** | sl336,el4,MS,50ep,W1 | 23.35 | 11.88 | 0.774 | 改善2.2%<3%无差异；E_r=-11.8优35%但主指标不支持 | Stage 8 | ✓ |
| **EXP-18-3a** | 08.14 | Stage 8 | **Round 3 d_ff 2048→512** | sl336,df512,MS,50ep,W1 | 25.32 | 12.67 | 0.741 | ❌ 恶化6.1%≥5%，512容量不足 | Stage 8 | ✓ |
| **EXP-18-3b** | 08.14 | Stage 8 | **Round 3 d_ff 2048→1024** | sl336,df1024,MS,50ep,W1 | 24.83 | 14.97 | 0.752 | 恶化4.0%，趋势单调，维持2048 | Stage 8 | ✓ |
| **EXP-18-4a** | 08.14 | Stage 8 | **Round 4 d_model 128→64** | sl336,dm64,MS,50ep,W1 | 24.17 | 13.39 | 0.763 | 差1.3%但step0恶化17.6%，不采"无差异" | Stage 8 | ✓ |
| **EXP-18-4b** | 08.14 | Stage 8 | **Round 4 d_model 128→256** | sl336,dm256,MS,50ep,W1 | 24.70 | 13.67 | 0.751 | ❌ 恶化3.5%≥3%淘汰；E_r=-1.4留档 | Stage 8 | ✓ |
| **EXP-18-5a** | 08.14 | Stage 8 | **Round 5 dropout 0.05→0.1** | sl336,do0.1,MS,50ep,W1 | 22.92 | 10.56 | 0.785 | 改善4.0%≥3%，正则不足 | Stage 8 | ✓ |
| **EXP-18-5b** | 08.14 | Stage 8 | **Round 5 dropout 0.05→0.2** | sl336,do0.2,MS,50ep,W1 | **22.62** | 11.01 | **0.789** | ✅ 改善5.2%，阶段1 新基线。E_r=-24.4留档。**同配置跨环境对照 = EXP-26（新环境 22.87 / 滚动 50.29）** | Stage 8 | ✓ |
| **EXP-18-6a** | 08.14 | Stage 8 | **Round 6 gelu→relu** | sl336,relu,MS,50ep,W1 | 22.96 | 12.51 | 0.785 | 差1.5%<3%无差异，维持gelu | Stage 8 | ✓ |
| **EXP-18-7a** | 08.14 | Stage 8 | **Round 7 individual 0→1** | sl336,ind1,MS,50ep,W1 | 24.13 | 13.26 | 0.764 | ❌ 恶化6.7%≥3%，维持ind=0 | Stage 8 | ✓ |
| **EXP-19-2** | 08.14 | Stage 8 | **验证 W2(Cycle24) 最优配置** | do0.2最优配置,W2 | 20.03 | 36.00 | 0.579 | 未退化；弱周期R²/step0弱 | Stage 8 | ✓ |
| **EXP-19-3** | 08.14 | Stage 8 | **验证 W3(Cycle25部分) 最优配置** | do0.2最优配置,W3 | 21.11 | 10.12 | 0.684 | E_r=-70.2，峰值压制系统性瓶颈 | Stage 8 | ✓ |
| **EXP-20-1** | 08.14 | Stage 9 | **探索期 revin=0 诊断** | sl336,revin0,MS,50ep,W1 | 22.72 | 14.99 | 0.791 | 滚动崩溃(1967万)。机制3证伪：RevIN是滚动稳定性支柱 | Stage 9 | ✓ |
| **EXP-20-2a** | 08.15 | Stage 9 | **探索期 pred_len=12** | sl336,pl12,MS,W1 | 21.38* | 8.18 | 0.813 | 滚动52.21≈pl24。*跨pl不可比 | Stage 9 | ✓ |
| **EXP-20-2b** | 08.15 | Stage 9 | **探索期 pred_len=48** | sl336,pl48,MS,W1 | 24.05* | 21.41 | 0.756 | 滚动崩溃(37万)，pl48禁区 | Stage 9 | ✓ |
| **EXP-20-3** | 08.14 | Stage 9 | **探索期 wmse α=1.0** | sl336,wmse,MS,W1 | 25.92 | 10.09 | 0.730 | 峰值改善92%(滚动峰-2.2)但全步恶化14.6% | Stage 9 | ✓ |
| **EXP-20-4** | 08.15 | Stage 9 | **探索期 sqrt 变换** | sl336,sqrt,MS,W1 | 21.40 | 11.82 | 0.800 | 滚动改善45%(27.80)但峰值更差(-64.6) | Stage 9 | ✓ |
| **EXP-21-1** | 08.15 | Stage 9 | **探索期 pow0.7 变换** | sl336,pow07,MS,W1 | 22.15 | 14.98 | 0.793 | 滚动22.50 | Stage 9 | ✓ |
| **EXP-21-2** | 08.15 | Stage 9 | **探索期 pow2/3 变换** | sl336,pow23,MS,W1 | 22.15 | 15.35 | 0.792 | 滚动22.13(变换系最优) | Stage 9 | ✓ |
| **EXP-21-3** | 08.15 | Stage 9 | **探索期 log1p 变换** | sl336,log1p,MS,W1 | 21.85 | 7.70 | 0.769 | 全步E_r=+1.3惊人但滚动峰-47.8 | Stage 9 | ✓ |
| **EXP-22-1** | 08.15 | Stage 9 | **探索期 loss=mae** | sl336,mae,MS,W1 | 22.88 | 16.84 | 0.780 | 滚动124恶化2.5倍，mae关停 | Stage 9 | ✓ |
| **EXP-22-2** | 08.15 | Stage 9 | **探索期 wmse α=0.5** | sl336,wmse0.5,MS,W1 | 24.35 | 9.72 | 0.760 | 滚动峰-9.7(改善64%)+滚动38.87(改善23%)，折中 | Stage 9 | ✓ |
| **EXP-22-3** | 08.15 | Stage 9 | **探索期 wmse_th 阈值权重** | sl336,wmse_th,MS,W1 | 24.03 | 9.72 | 0.765 | **loss系最佳：峰-6.2(77%)+滚动33.92(33%)+低值损伤最小** | Stage 9 | ✓ |
| **EXP-22-4** | 08.15 | Stage 9 | **探索期 非对称惩罚** | sl336,asym,MS,W1 | 26.04 | 12.04 | 0.731 | 整体抬高不稳，滚动峰转高估+25.5 | Stage 9 | ✓ |
| **EXP-23-1** | 08.15 | Stage 9 | **探索期 block24无重叠（外推策略）** | 5b/19-2/19-3模型 | W1 21.29 / W2 27.28 / W3 23.75 | — | — | **三窗口优于滚动44-59%！阶段3外推策略证据** | Stage 9 | ✓ |
| **EXP-23-2** | 08.15 | Stage 9 | **探索期 block24重叠12** | 同上 | W1 58.23 / W2 56.76 / W3 56.03 | — | — | 接缝平均反而更差，重叠法放弃 | Stage 9 | ✓ |
| **EXP-24** | 08.20 | Stage 9 | **极小值专项评估（分析任务）** | 三窗口已定论模型 | — | — | — | 谷值区=模型最弱区：滚动无谷/负值崩塌，block时间±3月可用但幅度差1-2量级。阶段3谷值需专门策略 | Stage 9 | ✓ |

> ⚠️ **必须了解的坑**：
> - Baseline B (13.02) 和 EXP-14 (9.08) 的 step0 不可直接比——配置差 9 项
> - EXP-05~11 在 MS mode 下，M mode 下未验证的结论不能推广
> - ⚠️ 目录命名：`pl`=pred_len[^1]
>   不是`patch_len`！patch_len 和 stride 不在目录名中，只能从 checkpoint 读取。AI 曾将 `pl24` 误写为 `patch=24`，是错的。
> - z-score RSE 和物理 MAE 不可互推，指标不统一
>
> > 待查问题标注 `⚠️ [YYYY-MM-DD提出]`。超过 3 个月未解决的自动归档为"无法查证"。

---

## Stage 0: MinMax + 1749+ 时代（2026.04.08 — 04.16）

### 0.1 数据

| 项目 | 内容 |
|------|------|
| 数据文件 | `sunspot_with_cycle.csv`（推测，五月文档提及使用的是 1867+ 文件不同） |
| 时间范围 | 1749-2020（约 3321 个月） |
| 训练集 | 1749–1995（约 2964 个月，含峰值 398.2） |
| 测试集 | 2009–2020（132 个月，低活动期） |
| 特征列 | ssn, month_sin, month_cos, year_norm, cycle_phase（5 维） |
| 标准化 | MinMaxScaler（全局 fit，无区分 train/test） |
| 可查证性 | ⚠️ 代码和数据位于用户本机 `F:\Downloads\patchTST_main\PatchTST-main\PatchTST_supervised\` |

### 0.2 配置

| 参数 | 值 |
|------|-----|
| 模型 | PatchTST |
| seq_len | 132（11 年） |
| pred_len | 24（2 年） |
| d_model | 512 |
| n_heads | 8 |
| e_layers | 2 |
| d_ff | 2048 |
| patch_len | 12 |
| stride | 6 |
| revin | 0 |
| batch_size | 32 |
| learning_rate | 0.0001 |
| patience | 10 |
| train_epochs | 50 |
| seed | ? 待确认 |
| 训练入口脚本 | ? 待确认 (run_longExp.py 或 run_sunspot_fixed.py) |
| 可查证性 | ⚠️ 本机存档 |

**代码改动记录（来源：用户 2026.04.16 文档）：**
- `models/PatchTST.py` 第 95 行：添加 `x = F.relu(x)  #2026.04.09添加`
- `run_longExp.py` 第 63 行：`default='huber'  #0206.04.09修改`
- 操作顺序：先加 ReLU，后改默认 Loss

**训练命令**：⚠️ 待补充（位于用户本机）

### 0.3 实验结果

Five experiments, all under MinMax normalization, all evaluated on the same test set (2009→2020, 132 months):

| 实验 | Loss | 激活 | MAE (物理) | RMSE | 预测最小值 | 预测最大值 | 负值率 | 出处 |
|------|------|------|-----------|------|-----------|-----------|--------|------|
| MinMax 基线 | MSE | Linear | 25.80 | 34.98 | -11.99 | 144.21 | 5.56% | 用户 04.16 文档 |
| 声称 ReLU | MSE | ReLU | — | — | 0.00 | ~144 | 0% | 用户 04.16 文档 |
| Huber_Test | Huber | ReLU | 27.36 | 36.51 | 0.00 | 140.82 | 0% | 用户 04.16 文档 |
| 实验 D | Huber | ReLU | 27.36 | 36.51 | 0.00 | 140.82 | 0% | 用户 04.16 文档 |
| Softplus_Huber | Huber | Softplus | 28.12 | 35.66 | 9.20 | 126.73 | 0% | 用户 04.16 文档 |

测试集物理范围：[0.20, 216.00]

数据来源标注：「用户 04.16 文档」指用户 2026.04.16 提供的阶段总结报告。具体计算方式和 scaler 参数待确认。

### 0.4 关键发现与结论

- ReLU 消除负值（5.56% → 0%）
- Huber Loss 在已有 ReLU 时无额外贡献（结果与 MSE+ReLU 几乎相同）
- Softplus 不适用（引入系统性高估，上限从 ~144 降至 ~126）
- **所有配置预测上限均远低于真实峰值 216**，根因判断为 MinMax 归一化受 398.2 极值压缩
- 下一步计划：换 Log / Box-Cox 归一化

### 0.5 探索目标

【留空】

### 0.6 收获

【留空】

### 0.7 不足

【留空】

---

## Stage 1: 1867+ Baseline B 确立（2026.05.06 — 05.07）

### 1.1 数据

| 项目 | 内容 |
|------|------|
| 数据文件 | `sunspot_1867-02_2025-10_original_sincos.csv` |
| 服务器路径 | `/root/code/patchTST-sunspot-prediction/PatchTST_supervised/dataset/sunspot_1867-02_2025-10_original_sincos.csv` |
| 时间范围 | 1867-02 到 2025-10（1905 个月） |
| 训练集 | 1867-02 到 2008-12（1703 个月） |
| 验证集 | 2009-01 到 2019-12（132 个月） |
| 测试集 | 2020-01 到 2025-10（70 个月） |
| 特征列 | date, ssn, month_sin, month_cos（4 列） |
| 归一化 | z-score（StandardScaler，fit on train only）+ RevIN（模型内部） |
| 可查证性 | ✓ 数据文件在服务器上可查；⚠️ 训练代码和 checkpoint 在本机 |

### 1.2 配置

| 参数 | 值 |
|------|-----|
| 模型 | PatchTST |
| Head | **Linear**（无激活函数） |
| seq_len | 132（11 年） |
| pred_len | 24（2 年） |
| d_model | 128 |
| n_heads | 16 |
| e_layers | 3 |
| d_ff | 256 |
| patch_len | **12**（目录名写 16，实际 checkpoint 存的是 12） |
| stride | **6**（目录名写 8，实际 checkpoint 存的是 6） |
| revin | 1 |
| dropout | 0.05 |
| fc_dropout | 0.05 |
| head_dropout | 0.0 |
| 优化器 | Adam |
| learning_rate | 0.0001 |
| epochs | 50 |
| seed | ? 待确认 |
| 训练入口脚本 | ? 待确认 (run_longExp.py 或 run_sunspot_fixed.py) |
| 可查证性 | ⚠️ 代码在本机 |

**代码 bug 修复记录（来源：用户 2026.05.06 文档）：**
1. `data_factory.py`：`drop_last=True` → `drop_last=False`（否则测试集丢弃最后 15 个样本）
2. `exp_main.py`：`np.array(preds)` → `np.concatenate(preds, axis=0)`（否则 batch 拼接报错）

**训练命令**：⚠️ 待补充（位于用户本机）

### 1.3 实验 A（buggy，drop_last=True）

| 指标 | 数值 | 出处 |
|------|------|------|
| 测试样本数 | 32（47 − 15 被丢弃） | 用户 05.06 文档 |
| 预测覆盖 | 2020-01 ~ 2022-08 | 用户 05.06 文档 |
| 物理 MAE | 11.15 | 用户 05.06 文档 |
| 物理 RMSE | 12.71 | 用户 05.06 文档 |
| 预测范围 | [0.9, 93.5] | 用户 05.06 文档 |
| 真实范围 | [0.2, 96.5] | 用户 05.06 文档 |

### 1.4 实验 B（完整基线，bug fixed）

| 指标 | 数值 | 出处 |
|------|------|------|
| 测试样本数 | 47 | 用户 05.06 文档 |
| 预测覆盖 | 2020-01 ~ 2023-11 | 用户 05.06 文档 |
| 物理 MAE | 13.02 | 用户 05.06 文档 |
| 物理 RMSE | 16.66 | 用户 05.06 文档 |
| 峰值真实值 | 160.5 | 用户 05.06 文档 |
| 峰值预测值 | 131.3（低估 ~18%） | 用户 05.06 文档 |
| z-score MAE | ? 待查证（用户本机 npy） | — |
| 负值预测率 | 0% | 用户 05.06 文档 |

**Checkpoint 路径**（来源：用户 05.06 文档）：
```
checkpoints/Baseline_1867plus_D128_RevIN1_Linear_PatchTST_custom_ftMS_sl132_ll48_pl24_dm128_nh16_el3_dl1_df256_fc1_ebtimeF_dtTrue_Baseline_1867plus_D128_RevIN1_Linear_0/full_checkpoint.pth
```

**Results 路径**（来源：用户 05.06 文档）：
```
F:\Downloads\patchTST_main\PatchTST-main\PatchTST_supervised\results\Baseline_1867plus_D128_RevIN1_Linear_PatchTST_custom_ftMS_sl132_ll48_pl24_dm128_nh16_el3_dl1_df256_fc1_ebtimeF_dtTrue_Baseline_1867plus_D128_RevIN1_Linear_0\
```

### 1.5 关键发现与结论

- 低值区（SSN < 50）拟合良好
- 高值区系统性低估（真实 160.5 → 预测 131.3）
- Step 23 预测在 2024-2025 段完全平坦化，丢失上升趋势
- 诊断：Linear head 在 pred_len=24 的任务难度下碰到了能力上限
- 建议：从 A1（ReLU head）开始改进

### 1.6 数据来源—结果出处对照

| 结果 | 数值 | 出处 |
|------|------|------|
| 物理 MAE=13.02 | step 0 物理 MAE（用户 5 月原始记录确认） | 用户 05.06/05.07 文档，npy 在 F:\Downloads |
| 物理 RMSE=16.66 | 全 47 窗口物理 RMSE | 同上 |
| 峰值低估 18% | 真实 160.5 → 131.3 | 同上 |
| z-score MAE | ? 待查证 | — |

### 1.7 探索目标

【留空】

### 1.8 收获

【留空】

### 1.9 不足

【留空】

---

## Stage 2: H1/H2 诊断 + A-H 清单（2026.05.07 — 05.15）

基于 Stage 1 实验 B 的同一个 checkpoint（未重新训练）。

### 2.1 H2 多步长视图

用 `pred.npy`（47 samples × 24 steps）中 step 0/6/12/18/23 的预测值分别画曲线。

- step 越大 → 曲线越平坦，退化是渐进式的
- 没有任何一条线能完整覆盖 2020-2025
- 全步平均 MAE = 23.91 ⚠️ 待确认计算口径：全部 47×24=1128 个预测点，还是仅取了 step 0/6/12/18/23 五个位置的 47×5=235 个点？这决定了能否与 EXP-14 的全步 23.87 直接比较。（来源：用户 05.07 文档）

### 2.2 H1 逐月滚动预测

每次只取 step 0，推进 1 个月后更新输入。

- 全周期（2020-01 ~ 2025-10）MAE = 33.13（来源：用户 05.07 文档）
- 初期 MAE ≈ 24，峰顶期 MAE ≈ 54
- 结论：模型对自身输出的微小误差极其敏感

### 2.3 学长 24-step block 建议

每次取全部 24 个预测值，每隔 24 个月向前推进。

- 2020-01 ~ 2021-12（24 个月，全真实输入）
- 2022-01 ~ 2023-12（24 个月，输入中 18% 是预测值）
- 2024-01 ~ 2025-12（24 个月，输入中 36% 是预测值）
- 覆盖范围解决了，但失真速度更快
- 这是 Stage 3 转向 M4 路线的前序工作

### 2.4 A-H 改进清单

| 维度 | 编号 | 改动 |
|------|------|------|
| A. Head | A1 | Linear → ReLU head |
| | A2 | 增大 hidden dim |
| B. Backbone | B1 | d_model 128→256 |
| | B2 | encoder layers 增加 |
| C. Training | C1-C5 | epochs/scheduler/lr |
| D. Loss | D1 | 高值区加权 Loss |
| | D2 | Huber Loss |
| E. Data | E1 | Log 变换 |
| | E2-E4 | 过采样、增强 |
| F. Post | F1 | 线性校准 |
| G. Long | G1-G3 | 换模型/Ensemble |
| H. Coverage | H1-H4 | 滚动/缩短 seq/pred |

05.07 建议第一优先级为 A1（ReLU head）+ D1（高值加权 Loss）。

### 2.5 05.15 完整项目总结

用户产出最终版项目文档，包含配置、结果、代码路径、改进方向。文档位于用户本机。

### 2.6 探索目标

【留空】

### 2.7 收获

【留空】

### 2.8 不足

【留空】

---

## Stage 3: 15 次实验（2026.04.xx — 06.14）

> ⚠️ 时间线澄清：EXP-01~12 在 04.xx-05.13 期间完成（穿插于 Stage 0-2）；EXP-13~15 在 05.18-06.14 完成（配置变更后 + M4 路线引入）。<br>
> 05.18 同时发生两件事：用户转向 M4 路线（§3.1）+ PatchTST 配置系统性变更（§3.2）。但 EXP-01~12 在此变更之前，配置属于前一期。仅 EXP-13~15 使用了新配置。

### 3.1 学长 M4 Waldmeier 方案引入

用户 05.18 起转向学长博士的 M4 Waldmeier 参数化曲线方案。

- M4 代码位于（服务器）：`PatchTST_supervised/shixiong_m4/coding/solar_cycle_optimization_framework_package(1)/`
- M4 方案逻辑：Waldmeier Gamma 曲线（4 参数：A 峰值振幅, tp 上升时间, alpha 不对称参数, floor 基础噪声），通过早期 36 个月观测拟合参数，绘制完整曲线
- M4 Cycle 25 预报 MAE = 3.32（远优于 PatchTST 基线，来源：AGENTS.md）

### 3.2 PatchTST 配置变更记录

M4 方案引入后，PatchTST 侧的实验配置发生了系统性变更：

#### 数据变更

| 项目 | Stage 1-2 | Stage 3 →
|------|-----------|----------|
| 数据文件 | `sunspot_1867-02_2025-10_original_sincos.csv` | `sunspot_with_cycle.csv` |
| 时间范围 | 1867-2025（1905 月） | 1749-2025（3321 月） |
| 训练集行数 | 1703 | 3119 |
| 列数 | 4 (date, ssn, sin, cos) | 8 (year, month, ssn, date, sin, cos, year_norm, cycle_phase) |
| 可查证性 | ⚠️ 本机 | ✓ 服务器 `/root/code/patchTST-sunspot-prediction/PatchTST_supervised/dataset/sunspot_with_cycle.csv` |

#### 模型参数变更

| 参数 | Stage 1-2 | Stage 3 → |
|------|-----------|----------|
| seq_len | 132 | **96** |
| n_heads | 16 | **8** |
| e_layers | 3 | **2** |
| d_ff | 256 | **2048** |
| patch_len | 12 | **16** |
| stride | 6 | **8** |
| dropout | 0.05 | 0.2（默认） |
| epochs | 50 | **10** |
| 可查证性 | ⚠️ 本机 | ✓ 服务器 |

变更原因：? 无文档记录

#### ⚠️ 目录命名规则的已知坑

PatchTST 实验目录名中：
- `sl` = seq_len（序列长度）
- `pl` = pred_len（预测长度）
- `ll` = label_len（标签长度）
- `dm` = d_model
- `nh` = n_heads
- `el` = e_layers
- `df` = d_ff

**patch_len 和 stride 不在目录名中。** 唯一确认方式是从 checkpoint `.pth` 文件中读取 `PatchTST_backbone.patch_len` 和 `PatchTST_backbone.stride`。历史文档中凡标注了 patch_len 却未注明"checkpoint 读取"的，均为推测，不可靠。

例如 Baseline B（Stage 1）的目录名不含 patch_len，但 05.07 从 checkpoint 确认实际值为 patch_len=12, stride=6（目录名中有 `pl24`，那是 pred_len=24，不是 patch_len）。

### 3.3 15 次实验记录

数据来源：`/root/code/patchTST-sunspot-prediction/result.txt`（69 行）
附加结果：`/root/code/patchTST-sunspot-prediction/PatchTST_supervised/result.txt`（1 行，dry run）

注：以下 z-score MAE/MSE/RSE 均来自 result.txt。物理 MAE 来自 AGENTS.md 记录或 npy 反算。

#### 阶段 1：代码验证

| 实验 | 名称 | result.txt 行 | MSE(z) | MAE(z) | RSE | 说明 |
|------|------|--------------|--------|--------|-----|------|
| EXP-1 | weather_96_96 | 1-9 (3 runs) | 0.186 | 0.227 | 0.569 | Weather 基准数据集，代码验证通过 |

#### 阶段 2：分阶段训练探索

Recorded in project_summary_2026-07-17.md as "Phase Training" — three cycle division methods with four-stage independent training + rolling concatenation. Results and models were on a worktree branch, not on this main branch. See project_docs/project_summary for details: rise MAE=40.4, peak MAE=51.8, decline MAE=36.7, trough MAE=6.3.

#### 阶段 3：全量数据 + M mode 早期尝试

| 实验 | 名称 | result.txt 行 | MSE(z) | MAE(z) | RSE | 说明 |
|------|------|--------------|--------|--------|-----|------|
| EXP-2 | sunspot_cycle_epoch10 | 10-15 (2 runs) | 0.087~0.097 | 0.110~0.111 | 0.196~0.204 | Cycle 23 留出测试 |
| EXP-3 | sunspot_feat3_epoch10 | 16-17 | 0.090 | 0.121 | 0.197 | 特征 4→3 列 |
| EXP-4 | sunspot_96_132 | 19-23 (2 runs) | 0.042~0.057 | 0.116~0.158 | 0.166~0.193 | pred_len 96→132 |

#### 阶段 4：MS mode 消融（死路）

全部 MS mode (ftMS)，sl=132。⚠️ patch_len 未在目录名中记录，不能确认；Baseline B 同期 sl=132 时 checkpoint 读出的 patch_len=12。

| 实验 | 名称 | result.txt 行 | MSE(z) | MAE(z) | RSE | 说明 |
|------|------|--------------|--------|--------|-----|------|
| EXP-5 | Sunspot_PatchTST_MS | 25-29 (2 runs) | 0.090~0.152 | 0.227~0.289 | 0.495~0.645 | M→MS（一次改 3 变量） |
| EXP-6 | Sunspot_PatchTST_MS_NoES | 31-32 | 0.099 | 0.234 | 0.521 | 关 EarlyStopping |
| EXP-7 | Sunspot_PatchTST_MS_MinMax | 34-35 | 0.002 | 0.031 | 0.397 | StandardScaler→MinMax |
| EXP-8 | Sunspot_PatchTST_ReLU_Test | 37-38 | 0.002 | 0.030 | 0.389 | GELU→ReLU |
| EXP-9 | Sunspot_Huber_Test | 40-41 | 0.002 | 0.030 | 0.389 | MSE→Huber |
| EXP-10 | Sunspot_Baseline_MSE | 43-44 | 0.002 | 0.030 | 0.389 | 回到 MSE baseline |

EXP-9 的关键发现：Huber loss 的 RSE 和 MSE 完全一样（0.389），瓶颈不在 loss 形式。

| 实验 | 名称 | result.txt 行 | MSE(z) | MAE(z) | RSE | 说明 |
|------|------|--------------|--------|--------|-----|------|
| EXP-11 | Sunspot_Softplus_Huber | 46-50 (2 runs) | 0.002~0.002 | 0.040~0.040 | 0.473~0.474 | Softplus+Huber，更差 |

#### 阶段 5：1867+ 截断（死路）

| 实验 | 名称 | result.txt 行 | MSE(z) | MAE(z) | RSE | 说明 |
|------|------|--------------|--------|--------|-----|------|
| EXP-12 | Baseline_1867plus_D128_RevIN1_Linear | 52-62 (4 runs) | 0.107~0.215 | 0.249~0.337 | 0.524~0.643 | 1867+ 截断 + dm128 + nh16 + el3 + df256（同时改多变量） |

#### 阶段 6：单变量对照

| 实验 | 名称 | result.txt 行 | MSE(z) | MAE(z) | RSE | 物理 MAE | 物理 RMSE | R² | 出处 |
|------|------|--------------|--------|--------|-----|----------|-----------|-----|------|
| EXP-13 | dm512 基线 | 64-65 | 0.085 | 0.141 | 0.316 | 25.27 | 34.41 | 0.539 | result.txt + AGENTS.md |
| **EXP-14** ✓ | **dm128 基线（历史锚点；"当前基线"见工程状态表，本文件不写"当前"）** | **67-68** | **0.079** | **0.125** | **0.304** | **23.87** | **33.29** | **0.568** | result.txt + npy 反算 |
| EXP-15 | dm128 dry run | PatchTST_supervised/result.txt:1-2 | 0.565 | 0.563 | 0.813 | — | — | — | ⚠️ 待确认 d_ff（2048 还是 256？如为 256 则与 EXP-14 同时改变了 dm+df 两个变量） |

**EXP-14 误差分层（来源：AGENTS.md）：**
- SSN 0-50: MAE=6.6
- SSN 50-100: MAE=12.4
- SSN 100-150: MAE=27.1
- SSN >150: MAE=68.8

**EXP-14 npy 数据（✓ 服务器可查）：**

| 指标 | z-score 值 | 物理值 |
|------|-----------|--------|
| MAE (全 47 步平均) | 0.125 | 23.87 |
| MAE (step 0 only) | 0.052 | 9.08 |
| R² | — | 0.568 |

反算代码：
```python
import numpy as np; import pandas as pd
from sklearn.preprocessing import StandardScaler
df = pd.read_csv('PatchTST_supervised/dataset/sunspot_with_cycle.csv')
scaler = StandardScaler(); scaler.fit(df['ssn'].values[:3119].reshape(-1,1))
pred_z = np.load('results/sunspot_PatchTST_custom_ftM_sl96_ll48_pl24_dm128_nh8_el2_dl1_df2048_fc1_ebtimeF_dtTrue_test_0/pred.npy')
true_z = np.load('results/sunspot_PatchTST_custom_ftM_sl96_ll48_pl24_dm128_nh8_el2_dl1_df2048_fc1_ebtimeF_dtTrue_test_0/true.npy')
pred_phy = scaler.inverse_transform(pred_z[:,:,2].reshape(-1,1)).reshape(47,24)
true_phy = scaler.inverse_transform(true_z[:,:,2].reshape(-1,1)).reshape(47,24)
mae_all = np.mean(np.abs(pred_phy - true_phy))    # 23.87
mae_s0  = np.mean(np.abs(pred_phy[0] - true_phy[0]))  # 9.08
```

Files:
- pred.npy: `/root/code/patchTST-sunspot-prediction/results/sunspot_PatchTST_custom_ftM_sl96_ll48_pl24_dm128_nh8_el2_dl1_df2048_fc1_ebtimeF_dtTrue_test_0/pred.npy`
- true.npy: `/root/code/patchTST-sunspot-prediction/results/sunspot_PatchTST_custom_ftM_sl96_ll48_pl24_dm128_nh8_el2_dl1_df2048_fc1_ebtimeF_dtTrue_test_0/true.npy`

### 3.4 Level 2 相关代码（服务器上）

M4 包络代码路径：`/root/code/patchTST-sunspot-prediction/PatchTST_supervised/shixiong_m4/coding/solar_cycle_optimization_framework_package(1)/`

### 3.5 探索目标

【留空】

### 3.6 收获

【留空】

### 3.7 不足

【留空】

---

## Stage 4: Level 3 残差预测（2026.07.13）

### 4.1 方案设计

- M4 Waldmeier 生成 Gamma 曲线（物理基线）
- PatchTST 预测 SSN 与 M4 包络之间的残差
- 训练用 best-fit 残差，测试期望降低 M4 预报误差

### 4.2 配置

延续 Stage 3 EXP-14 配置（dm128, seq=96, pred=24, patch16/8）。

代码位于 worktree：`/root/code/patchTST-sunspot-prediction-level3/`

关键代码文件（来源：AGENTS.md）：
- `PatchTST_supervised/prepare_level3_residual.py` — M4 校准 + 预报 + 残差生成
- `PatchTST_supervised/eval_level3_residual.py` — 残差预测评估

### 4.3 结果

来源：`/root/code/patchTST-sunspot-prediction-level3/result.txt` line 70-74

| 运行 | MSE(z) | MAE(z) | RSE |
|------|--------|--------|-----|
| run 1 | 0.111 | 0.154 | 0.384 |
| run 2 | 0.149 | 0.162 | 0.449 |

物理 MAE：M4 alone = 3.32，M4 + PatchTST 残差 = 4.48（退化）（来源：AGENTS.md）

### 4.4 失败原因分析

记录于 AGENTS.md：
> best-fit 包络的残差（训练集 std=10.16）无预测信号——每个周期 Gamma 偏差是独有不重复的结构。PatchTST 学到的是输出均值≈0，叠加到 M4 预报上只加噪声。

### 4.5 探索目标

【留空】

### 4.6 收获

【留空】

### 4.7 不足

【留空】

---

## Stage 5: 天花板探测（2026.07.17）

### 5.1 目的

探测纯数据驱动方法在太阳黑子预测中的性能表现：
1. 信息量饱和：seq_len 96→192→336
2. 模型结构：DLinear vs DLinear-I vs PatchTST

### 5.2 实验矩阵

代码位于 worktree：`/root/code/patchTST-sunspot-prediction-ceiling-probe/`

数据文件：`sunspot_with_cycle.csv`（Stage 3 的 1749+ 版本）
数据切分：同 Stage 3（train 3119 / val 132 / test 70）

#### 五组实验

| 实验 | 模型 | seq_len | 归一化 | lr | epoch | 训练脚本 | 日志文件 | ✓ 可查证 |
|------|------|---------|--------|-----|-------|---------|---------|---------|
| A | PatchTST | 96 | RevIN=1 | 0.0001 | 10 | run_sunspot_fixed.py | — | ✓ (npy + result.txt) |
| B | PatchTST | 192 | RevIN=1 | 0.0001 | 30 | run_seq192.py | log_seq192.txt | ✓ |
| C | PatchTST | 336 | RevIN=1 | 0.0001 | 30 | run_seq336.py | log_seq336.txt | ✓ |
| D1 | DLinear (ind=0) | 96 | RevIN=0, affine=0 | 0.005 | 30 | run_dlinear.py | log_dlinear.txt | ✓ |
| D2 | DLinear-I (ind=1) | 96 | RevIN=0, affine=0 | 0.005 | 30 | run_dlinear_i.py | log_dlinear_i.txt | ✓ |

**DLinear-I 完整参数（来源：log_dlinear_i.txt）：**
```
model=DLinear, seq_len=96, pred_len=24, enc_in=3, seed=2021
d_model=128, e_layers=2, d_ff=2048, kernel_size=25
revin=0, affine=0, individual=1, moving_avg=25
es=16, patience=5, epoch=30, lr=0.005, loss=mse, dropout=0.05
train=3000 samples, val=109, test=47
```

**统一参数（A-E）：** pred_len=24, enc_in=3, seed=2021, bs=16

**各组不同的关键参数：**
- A 组 lr=0.0001, 10 epochs；B-C 组 lr=0.0001, 30 epochs；D1-D2 组 lr=0.005, 30 epochs
- A-C 组 RevIN=1；D1-D2 组 RevIN=0, affine=0

### 5.3 结果

来源：`/root/code/patchTST-sunspot-prediction-ceiling-probe/result.txt` + npy 反算（反算代码同 §3.3 EXP-14 的方法，StandardScaler fit on 3119 train samples）

| 实验 | result.txt 行 | MSE(z) | MAE(z) | step 0 物理 MAE | 全步 物理 MAE | R² |
|------|--------------|--------|--------|----------------|-------------|-----|
| A PatchTST sl96 | 67-68 (复用 EXP-14) | 0.079 | 0.125 | **9.08** | 23.87 | 0.568 |
| B PatchTST sl192 | 76-77 | 0.069 | 0.120 | **12.30** | 22.02 | 0.625 |
| C PatchTST sl336 | 79-80 | 0.057 | 0.112 | **10.87** | 20.54 | 0.692 |
| D1 DLinear ind=0 | 70-71 | 0.051 | 0.106 | 19.04 | 20.31 | 0.722 |
| D2 DLinear-I ind=1 | 73-74 | 0.046 | 0.094 | 19.36 | **19.30** | **0.751** |

npy 文件路径（✓ 服务器可查）：
- A: `results/sunspot_PatchTST_custom_ftM_sl96_ll48_pl24_dm128_nh8_el2_dl1_df2048_fc1_ebtimeF_dtTrue_test_0/pred.npy`
- B: `results/ceiling_seq192_PatchTST_custom_ftM_sl192_ll48_pl24_dm128_nh8_el2_dl1_df2048_fc1_ebtimeF_dtTrue_ceiling_seq192_0/pred.npy`
- C: `results/ceiling_seq336_PatchTST_custom_ftM_sl336_ll48_pl24_dm128_nh8_el2_dl1_df2048_fc1_ebtimeF_dtTrue_ceiling_seq336_0/pred.npy`
- D1: `results/ceiling_dlinear_DLinear_custom_ftM_sl96_ll48_pl24_ceiling_dlinear_0/pred.npy`
- D2: `results/ceiling_dlinear_i_DLinear_custom_ftM_sl96_ll48_pl24_ceiling_dlinear_i_0/pred.npy`

### 5.4 可比性说明

⚠️ **重要：PatchTST（A-C 组）和 DLinear（D1-D2 组）不可直接跨组比数值。**

不可比原因：
| 差异 | PatchTST 组 | DLinear 组 |
|------|------------|-----------|
| 归一化 | RevIN=1（模型内部 normalize + denormalize） | RevIN=0, affine=0（不归一化，依赖 StandardScaler 预处理） |
| 学习率 | 0.0001 | 0.005（50 倍差异） |
| 训练轮数 | 10 (sl96) / 30 (sl192/336) | 30 |
| 架构 | Transformer + patching + self-attention | Linear decomposition + linear layers |

**可比性总结：**
- A vs B vs C（PatchTST 内部）：可比 ✓，可讨论 seq_len 的影响
- D1 vs D2（DLinear 内部）：可比 ✓，可讨论 individual 通道独立的影响
- PatchTST vs DLinear：不可直接比 ✗（归一化、lr、架构均不同）

**之前 AGENTS.md 和 project_summary 中记录的「DLinear-I 全面超过 PatchTST (MAE=19.30 vs 20.54)」「硬天花板 MAE≈19.30」是基于跨组比较得出的，前提不成立，需修正。**

各组内部结论：
- PatchTST 组：seq_len 从 96→336，全步 MAE 从 23.87→20.54。更多上下文有帮助但边际递减
- DLinear 组：individual=1（每通道独立线性层）比 individual=0 更好（19.30 vs 20.31）
- PatchTST sl96 step 0（MAE=9.08）是其最佳单次预测
- DLinear-I 全步平均（MAE=19.30）是全步口径下最低

### 5.5 探索目标

【留空】

### 5.6 收获

【留空】

### 5.7 不足

【留空】

---

## Stage 6: Phase 0 文献奠基（2026.07.23 — 08.09）

### 6.1 文献清单

14 篇文献位于：`/root/code/patchTST-sunspot-prediction/literature/`

| # | 文件名 | 论文 |
|---|--------|------|
| 1 | `太阳黑子，来源可疑lrsp-2015-4.pdf` | Hathaway (2015) The Solar Cycle |
| 2 | `s41116-020-0022-z.pdf` | Petrovay (2020) Solar cycle prediction |
| 3 | `2205.13504v3.pdf` | DLinear (Zeng et al., AAAI 2023) |
| 4 | `2211.14730v2.pdf` | PatchTST (Nie et al., ICLR 2023) |
| 5 | `数据处理/Solar cycle prediction using a long short-term memory...` | Wang et al. (2021) RAA |
| 6 | `Forecasting_Sunspot_Time_Series_Using_Deep_Learnin.pdf` | Pala & Atici (2019) Solar Phys |
| 7 | `Forecasting_Solar_Cycle_25_Using_Deep_Neural_Netwo.pdf` | Benson et al. (2020) Solar Phys |
| 8 | `1-s2.0-S0273117724000371-main.pdf` | Kumar & Kumar (2024) ASR |
| 9 | `s11207-025-02510-3.pdf` | Kumar & Kumar (2025) Solar Phys |
| 10 | `stab1159.pdf` | Xiong et al. (2021) MNRAS |
| 11 | `A New Declining Phase Precursor and an Early Prediction of Cycle 26 Maximum.pdf` | Chapman (2026) ApJ |
| 12 | `s11207-025-02577-y.pdf` | Gerçeker et al. (2025) Solar Phys |
| 13 | `ARIMA预测第二十五周太阳黑子数月均值(1).pdf` | ARIMA 预测（中文） |
| 14 | `太阳黑子第25期的统计预报(5)(2).docx` | 中文统计预报（未成功解析） |

### 6.2 阅读笔记产出

- `literature/literature_reading_notes.md` — 14 篇论文精读摘要 + 横向对比
- `literature/literature_reading_notes_detailed.md` — 13 篇论文完整结构化详注（三句话、实验设计、精度数值、方法论判断）
- 中文 docx 文件未成功解析文本

### 6.3 探索目标

【留空】

### 6.4 收获

【留空】

### 6.5 不足

【留空】

---

---

## Stage 7: 新 Baseline B 复现 — EXP-16c（2026.08.10）

> ⚠️ EXP-16 和 EXP-16b 已宣告无效（误用 run_sunspot_fixed.py 而非原管线 run_longExp.py）。EXP-16c 是唯一有效版本。

### 目的

用 run_longExp.py（原管线）+ Baseline B 严格参数在 1749+ 数据上复现基线。

### 配置

| 参数 | EXP-16c | EXP-14 | 原始 Baseline B |
|------|--------|--------|----------------|
| 训练脚本 | run_longExp.py | run_longExp.py | run_longExp.py |
| 数据 | 1749+ (3321月) | 1749+ (3321月) | 1867+ (1905月) |
| features | MS | M | MS |
| seq_len | 132 | 96 | 132 |
| n_heads | 16 | 8 | 16 |
| e_layers | 3 | 2 | 3 |
| d_ff | 256 | 2048 | 256 |
| patch_len | 12 | 16 | 12 |
| stride | 6 | 8 | 6 |
| batch_size | 32 | 16 | 32 |
| epochs | 50 (ES@38) | 10 | 50 (ES@31) |
| itr | 1 | 1（推测） | 2（仅test第2轮） |

### 结果

| 指标 | EXP-16c | EXP-14 | dm512 | 原始 Baseline B |
|------|--------|--------|-------|----------------|
| step0 MAE | 11.21 | 9.08 | — | 13.02 |
| 全步 MAE | 24.54 | 23.87 | 25.27 | 23.91 |
| R² | 0.532 | 0.568 | 0.539 | — |
| E_r | -85.5 | -75.8 | — | -29.2 |
| **滚动 MAE** | **36.37** | 149.92 | 23.12 | 33.13 |
| 训练 epochs | 38 (ES@20) | 10 | 10 | 31 (ES@100) |

### 结论

**run_longExp.py 原管线复现成功。** step0=11.21 优于原始 Baseline B（13.02，1867+ 数据），说明 seq=132 + nh16 + el3 的架构在更宽数据上也有效。但滚动=36.37 差于原始 B（33.13）。峰值-85.5 与 EXP-14（-75.8）同量级。2026-11-21 复核后，不再把该现象单独归因于 StandardScaler；Scaler 是线性可逆变换，峰幅问题需结合任务权重、外推和模型能力解释。

**配置文件**：见 project_docs/EXP-16c_experiment.md。checkpoint 在 `checkpoints/sunspot_...EXP-16c_0/`（run_longExp.py 路径，非 PatchTST_supervised/checkpoints/）。

---

## 附录 A: 配置对比总表

| 参数 | Stage 0 (Apr) | Stage 1-2 (May) | Stage 3-5 (Jun-Jul) |
|------|---------------|-----------------|---------------------|
| 数据文件 | ? | sunspot_1867-02_2025-10_original_sincos.csv | sunspot_with_cycle.csv |
| 时间范围 | 1749-2020 | 1867-2025 | 1749-2025 |
| 训练集行 | ~2964 | 1703 | 3119 |
| 特征数 | 5 | 4 | 3 (有效使用) |
| 归一化 | MinMax | z-score + RevIN=1 | z-score + RevIN=1 |
| seq_len | 132 | 132 | 96 |
| pred_len | 24 | 24 | 24 |
| d_model | 512 | 128 | 128 |
| n_heads | 8 | 16 | 8 |
| e_layers | 2 | 3 | 2 |
| d_ff | 2048 | 256 | 2048 |
| patch_len | 12 | 12 | 16 |
| stride | 6 | 6 | 8 |
| dropout | ? | 0.05 | 0.2 |
| epoch | 50 | 50 | 10/30 |

## 附录 B: 结果数值总表

| 实验 | 评估方式 | z-score MAE | 物理 MAE | R² | 出处 |
|------|---------|------------|----------|-----|------|
| Apr MinMax 基线 | ? | — | 25.80 | — | 用户 04.16 文档 |
| Apr MSE+ReLU | ? | — | — | — | 用户 04.16 文档 |
| May 实验 B | step 0 | ? | 13.02 | — | 用户 05.06 文档 |
| May H2 全步平均 | 全 47 步 ⚠️ 待确认计算口径 | — | 23.91 | — | 用户 05.07 文档 |
| May H1 滚动 | 全 70 个月 | — | 33.13 | — | 用户 05.07 文档 |
| Jun dm512 (EXP-13) | 全 47 步 | 0.141 | 25.27 | 0.539 | result.txt + AGENTS |
| Jun dm128 (EXP-14) | 全 47 步 | 0.125 | 23.87 | 0.568 | result.txt + npy 反算 |
| Jun dm128 (EXP-14) | step 0 | 0.052 | **9.08** | — | npy 反算 |
| Jul DLinear-I | 全 47 步 | 0.094 | 19.30 | 0.751 | result.txt + npy 反算 |
| Jul DLinear-I | step 0 | — | 19.36 | — | npy 反算 |
| Jul PatchTST sl336 | 全 47 步 | 0.112 | 20.54 | 0.692 | result.txt + npy 反算 |
| Jul PatchTST sl336 | step 0 | — | 10.87 | — | npy 反算 |
| Jul PatchTST sl192 | 全 47 步 | 0.120 | 22.02 | 0.625 | result.txt + npy 反算 |
| Jul M4 Waldmeier | Cycle 25 | — | 3.32 | — | AGENTS.md |
| Jul Level 3 残差 | ? | 0.154~0.162 | 4.48 | — | result.txt + AGENTS |
| **Aug EXP-17-0a (sl96)** | W1 全 125 步, MS | 0.371 | 25.24 | 0.736 | result.txt + npy 反算 |
| **Aug EXP-17-0a (sl96)** | W1 step 0, MS | — | 8.81 | — | npy 反算 |
| **Aug EXP-17-0b (sl336)** | W1 全 125 步, MS | 0.351 | 23.87 | 0.769 | result.txt + npy 反算 |
| **Aug EXP-17-0b (sl336)** | W1 step 0, MS | — | 11.39 | — | npy 反算 |
| **Aug EXP-17-0a-r2 (sl96, 串行)** | W1 全 125 步, MS | 0.357 | 24.27 | 0.757 | 最终模型口径，result.txt + npy 反算 |
| **Aug EXP-17-0b-r2 (sl336, 串行)** | W1 全 125 步, MS | 0.390 | 26.53 | 0.704 | 最终模型口径，过拟合。result.txt + npy 反算 |
| **Aug EXP-18-1a 补测 (pl12, 最佳模型)** | W1 全 125 步, MS | 0.376 | 25.54 | 0.739 | 08.14 补测口径，差基线 6.9% |
| **Aug EXP-18-1c 补测 (pl24, 最佳模型)** | W1 全 125 步, MS | 0.346 | 23.53 | 0.775 | 08.14 补测口径，优基线 1.4% 无差异 |
| **Aug EXP-18-2b (el3)** | W1 全 125 步, MS | 0.345 | 23.43 | 0.777 | 差 1.8% 无差异 |
| **Aug EXP-18-2c (el4)** | W1 全 125 步, MS | 0.344 | 23.35 | 0.774 | 差 2.2% 无差异；E_r=-11.8 留档 |
| **Aug EXP-18-3a (df512)** | W1 全 125 步, MS | 0.372 | 25.32 | 0.741 | 恶化 6.1% 淘汰 |
| **Aug EXP-18-3b (df1024)** | W1 全 125 步, MS | 0.365 | 24.83 | 0.752 | 恶化 4.0%，维持 2048 |
| **Aug EXP-18-4a (dm64)** | W1 全 125 步, MS | 0.356 | 24.17 | 0.763 | 差 1.3%，step0 劣 17.6% |
| **Aug EXP-18-4b (dm256)** | W1 全 125 步, MS | 0.363 | 24.70 | 0.751 | 恶化 3.5% 淘汰 |
| **Aug EXP-18-5a (do0.1)** | W1 全 125 步, MS | 0.337 | 22.92 | 0.785 | 改善 4.0% |
| **Aug EXP-18-5b (do0.2)** | W1 全 125 步, MS | 0.333 | **22.62** | **0.789** | **改善 5.2%，阶段1最终基线** |
| **Aug EXP-18-6a (relu)** | W1 全 125 步, MS | 0.338 | 22.96 | 0.785 | 差 1.5% 无差异 |
| **Aug EXP-18-7a (ind1)** | W1 全 125 步, MS | 0.355 | 24.13 | 0.764 | 恶化 6.7% 淘汰 |
| **Aug EXP-19-2 (W2, 最优配置)** | W2 全 109 步, MS | 0.292 | 20.03 | 0.579 | Cycle 24 弱周期；step0=36 接缝弱 |
| **Aug EXP-19-3 (W3, 最优配置)** | W3 全 48 步, MS | 0.309 | 21.11 | 0.684 | Cycle 25 部分；E_r=-70.2 峰值压制 |
| **Aug W1+W2 平均** | 主决策指标 | — | **21.33** | — | 较初始基线 23.87 改善 10.6% |
| Aug EXP-20-1 (revin=0) | W1 全125步 | 0.334 | 22.72 | 0.791 | 滚动崩溃1967万 |
| Aug EXP-20-2a (pl=12) | W1 全137步 | 0.315 | 21.38* | 0.813 | *跨pl不可比；滚动52.21 |
| Aug EXP-20-2b (pl=48) | W1 全101步 | 0.354 | 24.05* | 0.756 | *跨pl不可比；滚动崩溃37万 |
| Aug EXP-20-3 (wmse a=1.0) | W1 全125步 | 0.381 | 25.92 | 0.730 | 滚动峰-2.2(改善92%) |
| Aug EXP-20-4 (sqrt) | W1 全125步 | 0.296 | 21.40 | 0.800 | 滚动27.80(改善45%) |
| Aug EXP-21-1 (pow07) | W1 全125步 | 0.322 | 22.15 | 0.793 | 滚动22.50 |
| Aug EXP-21-2 (pow23) | W1 全125步 | 0.321 | 22.15 | 0.792 | 滚动22.13(变换系最优) |
| Aug EXP-21-3 (log1p) | W1 全125步 | 0.249 | 21.85 | 0.769 | 全步E_r=+1.3 |
| Aug EXP-22-1 (mae) | W1 全125步 | 0.337 | 22.88 | 0.780 | 滚动124恶化 |
| Aug EXP-22-2 (wmse a=0.5) | W1 全125步 | 0.358 | 24.35 | 0.760 | 滚动峰-9.7 |
| Aug EXP-22-3 (wmse_th) | W1 全125步 | 0.354 | 24.03 | 0.765 | 滚动峰-6.2+滚动33.92(loss系最优) |
| Aug EXP-22-4 (asym) | W1 全125步 | 0.383 | 26.04 | 0.731 | 滚动峰转高估+25.5 |
| Aug EXP-23-1 (block24无重叠) | W1/W2/W3 轨迹 | — | 21.29/27.28/23.75 | — | 优于滚动44-59% |
| Aug EXP-23-2 (block24重叠12) | W1/W2/W3 轨迹 | — | 58.23/56.76/56.03 | — | 重叠法更差 |
| Aug EXP-24 (极小值评估) | 三窗口谷点分析 | — | — | — | 谷值区系统性弱；block时间±3月可用；幅度量级级错误 |

## 附录 C: 缺失信息清单

| # | 缺失内容 | 所在阶段 | 备注 |
|---|---------|---------|------|
| 1 | Stage 0 训练命令（CLI） | Stage 0 | 位于用户本机 |
| 2 | Stage 0 训练入口脚本名称 | Stage 0 | run_longExp.py 还是 run_sunspot_fixed.py？ |
| 3 | Stage 0 seed 值 | Stage 0 | — |
| 4 | Stage 1 训练命令（CLI） | Stage 1 | 位于用户本机 |
| 5 | Stage 1 训练入口脚本名称 | Stage 1 | — |
| 6 | Stage 1 实验 B 的 z-score MAE | Stage 1 | 用户本机 npy 可查 |
| 7 | Stage 1 seed 值 | Stage 1 | — |
| 8 | Stage 3 配置变更原因 | Stage 3 | 谁决定的、为什么 |
| 9 | Stage 3 各实验的具体 run 命令 | Stage 3 | — |
| 10 | A-H 清单的实际执行情况 | Stage 2→3 | 哪些试了、结果如何 |

---

## Stage 8: 阶段1 参数搜索 — Round 0 (2026-08-12)

### 目的

在 features=MS, epochs=50, W1(Cycle 23) 回测窗口上，用唯一变量 seq_len 96 vs 336 确定后续所有实验的 seq_len 骨架。

### 新基础设施

- 新增 `--test_start` / `--test_end` CLI 参数，支持多回测窗口按年月切分
- 修复 `--activation` 不传递给 PatchTST backbone 的 bug
- 修复 `exp_main.py` torch.load 的 PyTorch 1.11 兼容性
- 新增 `save_config.py` 支持 test_start/test_end 记录

### EXP-17-0a (sl96) / EXP-17-0b (sl336)

详见 `EXP-17-Round0_experiment.md`。全步 MAE：sl96=25.24, sl336=23.87。sl336 改善 5.4%，选为后续基线。

| 指标 | 0a (sl96) | 0b (sl336) |
|------|:---:|:---:|
| 全步 MAE | 25.24 | **23.87** |
| step0 MAE | **8.81** | 11.39 |
| R² | 0.736 | **0.769** |
| E_r | -36.2 | **-17.8** |
| 滚动 MAE | **43.51** | 71.79 |

> ⚠️ **2026-08-13 口径修正**：Round 0 旧数据（0a/0b）为"最佳 checkpoint 口径"（训练被 timeout 打断后经 `--is_training 0` 补测，加载 EarlyStopping 最佳权重），而 Round 1 及以后为"第 50 轮最终模型口径"（一次性 train→test）。两代口径不一致。已决定 2026-08-13 串行重跑（EXP-17-0a-r2 / EXP-17-0b-r2，最终模型口径），旧数据保留仅作追溯。官方基线以 -r2 为准。

### 2026-08-13 -r2 重跑结果 + 门禁触发

| 指标 | 0a-r2 (sl96) | 0b-r2 (sl336) |
|------|:---:|:---:|
| 全步 MAE | 24.27 | 26.53 |
| step0 | 18.21 | 12.87 |
| R² | 0.757 | 0.704 |
| E_r | -18.8 | -15.0 |

- 可复现性门禁未通过：0b-r2(26.53) vs 旧0b(23.87) 偏差 11.1% > 5%
- 根因：sl336 在 50ep 下严重过拟合（val loss epoch4=0.288 → epoch50=0.36，连续 46 轮恶化）；sl96 全程 0.25-0.32 稳定
- 代码根源：`exp_main.py:287`（test() 内加载最佳权重的代码）2026.04.02 被注释；补测路径 `exp_main.py:296-306` 才加载 `full_checkpoint.pth`，train→test 用最终模型
- 决策：方案 B（零代码命令链：train && 补测，统一最佳模型口径），经补测+重审后定最终基线

---

## Stage 8b: 阶段1 参数搜索 — Round 1 patch_len/stride (2026-08-12)

### 目的

在 Round 0 基线 (sl336) 上，测试 patch_len/stride 三种组合（绑定，比值恒 2:1）。

### 结果

| 指标 | 1a (12,6) | 基线 (16,8) | 1c (24,12) |
|------|:---:|:---:|:---:|
| 全步 MAE | 26.85 | **23.87** | 25.84 |
| step0 MAE | 16.62 | 11.39 | **10.26** |
| R² | 0.693 | **0.769** | 0.720 |
| E_r | -31.6 | -17.8 | +7.6 |
| 150+ 分层 | 39.8 | **29.0** | 32.3 |

**结论**：patch_len=16/stride=8 全面胜出（1a 恶化 12.5%，1c 恶化 8.3%）。参数固定为 16/8，不再搜索。详见 `EXP-18-Round1_experiment.md`。

---

## Stage 8c: 阶段1 参数搜索完成 — 最终配置与验证 (2026-08-14)

### 搜索历程（W1窗口，最佳模型口径，命令链模式）

| Round | 变量 | 结果 |
|-------|------|------|
| 0 | seq_len | 336 胜 (23.87 vs 25.24) |
| 1 | patch_len/stride | (16,8) 维持 |
| 2 | e_layers | 2 维持（三深度 <3% 无差异） |
| 3 | d_ff | 2048 维持（512 恶化 6.1%，单调敏感） |
| 4 | d_model | 128 维持（64/256 均更差） |
| 5 | dropout | **0.2 胜，改善 5.2%（22.62）** |
| 6 | activation | gelu 维持 |
| 7 | individual | 0 维持 |

### 最终配置

```
seq_len=336, patch_len=16, stride=8, e_layers=2, d_ff=2048, d_model=128,
n_heads=8, dropout=0.2, fc_dropout=0.2, head_dropout=0.0, individual=0,
activation=gelu, features=MS, epochs=50, patience=100, seed=2021,
口径=最佳val模型（命令链 train&&补测）
```

### 三窗口验证

| 窗口 | 全步 MAE | R² | E_r | 滚动 MAE | 滚动峰值预测 |
|------|:---:|:---:|:---:|:---:|:---:|
| W1 (Cycle 23) | 22.62 | 0.789 | -24.4 | 50.41 | 217.6/244.3 |
| W2 (Cycle 24) | 20.03 | 0.579 | +16.0 | 66.80 | 121.4/146.1 |
| W3 (Cycle 25) | 21.11 | 0.684 | -70.2 | 42.05 | 85.4/216.0 |

W1+W2 平均全步 = 21.33（较初始基线 23.87 改善 10.6%）。

### 核心结论

1. 调参有效但有限：唯一实质改善来自 dropout（5.2%），其余维度在基线附近饱和
2. **峰值压制是系统性瓶颈**：三窗口 150+ 段 MAE 28-57，滚动峰值低估 -25 至 -131（W3 预测 85.4 vs 真实 216）。已支持的是任务/MSE 权重和外推困难；2026-11-21 复核不再把 StandardScaler 单独列为成因，参数搜索不足以单独解决
3. 极小值接缝处最弱（W2 step0=36）
4. 阶段2计划：数据更新到 2026.07 后用全部数据+此配置重新训练（不调参）；阶段3滚动外推

---

## Stage 9: 探索期 — 变换/loss/外推策略三系列（2026-08-14 ~ 08-15）

> 阶段1 之后、开学之前的自主探索。判定标准为待议项（见 judgment_criteria_discussion_2026-08-15.md，待景修批注）。
> 全部实验：W1 窗口（除 EXP-23 三窗口）、最佳模型口径、单种子 seed=2021。

### 目的

阶段1 结论是"参数已饱和、峰值压制是瓶颈"。探索期从三个更外层切入：
数据表示（变换）、训练目标（loss）、使用策略（block vs 滚动）。

### 三系列结果摘要

| 系列 | 最佳候选 | 关键数字 |
|------|---------|---------|
| 变换（EXP-21） | pow23 / log1p | 滚动 MAE 22.13/22.63（基线 50.41，改善 55%+）；log1p 全步 E_r=+1.3 |
| loss（EXP-22） | wmse_th（阈值加权） | 滚动峰 -6.2（改善 77%）、滚动 33.92（改善 33%）、低值损伤最小 |
| 外推策略（EXP-23） | block24 无重叠 | 三窗口 MAE 21.29/27.28/23.75，优于滚动 44-59% |

### 核心发现

1. **机制4（新识破）**：右偏分布是滚动误差爆炸的主要放大器——所有变换让滚动改善 45-56%
2. **机制3 证伪**：RevIN 不是峰值压制元凶，是滚动稳定性支柱（revin=0 滚动崩溃）
3. **口径分裂**：全步（125 独立窗口）与滚动/block（自回归轨迹）的结论经常相反（wmse_th 全步恶化 7% 但滚动改善 33%）
4. **加权家族的权衡曲线**：α=1.0（峰-2.2/低值15.8）→ α=0.5（峰-9.7/低值14.4）→ 阈值（峰-6.2/低值13.7），阈值效率最高
5. **block 优于滚动**：回填频率低 24 倍 → 误差自回归累积机会少；重叠法反而更差

### 待办（判定批注后）

- 组合实验：pow23+wmse_th（C-1）、block+wmse_th（C-2），按"新基线+单变量"框架
- 极小值专项评估（阶段3 前置）→ ✅ EXP-24 已完成（2026-08-20，见下）
- 优胜配置 W2/W3 验证

### EXP-24 极小值专项评估（2026-08-20，分析任务）

> 类型：分析任务（复用三窗口已定论 checkpoint，无训练）。预检表跑前写完（含坑回顾行 26/24/25）。
> 数据口径：月均 argmin 为主 + 平滑参照（标注边界效应污染）。对拍全 PASS。

**结果**（5 谷点三口径，详见 EXP-24_experiment.md）：

| 谷点 | 真实谷 | 滚动 | block |
|------|--------|------|-------|
| W1 起点谷 1996-10 | 0.7 | +1月，-6.2⚠️负值 | 无谷，段内最小 4.2 |
| W1 终点谷 2008-08 | 0.3 | 无谷，崩塌-194.2 | -3月，15.3 |
| W2 起点谷 2009-08 | 0.0 | 无谷，55.6 | +1月，31.5 |
| W3 起点谷 2020-02 | 0.2 | +9月，-6.8⚠️负值 | +2月，-2.4⚠️负值 |

**结论**：谷值区=模型系统性最弱区（"接缝弱区"证实）；谷值幅度预测不可靠（量级级错误）；
block 在谷值时间定位上系统性优于滚动（±3月 vs +9/无谷）；阶段3"25 周期最小值"需专门策略。
图：`plots/fig_W1_trough_2008-08_2026-08-20.png`。

---

## Stage 7：新环境重基线（2026-10-10）

> 注：本节原只存在于 `GPU-exp25` 分支，2026-10-11 收敛合并时补回主线。

> **性质**：换云服务器后的**环境重基线**，不是单变量对照实验。目的不是回答科学问题，
> 而是为新环境下所有后续实验重建对比锚点。
> ⚠️ 预检表由 AI（Codex）代填，景修当晚授权代笔、未逐项确认——**明早需补签或否决**（见 `EXPERIMENT_EXP-25.md`）。

### EXP-25 — ❌ 作废（误用 do0.05 旧配置，不构成基线）

> **作废声明（2026-10-10，景修判定）**：本实验配置用的是 `dropout 0.05`，即 Round 5 之前
> 的 `EXP-17-0b` 旧配置；当时的基线是 `EXP-18-5b`（`dropout 0.2`）。
> 误用来源是当时 SOP §4 的标准 ARGS 停留在旧版本（已修正，见 SOP 坑 34）。
> **保留价值**：与 `EXP-26`（同环境 do0.2）配对，构成"同配置环境对照（差异 ≤1%）"与
> "dropout 口径分裂"两组干净证据。**引用时不得称其为基线。**

| 项目 | 值 |
|------|-----|
| 日期 | 2026-10-10 |
| 分支 / worktree | `GPU-exp25` / `/output/GPU-exp25` |
| 环境 | Python 3.10.18 + **torch 2.8.0+cu128 + RTX A6000 (48G)**；`NVIDIA_TF32_OVERRIDE=0` |
| 配置 | 与 SOP §4 标准 ARGS **零改动**（sl336/ll48/pl24/dm128/nh8/el2/df2048/patch16/stride8/revin1/dropout0.05/50ep/bs16/lr1e-4/mse/gelu/seed2021），W1 窗口，num_train=2838 |
| 口径 | 命令链 train && 补测，正式值取**补测段**（最佳 val 模型） |
| 训练耗时 | **约 1.24 s/epoch**（GPU），50ep 约 1 分钟（旧机 CPU 约 22 s/epoch，约 18 分钟） |

**物理四指标**（`scripts/eval_metrics.py --config configs/EXP-25_2026-10-10.json`）

| 指标 | 值 |
|------|-----|
| step0 MAE | **11.41** |
| 全步 MAE | **23.37** |
| RMSE | 29.79 |
| R² | **0.777** |
| E_r（峰值幅度误差） | −6.8 |
| E_m（峰值时间误差） | 0 |

误差分层（MAE）：0-50 → 13.8；50-100 → 23.3；100-150 → 30.3；>150 → 29.9

**滚动评估**（`roll_eval.py`，全 70 月）：滚动 MAE **30.32**；前期（前 23 月）18.63；后期（后 23 月）40.93；后期/前期 **2.2×**；真实峰值 244.3 vs 预测 224.3（误差 −20.0，第 48 月）

**新旧环境对比（同配置、同窗口、同口径）**

| 项 | 旧环境（EXP-17-0b，torch 1.11 CPU） | 新环境（EXP-25，torch 2.8 GPU） | 差异 |
|----|-----------------------------------|------------------------------|------|
| 全步 MAE | 23.87 | **23.37** | **−2.1%** |

> ⚠️ **以下结论已作废（2026-10-10）**：它拿 0b（do0.05）当参照系，而 0b 不是当前基线。
> 正确的环境对照见 `EXP-26`（同配置 do0.2 新旧环境：全步 +1.1% / 滚动 −0.24%，均 ≤1%）。
> 保留原文仅供追溯当时的判断过程。

> ~~**结论（AI 判断）**：新环境在零配置改动下复现旧基线，偏差 2.1%，
> 说明 torch 1.11→2.8、CPU→GPU（TF32 关闭）**没有破坏可比性量级**。~~
> ⚠️ 但 2.1% 与单种子噪声同量级（本项目全部实验 seed=2021 单次训练），
> **不足以断言"环境无影响"**，只能说"偏差可接受、锚点已重建"。
> ⚠️ 探索期记录里的"滚动基线 50.41"与本实验 30.32 相差 40%，**口径/配置尚未核实一致**，
> 不做"改善"解读，留待景修确认对照关系。

**环境兼容改动（对所有实验生效，非实验变量）**

| 文件 | 改动 |
|------|------|
| `PatchTST_supervised/exp/exp_main.py` | 新增 `_load_checkpoint()`，兼容 torch≥2.6 的 `weights_only=True` 默认值 |
| `roll_eval.py` | `load_model()` 同一兼容处理 |
| `PatchTST_supervised/utils/tools.py`（含 `sunspot_code_package` 与 FEDformer 副本） | `np.Inf` → `np.inf`（numpy 2.0 已移除） |
| `scripts/eval_metrics.py` | 修既有 bug：results 目录名格式串缺 `--itr` 后缀参数，config 模式必然 IndexError |
| `roll_eval.py` | 同上 bug 修复；另注：其 config 模式的 checkpoint 默认路径 `PatchTST_supervised/checkpoints/` 与实际输出 `./checkpoints/` 不一致，本次改用**手动模式**执行 |

**未做/欠账**

- ⚠️ `roll_eval.py --config` 的 checkpoints 路径不一致问题**未修**（仅绕开），需景修确认正确默认值
- ⚠️ `result.txt` 中留有本次冒烟测试的两行（des=`EXP-25-smoke`）与对应 `results/` 目录；属 AI 测试产物，未擅自删除，待景修决定
- ⚠️ 未跑多种子；单种子限制照旧
- ⚠️ 历史"滚动基线 50.41"的来源配置未核实

---

## Stage 10：2026-10 数据与顺序块五折基线

### B26M-E00 — 新数据五折锚点

| 项目 | 值 |
|---|---|
| 日期 | 2026-11-19 |
| 分支 / worktree | `BASE-2026-11-M` / `/output/BASE-2026-11-M` |
| 数据 | `sunspot_with_cycle_monthly_2026-10.csv`，1749-01–2026-10，3334 月 |
| 切分 | 顺序 667/667/667/667/666 月五折；每折其余四块训练，外层块验证 |
| 内层验证 | 每个训练块最后 132 月，仅用于 EarlyStopping |
| 配置 | sl336/ll48/pl24/dm128/nh8/el2/df2048/p16/s8/do0.2/revin1/lr1e-4/bs16/50ep/seed2021 |
| 正式值 | 完成后仅评价一次的外层 fold；不是训练中 test loss |

物理指标：

| Fold | 外层验证 | Full MAE | Block24 MAE |
|---|---|---:|---:|
| F1 | 1749-01–1804-07 | 36.60 | 41.31 |
| F2 | 1804-08–1860-02 | 31.39 | 32.04 |
| F3 | 1860-03–1915-09 | 38.13 | 37.88 |
| F4 | 1915-10–1971-04 | 31.37 | 32.97 |
| F5 | 1971-05–2026-10 | 30.62 | 31.04 |
| 汇总 | — | **33.62 ± 3.11** | **35.05 ± 3.92** |

产物：

- `EXPERIMENT_B26M-E00.md`
- `analysis/B26M-E00_seed2021/`
- `plots/B26M-E00_cv5_curves_seed2021.{png,pdf}`
- 五折 `configs/`、`logs/`、`results/`

结论：CV5 管线通过；建立新数据锚点。不得把该均值直接与 2025-10 快照的历史基线比较。下一轮为 G1 `seq_len=132`。

### B26M-G1-SL132 — 历史长度实验

| 项目 | 值 |
|---|---|
| 日期 | 2026-11-19 |
| 对照 | `B26M-E00`（seq_len=336） |
| 改动 | `seq_len=132`，其余固定 |
| Full MAE | **27.82 ± 3.17**（E00 33.62 ± 3.11） |
| Block24 MAE | **27.86 ± 3.28**（E00 35.05 ± 3.92） |
| 相对改善 | Full **16.94%**；Block24 **20.18%** |
| 判定 | 五折全部改善；保留 seq_len=132 进入后续结构比较 |

注意：seq_len 缩短会增加有效训练窗口数，因此改善不能完全归因于“历史信息长度”。详见 `EXPERIMENT_B26M-G1-SL132.md`。

### B26M-G2 — patch 局部尺度

| 配置 | Full MAE | Block24 MAE | 判定 |
|---|---:|---:|---|
| 16/8（E00） | 33.62 ± 3.11 | 35.05 ± 3.92 | 对照 |
| 24/12 | **32.87 ± 3.86** | **33.91 ± 4.50** | 候选，未达 3% 主门槛 |
| 36/18 | **32.78 ± 3.76** | 34.19 ± 5.40 | 候选，Block 最差折恶化 5.74% |

结论：G2 无稳定胜者，保留 24/12 与 36/18。该轮固定 `seq_len=336`，不能直接回答 G1 winner `seq_len=132` 上的最优 patch。详见 `EXPERIMENT_B26M-G2_patch_scale.md`。

### G3 与调参收口

- G3 短上下文：S01/S12/S24/S132 的 Full MAE 分别为 38.88/34.85/32.76/30.86；全部落后 `seq132 + patch16/8`，不进入候选。
- 交互复核后，P36/P24 在 seq132 上略优于 P16，但差异小于 3%。
- learning rate：首轮暂选 3e-4；P36 后续三 seed 复核仍略优，但单 seed 配对区间跨零。
- batch size：P36 首轮暂选 32；P24 的 16/32 打平，后续 128/256 在当前配方五折全败。
- dropout：维持 0.2。
- n_heads：维持 8。
- 三 seed：P36 Full 26.83 ± 0.14、Block 26.46 ± 0.35；P24 Full 27.11 ± 0.15、Block 27.15 ± 0.17。
- 暂定候选：`BASE-2026-11-M-CAND-P36`，待景修确认后启用正式基线 ID。

详见 `EXPERIMENT_B26M-G3_short_context.md` 与 `EXPERIMENT_B26M-tuning_rounds.md`。

### B26M 后续参数验证

- LR：P36 `3e-4` 三 seed Full 均值 27.03、Block 26.91；`1e-3` 为 27.30、27.15。
  保留 `3e-4`，但单 seed 配对区间跨零。
- Batch：128/256 的 Full 为 28.01/28.98，均五折劣于 batch32 的 27.00；
  结论只限当前 50 epoch 与调度。
- Seq 控制：seq132 仅保留与 seq336 相同的 703/704 个训练窗口后，Full 为 28.36；
  仍 5/5 优于 seq336 的 33.62，但比完整窗口 seq132 的 27.82 差 0.54。
- 结论：seq132 优势主要来自 sequence/token 结构，训练窗口数也有约 0.54 MAE 贡献；
  不能把原 G1 全部差值只归因于历史长度。

详见 `EXPERIMENT_B26M-followup_validation_2026-11-19.md`。

### B26M p24 双基线补强（2026-11-20）

`lr × batch` 完整 2×2 三 seed：

| lr | batch | Full MAE | Block24 MAE |
|---:|---:|---:|---:|
| 3e-4 | 16 | 27.15 ± 0.28 | 26.91 ± 0.26 |
| **3e-4** | **32** | **26.83 ± 0.14** | **26.46 ± 0.35** |
| 1e-3 | 16 | 27.30 ± 0.06 | 27.14 ± 0.58 |
| 1e-3 | 32 | 27.36 ± 0.54 | 27.56 ± 1.20 |

最终候选补 seed2022/2023 后，五 seed Full=26.83±0.10、Block24=26.48±0.25，
与三 seed 基本重合。p24 最佳基线确定为 `BASE-2026-11-M-CAND-P36`。

图件：`analysis/p24_dual_summary/p24_lr_batch_heatmap.{png,pdf}`、
`analysis/p24_dual_summary/p24_candidate_five_seed.{png,pdf}`、
`plots/fig_p24_structure_stability_2026-11-20.{png,pdf}`、
`plots/fig_p24_candidate_five_seed_stability_2026-11-20.{png,pdf}`。

### B26M 容量审计与完整周期盲测（2026-11-21）

容量审计补测 `d_model=16/32/64/256`、`e_layers=1/3`、`d_ff=512/1024`。
当前 `D128/E2/F2048` 五 seed Full/Block24 为 26.83/26.48；E3 为
26.76/26.39，差异不足 1% 且 seed 内方向不一致，未达到换模门槛。
因此 `PR24-SL132-PL36-S18-D128-H8-E2-F2048-DO02-FC02-LR3E4-BS32`
冻结为技术基线，见 `project_docs/PR24_BASELINE_FREEZE_2026-11-21.md`。
2026-11-23 景修验收后，该配置正式作为后续改进的 PR24 reference baseline；
峰幅能力限制和采纳门槛见 `project_docs/PR24_BASELINE_ACCEPTANCE_2026-11-23.md`。

随后在 SC20/SC21/SC24 三个完整周期上按时间顺序重新训练五个 seed，
不使用五折测试替代未来预测。三种方法为：PR24 observed-update block24、
PR24 recursive block24、PR132 direct。

| 周期 | PR24 更新 | PR24 递归24 | PR132 direct |
|---|---:|---:|---:|
| SC20 | 25.27 | 42.39 | 52.15 |
| SC21 | 26.30 | 28.23 | 38.84 |
| SC24 | 14.78 | 14.48 | 29.82 |

递归 block24 的峰时绝对误差为 4.8/10.8/8.0 月，峰幅误差为
-88.80/+20.03/-0.65 SSN；强周期 SC20 明显压低峰值，弱周期 SC24 接近真实。
PR132 direct 在三个周期都压低峰值。详见
`EXPERIMENT_B26M-cycle-holdout_2026-11-21.md`。

### A0 raw / 13m 平滑口径与周期上下文初筛（2026-11-23）

A0 两个口径统一到 1749-07–2026-04，共 3322 月；五折日期和 PR24 参数固定，
只改变 SSN 序列口径。两口径各训练 25 个 fold×seed。

| 口径 | Full MAE | Block24 MAE | Normalized MAE |
|---|---:|---:|---:|
| raw | 26.913 ± 0.122 | 27.331 ± 0.284 | 0.4003 |
| 13m smoothed | 16.439 ± 0.251 | 17.903 ± 0.400 | 0.2632 |

13m 平滑版误差更低，且按目标标准差缩放后仍更低；但当前 pipeline 是同序列
输入+目标，中心平滑只到 2026-04，因此它是回顾性基线，不是 2026-10 可部署输入。
详见 `EXPERIMENT_B26M-A0-raw-vs-smoothed_2026-11-23.md`。

周期上下文表由 1749 起的 SSN 因果构造 25 个周期，24 个有完整下一周期目标。
leave-one-cycle-out 初筛中，峰幅有一点信号：raw RF MAE 55.73，气候中位数
59.24；13m reduced Ridge 45.81，气候中位数 47.29。峰时和目标谷时没有稳定
超过中位数。按当前可见波动硬分三组的快速 pilot 使峰幅 MAE 变差，因此不作为
正式基线，后续只考虑因果软门控。F10.7 与 WSO 数据清洗和覆盖范围见
`project_docs/DATA_QUALITY_2026-11-23_external_indices.md`。

### E1 Oracle 条件阶段（2026-11-23）

预登记和预尸检见
`project_docs/PLAN_2026-11-23_cycle_head_conditioned_shape.md`。

E1a 对已有 PR24 recursive block24 五 seed 曲线做不可部署的 Oracle 峰幅缩放。
SC20/SC21/SC24 的 MAE 分别从 `42.39/28.20/14.45` 变为
`30.54/24.48/14.50`，三周期平均改善 `13.61%`；峰时不变。SC20 谷幅误差由
`+15.20` 增至 `+33.16`，说明幅度条件有价值，但纯乘法会恶化谷区。

E1b 使用显式 FiLM 条件网络比较 `none/amp/time/both`，每模式先在
SC20/21/24 上跑 seed2021。`amp` 使 SC20/21 MAE 改善 `9.46%/6.88%`，
但使 SC24 恶化 `49.03%`，违反最差周期不得恶化超过 10% 的安全门槛。
`time` 和 `both` 的条件扰动方向不稳定且多个周期严重恶化。最终不扩五 seed、
不进入 E3；后续只能尝试“受约束幅值/谷值重构”或独立测试 scheduled sampling。

### R1 局部峰重构与 T1 scheduled sampling（2026-11-23）

R1-A 用 H=24 的 raised-cosine 核只修正峰附近，核在谷区严格为 0。
Oracle 真实峰幅下 SC20/21/24 MAE 为 `30.181/26.784/14.436`，相对 PR24
改善 `28.81%/5.01%/0.11%`，谷幅和谷时完全不变。H=12/24/36 敏感性方向一致。

R1-B 把 Oracle 峰幅换成周期上下文 Ridge/RF 预测。该批以 13m 峰为目标：
Ridge 的曲线 MAE 变化为 `+7.92%/+0.07%/-24.21%`，RF 为
`+1.50%/+1.51%/-39.31%`。13m 口径下 SC24 被显著改坏。
但 SC24 raw 峰=146.1、13m 峰=115.33；Ridge 的 SC24 raw 峰 144.94，
raw 口径下几乎命中。因此不能把该批写成“全面失败”，详见下段 R1B-RAW 与
`project_docs/ANALYSIS_2026-11-23_peak_definition_raw_vs_smoothed.md`。

T1-v2 在 SMOKE 发现选模早于干预后，预登记“teacher/scheduled 均从第25 epoch
起选最佳 rollout checkpoint”并重跑。seed2021 的 SC20/21/24 MAE 为：
teacher `38.221/34.668/13.159`，scheduled `38.796/31.500/12.895`；
只有 SC21 改善超过 5%，未达 2/3 周期门槛。按预登记停止，不运行 T2 rollout loss。

R1B-RAW 进一步把局部重构目标改为 raw 月均峰值。Oracle raw 可精确命中峰幅，
但 SC21/SC24 曲线 MAE 分别恶化 `16.5%/23.9%`。周期上下文 Ridge-raw/RF-raw
对 SC24 预测峰幅为 `200.8/208.2`，真值 `146.1`，均严重高估；
因而 R1-B 系列值得继续，但当前 Ridge/RF 不是可用幅度模型。

### R1B 多周期双轨与双峰审计（2026-11-23）

R1B-MULTI 把周期级峰幅模型扩展到 24 个完整周期的 LOOCV，并在目标周期
SC19–SC24 上做严格时间顺序扩测。raw 和 13m 分开训练、分开评价。

时间顺序扩测结果：raw W0-RF MAE `44.70`，气候中位数 `61.63`，三个时间块
全部改善；13m W0-RF `38.63` 对 `49.53`，两个时间块改善。说明现有 SSN
周期上下文含峰幅弱信号，但绝对误差仍大。

W1 的上升速率、峰后斜率等特征没有稳定增量：raw/13m 扩测 MAE 反而变为
`56.98/54.68`。aa 的 W2 相对同覆盖期 W1-control 也没有稳定增量：raw 仅改善
`0.10 SSN`，13m 恶化 `0.78 SSN`。RF 因此继续保留为峰幅候选，但当前不能作为
已校准点预测。

当前 SC26 候选约为 raw `181–206`、13m `127–140`，仍未接成完整月曲线。
R1A Oracle 不受影响，继续作为局部峰值注入器；问题主要在峰幅供给器。

双峰审计对 SC1–24 使用四类序列口径和三个 prominence 阈值，共 12 个配置。
结果：9 个 stable double（SC2、7、12、14、16、18、22、23、24）、1 个
stable single、14 个 ambiguous；没有任何周期在全部配置中保持不变。
因此不启动硬分类或双峰 PatchTST。

同日完成峰区残差文献评审，形成“RF/R1A 锁定主峰 + 1–3 个紧支撑峰区基函数
 + forecast-origin residual + selective deployment”的待验证方案。该方案
尚未运行。这里的“下一步”已被 2026-11-24 的 R1B-NEXT 防泄漏审计取代。

证据：

- `analysis/r1b_multicycle/`
- `analysis/double_peak_audit/`
- `project_docs/RESEARCH_2026-11-23_double_peak_modeling_options.md`
- `project_docs/RESEARCH_2026-11-23_peak_residual_correction.md`
- `project_docs/EVALUATION_2026-11-23_constrained_peak_residual.md`

### R1B-NEXT 防泄漏审计（2026-11-24）

四项 R1B-MULTI 基线精确复现：raw Ridge/RF `40.981/44.703`，13m
Ridge/RF `34.449/38.633`。截断审计 647/647、目标盲区 322/322、
13m 特征 manifest 173/173 通过；周期 1 无上一周期峰，两项标为不适用。

未来污染审计标记 161/353 项。污染原起报点之后的 SSN 后，完整周期峰时改变，
`origin = peak + 24m` 随之在 SC19–SC24 七个上下文中统一后移 31 月，
并改变当前峰、`smooth_at_origin` 和 24 月下降量。该结果证明名义起报点选择
依赖未来整周期信息；固定 `t0` 的截断测试本身通过。

当前状态为 `blocked_pending_review`，不是已定性失败。景修需先判断
retrospective 起报点设计是否可接受，审核前不运行目标表示、RF 结论或消融。

按景修后续指示，W0 性能对照已对称补跑：

- raw：Ridge-raw MAE 最低 `38.72`，但 SC23 恶化 `108.93%`；
- 13m：Ridge-log1p MAE 最低 `34.45`，但 SC23 恶化 `147.05%`；
- 13m RF-raw MAE `35.68`，5/6 周期改善，最差周期仅恶化 `1.05%`；
- 不指定主口径，不自动给 RF 保留/淘汰结论。

证据：`analysis/r1b_next/`、
`EXPERIMENT_B26M-R1B-NEXT_2026-11-24.md`。

### PR24 多任务 V0：四辅助输出完整验证（2026-11-28）

V0 新增独立 `cycle_length` 辅助输出，形成“曲线 + 峰幅 + 峰时 + 谷时 +
周期长度”的 `all4`；固定辅助权重 0.1。raw 与官方 13m 分别使用各自数据、
峰幅目标和训练轨迹，不混合标签。

CV5 五 seed 结果：raw base/all4 Full `26.821/26.789`，Block24
`26.461/26.478`；13m base/all4 Full `16.439/16.309`，Block24
`17.903/17.612`。raw 只有 4/5 seed 的 Full 和 3/5 seed 的 Block24 改善；
13m 两项均为 3/5。小幅均值变化没有形成稳定净增益。

时间顺序留出改用实际目标周期 SC21/SC22/SC24 命名。60 个 base/all4
五 seed run 的配置、数据和标签哈希、`outer_val` 与结果目录一一对应审计通过。
配对 curve MAE 的 15 个 seed-target 组合中，all4 胜出数分别为：raw recursive
7/15、raw update 5/15、13m recursive 7/15、13m update 7/15。raw recursive
峰时均值 `7.87→7.07` 月、2/3 目标周期改善，但 13m 不成立，故只保留为
峰时弱线索。

周期长度头 CV5 MAE 为 raw/13m `14.03/13.95` 月，训练折中位数基线
`13.91/13.92` 月；模型 ±6 月命中率 `17.7%/15.9%`，中位数 `30.3%/30.4%`。
三组 chrono 均差于中位数。该头当前只能作诊断输出，不能直接控制模板长度。

证据：

- `EXPERIMENT_B26M-PR24-MULTITASK-V0_2026-11-28.md`
- `analysis/pr24_multitask_v0_cv5/`
- `analysis/pr24_multitask_v0_chrono/audit.json`
- `analysis/pr24_multitask_v0_aux_summary.csv`
- `analysis/pr24_multitask_v0_cycle_length/summary.csv`

### PR24 多任务 V0 候选真实未来预测（2026-11-28）

> **BASE 错误**：以下未来曲线在 train-mode Dropout 开启时递归生成。
> 训练、checkpoint 和 SC24 盲测仍有效；未来峰谷仅保留为历史证据。

对 raw/13m 两条数据轨道分别从零重训 `base` 和 `all4`，各五 seed，
共 20 个未来候选。raw 起报 2026-10，13m 起报 2026-04，均做 168 月
recursive block24，正式输出 clip0。

未来峰谷中位数：

- raw base：谷 2030-04 / 0.21，峰 2034-08 / 128.21；
- raw all4：谷 2030-08 / 2.48，峰 2035-05 / 125.91；
- 13m base：谷 2030-03 / 3.51，峰 2034-09 / 146.07；
- 13m all4：谷 2030-06 / 0.00，峰 2034-08 / 135.22。

SC24 历史盲测 recursive MAE：raw base/all4 `14.483/14.243`，
13m `9.438/8.748`；observed-update 为 raw `14.779/15.187`，
13m `8.554/8.206`。互有胜负，未确定主配置。

20 个 config、forecast、checkpoint 与数据哈希审计通过。实际未来图和
SC24 图均按 raw/13m 分开输出 PNG/PDF。

证据：

- `EXPERIMENT_B26M-PR24-MULTITASK-FUTURE-V0_2026-11-28.md`
- `analysis/pr24_multitask_v0_future/`
- `analysis/pr24_multitask_future_v0_candidates/`

### PR24 V1-A 事件模板与门控残差筛选（2026-11-28）

复用 base/all4 的 raw/13m 五 seed chrono 曲线，以 all4 预测峰/谷时间和
R1B Ridge/RF 峰幅构造局部模板，再比较固定门控残差。共 60 条 profile、
3660 个 detail 结果和 80 个完整 width=24 候选。

通过完整门槛的候选为 0。13m 最好的 baseline-centred Ridge/g=0.75 平均
曲线改善 2.83%，最差 target 仍恶化 4.25%，峰幅 3/3 改善但峰时 0/3；
raw 最差 target 退化超过 10%。当前事件时间头不足以稳定控制模板，
不启动 V1-B 残差头训练。

本轮修正两处会污染比较的错误：严格迭代模板在事件峰偏离实际峰时产生
170 个无灵敏度组合，已改用可审计的单步增量模板；候选汇总原先未强制
五 seed 完整，导致 `g=1` 非零，已改为完整覆盖后才进入比较。

证据：`EXPERIMENT_B26M-PR24-MULTITASK-V1A_2026-11-28.md`、
`analysis/pr24_multitask_v1a_template_gate/`。

### PR24 V2 曲线—事件一致性筛选（2026-11-28）

在 all4 上增加可微曲线—峰谷事件一致性损失，筛选 raw、seed2021、fold1–4。
consistency weight 0.05/0.10 的 Full MAE 为 `27.190/27.199`，Block24 为
`26.724/26.723`；相对 V0 all4 只有 0.05%–0.15% 的微小改善。

峰时和谷时误差约改善 0.01–0.02 月，但峰幅和周期长度变差，0/2 通过
辅助指标不退化门。按预登记停止，不扩五 seed、不跑 chrono，不据此选择
主配置。

证据：`EXPERIMENT_B26M-PR24-MULTITASK-V2-SCREEN_2026-11-28.md`、
`analysis/pr24_multitask_v2_screen/`。

### PR24 V3 辅助头拓扑筛选（2026-11-28）

在 raw、seed2021、fold1–4 上比较 linear、MLP128 和 MLP256 辅助头。
MLP128 的 Full/Block24 分别退化 `1.58%/1.12%`，超过 1% 曲线门。
MLP256 的 Full/Block24 变化为 `+0.57%/+0.02%`，峰时/谷时 MAE
改善 `3.77%/12.61%`，峰幅改善 `1.35%`，周期长度退化 `3.94%`，
通过 raw 预设门。

13m MLP256 的曲线、峰时和谷时均改善，但周期长度 MAE 恶化 `10.91%`，
超过 5% 门。预先规定 raw/13m 同时通过才扩展，因此不跑五 seed 和 chrono。
主配置仍未选择。

证据：`EXPERIMENT_B26M-PR24-MULTITASK-V3-TOPOLOGY_2026-11-28.md`、
`analysis/pr24_multitask_v3_topology/`。

#### MLP-256 全量探索性扩展

景修要求不修改原门槛，但把 MLP-256 作为 exploratory candidate 跑满五 seed
和 chrono。CV5 相对 V0 linear all4：raw Full/Block24 为
`27.003/26.849`，恶化 `0.80%/1.40%`；13m 为 `16.413/17.669`，
恶化 `0.63%/0.32%`。raw 和 13m 均只有 1/5、2/5 seed 改善。

chrono 为混合结果：raw SC22 recursive 改善 10.53%，13m SC21/22 recursive
改善 4.31%/7.87%，但 13m SC24 recursive 恶化 7.52%，update 与 recursive
方向不一致。原预登记门槛结论保持“不通过”，不选主配置。

证据：`EXPERIMENT_B26M-PR24-MULTITASK-V3-FULL_2026-11-28.md`、
`analysis/pr24_multitask_v3_full/`。

### PR24 V1-B 学习型残差门控（2026-11-28）

V1-B 用 leave-one-target-cycle-out RandomForest 学习 V1-A 残差门控。
240 条逐 seed 结果、48 个组中 27 组优于 baseline，oracle gate 可改善
43 组。raw SC21 的 Ridge/baseline 组改善 18.84%，13m SC22 改善 16.98%。
该结果仍是 post-hoc，且依赖 R1B forecast-origin 待审问题；不选主配置。

首次汇总因 `groupby` 后直接 `assign` 失败，已修正并完整重跑。
证据：`EXPERIMENT_B26M-PR24-MULTITASK-V1B_2026-11-28.md`。

### PR24 V2 一致性全量（2026-11-28）

consistency weight 0.05 扩到 raw/13m 五 seed 与 chrono。CV5 raw 为
`26.864/26.604`，13m 为 `16.325/17.641`，每轨只有 1/5 Full 和 2/5
Block24 seed 改善。chrono 仅 raw SC21 的 update/recursive 同时略好，
13m SC22 recursive 恶化 8.42%。不扩展固定权重搜索。

证据：`EXPERIMENT_B26M-PR24-MULTITASK-V2-FULL_2026-11-28.md`。

### PR24 V4 PR132 全量（2026-11-28）

PR132 base/all4 完成 100 个 CV5 run 和 60 个 chrono run。all4 的 Full
与 direct-cycle 在 raw/13m 均差于 base；十组 track-seed 配对中只有 2 组
两项指标同时改善。chrono 混合：13m SC24 改善 19.85%，raw SC24 恶化
11.43%。主配置未选择。

证据：`EXPERIMENT_B26M-PR24-MULTITASK-V4_2026-11-28.md`。

### PR24 V5 选择性部署（2026-11-28）

选择性门使用双峰稳定性、事件峰位、R1B 训练支持和模板峰误差。120 条结果中
启用率 15.83%，只有 SC21 会启用；SC22/SC24 因 stable double 全部回退。
代表性改善 raw SC21 all4 Ridge 为 1.55%，13m SC21 base Ridge 为 0.99%。
首次运行因浮点字符串直接 `int()` 失败，修正后完整重跑。

证据：`EXPERIMENT_B26M-PR24-MULTITASK-V5-SELECTIVE_2026-11-28.md`。

### V3 PCGrad / GradNorm-style 筛选（2026-11-28）

PCGrad 在 raw seed2021/fold1–4 的 Full/Block24 改善
`0.24%/0.90%`，峰时、谷时、峰幅均改善，但周期长度恶化 8.62%。
GradNorm-style proxy 的曲线和周期长度均未过门。两者均不扩五 seed。

证据：`EXPERIMENT_B26M-PR24-MULTITASK-V3-GRAD_2026-11-28.md`。

### V 系列代表性改善曲线汇总（2026-11-29）

从 V1-B、V2-full、V3-full、V4-full、V5 中按“同 track、同 target、
同 method”的配对 MAE 选取 11 个代表性改善案例，生成 11 张独立曲线图
和 1 张总排名图。图内同时标出原始 MAE、优化 MAE、变化百分比、
五 seed 范围与真实曲线。

最大局部改善为 V4 13m SC24 direct-cycle `-19.85%`、V1-B raw SC21
post-hoc learned gate `-18.84%`、V1-B 13m SC22 `-16.98%`。
这些均不是全局主配置的胜出证据。

证据：`ANALYSIS_2026-11-29_vseries_improvement_curves.md`、
`analysis/pr24_multitask_v_series_improvements/`。

### V3 MLP-256 真实未来预测（2026-11-29）

按 V3 MLP-256 all4 配置分别重训 raw/13m、五 seed，并生成 168 月
recursive block24 条件情景。审计 `10/10 PASS`。

raw 的谷中位为 `2030-09 / 4.94`，峰中位为 `2034-11 / 137.27`；
13m 的谷中位为 `2030-08 / 1.97`，峰中位为
`2034-02 / 165.51`。13m 五 seed 峰幅范围 `114.26–182.22`，分散明显。
没有未来真值，因此这些结果不能转换为未来 MAE。

证据：`EXPERIMENT_B26M-PR24-MULTITASK-V3-FUTURE_2026-11-29.md`、
`analysis/pr24_multitask_v3_mlp256_future/`。

### 两步走 Stage 1 纯事件模型（2026-11-29）

Stage 1 不使用曲线头或联合曲线 loss，只预测峰幅、峰时、谷幅、谷时。
CV5 50/50、chrono 30/30 完成，审计 `PASS`。

CV5 相对气候中位数，raw/13m 峰时改善 `26.1%/26.6%`，谷时改善
`38.6%/40.3%`。峰幅 CV5 改善，但 chrono 相对 V0 all4 为
raw `+2.8%`、13m `+19.1%`。谷幅在 raw/13m SC21 仍明显差于中位数。
Stage 2 必须使用预测事件，并保留 baseline fallback 与扰动测试。

证据：`EXPERIMENT_B26M-EVENT2STAGE-STAGE1_2026-11-29.md`、
`analysis/pr24_stage1_full/audit.json`。

### 两步走 Stage 2 事件条件化曲线 screen（2026-11-29）

使用 Stage 1 的 out-of-fold 预测事件，在 PR24 base 和 V0 all4 上测试局部
时间修正、软峰幅修正和 peak-only 分支。五 seed × folds1–5 的 CV5，以及
SC21/22/24 × 五 seed 的 chrono 完成。

`S2 time + soft amplitude` 相对 PR24 base 的 Full MAE 为 raw
`-0.22%`、13m `-0.89%`；chrono 为 raw `-0.52%`、13m `-1.65%`。
收益集中在峰区，单独事件时间几乎无效。raw 的谷区和跨 seed 方向仍不稳定，
因此只保留为条件性候选，不设默认配置。

低维 Ridge 学习残差同时完成五 seed CV5 和 chrono。它能进一步改善峰区，
但 chrono 谷区在 raw/13m 分别变差 `+1.48%/+5.03%`，整段收益也未超过
手工 S2。因此当前停止继续增加残差复杂度。

证据：`EXPERIMENT_B26M-EVENT2STAGE-STAGE2_2026-11-29.md`、
`analysis/pr24_stage2_event_screen/audit.json`、
`analysis/pr24_stage2_event_chrono/audit.json`、
`analysis/pr24_stage2_residual_screen/audit.json`、
`analysis/pr24_stage2_residual_chrono/audit.json`。

### 两步走真实未来预测（2026-11-29）

> **BASE 错误**：以下 future curve 和 Stage 1 事件输出均由缺失
> `model.eval()` 的旧入口生成。正式结果引用下一节 EVALMODE-FUTURE。

全历史重新训练 raw/13m 的 Stage 1 事件模型各五 seed，再从最新端点生成
168 月未来曲线。Stage 2 的峰修正在 raw/13m 五 seed 全部启用；谷事件因
预测约 2037 年进入官方极小期且谷幅约 306–393 SSN，超出历史官方极小期
范围，被安全门全部回退。

五 seed 中位最终峰：

- raw base `2034-08 / 128.21`，两步走 `2035-02 / 142.07`；
- 13m base `2034-09 / 146.07`，两步走 `2035-02 / 154.96`。

证据：`EXPERIMENT_B26M-EVENT2STAGE-FUTURE_2026-11-29.md`、
`analysis/pr24_event2stage_future/audit.json`。

### PR24 Future eval-mode 重放与图件重建（2026-11-29）

保留全部已有 checkpoint，不重新训练；40 条模型未来曲线和 10 条 Stage 1
事件输出统一使用 `model.eval()` 重放。原始数据、标签、切分和 checkpoint
均未修改。

正式 PR24 curve-only 基线：

- raw：逐 seed 峰中位 `104.82 @2035-06`；中位曲线峰 `104.73 @2035-10`；
- 13m：逐 seed 峰中位 `128.39 @2035-02`；中位曲线峰 `126.94 @2035-07`。

eval-mode 两步走：

- raw：峰修正 5/5 启用、谷修正 1/5；逐 seed 峰中位
  `118.90 @2034-11`，谷区基本不变；
- 13m：峰修正 5/5 启用、谷修正 0/5；逐 seed 峰中位
  `134.89 @2034-11`，谷区不变。

方法族图、V0/V3/早期多任务峰修正图、峰谷数据表和完整图名已写入：

- `EXPERIMENT_B26M-PR24-EVALMODE-FUTURE-REBUILD_2026-11-29.md`
- `FIGURES_2026-11-29_evalmode_future.md`
- `analysis/pr24_evalmode_future_2026-11-29/`

方法族图同时保留 2026-11-27 的历史 train-mode 多任务轮廓，raw 峰
`137.2 @2035-01`、13m 峰 `153.9 @2034-02`，用于追溯其峰值修正前状态；
该历史曲线有显式 Dropout 标记，不与 eval-mode 正式 base 混淆。

### “效果更好”的证据与文献边界（2026-11-29）

使用 `deep-research` 对太阳周期预测、平滑口径、预测评价和多任务学习做定向
调研。当前最强可写结论是事件时间相对气候中位数有稳定技能；尚不能写成相对
物理前兆或 DTW analog 全面领先。论文材料需补同协议外部基线、消融、逐周期、
分 horizon、统计不确定性和失败边界。

证据：`project_docs/ANALYSIS_2026-11-29_claiming_improvement_evidence_plan.md`。

### B26M-26YUCE：SC26 重训与 gated/free 双线（2026-12-01）

旧 SC26 Stage1 复用了 V0 四头标签，把“谷时、周期长度”误当成“谷幅、
谷时”，使旧 Stage1 谷幅出现 290–389 的物理异常。本次建立 Stage1 专用
标签，四头恢复为 `峰幅、峰时、谷幅、谷时`，并重新训练 raw/smooth13 各五
seed。

正式运行 `B26M-26YUCE`：

- V0 10/10、Stage1 10/10，全部 50 epoch；
- config/checkpoint/log 均 20/20；
- block24、horizon168、eval mode、clip0；
- 每条曲线 168 行，NaN=0，负值=0；
- `26yuce/audit.json = PASS`。

SC26 条件结果：

| 方法 | 轨道 | 门控/应用 | 峰值中位 |
|---|---|---:|---:|
| Ridge gated | raw | 1/5 | 2035-11 / 97.48 |
| Ridge gated | smooth13 | 0/5 | 2036-01 / 120.07 |
| Ridge free | raw | 5/5 | 2035-11 / 202.82 |
| Ridge free | smooth13 | 5/5 | 2036-01 / 165.24 |

raw free 的官方平滑极值为 202.82，原始月均曲线峰为 212.59。gated/free
两条线并存，gated 保持景修选定的主模型身份；free 只用于说明 Ridge 目标
稳定应用后的结果，不替换主模型。

证据：`EXPERIMENT_B26M-26YUCE_2026-12-01.md`、`26yuce/RUN_LOG.md`、
`26yuce/audit.json`、`26yuce/figures/SC26_gated_vs_free_*.png`。

### B26M-SC26-AB：raw 重训与 R1B A/B（2026-12-02）

为避免 2026-12-01 raw 峰谷后处理平滑问题，建立独立实验目录
`sc26_ab_2026-12-02/`，从 raw 全历史重新训练 V0 五 seed，并在同一批 V0 上
比较两种 R1B 下降特征：

- A：`decline_pct_24m` 使用平滑峰与 causal 13m；
- B：`decline_pct_24m_raw` 使用 raw 峰与 raw 起报月值。

训练与推理：

```text
raw origin=2026-10
V0 seeds=2019–2023
epochs=50
R1B=Ridge(alpha=10), raw target
horizon=168
block=24
raw extrema smoothing=none
```

R1B 峰幅：

| 变体 | SC24（真值146.1） | SC25（真值216.0） | SC26 |
|---|---:|---:|---:|
| A | 177.936 | 210.609 | 212.585 |
| B | 204.489 | 232.924 | 219.020 |

SC26 曲线：

- V0 峰中位 `102.520 @2035-12`，范围 `97.644–107.160`；
- A/B gated 均 `1/5` 激活，中位 `105.659`；
- A gated 范围 `97.644–212.585`；B gated 范围 `97.644–219.020`；
- A free/B free 为 `212.585/219.020`；
- 谷中位 `2030-08 / 0.00`。

泄漏与完整性：

- A/B SC26 目标遮蔽/篡改 6/6 PASS；
- A/B SC24/SC25/SC26 截断到起报点重建 6/6 PASS，差值为 0；
- 23 条 SC26 训练样本的当前 raw 峰均不晚于各自起报点；
- 5/5 V0、25 条曲线、168 行，NaN=0、负值=0；
- `audit.json=PASS`；SC26 无真值，不批准 push。

证据：`EXPERIMENT_B26M-SC26-AB_2026-12-02.md`、
`sc26_ab_2026-12-02/audit.json`、
`sc26_ab_2026-12-02/figures/SC26_AB_raw_forecast.png`。

### B26M SEED-ENVELOPE-GATE（2026-12-09）

目的：把 seed 级事件门控替换为周期级“严重低估 + 事件一致”门控，
并以新 seed `2024–2028` 作为论文主结果。

门控：

```text
G_k = 1[(Ahat_k - max_seed(V0 peak)) / current_peak > 0.25
      and all_seed |event_center - V0 peak| <= 24]
```

结果：

- 新 seed：SC24 raw/13m `0/5`；SC25/26 raw/13m `5/5`；
- 旧 seed 与 10 seed 合并模式相同；
- `tau=0.20–0.26` 内模式不变；
- SC25 新 seed 门控后 MAE：
  - raw `26.388 -> 22.946`；
  - 13m `22.516 -> 11.756`；
- SC26 新 seed 固定峰幅：
  - raw `212.585 @ 2035-09`；
  - 13m `165.237 @ 2034-12`。

完整性：

- 60 个新训练 run：30 baseline + 30 V0 all4；
- 60 forecast、50 block、60 config、60 checkpoint、60 log；
- 无空日志、无训练错误；
- 8 组 PNG+PDF 图件，图形数据审计 PASS。

边界：

- SC24/25 仍为开发历史，不是独立盲测；
- SC26 无真值；
- 新 seed 不是模型结构升级；
- 本实验跑前未先写模板和预尸检，已作为流程缺陷记录。

证据：

```text
EXPERIMENT_B26M-SEED-ENVELOPE-GATE_2026-12-09.md
project_docs/REPORT_2026-12-09_gate_seed_stability.md
analysis/GATE_SEED_STABILITY_2026-12-09/audit.json
yubaocailiao/prototype_academic-newseed/figure_data_audit.json
```
