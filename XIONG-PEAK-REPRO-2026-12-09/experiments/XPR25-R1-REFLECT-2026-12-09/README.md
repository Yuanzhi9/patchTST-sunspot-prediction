# XPR25-R1-REFLECT-2026-12-09

> **状态：SUPERSEDED。** 边界修正有效，但偏度定义仍错误；现役因果组件见
> `XPR25-R1-RAMASWAMY-2026-12-09`。

## 目的

修正旧因果条件中“单边 Gaussian”与论文“中心 Gaussian”不一致的问题。

V2 因果条件规则：

- 每个目标周期只取截至起报点的 raw SSN；
- 在截断序列末端使用 reflection padding；
- 对补边后的序列应用中心 Gaussian `sigma=3.6`；
- aa 使用截至四年前兆窗口末月的中心 tapered 13-month smoothing；
- 所有输入均不晚于对应起报时刻。

## 与旧实验的关系

旧实验 `XPR25-R1-2026-12-09` 保留，不下结论性覆盖。新实验独立登记、独立
运行和独立评价。
