# 与开发仓的关系

```
lvpanhao_Ops（开发仓，继续开发）
   │  每完成一个算子验收批次
   ▼
advanced_compiler_agent（本仓 = 验收结构 + 框架执行环境）
   ├─ 01-06/           验收结构：总表、口径、算子交付、一键验收、留痕、说明
   ├─ kernel/tests/benchmark：snapshot 拷贝 + 记录来源 commit（kernel/SOURCE.md）
   ├─ 结果：冻结在 05-结果留痕/<日期>/
   └─ tilelang-mlir-ascend-950/：框架执行环境，保留给团队协作（clone 即用）
```

- 本仓**只进已验证的算子产物**；框架目录作为团队开发资产保留，验收方不碰；
- kernel 采用 snapshot 拷贝 + commit 记录，**不用 git submodule**（验收方无需处理子模块依赖）；
- 每次交付打 tag（如 `accept-2026-12-08`），验收方按 tag 取货；
- 团队协作规则、分支策略见 [团队提交规范.md](团队提交规范.md)。
