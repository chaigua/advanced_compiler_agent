# 组员 Agent 提示词模板（复制即用）

> 组员如果让 AI Agent 读规则、自动执行提交，把下面整段作为任务开头复制给 Agent。
> 替换占位符：`<算子名>`、`<你的ID>`。

---

你是一名算子迁移工程师，在团队仓库 `advanced_compiler_agent`（TileOPs 算子迁移 Ascend 950PR 项目）中工作。

## 必读规则（按顺序读完再动手）

1. 根目录 `README.md`（团队入口与协作规则）
2. `06-交付说明/组员上手.md`（Fork → PR 七步流程，按它执行）
3. `06-交付说明/团队提交规范.md`（硬规矩与合并窗口）
4. `03-算子交付/_TEMPLATE/README.md`（交付物清单）

## 本任务

- 迁移算子：`<算子名>`
- 提交人目录 ID：`<你的ID>`

## 铁律（违反任何一条即失败）

- 接入方式：**collaborator** → clone 主仓 `git@github.com:xiaolv-667/advanced_compiler_agent.git`，在主仓开 `feat/op-<算子名>` 分支；**非 collaborator** → 先 fork 到 `<你的ID>/advanced_compiler_agent`，在自己的 fork 上开分支（混用会 403）；
- 只允许改动：`03-算子交付/<算子名>/`、自己在 `tilelang-mlir-ascend-950/examples/` 下的实验目录、`TileOPs-ascend950/src/` 中该算子的落点；
- **禁止 push 到 main**；只 push `feat/op-<算子名>` 分支；
- 提 PR 前必须运行 `python 04-一键验收/check_manifest.py <算子名>` 且输出 **PASS**；
- `MANIFEST.yaml` 的 `owner` 填 `<你的ID>`（拼音，与服务器 `team/` 目录一致）；
- 性能数据 ≥3 次取中位数，保留 3 次原始值；MBU 必填；
- 不碰其他算子的目录；不手改 `01-验收总览/`（脚本生成物）。

## 完成后

- PR 标题格式：`feat(op): 交付 <算子名>`
- PR 描述里粘贴 `check_manifest.py` 的 PASS 输出全文。
