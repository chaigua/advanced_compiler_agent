# 环境要求

## 只读结论（验收方可选）

- 无需任何环境：看 `01-验收总览/验收总表.md` + `05-结果留痕/`。

## 复现验收（验收方 / 团队）

| 项 | 要求 |
|---|---|
| NPU | Ascend **950PR**（`npu-smi -t board` 报 `NPU Name: 9579`），28 cube / 56 vector |
| CANN | 9.2.x（推荐 9.2.1） |
| Python | 3.12 |
| 包 | torch 2.13.0+cpu / torch-npu 2.13.0rc1 / tilelang 0.1.15 |
| 工具 | `python`、`pytest`、PyYAML（`pip install pyyaml`） |

> 注意：950PR 非 canonical 950DT（32/64）。同效率 kernel 在 PR 上的 MFU 天然比 DT 低约 12.5%，
> 峰值基准必须用 950PR 自己的规格（见 02-验收口径/MFU口径.md 第 4 节）。

## 一键自检

```bash
bash 04-一键验收/check_env.sh
```
