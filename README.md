# advanced_compiler_agent — 950PR 算子迁移团队协作仓

把 TileOPs 的 LLM 算子从 GPU 迁移到华为昇腾 **Ascend 950PR**，并在 950PR 上做正确性验证与性能优化。

**本仓是团队内部协作仓**：各算子负责人在这里迁移、调优自己负责的算子；验收区（01-06 编号目录）暂缓启用。

- 硬件：Ascend950PR（`npu-smi` 报 `NPU Name: 9579`，28 cube / 56 vector）
- 软件：CANN 9.2.x / python 3.12 / torch 2.13.0+cpu / torch-npu 2.13.0rc1 / tilelang 0.1.15
- 环境指纹：`env/versions.txt`、`env/env-manifest.json`、`env/requirements-freeze.txt`

---

## 你是团队成员？（照这里干活）

### 1. 新机器就位（clone 后跑一条命令）

```bash
git clone git@github.com:xiaolv-667/advanced_compiler_agent.git
cd advanced_compiler_agent
bash restore.sh            # 装依赖 + 生成本机工具链锁 + 无卡编译冒烟
```

### 2. 启动迁移框架（Agent 流水线）

```bash
cd tilelang-mlir-ascend-950
source .agents/platforms/toolchains/ascend/env-950pr.sh
check_950pr                 # 四项自检
opencode                    # 选 tilelang-op-conductor
```

### 3. 提交算子（一人一目录，5 步）

> **新来的先读 [06-交付说明/组员上手.md](06-交付说明/组员上手.md)**（5 分钟，从 Fork 到 PR 的傻瓜流程）。

```bash
git checkout -b feat/op-<算子名>                 # 1. 开分支
# 2. 拷贝 03-算子交付/_TEMPLATE → 03-算子交付/<算子名>/，填 MANIFEST.yaml 与验收报告
python 04-一键验收/check_manifest.py <算子名>    # 3. 本地校验
python 04-一键验收/generate_report.py            # 4. 重建总表（确认自己的行进去了）
git push && 提 PR                                # 5. 提交，维护者合并
```

详细规范见 [06-交付说明/团队提交规范.md](06-交付说明/团队提交规范.md)。

## 协作规则（必读）

| 规则 | 内容 |
|---|---|
| 一人一目录 | 只动 `03-算子交付/<自己的算子>/`，不碰别人的目录 |
| 分支 + PR | **禁止直接 push main**。每人开 `feat/op-*` 分支，提 PR；main 由维护者（吕盼豪）统一合并 |
| 总表不手改 | `01-验收总览/` 下的表由 `generate_report.py` 生成，防多人冲突 |
| 结果留痕隔离 | 结果写 `05-结果留痕/<日期>/<自己的算子>/` |
| 三件套归位 | 算子代码 → `TileOPs-ascend950/`；优化经验 → `团队算子优化经验-总汇.md`；瓶颈报告 → 各自算子目录 `perf_opt/`、`evidence/` |
| 卡位 | 用卡前先 `npu-smi info` 确认空卡；同一时间只允许一人跑 benchmark |
| 接入方式 | 默认 fork + PR（零配置，人多人少都行）；若加 collaborator，必须同步开启 main 分支保护 |

## 目录速览（团队视角）

| 路径 | 作用 |
|---|---|
| `tilelang-mlir-ascend-950/` | 框架执行环境（conductor + 子代理 + 知识库 + 算子实验） |
| `TileOPs-ascend950/` | 交付目标仓（kernel 落点 + tests + benchmarks） |
| `TileOPs/` | GPU 上游算子库，迁移源（`$GPU_REPO`，只读） |
| `03-算子交付/` | 每算子一个目录：MANIFEST + kernel + tests + precision + perf |
| `04-一键验收/` | 自测脚本：环境自检 / 一键跑 / 报告生成 |
| `01-验收总览/`、`02-验收口径/`、`05-结果留痕/`、`06-交付说明/` | 验收相关（**暂缓启用**，2/11 验收前启用） |
| `gpu_mirror_950pr/` | 950PR 镜像/工作负载对照 |
| `ascend950-eval/` | 可行性/迁移流程文档 |
| `env/` | 环境指纹、依赖锁、版本记录 |
| `团队算子优化经验-总汇.md` | 团队踩坑与优化经验（持续积累） |
| `wheels/` | torch-npu 等 PyPI 拿不到时的本地 wheel |

## 哪些东西不在仓库里

仓库刻意**不存**大件，按需重建或单独同步：

| 内容 | 体积 | 处理方式 |
|---|---|---|
| `venv-ascend950/` | 1.4G | 不入库，`restore.sh` / `setup.sh` 现场创建 |
| `/usr/local/Ascend`（CANN） | 13G | 随驱动盘安装，不入库 |
| `shared_assets/`（模型 + 数据集） | ~6.3T | 不入库，见 [ASSETS.md](ASSETS.md) |
| `**/reports/`、msprof 产物、`kernel_meta/` | 数百 MB | 不入库（生成物，跑一次就有） |
| `.deepseek.key` / `.env` | 几十字节 | 不入库（密钥）；本机自行放置 |

## 真的要用卡

```bash
export ASCEND_RT_VISIBLE_DEVICES=0          # 先 npu-smi info 选一张空卡
export PYTHONPATH=$PWD/tilelang-mlir-ascend-950/examples/TileOPs:$PYTHONPATH
python -m pytest tilelang-mlir-ascend-950/examples/TileOPs/tests/ops/<你的算子测试> -q
```

编译和设计阶段不占卡（`ASCEND_RT_VISIBLE_DEVICES=` 置空即可），只有精度与调优阶段需要独占卡。

## 常见问题

| 现象 | 处理 |
|---|---|
| `fingerprint differs from ...` | 锁不是本机生成的，重跑 `bash setup-framework.sh` |
| `torch-npu` 装不上 | 确认 `wheels/` 下有 cp312 的 wheel，且用 `--no-index --find-links wheels` |
| `unrecognized device model` | `npu-smi info -t board -i 0` 看 `NPU Name` 是否为 9579 |
| `aclrtGetSocName` 失败 | 该驱动特性，型号统一用 `npu-smi info -t board` 取 |
| `Agent not found: "tilelang-op-conductor"` | 必须在 `tilelang-mlir-ascend-950/` 内启动 opencode，中途别换目录 |
| `CXX: None` 告警 | 编译走 `bishengir`，不经宿主编译器；涉及 host 编译时再设 `CXX` |

## 验收区说明（暂缓）

01-06 编号区为 **2/11 一阶段验收** 准备，目前不启用；启用步骤见
[验收仓库改造方案.md](验收仓库改造方案.md)（P2 样板：把各算子产物按模板填入并跑
`generate_report.py` 生成总表）。

改造全貌与两仓关系见 [06-交付说明/与开发仓关系.md](06-交付说明/与开发仓关系.md)。
