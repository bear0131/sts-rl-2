# Search Algorithm Evaluation & Diagnostics (`research/search`)

本目录用于离线诊断和评测 1-ply 战斗搜索与预算分配算法，按单向依赖组织：只调用主线已编译的库、cubin 和冻结 checkpoint，不修改主线训练、采样或 CUDA rollout 代码。

## 目录结构

- `bank.py`：`RootLeafBank` 打包、读取，以及按 `game_id` 严格留出的 `dev / holdout` 切分（保证同一局游戏与同一场战斗的所有根节点落在同一侧）。
- `sandbox.py`：L0 付费查询沙盒（`RootQuerySession` 禁止重复查询且隐藏评测世界）、冻结 teacher 输入打包（`pack_teacher_search_inputs`）与独立评测打分（`evaluate_root_decision`），并排输出 Q 遗憾、冻结 teacher 期望 Q 遗憾、双向胜负比例、`KL(P_ref || P_alg)`、`TV` 与 2×2 分离象限。
- `policies.py`：`CpuRacePolicy`（FP32 精确复现 GPU `Fast` 淘汰、早停与配对差值回填）、`UniformBudgetPolicy`（均匀预算曲线），以及 `FAST_CONFIG`、`FAST_VARGUARD_CONFIG`、`verify_cpu_fast_vs_gpu` 对齐校验。
- `analyze.py`：CLI 入口，支持 `pack`、`verify-parity`、`audit`、`summarize-cf` 和战局卡片格式化（`format_root_card`）。
- `native/search_audit.cpp` 与 `native/CMakeLists.txt`：独立 GPU 诊断可执行文件 `sts-search-audit`，复用主线静态库与 `live.cubin / room.cubin`，提供四个子命令：`collect`、`dump-bank`、`score-teacher`、`replay-cf`。

## 编译原生工具（GPU 机器）

假设主线已编译在 `/root/sts-turbo/build`：

```bash
cmake -S research/search/native -B /root/sts-search-research/build \
  -DSTS_BUILD_DIR=/root/sts-turbo/build \
  -DCMAKE_PREFIX_PATH=/root/miniconda3/lib/python3.12/site-packages/torch
cmake --build /root/sts-search-research/build -j8
```

## 常用流程

1. 采集真实多选战斗根节点：

```bash
sts-search-audit collect CHECKPOINT INIT_STSBAT LIVE_CUBIN ROOM_CUBIN OUT_DIR \
  --preset fast --steps 35 --max-roots 2048
```

2. 导出带独立评测世界的 L0 `RootLeafBank`（支持 `--start-root` 分片以控制显存）：

```bash
sts-search-audit dump-bank CHECKPOINT ROOTS_STSBAT LIVE_CUBIN ROOM_CUBIN OUT_CHUNK \
  --eval-worlds 128 --batch 32 --start-root 0 --max-roots 512
```

3. 打包分片并做 CPU 与 GPU `Fast` 逐根对齐校验：

```bash
python -m research.search.analyze pack BANK_DIR CHUNK_0 CHUNK_1 ... --collect-meta collect_meta.jsonl
python -m research.search.analyze verify-parity BANK_DIR
```

4. 在本地写新分配策略并在 `dev` 上快速迭代：

实现满足 `AllocationPolicy` 协议的 `run(self, session: RootQuerySession) -> AllocationResult`，通过 `run_policy_on_bank(bank, policy, dev_indices)` 运行；需要精确冻结 teacher 分布时，用 `pack_teacher_search_inputs` 导出 `float32[M, 198, 2]` 并交给 GPU `score-teacher`：

```bash
sts-search-audit score-teacher CHECKPOINT ROOTS_STSBAT LIVE_CUBIN SEARCH_IN_BIN LOGP_OUT_BIN \
  --indices INDICES_JSON --batch 64
```

5. L1 同状态完整战斗反事实续打：

对挑出的分歧状态准备 `cases.json`（每条记录含 `root_id` 与若干候选首手 `{label, button}`），在同一批配对随机世界下只替换第一手，其余步骤交给同一续打策略打完整场战斗：

```bash
sts-search-audit replay-cf CHECKPOINT ROOTS_STSBAT CASES_JSON LIVE_CUBIN ROOM_CUBIN CF_OUT_JSON \
  --replicas 24 --continuation off --max-steps 160 --chunk 10
python -m research.search.analyze summarize-cf CF_OUT_JSON --bank BANK_DIR
```

## 本地单元测试

```bash
.venv/bin/python -m unittest tests/test_search_research.py -v
```

大体积二进制产物（`bank.npz`、`.stsbat`、`*_in.bin`、`*_logp.bin`）存放在 git 忽略的 `runs/local/search-research/`，不入库。
