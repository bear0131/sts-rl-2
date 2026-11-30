# Search Algorithm Evaluation & Diagnostics (`research/search`)

本目录用于研究一步战斗搜索和预算分配，复用主线的模拟器、模型和 CUDA 采样器。训练可以单独安装和运行。

## 目录结构

- `bank.py`：`RootLeafBank` 打包、读取，以及按 `game_id` 严格留出的 `dev / holdout` 切分（保证同一局游戏与同一场战斗的所有根节点落在同一侧）。
- `sandbox.py`：L0 付费查询沙盒（`RootQuerySession` 禁止重复查询且隐藏评测世界）、冻结 teacher 输入打包（`pack_teacher_search_inputs`）与独立评测打分（`evaluate_root_decision`），并排输出 Q 遗憾、冻结 teacher 期望 Q 遗憾、双向胜负比例、`KL(P_ref || P_alg)`、`TV` 与 2×2 分离象限。
- `policies.py`：`CpuRacePolicy`（FP32 精确复现 GPU `Fast` 淘汰、早停与配对差值回填）、`UniformBudgetPolicy`（均匀预算曲线），以及 `FAST_CONFIG`、`FAST_VARGUARD_CONFIG`、`verify_cpu_fast_vs_gpu` 对齐校验。
- `analyze.py`：CLI 入口，支持 `pack`、`verify-parity`、`audit`、`summarize-cf` 和战局卡片格式化（`format_root_card`）。
- `native/search_audit.cpp` 与 `native/CMakeLists.txt`：独立 GPU 诊断可执行文件 `sts-search-audit`，复用主线静态库与 `live.cubin / room.cubin`。`collect`、`dump-bank`、`score-teacher`、`replay-cf` 处理战斗根节点，`seed-games`、`select-games` 创建和接续整局对照。

## 编译原生工具（GPU 机器）

下例使用主线静态库的构建目录 `/root/sts-turbo/build`。该目录由 `STS_PYTHON=OFF` 的 CMake 配置生成，包含 `libsts_game.a`。

```bash
cmake -S research/search/native -B /root/sts-search-research/build \
  -DSTS_MAIN_SOURCE="$PWD" -DSTS_MAIN_BUILD=/root/sts-turbo/build \
  -DSTS_TORCH_ROOT=/root/miniconda3/lib/python3.12/site-packages/torch
cmake --build /root/sts-search-research/build -j8
```

## 常用流程

1. 采集真实多选战斗根节点：

```bash
sts-search-audit collect CHECKPOINT INIT_STSBAT LIVE_CUBIN ROOM_CUBIN OUT_DIR \
  --race-preset fast --steps 35 --max-roots 2048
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

## 在原生训练中使用 paired-precision

每个多选战斗根先给每个动作分配 18 个共同的随机世界。对每个世界，先算所有动作的平均回报，再计算每个动作相对这个平均值的差。各动作的差在 18 个世界中的样本标准误都不超过 0.005，且至少一个叶子的回报绝对值超过 0.0001 时，搜索在这里结束。其余根继续计算主线预算内剩下的所有叶子。预算不足 18 个完整世界时直接用满，包括最后一个世界只覆盖部分动作的情形。

这个标准误供算法决定计算量。18 个世界可能都没有遇到某种罕见的死法。要给出有限样本的误差保证，还需计入回报取值范围等因素。[Veness 等，共同随机数与搜索方差](https://proceedings.neurips.cc/paper/2011/hash/d736bb10d83a904aefc1d6ce93dc54b8-Abstract.html) · [Mnih 等，经验 Bernstein 停止规则](https://icml.cc/Conferences/2008/papers/523.pdf)

teacher 始终读取每个动作已查叶子的原始平均回报。采样器把同一份搜索输入和实际出手概率写入训练轨迹，供 PPO 和学生蒸馏使用。需要本版本构建的原生采样器和 CUDA 模块。

```bash
STS_SAMPLER_FLAGS="--race-preset paired-precision" bash tools/run_native_training.sh \
  "$checkpoint" "$boundary" "$modules/live.cubin" "$modules/room.cubin" "$output" 2
```

轮次回执的 `stats.search_allocation` 和更新后存档的 `native_search_allocation` 记录本轮采样用的算法。聚合后的 `search_allocation_by_rank` 按 rank 列出各机设置。后续启动时用相同的采样参数即可续训。若存档使用 Muon，优化器的 PyTorch 需要提供 `torch.optim.Muon`。CP568 验证环境的优化器使用 PyTorch 2.9.1+cu128，原生采样器链接 LibTorch 2.8.0+cu128。

## 比较同种子的完整游戏

评测只从 checkpoint 导出推理所需的权重和模型配置，再从同一份游戏模板读取角色、进阶等级、奖励规则和限时。两组使用相同的种子、起始编号和游戏数，从涅奥开始。每个编号只计首局，已经结算的游戏从下一段中移出。在指定步数内仍有游戏没有结算时，命令会报出剩余数量。游戏规则判定的截断在结果中单列。

```bash
for preset in off paired-precision; do
  python -m research.search.analyze games "$checkpoint" "$boundary" "$modules" "$out/$preset" \
    --binary "$audit" --sampler "$sampler" --seed 763021 --count 128 --preset "$preset"
done
```

比较前核对两份 `cohort.json` 中的起始边界和模型摘要，再按 `games.json` 中的游戏编号配对。`dump-bank --candidate paired-precision` 还可以在同一批战斗根上导出 GPU 实际使用的动作访问数、均值和 teacher 对数概率，数组顺序与 `public_order.i32` 一致。

## 本地单元测试

```bash
.venv/bin/python -m unittest tests/test_search_research.py -v
.venv/bin/python -m unittest discover -s tests/unit -p test_paired_precision.py -v
```

大体积二进制产物（`bank.npz`、`.stsbat`、`*_in.bin`、`*_logp.bin`）存放在 git 忽略的 `runs/local/search-research/`，不入库。
