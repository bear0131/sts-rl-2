# Astra 交接：当前在跑测试与初步结果

- 生成：2026-12-16 02:20:54 BJT
- 来源：本地 DSH 会话 w06（Windows 主机）；远端 BJ4 为只读 SSH 查询
- 交付：本文件随 `sts-rl-2` 的 `main` 提交交付，请 Astra 以此作为当前快照

## 1. BJ4 训练：0.5B 样本的两分支 A/B

### 1.1 `astra_18m` 母线与共享 R3600 起点

- `astra_18m` 于 2026-12-15 15:42:56.868 BJT 启动；2026-12-16 01:27:17.197 BJT 按用户要求停止在 `R3647`，原因见 `/root/autoresearch_runs/astra_18m/user_fork_stop.txt`（为 R3600 matched forks 释放四卡）；`latest_committed.json` 保留 `R3600`。
- 共享起点是 `astra_18m` 的 R3600 四卡快照（`rank0..3/stage2_r3600.pt`，由启动器校验 SHA-256）。母线 R3601–R3647 的进度不属于两个分支的对比范围。
- R3600 正式冻结评测（`history.json`）：`no_search_ema` heart_wins **50/256 = 19.53%**；`no_search` heart_wins 为 **35/256 = 13.67%**。注意：agy 在 01:26 与 01:45 的日志写 raw 39/256，与当前 `history.json` 不一致，请 Astra 后续核对；这不影响两分支从同一 R3600 起点比较。
- R3600 checkpoint 的 `ramp_natural_wins=67,670`，`terminal_mix≈0.2253`；本次分支测试不改变 reward、anchor 或超参。

### 1.2 分支 A `astra_18m_r3600_full`（当前唯一在跑的训练）

- 启动：2026-12-16 **01:28:38.934 BJT**；命令 `python3 -u /root/autoresearch_runs/audit/day14/astra_ppo.py full`；输出目录 `/root/autoresearch_runs/astra_18m_r3600_full`。
- 相对母线的改动（完整见 `changes.json`）：
  - `out_dir`: `/root/autoresearch_runs/astra_18m` → `/root/autoresearch_runs/astra_18m_r3600_full`
  - `rounds`: `7920` → `4554`
  - `finish_at_unix`: `1797399600` → `0`
  - `resume_dir`: `""` → `/root/autoresearch_runs/astra_18m`
  - `resume_round`: `0` → `3600`
  - `ppo_row_rate`: `0.625` → `1.0`
  - 其余参数沿用 R3600 的 `launch_manifest.json`。
- 预算：R3601→R4554，共 **954 轮**；`954 × 524,288 = 500,170,752` 环境样本 ≈ **0.5B**；`finish_at_unix=0`，无墙钟截止。
- 单轮结构：4×RTX 5090 DDP，`num_envs=512`/rank，`horizon=256`，每轮 32 次更新；`macro_batch=4096`/rank，`micro_batch=2048`，`ppo_epochs=1`。分支 A 有效全局行数每更新 = `4×4096×1.0 = 16,384`（母线 p625 = `4×4096×0.625 = 10,240`）。
- 截至 **2026-12-16 02:20:54 BJT**：`R3788`，`global_timesteps=1,608,318,976`；`col_s≈4.834`，`upd_s≈9.202`；`history.json` 尚无分支自己的冻结评测记录（0 evals）。运行进程：`PID 842476`（launcher）、`842492`（torchrun）、`842496–842499`（4 ranks）。
- 公开监控站默认 run 已切换为 `autoresearch_astra_18m_r3600_full`（main `a0937ea`，见 `worklog/2026-12-16.md` 的 01:45 巡检记录）。
- agy 01:45 日志预计分支 A 约 05:20 BJT 完成，并在分支 A 严格单卡冻评后才启动分支 B；以实际进度为准。

### 1.3 分支 B `astra_18m_r3600_p625`（已排队，尚未启动）

- 计划命令：`python3 -u /root/autoresearch_runs/audit/day14/astra_ppo.py p625`；同样从 R3600 分叉、同样 954 轮 / 0.5B 样本，`ppo_row_rate` 保持 `0.625`。
- 截至 **02:20:54 BJT** 未发现 p625 进程或输出目录。
- 对比要点：同起点、同种子、同模型/优化器/学习率/目标调度，唯一差异是是否保留全量 PPO 行；按相同累计样本/轮数和各自严格冻评对比，不混入母线 R3601–R3647。

## 2. 本地梯度噪声 / 临界 batch 测试（actor policy，已跑完）

- 目标：用 R3600 策略的真实 on-policy 样本估计梯度噪声与临界 batch，判断有效 batch 的收益拐点。
- 环境：Windows 主机，单张 **RTX 4060 Laptop 8GB**；Python 3.14.2 + torch 2.10.0+cu126；本地 MSVC 构建的 `sts_v2_native.pyd`（`OBS_VERSION=23`、`RUN_RULES_VERSION=2`）；源码使用与 R3600 源清单一致的 `/dev/shm/sts2-src-astrain15.d4qrz6HM` 快照；checkpoint 从 `astra_18m/rank0/stage2_r3600.pt` 裁剪（含 `env_replay`）。
- 数据：恢复 R3600 的 512 个 in-progress 环境，按当前 teacher 采样 128 步，抓取 65,536 行；过滤 `n_legal>=2 & ~trunc` 后 upper 11,889 行、combat 45,128 行。原始 advantage 均值/标准差：upper `0.03479 / 0.49833`，combat `-0.000736 / 0.23333`；按训练口径逐相位 zscore。
- 梯度口径：仅 actor PPO surrogate 在当前策略处的梯度 `g_i = -A_i ∇θ log π(a_i|s_i)`；组梯度为随机抽取 b 行的均值。**不包含** entropy、value、transition 辅助项、row sampling 权重及 PPO ratio/裁剪异常值；这是 actor policy gradient noise 诊断，不是完整训练梯度。
- 估计：每个相位随机打乱 PG 行并切成固定大小组；用组梯度样本方差和有限总体修正估计逐行梯度协方差 trace（`tr(Σ)`）；信号分别用 (a) 全样本均值平方（受噪声正向偏移，naive）与 (b) 独立半样本均值内积（无偏但方差大）估计；`B_noise_rows = tr(Σ) / ||μ||²`。

结果（h128，02:19:32 BJT 完成）：

| 相位 | PG 行数 N | 组大小 b | 组数 K | tr(Σ) | 均值²（naive） | B_noise rows（naive） | 半样本交叉 μ² | B_noise rows（半样本交叉） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| upper | 11,889 | 32 | 371 | 492.68 | 0.04972 | 9,909 | 0.01115 | 44,189 |
| combat | 45,128 | 64 | 705 | 1,201.64 | 0.02206 | 54,475 | 0.000115 | 信号不收敛（naive ≈ 1.05e7） |

- 小样本偏差：N 与 B_noise 同量级时，naive 均值² 含 `tr(Σ)/N` 噪声项，会把 B_noise 系统性压低；h32 的 naive 值只有 upper 2,716 行 / combat 11,744 行（N=2,897 / 11,425），与 h128 的 9,909 / 54,475 一起说明 naive 估计尚未收敛。半样本交叉对 upper 给出约 4.4×10⁴ 行，对 combat 在当前样本下无法把信号从零噪声中分辨出来。
- 对照当前每更新 PG 行数：分支 A 约 upper 2,973、combat 11,322；p625 约 upper 1,873、combat 7,057（由 R3600/R3601 的 `pg_valid_upper/pg_valid_combat` 和 32 次更新换算，p625 计数乘 0.625）。当前数据下两个相位都**未显示 batch-size 饱和**，但本测试是 actor-only、单 checkpoint、单条 128 步 rollout 的初步结果。
- 初步合并（用全样本均值，naive、假设相位独立）：full 的噪声/信号方差比约 **3.8**，p625 约 **6.0**；由于信号估计有正偏，这只是乐观估计，真实临界 batch 可能更大，**不能作为最终临界 batch 结论**。
- 本地脚本/产物位于 Windows `D:\tmp\astra_noise`（未同步到 BJ4）：`capture_astra.py`、`grad_noise_probe.py`、`combine_mu.py`、`rollout_h128.pt`、`upper_h128_noise.log`、`combat_h128_noise.log`、`mu_upper_h128.pt`、`mu_combat_h128.pt`。本地测试进程已于 02:19:32 BJT 全部结束；本地没有训练进程在跑。

## 3. 待 Astra/后续接手

1. 等分支 A 到 R4554 并做严格单卡冻评后，从同一 R3600 起点启动分支 B `p625`，按相同轮数/累计样本和各自冻评比较；不混入母线 R3601–R3647。
2. 本地梯度噪声结论当前只作为方向性参考：critical batch 的数量级看起来远大于当前 full batch；正式裁决仍以远端 0.5B A/B 为准。若要细化，需要更长 rollout/更多样本降低 μ² 噪声、混合相位组梯度（按实际每更新行数），并把 entropy/value/transition 与 PPO ratio/row sampling 纳入完整梯度。
3. 请核对 R3600 raw 冻评 35/256 与 agy 工作日志 39/256 的差异。
4. 母线 `astra_18m` 的 R3600 matched fork 尚未决定是否继续；分支测试完成前不要恢复母线训练。
