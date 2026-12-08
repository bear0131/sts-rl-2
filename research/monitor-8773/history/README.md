# agy 接手以来的训练曲线

截至 2026-12-08 的 Git 快照。共有 **43 条训练的连续逐轮记录，共 10,716 条**，按训练 ID 和轮号去重。另有 **29 条早期实验**只找回部分训练点、冻结评测、区间统计或测速。[机器可读索引](catalog/index.json) 列出每条训练的文件、轮数、缺口和 SHA-256。

![铁甲 A20 两条四机主线的训练回报与碎心率](catalog/ironclad-r1-r2.png)

| 四机战士训练 | 已收录轮次 | 零搜索冻结评测 |
| --- | ---: | ---: |
| [R1 主线](a20heart-v2-r1.json.gz) | 1–924 | 31 个轮次 |
| [R2 从零主线](a20heart-v2-r2.json.gz) | 1–1,038 | 20 个轮次 |
| [R1 第一次回滚前](a20heart-v2-r1-pre-rollback-400.json.gz) | 400–430 | R425，128 局 |
| [R1 第二次回滚前](a20heart-v2-r1-before-second-rollback.json.gz) | 401–432 | R424，128 局 |

两条回滚分支各自的冻结评测取自 [12 月 1 日实测日志](../../../worklog/2026-12-01.md)。R1 第一次回滚文件的 R400 是分叉的公共起点。每个分支保留自己的后续轮号。R2 在 R25 和 R68 更换采样规模，使用文件中逐轮的 `global_timesteps`。不同训练的 `rollout_round` 不代表相同的训练预算。训练碎心率使用当轮完局数为分母，冻结评测的局数在相应评测字段中。

### 读取数据

- 本目录顶层的 `.json.gz` 与 8773 历史导入器兼容。解压后读取 `rows`，用 `rollout_round` 定位轮次。R1、R2 结合了本机四卡归档与原有冻结评测，两份来源共同记录的轮号和累计步数已逐点核对。
- [逐轮实验数据](experiments/) 保留原训练器的数值字段，覆盖北京的 Wave-WMT、Stage 2 多条对照、v22–v31，以及开封 GMAC 64/128 和原实验机 WMT v2 两组。解压后读取 `rounds`；`evals` 和可选的 `base_eval` 单列。碰到同轮重复记录时优先使用存档历史，再用完整日志记录或控制台实测补尾部。每行 `source` 标注取值来源，控制台小数精度依原输出。训练中途停止或从断点分叉的实验只收录它实际跑过的区间。仅当源数据给出累计步数，或单次训练的固定采样配置完整时，才写累计步数。
- [早期实验的已核实数据点](milestones/reported-points.json) 包括单卡初版、消融、猎手、机器人、观者和第一代 WMT。每条数据附工作日志行号。评测按搜索模式分开，`windows` 记录多轮合计；`contN_*` 的轮号统一用父存档 N 加续训轮数。两台原实验机在本次采集时不可连接，因而这些实验缺少完整逐轮文件。
- 同一训练有时同时提供监控格式和训练器格式，使用同一个 `run_id` 对应。北京 v23 重启前与 Softplus 重启后分别归档。v31 是采集时的快照，后续轮次由实时监控继续记录。

### 逐轮文件清单

| 训练 ID | 轮次范围 | 点数 | 下载 |
| --- | ---: | ---: | --- |
| `a20heart-v2-r1-before-second-rollback` | 401–432 | 32 | [8773](a20heart-v2-r1-before-second-rollback.json.gz) |
| `a20heart-v2-r1-pre-rollback-400` | 400–430 | 31 | [8773](a20heart-v2-r1-pre-rollback-400.json.gz) |
| `a20heart-v2-r1` | 1–924 | 924 | [8773](a20heart-v2-r1.json.gz) |
| `a20heart-v2-r2` | 1–1038 | 1038 | [8773](a20heart-v2-r2.json.gz) |
| `stage2_ddp2_nosearch_200r` | 1–189 | 189 | [8773](stage2_ddp2_nosearch_200r.json.gz) · [训练器](experiments/stage2_ddp2_nosearch_200r.json.gz) |
| `stage2_ddp2_v2aligned_pure_ppo_gmac` | 1–21 | 21 | [8773](stage2_ddp2_v2aligned_pure_ppo_gmac.json.gz) · [训练器](experiments/stage2_ddp2_v2aligned_pure_ppo_gmac.json.gz) |
| `stage2_ddp2_v2aligned_pure_ppo_gmac128` | 1–478 | 478 | [8773](stage2_ddp2_v2aligned_pure_ppo_gmac128.json.gz) · [训练器](experiments/stage2_ddp2_v2aligned_pure_ppo_gmac128.json.gz) |
| `stage2_ddp4_v23_pure_ppo_24h_pre_softplus` | 1–53 | 53 | [8773](stage2_ddp4_v23_pure_ppo_24h_pre_softplus.json.gz) · [训练器](experiments/stage2_ddp4_v23_pure_ppo_24h_pre_softplus.json.gz) |
| `smoke_ddp2` | 1–3 | 3 | [训练器](experiments/smoke_ddp2.json.gz) |
| `smoke_stage2` | 1–2 | 2 | [训练器](experiments/smoke_stage2.json.gz) |
| `smoke_stage2_v2` | 1–2 | 2 | [训练器](experiments/smoke_stage2_v2.json.gz) |
| `stage2_ddp2_fork120_wmt_local_200r` | 121–135 | 15 | [训练器](experiments/stage2_ddp2_fork120_wmt_local_200r.json.gz) |
| `stage2_ddp2_loweta_isppo_200r` | 1–60 | 60 | [训练器](experiments/stage2_ddp2_loweta_isppo_200r.json.gz) |
| `stage2_ddp4_v23_pure_ppo_24h` | 1–337 | 337 | [训练器](experiments/stage2_ddp4_v23_pure_ppo_24h.json.gz) |
| `stage2_ddp4_v24_hlgauss_pure_ppo` | 1–660 | 660 | [训练器](experiments/stage2_ddp4_v24_hlgauss_pure_ppo.json.gz) |
| `stage2_ddp4_v25_high_density_ema_pure_ppo` | 1–118 | 118 | [训练器](experiments/stage2_ddp4_v25_high_density_ema_pure_ppo.json.gz) |
| `stage2_ddp4_v25b_high_density_ema_pure_ppo` | 1–2501 | 2501 | [训练器](experiments/stage2_ddp4_v25b_high_density_ema_pure_ppo.json.gz) |
| `stage2_ddp4_v26_600m_balanced_meta_ppo` | 1–127 | 127 | [训练器](experiments/stage2_ddp4_v26_600m_balanced_meta_ppo.json.gz) |
| `stage2_ddp4_v27_600m_decoupled_linear_ppo` | 1–132 | 132 | [训练器](experiments/stage2_ddp4_v27_600m_decoupled_linear_ppo.json.gz) |
| `stage2_ddp4_v28_600m_shared128_pema_ppo` | 1–1295 | 1295 | [训练器](experiments/stage2_ddp4_v28_600m_shared128_pema_ppo.json.gz) |
| `stage2_ddp4_v29_600m_slotgrp_cmap_2048e_ppo` | 1–259 | 259 | [训练器](experiments/stage2_ddp4_v29_600m_slotgrp_cmap_2048e_ppo.json.gz) |
| `stage2_ddp4_v2aligned_pure_ppo_24h` | 1–1200 | 1200 | [训练器](experiments/stage2_ddp4_v2aligned_pure_ppo_24h.json.gz) |
| `stage2_ddp4_v30_600m_512h_2048e_slotgrp_cmap_ppo` | 1–241 | 241 | [训练器](experiments/stage2_ddp4_v30_600m_512h_2048e_slotgrp_cmap_ppo.json.gz) |
| `stage2_ddp4_v31_600m_512h_16st_uregfix_ppo` | 1–198 | 198 | [训练器](experiments/stage2_ddp4_v31_600m_512h_16st_uregfix_ppo.json.gz) |
| `stage2_scratch60_nosearch` | 1–32 | 32 | [训练器](experiments/stage2_scratch60_nosearch.json.gz) |
| `stage2_scratch60_wmt_kl` | 1–18 | 18 | [训练器](experiments/stage2_scratch60_wmt_kl.json.gz) |
| `stage2_v2_scratch80_nosearch` | 1–80 | 80 | [训练器](experiments/stage2_v2_scratch80_nosearch.json.gz) |
| `stage2_v2_scratch80_wmt_kl` | 1–80 | 80 | [训练器](experiments/stage2_v2_scratch80_wmt_kl.json.gz) |
| `stage2_v2_scratch80_wmt_kl_isppo_s24_g1468` | 1–80 | 80 | [训练器](experiments/stage2_v2_scratch80_wmt_kl_isppo_s24_g1468.json.gz) |
| `stage2_v2_scratch80_wmt_kl_loweta_isppo_s16_g1468` | 1–80 | 80 | [训练器](experiments/stage2_v2_scratch80_wmt_kl_loweta_isppo_s16_g1468.json.gz) |
| `v22b_closed_b16_s12_w6_30r` | 1–30 | 30 | [训练器](experiments/v22b_closed_b16_s12_w6_30r.json.gz) |
| `v22b_closed_b8_s12_30r` | 1–30 | 30 | [训练器](experiments/v22b_closed_b8_s12_30r.json.gz) |
| `v22b_closed_b8_s12_qreal005_30r` | 1–30 | 30 | [训练器](experiments/v22b_closed_b8_s12_qreal005_30r.json.gz) |
| `v22b_closed_b8_s20_30r` | 1–30 | 30 | [训练器](experiments/v22b_closed_b8_s20_30r.json.gz) |
| `v23_deep_w8_k4_b20_loweta_35r` | 1–35 | 35 | [训练器](experiments/v23_deep_w8_k4_b20_loweta_35r.json.gz) |
| `v23_replica_b8_s12_seed9137_30r` | 1–30 | 30 | [训练器](experiments/v23_replica_b8_s12_seed9137_30r.json.gz) |
| `v23_w4_k6_b16_s14_60r` | 1–60 | 60 | [训练器](experiments/v23_w4_k6_b16_s14_60r.json.gz) |
| `v23_wide_w6_k6_b24_loweta_35r` | 1–35 | 35 | [训练器](experiments/v23_wide_w6_k6_b24_loweta_35r.json.gz) |
| `v24_kl_deep_w8_k4_b20_35r` | 1–35 | 35 | [训练器](experiments/v24_kl_deep_w8_k4_b20_35r.json.gz) |
| `v24_kl_w4_k6_b16_s14_30r` | 1–30 | 30 | [训练器](experiments/v24_kl_w4_k6_b16_s14_30r.json.gz) |
| `v24_kl_wide_w6_k6_b24_35r` | 1–35 | 35 | [训练器](experiments/v24_kl_wide_w6_k6_b24_35r.json.gz) |
| `v2_closed_30r` | 1–30 | 30 | [训练器](experiments/v2_closed_30r.json.gz) |
| `v2_openloop_prior4x2_20r` | 1–20 | 20 | [训练器](experiments/v2_openloop_prior4x2_20r.json.gz) |
