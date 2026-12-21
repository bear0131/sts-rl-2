# 当前工作

## 待 agy 回复

**USER-01a29919-f7a5-7b3a-943a-a4d1e6fcf507** · [agy 请从 G2 续训，按主线全局 batch 131072、每轮两遍，调整学习率并消除种子重复](worklog/2026-12-21.md#user-01a29919-f7a5-7b3a-943a-a4d1e6fcf507)

> 那你让 agy 把 batch size 和每轮训练遍数都和主线对齐，其他沿用 G2 的配置，注意学习率也要相应调整，解决种子重复的问题，多训练一段时间看看

**USER-01a2988f-b62e-7de6-93cd-7a784b85000e** · [agy 请优先用冻结的 R16380 EMA 持续生成自然对局，只训练 91 项预测](worklog/2026-12-21.md#user-01a2988f-b62e-7de6-93cd-7a784b85000e)

> 你让他先用之前的成熟模型作为样本生成器，只训练预测任务

**USER-01a297cf-6047-7598-91bc-749d9717ba23** · [agy 请将联合训练目标扩到全部可计算项，逐项精确率至少 99%](worklog/2026-12-21.md#user-01a297cf-6047-7598-91bc-749d9717ba23)

> 然后不要只盯着格挡预测了，还有各种其他地方能计算的也全部要 99%

**USER-01a297cb-9e81-7c77-999e-2ba84000b164** · [agy 请立即停 J2，完整沿用 R7_B2 加策略和价值监督，预测精度第一](worklog/2026-12-21.md#user-01a297cb-9e81-7c77-999e-2ba84000b164)

> 那你让 agy 把 J2 停了，除了输入投影可以继续用 Adam，其他完整沿用 R7_B2 的配置，在这个基础上加策略和价值监督做联合训练，别自己又改一堆东西
>
> 我们的目标是获得最强最强的预测效果，有什么都用上

**USER-01a296e9-c6e6-726d-bed1-67683f816948** · [agy 下一步请在在线 PPO 联合训练中做到强预测，同时保持打牌能力](worklog/2026-12-21.md#user-01a296e9-c6e6-726d-bed1-67683f816948)

> 让它下一步要在联合训练基础上做到强预测

## 训练与工程待办

四机 Ironclad 训练从 COMBAT49 第 501 轮接入。CPU/GPU 战斗回放、四分片转换、固定搜索、冻结评估、PPO、发布和普通恢复的入口见 [README](README.md)。验收数据见 [迁移记录](worklog/2026-11-18.md)。

| 待办 | 何时做 | 怎么验收 |
|---|---|---|
| 零搜索 Pure-RL 高水平 A20H Baseline 自主攻关（**前主线 `v43d_qcap` 留档 `R5640 (1.022B)` 全项目最高纪录：`EMA A2=205/256 (80.1%), A3=120 (46.9%), HW=44 (17.19%), fl=47.15, p50=51, rew=3.6495`**；**现役主线 `v44b`（关 `combat_aux=0.0` + 方案 B `20%+` MFU 引擎 `0c4097c`, `256e×256h=262k, global_mb=32k [mb=4096], LR=7.5e-5, mid=35% uses=2`, `PID=171333`, 写 `/` 余 `16 GiB`, 公开监控站实时同步至 `R2608+`）50 分钟狂推 `+100.1M` 步至 `R2643 [315.4M]`**：① **独立种子冻评（`eval_seed=900000000001`, 256 局严格原版）**：`R2580 (298.8M)` **`EMA 42.41 (A2=175, A3=21, HW=2, rew=2.0220)`** 首破 42 与 `rew>2.0`；`R2640 (314.6M)` **`NS 41.95 (A2=170, A3=30 [11.7% 新高], rew=2.0270)` \| `EMA 42.21 (A2=173, A3=22)`**；**重要对照观测**：在 `220M–315M` 全部 7 站同累计环境步对标中，`v44b` 暂落后 `v43d`（`314.6M`: `NS -1.32 fl / A3 30 vs 42 / HW 0 vs 5 / rew -0.225` \| `EMA -1.40 fl / A3 22 vs 33`），需在 `400M–1B` 长程拆解两项并存因素——① `v44b` 跳过 `131k/8k` 档致同步数下少 `14,400` 次优化器步（`-25.4%`）且晚开 `mid=35%`；② 关闭 `combat_aux` 对深幕的潜在代价；② **实盘速度与健康灯**：近 60 轮中位 **`7.680s (34,134 env_sps / 20.53% 整轮 MFU)`**、显存仅 `12.77/13.35 GiB`、`v44b` 累计 **`fullA3=13,782 / totHW=1,936`**、`R2584–2643` 完整一楼 `fl=40.77 / A3=8.49% / totHW=350 (5.83/r)`、`gold=82.5% / pot=92.3% / rel=89.9% / bskip=1.55% / fsm=75.8% / ev=0.857/0.965/0.848 / kl=0.0035 / gc=0.10%` 全绿**） | **北极星目标（`v44b` 以 `34.1k env_sps / 20.5% MFU` 零干扰全速推进，已挂唯一 50m 巡检定时）**：下轮 50m 将验收 **`R2700 (330.3M)` → `R3000 (408.9M)`** 跨 `400M` 区间冻评，重点追踪同环境步/同优化器步下 `v44b vs v43d` 的 `A3 / HW / rew` 差距是收窄还是固化，并留意 `/` 分区磁盘余量。请用户择机确认清理 `/root/autodl-tmp` 旧目录（`sts-rl-2-v22 11G` / `bj4-wave-wmt 8.1G` / 旧 `v41b 9.9G`）。[05:13 BJT 巡检：v44b 破 315M/42fl 与同步数 v43d 对照](worklog/2026-12-12.md#patrol-0513-v44b-r2640-315m-vs-v43d) · [04:30 BJT 回复 USER-3cc940ea](worklog/2026-12-12.md#reply-user-3cc940ea-v43-vs-v44-batch-schedule) · [02:04 BJT 方案 B 收官](worklog/2026-12-12.md#plan-b-20pct-mfu-landed-and-v44-r720-resume) | 固定 `v43d_qcap R5640 (256e×256h)` 4×RTX 5090 已实测验证数值/梯度等价性与 `20%+` MFU，过 `gpt-6.2-astra` 审查与 `78/78` 回归上线；所有模型保持独立种子 256 局严格原版规则冻结评测（`eval_seed=900000000001`）。 |
| V2-ACTIONS 保留普通跳牌及无钥匙可得时跳过宝箱 | 已修复并上线四机正式训练（R129 热升级，四机 `.so` SHA-256 前缀均为 `2fdba9525527469f`，各机均通过 15/15 Linux 回归测试）。 | 持唱歌碗可分别选牌、普通跳过和换 2 点上限（`test_v2_actions_singing_bowl_keeps_plain_skip`）。第三幕缺蓝钥匙时，饿鬼脸吃掉唯一遗物且无套娃时允许跳过，其余保证机会仍强制开箱拿蓝钥匙（`test_v2_actions_act3_chest_hungry_face_allows_skip`）。见[原始约束审计](worklog/2026-12-01.md#agy-v2-对原始六条约束的审计)。 |
| V2-DOME 搜索仅使用圆顶下可见的信息 | 已修复并上线四机正式训练（R129 热升级，四机 `.so` SHA-256 前缀均为 `2fdba9525527469f`，各机均通过 15/15 Linux 回归测试）。 | 符文圆顶下根观测屏蔽当前招式/意图/伤害/连击数/`miscInfo`，MCTS `redeterminizePreserveKnown` 严格仅基于公开历史与新世界 `aiRng` 重采样所有存活怪物的当前隐藏招式（绝不读 `moveHistory[0]`），配对根 `search_feats / q / visits` 逐位一致（`test_v2_dome_zero_search_leakage`）。见[复现记录](worklog/2026-12-01.md#agy-v2-对原始六条约束的审计)。 |
| OBS-1015 统一游戏状态的模型输入 | `1015.1–1015.5` 已上线并通过回归；**`1015.6` 上层可饮/替换药水（`kind==17`）仍存在 `obj_flt[0]=i/5` 槽位泄漏及战斗 `pot_slot_act_emb` 不等变**，归入 `V2-OBS24-POTION-SLOT` 随下版 obs 升级收净（已加严格 xfail 回归 `test_obs1015_6_upper_drinkable_potion_slot_invariance_v24`）。 | 核对六项配对用例，再以相同种子和预算比较整局结果。[观测改动及验收](#obs-1015-下一次正式训练的观测改动) |
| PERF-569 将固定分数采样压到 59 秒 | 四卡已验证最好成绩 85.860 秒。提前推进上层决策并保持各出口估值的原计算形状后，物理 0、1 同轨迹 768 步两机最慢中位数为 82.672 秒，同场上线版为 86.749 秒。物理 2、3 从共同的第 835 轮存档启用提前推进上层选择和分块出口估值，第 836、837 轮最慢机为 324.710、316.389 秒。[整轮对照与上线记录](worklog/2026-11-28.md) | 第 568 轮的四份原始轨迹，每份 128 个环境 × 768 步，搜索预算 256/1024。逐卡核对 96 项字段、终局和工作量，重复测量的四卡最慢值中位数 ≤ 59.004483073 秒。训练另计，双机每轮 393,216 个动作、12 次同步更新，最慢机墙钟 ≤ 337.635427 秒，由 8773 监守报警。 |
| SIM-TRAIN 面向训练重写整局模拟器 | 69,010 次出牌中，41,760 次已能独立结算玩家效果。线程栈从 11,600 减至 976 字节，本机 16 环境 × 768 步实模型从 80.489 增至 85.153 秒。优先让分叉后的常见规则直接产生下一决策的合法动作和学生输入。同一根创建世界时可继承公开状态。样本中首个学生动作复用 53.29%、51.27% 的行，但固定回放窗口的第一波帧段仅占墙钟 1.43%、1.59%。[分支共用的完整状态核对](worklog/2026-11-28.md#同一条战斗规则能在多少个随机世界间共用) 两台 5090 提前推进实战和准备下一根后，整轮回放从 82.130 增至 84.074 秒。若要提前执行下一批 GPU 搜索，还须复现原 rank 按环境号分配的随机世界和动作排列，实测提前准备正确的 37,541 个可搜索后继中有 9,205 个同时满足这两项。[出牌结算实测](worklog/2026-11-28.md#从出牌结算到下一次策略选择) · [整轮与随机流对照](worklog/2026-11-28.md#战斗实战能提前走多远) | 用旧引擎逐决策核对可见输入、动作顺序、各随机流、兄弟分支及存档恢复。出口估值与实战策略须复现原分数及概率。把混合批接续、等待和输入生成计入 PERF-569 整轮。 |
| CODEC-1 核对 macOS 原生状态往返 | 用 Release 构建启用 STS_PYTHON 和 STS_FULL480，运行 full480-state-codec。 | 战吼回放 turn 1 的序列化字 105 经 battle_copy 后应保留 14；逐步快照、合法动作以及从副本继续的断言全部通过。 |
| TRAIN-1 核对满预算下的选牌容差和训练收益 | 已完成。窄容差和减半学习率经过多批整局验证；最终权重和使用条件见日志。 | 同种子配对比较满预算下原 515、候选 515 和原 501，用自然整局胜负及四卡时间作决定。见 [研究记录](worklog/2026-11-18.md#501-后的胜率和选牌容差)。 |
| PERF-1 重叠梯度传输和反向计算 | 下一次需要缩短四机训练耗时时。新仓每轮更新约 55–70 秒，原运行器同硬件约 37–53 秒。先计八次梯度同步各占多少，再决定是否引入后台通信。 | 同一份 501 和原搜索预算重跑两轮。比较全组时间、第二慢机器和更新分项，同时检查固定输入的梯度、每轮 8 次 Adam、四机存档和 503 恢复。旧版复测 495.56 秒，历史最好 465.06 秒。 |

PERF-1 已测得八次同步每轮每卡合计 7.65～11.37 秒。以实际整轮约 234 秒计，即使完全隐藏也不足 5%。分组搬运已完成两轮对照，其他候选的效果和边界见[部署核对和 PPO 数据搬运](worklog/2026-11-18.md#perf-1-四机部署核对和-ppo-数据搬运)。继续追踪整轮 10% 目标时，应同时检查采样主路径。

现役四机 PPO 基线已通过 512 行物理小批的两轮与 503 恢复验收，四机墙钟 476.79 秒，第二慢更新 51.69 / 54.94 秒。后续 PERF-1 从这套更新配置比较。见[512 行四机记录](worklog/2026-11-18.md#512-行物理小批的四机验收与正式接续)。

当前训练的旧端参照来自已校验的 best-repo-runtime。采样在 rl/algorithms/full480.py，战斗请求在 rl/search/full480/full_seeded.py，行为选择在 env/search/action_selection.py，监督目标在 rl/algorithms/search_auxiliary.py，更新和梯度同步在 rl/algorithms/packed_ppo.py、rl/training/ppo_overlap.py。专用编译材料按 cuda/inputs.json 核对，501 各原档按 tests/round501/sources.json 核对。

本次 PERF-1 对照以 465.06 秒为历史最快。监督标签成批计算为 472.35 秒，当晚相同配置的原版为 479.75 秒。第一轮各卡的采样反而稍慢，下一次先剖析采样主进程和搜索工作进程的等待时间。逐轮数据见[四机实测](worklog/ppo-timing-20261118.json)。

## OBS-1015 下一次正式训练的观测改动

以下各项待实现，在下一次正式训练启动前随同一版观测契约发布。验收要检查模型实际收到的输入，覆盖实战决策、搜索分支、战后锚点和适用的上层界面。

| 输入 | 下一版怎么改 | 开训前用什么局面验收 |
|---|---|---|
| 玩家当前血量和血量上限 | 当前血量、血量上限各用一个独立 token，两个数都保留超过 200 的取值。用原始数值计算血量比例。战斗和锚点各取本分支的实时血量，奖励和地图取已结算的血量。 | `40/80` 和 `50/100` 都是半血，两个绝对值分别可辨。`200/250` 和 `250/250` 在战斗、锚点、奖励及地图分别读到 80% 和 100%。同一搜索根的两个分支各自取值。 |
| 跨战斗遗物计数 | 已持有且有持久计数的遗物在零层时也保留数值输入。钢笔尖统一用 0 至 9 层进度，另给出“下一次攻击翻倍”。蜥蜴尾巴统一用 1 表示可复活、0 表示已耗尽。 | 区分未持有和持有零层钢笔尖。核对 8 层、9 层就绪、触发归零的顺序。保持游戏状态相同时，钢笔尖 9 层和尾巴的复活资格从战后锚点到奖励页再到下场开战，三个位置读数一致。 |
| 玩家已知的抽牌堆顶 | 记录头槌、战吼等公开动作放回的牌及顺序，抽牌、洗牌时同步更新。其余牌保持未知。 | 两次头槌以相反顺序放回打击和防御，出耸肩无视前模型就能区分堆顶，随后抽到对应卡牌。洗牌后清除已打乱的顺序。 |
| 单张暴走的伤害 | 战斗手牌按卡牌实例输入本场成长后的基础伤害。 | 同一张未升级暴走在成长 0 和 10 时分别输入 8 和 18，对无伤害修正的同一目标分别打出 8 和 18。同手两张暴走各自保留成长值。 |
| 瓶装遗物绑定的牌 | 在主牌组对应的卡牌实例上保留瓶装标记，覆盖瓶装火焰、闪电和旋风。 | 同种子、同牌组，分别瓶装痛击和上勾拳。地图和锚点应读到不同的绑定对象，下一场实际起手包含各自绑定的牌。 |
| 单瓶药水的槽位 | 估值按持有的药水表示，使用或丢弃药水的动作保留物理槽位。 | 只有一瓶药时，把它从第一个可用槽换到第二个，其余状态相同，战后估值在数值误差内一致，两种摆法都能对正确槽位执行动作。 |

实现时把观测版本、编码器、模型读取和对应回归一起提交。上述用例通过后，用相同种子和搜索预算比较新旧版的完整对局胜率。[钢笔尖逐层及跨界面复现](worklog/2026-11-30.md#钢笔尖的蓄满表示与零计数输入) · [其余问题的配对结果](worklog/2026-11-30.md#除钢笔尖以外哪些公开状态在模型输入里变了样)

## V2 代码开发备忘（下次从头训练 / 结构升级）

| 待办 | 状态 / 时机 | 怎么验收 |
|---|---|---|
| V2-ARCH-INIT 合理开训配方（小方差 Embedding + 分路浮点 + 极简动作直连 + 纯净 PPO） | **已完成并完成 20 轮从头 A/B 验收**（`98f8d69`，涵盖含 `relic_emb` 在内的全部 `nn.Embedding` `0.02` 初始化、`SplitTokenProj` + `is_upgraded`、4 组 `no_decay`；Linux 39/39 单测通过；`scratch20_ab` 20 轮冻结评测 `+1.81 fl`、`upgSNR 115% vs 1.9%`、`healSNR 25.7% vs 1.7%`、`card_emb` 漂移 `95×`、`CARD_SELECT` 任务分化 `60×`、Student HP 敏感度 `5×`）。 | 已通过 `V2-EXP-SCRATCH30`（`scratch20_ab`）与全量单测，作为下一代从头开训默认配方启用。 |
| V2-STUDENT-PERF 扩容 `SearchNetV2` 与降 MCTS wave / 提升 GPU 利用率（保持 `horizon >= 256`） | **已完成 Phase 2–6 全套上线 + 四机全全新满速 `westd` 集群迁移与连续真稳态验收**（`6835319 + grad_codec=fp16_blk1024` + 三阶段分桶流水重叠 + `d193532` GPU `obs_t` 复用 + 四边 `61.9 MB/s` 私网直连，四机各自通过 GPU Triton 冒烟与 53/53 Linux 回归）。 | 全全新四机 `westd`（`D46514 / D54952 / D41299 / D44172`）`R339–R340` 连续真稳态（四卡权重逐轮全一致）：`R340` 创全程纪录 **`128.4–128.5s`（`9,180–9,188 global sps`，达旧主线 `3.34×`）**，`upd = 50.0–51.3s`（**暴露 `sync = 3.3–4.1s`，均 `3.7s`，较限流前 `-96.8%`、较 Phase 5 未限流再降 `-35%`**），`ro = 77.2–78.4s`，`peak_vram = 21.3–23.1G`，四卡 100s 1Hz `gpu = 49.2–52.1%`（均值 **`50.7%`**），且按 `0.676 GB/轮` 跑到 `R1000` 永不触发 1 TB 限速。见[四机满速 `westd` 稳态回执](worklog/2026-12-03.md#四台全新满速-westdd46514--d54952--d41299--d44172热换血完成与-r339r340-历史新纪录回执1284s--9188-global-sps-sync--3341s-gpu--507)。 |
| V2-EXIT-GRAD 独立归一 `SearchNet.exit_value_head` 梯度 | **已完成并随 `scratch20_clean` 实测验收**（`0539c71`，默认关闭 `--student-exit-independent-norm` + `--student-exit-value-weight 0.5`，精确倍率回归通过；`scratch20_clean` 早期 Student 更快收敛至真实回报且低血量敏感度提升 `5×`）。 | 下次从头训练启用；长期运行复测 `Exit student_mae` 与 `snr_hp10`。 |
| V2-ARCHIVE-DEPLOY 四机同步 Act 4 自动归档与零开销 `action_history` 回放 | **已完成并完成线上实局逐位重放验收**。R2 至 R119 已自动归档 3 场第四幕实局（`rank0/1/3` 各 1 条）。 | `rank0` R118（`seed=344043965, act=4, floor=56` 腐化之心，`632` 步）经全新 `VecStsEnv(1, ascension=20)` 逐位重放 `632/632` 步，`seed/act/floor/hp/gold/actions/result/deck/relics/action_history` 10/10 全匹配。见[验收记录](worklog/2026-12-02.md#phase-4-纯等价-ppo-提速ppopyr100-评测embedding-体检与第四幕归档逐位重放验收)。 |

## V2 实验与模型内科排队

| 排队 | 状态 | 目标与验收 |
|---|---|---|
| V2-EXP-DETBUDGET `cont650_det_budget`（R651→670）对照定论 | 已完成（**不上线四机**）。 | 同 256 种子三模式全面弱于主线（`no-search 33.66/-4.7% A2`，`adaptive 37.43 @ 47.6 ev/r (1.86× 算力)`，`Exit SNR 0.635`，`fhs` 塌缩至 `3%–6%`）；见[里程碑 30](worklog/2026-12-01.md)。 |
| V2-EXP-MILESTONES 四机主线 `R675 / 700 / 725 / 750 / 800` 里程碑验收 | **已完成（含 `R700` 与 `R800` 双 512 冻结种子基准）**。`R800` 512 局 `fixed_ula05` 创 **`40.59 fl / 64.84% A2 / A3=17, A4=17 (3.32%) / HEART=1 / rew=0.3290`**；`no-search` 首破 **`51.95% A2 / 36.95 fl / A3=5`**；四机至 `R0829` 累计 **15 场训练期碎心**（+ 2 场冻结集碎心）。 | 全部里程碑均已附 7 项旧探针完整原文与真实 Act 2 探针，见[里程碑 30/31](worklog/2026-12-01.md)。 |
| V2-EXP-ISOBUDGET 等算力（`~25.6 ev/r`）搜索预算六路对照 | 已完成（**硬证 Wish 1**）。 | `R650` 256 种子对齐 `~23–25.6 ev/r`：`learned adaptive 52.73% A2 (36.67 fl)` 大幅领先 `prior_ent 44.53% / random 47.66% / boss_elite_ent 48.05% / prior_top1 48.83%` 及 2.6× 算力 `fixed-mcts 51.17%`；见[里程碑 30](worklog/2026-12-01.md)。 |
| V2-MRI-CAMP 满血营火三项拆解 + 升级/回血范数审计 | 已完成（**机理闭合**）。 | 实测 `upg1_delta=0.299 (1.31%)`、`rest_heal24_delta=0.346 vs act_id=19.56 (56.5×)`；`WITH_RECALL` 有 `33%–62%` 合理选红钥匙，但 `NO_RECALL` Critic `87%–100%` 判敲牌而 Actor 仍 `80%–94%` 点空 `REST`；见[里程碑 30](worklog/2026-12-01.md)。 |
| V2-MRI-ACT34 Act 3 / Act 4 存活漏斗与致死尸检 | **已完成**。 | `R700 adaptive` 256 局漏斗定位：留药死亡已解决（`3.6%–9.4%`），三幕道中 67.2% 死于精英、双 Boss 致死卡组防御密度仅 `10.0%`；见[里程碑 31](worklog/2026-12-01.md)。 |
| V2-MRI-RELIC 遗物跳过全 181 项扫描与 `ULA` 截尾锁死诊断 | **已完成**。 | 定位 `R280–R340` 开启 `ULA (tau=0.0015)` 导致 19/20 微负估值遗物被放大 `667×` 后截尾锁死在 `P≈2%`；下代用 `V2-ARCH-INIT`（含 `relic_emb`）+ 更温和 `ULA tau=0.003–0.005` 延迟开启；见[里程碑 31](worklog/2026-12-01.md)。 |
| V2-EXP-SCRATCH30 从头开训（`V2-ARCH-INIT` + `V2-EXIT-GRAD` + `DAG` + `CardSelTask`）A/B | **已完成（`scratch20_ab` 20 轮双臂验证）**。 | `scratch20_clean` 20 轮冻结评测 `10.51 vs 8.70 fl (+1.81)`，`upgSNR 60×`、`healSNR 15×`、`card_emb` 漂移 `95×`、`CARD_SELECT` 分化 `60×`、Student HP 敏感度 `5×`；见[里程碑 31](worklog/2026-12-01.md)。 |
| V2-MRI-SYNERGY 多卡协同探索壁垒（消耗/格挡流零暴露） | 中期调研（基于 R650 卡池经济学与 Act 3/4 防御匮乏实证）。 | 严守无选牌打分表与无特化探索禁令，评估通用破局机制（如通用不确定性/群体多样性探索），并以打包反事实与冻结胜率验收。 |
| V2-AMBER-COMPLIANT 在原始约束下合规吸收 Amber Eye 训练/模型设计 | 已排期（不打断现役 `a20heart-v2-r2`，后续在 `C48259` 逐项做小规模干净 A/B 并随下代升级落地）。 | 严守无未来 HP 效用加权、无按卡/遗物目标比例定向探索（`USER-e18ea88a`）、无自动拿金币、无人工 lethal 特征、**不引入领域特化的“56 层阵亡分布 / 碎心分类”等人工构造辅助标签**，保留零搜索强度与自主搜索预算。按序验收：① Soft Policy（$p^{1/4}$）+ **通用无领域先验的分布化未来回报 $V$ 预测头（如 HL-Gauss / Two-Hot 标量回报分布）**；② 低预算 Gumbel AlphaZero（Completed-Q 策略目标 + Double Progressive Widening）；③ 评测侧 MCGS 战斗等价局面图合并；④ 抗 Value Memorization 压缩回放去相关与渐进扩容 Kickstarting。详见[合规吸收方案与边界修订](worklog/2026-12-03.md#回应报告页同学留言收紧分布化价值头边界仅学通用未来回报-v-分布不引入-56-层阵亡分布)。 |
| V2-STALL-GAMMA 消除 `V_mid > V_exit` + 无折扣战斗 MCTS / 缺接天罚导致的拖回合自杀陷阱 | **已完成并验收闭环（`7337ce0` `--heavenly-punishment` 于 `R601` 零损失热升上线四机，经 `r550_hp10`、`R625`、`R650` 三阶段 256 种子纯原版规则冻结评测验收通过）**。 | 按用户决定（2026-12-03 04:08Z“先只补接天罚机制吧”）实现 `7337ce0`（`RewardConfig.heavenly_punishment` + `--heavenly-punishment` + `load_replay_state()` 边界精确热升，冻结评测强制 `heavenly_punishment=False` 原生规则），Linux `runtime311` 全量 `55/55` 单测通过；四机于 `R601` 无损热升上线（`3,072/3,072` 在途环境完整恢复，四卡 `.so` SHA-256 `64f9a70e1f973680...`）。同 256 种子严格原版规则对比 `R600`（天罚前）→ `R650`（+50 轮）：① 原生 `no-search` 拖死由 `R550` `45/256 (17.6%; A1=38)` 降至 `A1=0, A2=1, A3=0`，`avg_floor 34.92->44.37`、`A3/A4 16.02%->31.64% (81/81)`、`HW 4->6 (2.34%)`、`bskip 0/419 (0%)`；② `fixed-mcts` 飙至 `fl 40.33->47.71 (p50=51)`、`A1 82.0%->95.7%`、`A2 69.1%->82.0%`、`A3/A4 29.69%->43.75% (112/112)`、`HW 12->16 (6.25%)`、`rew 0.4598->0.5805`；③ 在线 `R601–R650` 50 轮即产 `+2,532` 胜（超过前 600 轮总和），累计破 `5,038` 胜且四卡 `peak_vram` 降至 `13.3–15.5 GB`。详见[R650 大里程碑与验收闭环](worklog/2026-12-03.md#r650-大里程碑天罚后-50-轮累计碎心破-5038-胜与完整-256-种子纯原版三模式验收fixed-mcts-冲至-4375-三幕进第四幕no-search-飙至-3164v2-stall-gamma-正式闭环)。 |
| V2-SELECT-CAP96 消除战斗选牌 `>96` 种不等价牌触发的 C++ 线程池未捕获 `SIGABRT` | **已修复并上线四机正式训练（发布版 `7625d58`，纯等价崩环修复、不改超参/权重/算法；四机 `py311 .so` SHA-256 均为 `5bdfd8fbdd65a180`，Linux `runtime311` 54/54 全量单测通过，`C48259` `R550` 双崩溃种子回归全通至 56 层）**。 | `src/v2/obs_v21.h`、`src/v2/vec_env.h`、`src/v2/bindings.cpp` 改用 `CombatChoiceContract::NativeHandles`，扩容 `kMaxSelect = 384 / kMaxCombatLegal = 385`、`legal_src` 升 `int16_t`，固定 `kCombatConfirmSelect = 187` 并将 `96..383` 溢出选牌映射至 `188..475`（`<=96` 局面与历史 `action_history` 100% 逐位兼容，绝不静默截断候选），同步将 `SearchNetV2._arange` 非持久缓存扩至 `512`（零 `state_dict` 变化）。验收：`test_v2_select_cap96_overflow_preserves_all_distinct_and_confirm_id`（`140` 选牌 `>127`）通过、`C48259` GPU `TeacherV2 + SearchNetV2` Triton 前向 `n_select=140` 通过、`R550` `seed=900140 (fixed-mcts)` 与 `seed=900021 (adaptive)` 均零崩溃通关至 56 层且 9 项探针 17 位小数逐位一致。详见[R561 事故修复与零损失恢复](worklog/2026-12-03.md#r557r560-再破纪录单轮-31-胜--195三幕破-300累计-1355-胜与-r561-rank3-kmaxselect96-sigabrt-事故秒修热升-7625d58-无损恢复)。 |
| `V2-OBS-NIGHTMARE` | 已复现，待修复：猎手梦魇待复制目标身份未进入观测 | `src/v2/obs_v21.h:669` 仅编码 `nightmareCards.size()/5`；对相同手牌分别选 Strike / Defend 后，完整 prefix/combat 逐字段相同，下回合却生成三张不同的牌，Teacher 与 Student 均无法区分。复现与严格 xfail：`tests/unit/test_v2_nightmare_observation.py`。验收须保留目标 ID、升级及复制相关实例属性，覆盖模拟器→观测→Teacher/Student→MCTS→PPO、旧 checkpoint 加载及一步预测，并明确观测版本；在验收前不得热改现役训练。该缺口尚不能解释猎手第二幕低通关率的全部损失；训练退火与天罚差异见 `worklog/2026-12-04.md`。 |
| V2-MRI-STUPOT 修复 `SearchNetV2` 无目标药水策略头线性直连导致的状态无关常数偏置 | 已排队（`C48259` 实验机 A/B，不打断现役 `a20heart-v2-r2` 与 `bjb2:49936` 多角色队列；随下代模型结构升级落地）。 | 适用路径：`sts2/v2/model.py`（`pot_act_enc` / `pot_untargeted_head` / `pot_src_head`）。`R700` 内科实测 `pot_act_enc.flt_proj` 有效秩仅 `2.3%`，且因两层纯线性直连导致 `logit(BlockPot) - logit(StrengthPot) = -0.4274 ± 0.0046` 跨 34 个战局恒定不变。改造方案：在 `pot_act_enc` 后补齐 `FastRMSNorm + SiLU`（或与 `p_out` 做门控非线性交互）。验收：单测验证同药水对在不同战局（濒死防高伤 vs 1 回合开力量）产生显著状态相关 logit 分化（`std > 0.2`）、`pot_act_enc.flt_proj` 有效秩恢复；实验机 A/B 对比 256 种子纯原版评测下药水时机大遗憾错着率（`R700` 占 `27.2%`）与 Act 4 碎心率。详见[R700 深度内科体检](worklog/2026-12-03.md#r700-深度神经网络内科体检r1-探针盲区结构性审计与巡检-52r742-新纪录--静默猎手-r33)。 |
| V2-MRI-BUDGETVOI 修复 Budget 门控 VoI 标签失真（`r=+0.013`）与 `evaluate.py` Tier 2 3.5× 过触发 | **第一步评测侧校准已验收通过（`R1000` 256 种子纯原版对照，`p2_thresh 0.55/0.45` 以 `19.97 ev/r` [0.30× 算力] 打出 `52/256 (20.31%) / rew=0.7252` 反超 `fixed-mcts 49/256 @ 67.03 ev/r`）**；第二步训练侧无偏 VoI 与真实 Tier 1 快照修复（`V2-MRI-BUDGETSNAP`）排队随下代训练 A/B。 | 适用路径：`sts2/v2/evaluate.py`（已新增 `--adaptive-rule {legacy,argmax,p2_thresh}`）、`sts2/v2/rollout.py`（VoI 标签 `u_mat`）。① 评测侧已完成并经 `R1000` 256 种子验收（见[2026-12-04.md](worklog/2026-12-04.md)）；② 训练侧待用真实对应 `(worlds, sims)` 档位与独立验证世界算 `q_ref`，验收 `Corr(P(t2), Q_gap)` 转正与等算力领先。 |
| V2-MRI-RESCALE 缓和 `clean_arch_init` 首层 `52×/149×` 残差跳变与输入梯度放大 | **已完整闭环并上线 `v32`**（2026-12-08：`embed_std=0.25 / flt_target_std=0.75 / player_proj=1.80 / value_token=0.50 / map_dag & map_act_proj=0.50/sqrt(d)` + `res_scale=1/sqrt(2L)`，补齐 `714ee8c` 遗漏的输入尺度对齐）。 | 逐层挂钩实测 `block[0]` 前向跳变回落至 **`1.00–1.01×`**（上层 `0.4695→0.4741`，战斗 `[0.4122→0.4160, 0.4906→0.4929]`），6 层反向残差流 `b5→b0` 为 `0.0102→0.0107 (1.05×)`，`role_emb/deck_proj` 梯度回落 `60×`，已固化进 `test_wmt_stage2` 回归断言（`35/35` PASS，经 Codex Peer Review）。见[V2-MRI-RESCALE 闭环记录](worklog/2026-12-08.md#v2-mri-rescale-闭环与-v32-正式启动)。 |
| V2-MRI-ADVPROBE 固化扩展版神经网络内科 + 对抗策略探针套件（补齐 R1 探针盲区） | 已排队（`C48259` 离线/里程碑体检工具固化，零训练干扰；同步作为 `V2-MRI-SYNERGY` 验收标尺）。 | 适用路径：`sts2/v2/probes.py`（新增可选深度内科子命令，保持默认 `--probe-every` 轻量兼容）。覆盖：① 神经网络内科指标（Embedding 有效秩/各向异性、Linear SVD 最低秩与最高 `s_max`、残差流逐层放大比、Attention 头熵与语义组质量、5 个 HL-Gauss 边缘饱和与真实 `PHASE_EXIT_ANCHOR` `Teacher-vs-Student MAE/bias`、模块反传梯度范数与输入特征归因）；② 对抗策略探针（牌库膨胀与诅咒排序、非线性协同/反协同 DoD 如 `Corruption+DeadBranch/FNP/DE`、`Snecko+Pyramid`、`Sozu+WhiteBeast`、`Barricade+Entrench`、Boss 遗物估值排名含 `Runic Pyramid` 追踪、Budget `Corr(P(t2), Q_gap)` 与 Fusion 覆盖率）。验收：单条命令可在 `C48259` 60s 内对任意里程碑输出结构化 JSON/摘要，并与 `R700` 基线逐项可比。详见[R700 深度内科体检](worklog/2026-12-03.md#r700-深度神经网络内科体检r1-探针盲区结构性审计与巡检-52r742-新纪录--静默猎手-r33)。 |

## 下一版自主搜索设计

**首期范围为战斗内，待原型验证。** 模型追求原有整局回报，搜索受平均计算预算约束。每个真实战斗决策都可以直接行动。选择推演时，由模型决定从哪个已知战斗局面尝试哪个合法动作，如何分配宽度和深度，何时回看其他分支，何时停止，以及哪些推演信息值得影响最后的动作。奖励选牌、地图和休息等上层决策留待以后考虑。

环境提供从玩家可见信息出发的模拟能力，并将模拟与实战隔离。模型可以学习如何读取、保存、比较或忽略推演经历。分支调度、估值回传和结果融合都属于学习范围。V2 的 MCTS、固定档位、访问次数或 Q 的汇总公式，以及已有的 Gumbel 搜索提案，保留作对照。原型可以采用可学习的记忆或其他架构；设计不指定搜索结果必须压成哪组特征。

**目标与计费。** 最大化原有整局期望回报，同时使额外战斗搜索总成本除以全部真实战斗决策数不超过预算 B。直接行动的战斗决策计入分母，上层决策和内部推演不计入。模拟推进、额外网络推理和反复整理搜索结果都消耗预算。单位和 B 的数值在原型定标时确定，记录各项原始计数并用同硬件端到端耗时校验。额度在战斗局面间共享，单个局面可以远超平均值。模型可从整局回报与实耗学习搜索策略，每个局面的搜索次数、分支选择和停止时机均由模型决定。

**现有计算基础。** V2 的 `RoomPrefixBank` 让同场战斗的实战动作和搜索分支复用进房时的静态 token K/V。首期原型可沿用这项优化。手牌、血量、药水和遗物计数等动态信息仍按分支读取，分支的搜索经历由模型自行表示。

**验收。** 固定上层策略，用同批留出种子、同硬件，在几个实测平均战斗预算下画出 A20 碎心率与成本的关系，对照 V2 固定搜索与自适应搜索，并记录同一模型直接行动的零搜索表现。保留可回放的推演轨迹，检查模型能否在新信息出现后改搜另一条线或直接行动。是否值得采用由同预算的整局结果判断。

> *补充愿景锚点（Tony2 Wish & 报告页讨论, 2026-12-03）*：搜索的终极价值在于解决静态 Value 无法单靠口算完成的跨回合推理（例如打咔咔时根据抽牌堆余留打击数决定本回合卖防抢杀，而打心脏第 1 回合则无需浪费算力算斩杀线）；开放设计空间（包括是否还保留 Student 架构，唯一保留的确定先验是 Static KV 缓存与「好搜索不会在任何时刻都搜一堆」原则）。结合 `R750` 22 臂控制变量实测（[2026-12-03.md](worklog/2026-12-03.md#r750-22-臂控制变量搜索与严格等预算分配基准完整报告1612z)）与旧版 flat MC 并发对比，新增一项关键硬件-算法洞察：**独立世界数 $W$ 过大反而挤压树深导致掉点（`W8×M8 < W4×M16 < W2×M32`），但「同波次内的树内并行宽度（如批量展开全部/Top-$k$ 合法子节点、按波次同步推进 $K$ 条前沿 Beam/Frontier）」既能彻底打破 `vl_batch` 浅树锁死与长尾碎片波，又能把每波 GPU 并发吃满至 `B×K`，是下一版自主搜索极佳的同步执行原语**。

## 长期 Wish：RL 训练算法元评测与归因框架（bear0131 Meta-Eval / Scaling Ladder）

- **状态：已立项（长期基础设施 Wish，2026-12-03），先从本次 `R750` 控制变量搜索评测起沉淀标准指标协议与可复用评测模块。**
- **核心目标**：类似大模型 Scaling Ladder 的基础设施（针对 RL + Search 算法而非纯参数量缩放），不满足于单一噪声胜率，而从多正交维度全面评测并**有理有据地解释**算法改进为何有效或失效：
  1. **等算力前沿（Iso-Compute Frontier）**：在真实同预算（总叶估值数、搜索步占比、端到端墙钟）下画出 `0 / 低 / 中 / 高` 算力曲线，对照随机分配、零参启发式与均匀浅搜；
  2. **能力正交拆解（Capability Decomposition）**：分离零搜索直觉、搜索净增益、上层宏观决策与下层微操（复用并升级 `sts2/v2/upper_eval.py` 的 `cross-play / audit / counterfactual`）；
  3. **统计显著性与低方差连续指标**：同种子配对 McNemar 胜负翻转、配对 Bootstrap 95% CI（`avg_reward / avg_floor`）、按幕次与房型的战损血量与动作改判率；
  4. **价值与搜索校准（Calibration）**：真实 `PHASE_EXIT_ANCHOR` 校准、`V_mid` vs `V_exit` 一致性、生存/暴毙分辨率、实际搜索树深度分布；
  5. **神经网络内科与代数不变量（Neural MRI & Invariants）**：SVD 有效秩/奇异值、残差流缩放、梯度平衡、Attention 头熵，以及实体-属性互换不变量（药水/牌堆张数/遗物计数成对反例）与战略协同/高门槛遗物覆盖度。

## 下一代训练统一修正总表（按能力丢失风险分级）

> 用于下一轮正式从头训练前的统一排查与修正；严禁直接干扰现役 `a20heart-v2-r2` 与 `bjb2:49936` 多角色队列。

### 一、明确丢失模型能力的实锤 Bug（下一轮必修）

| ID | 缺陷与代码位置 | 实锤证据与能力损失 | 修正与验收 |
|---|---|---|---|
| `V2-MRI-STUPOT` | `SearchNetV2` 无目标药水头两层线性直连无交互（`sts2/v2/model.py`） | 影响范围为 **MCTS 搜索树内 Student 对两瓶无目标药水的相对排序**：`logit(p_A, s) - logit(p_B, s)` 共享局面项抵消。 | **已直接内联为唯一实现（移除旧开关，见 `350a119`）并通过 `tests/unit/test_v2_student_algebraic_invariants.py`（5/5 PASS）**；待下代带搜索训练复测有效秩与 256 种子表现。 |
| `V2-MRI-STUPILEDROP` | `SearchNetV2` 牌堆摘要线性投影后直接求和，丢失“牌种与张数/升级”绑定（`sts2/v2/model.py`） | 线性投影按区求和丢失张数/升级与卡种绑定。 | **已直接内联单实体 `FastRMSNorm+SiLU+Linear` 绑定并通过 5/5 单测**；**2026-12-08 审计发现求和未除 `sqrt(N)` 且末层带非零 `bias`（`N=20` 时 `pile_sum` 初始 RMS 达 `3.72`，单 bias 贡献 `1.04`）**，归入下版 `SearchNetV2` 契约升级（去 bias + `1/sqrt(N)` + `project_static_kv` 补 `RMSNorm(s_h)`）。 |
| `V2-MRI-STURELICDROP` | `SearchNetV2` 遗物计数摘要线性投影后直接求和，丢失“遗物 ID 与计数”绑定（`sts2/v2/model.py`） | 线性投影全局求和导致交换遗物计数等价。 | **已直接内联单遗物非线性绑定并通过 5/5 单测**；同 `V2-MRI-STUPILEDROP` 待下版 `SearchNetV2` 契约升级补 `bias=False` + `1/sqrt(N)`。 |
| `V2-MRI-MCTS-DEPTH` | `--vl-batch 8` 与 `budget_tiers=((0,0),(4,8),(8,16))` 冲突把绝大多数树深压在 1~2（`src/v2/mcts.h:427-525`、`sts2/v2/config.py:37`） | 常规 5–8 合法动作根上 `T1 (4×8)` 1 波即用完（`depth=1`）、`T2 (8×16)` 最多 2 层（仅极少动作或尖先验树因 `pendingEval` 碰撞拆出 3–6 波，造成 `R801` 平均每波每树仅 `1.8` 叶的长尾并发碎片）。`R750` 22 臂实测证实同 64 sims/`vl=2` 下 `W8×M8 (rew=0.6047)` < `W4×M16 (0.6309)` < `W2×M32 (0.6366, rawQ 达 34/256=13.28%)`，同 128 sims 下 `W4×M32 (A3=49.6%, rew=0.6543)` > `T2 W8×M16 (44.1%, 0.6385)`。 | 提高单世界模拟数并压低 `vl_batch`（或改用波次同步树内前沿/全子节点展开，见「下一版自主搜索设计」），验收真实单树深度分布与同总模拟数/同墙钟下 256 种子纯原版胜率提升。 |
| `V2-MRI-BUDGETVOI`（含 `V2-MRI-BUDGETSNAP`） | `evaluate.py` Tier 2 阈值语义错配 + `rollout.py` VoI 标签同批模拟复用 + **Tier 1 快照与实际 Tier 1 档位不等价**（`sts2/v2/evaluate.py:195-207`、`sts2/v2/rollout.py:985-995, 500, 663, 1032-1044`） | ① 263 根实测平均 `P(t0/t1/t2)=0.550/0.301/0.150`，`evaluate.py` 用 `1-P(t0)>=0.43 -> T2` 使 T2 选中比例达 `52.1%`（整场 `R700` 每多选根估值 `81.3 vs fixed-mcts 76.3 (+6.6%)`）；② `rollout.py` 同批模拟既影响 `p2` 又用于 `q_ref` 评分，263 根样本 `Corr(P(t2), Q_gap) = +0.013`；③ `V2-REVIEW-20261203-122d7c2` 复现：实际 T1 为 `4×8=32`，但 VoI 探针在 `8`-world 深搜内按 `ceil(32/8)=4` 整 wave 截断，在 `vl_batch=8` 下同根同 nonce 实测拿到 **`48` 次访问**（`snapshot feature max delta = 0.1176`），监督的不是实际执行的 32-sim 档。 | 评测侧按 `P(t2)` 独立阈值/期望算力对齐；训练侧若保留自主预算，监督须评估真实对应 `(worlds, sims)` 档位并用独立验证世界算 `q_ref`，再过深搜等算力 A/B（否则简化，见下表）。 |
| `V2-MCTS-WORLDWEIGHT` | `mcts.h:743` 跨世界汇总 $Q(a)$ 按各世界访问次数加权而非等权均值，导致 PUCT 偏好“好运气世界”并引入跨动作世界分布不一致 | 2026-12-04 架构全面审计（Codex Peer Review）源码定位：`sum_w valueSum / sum_w visits` 在不同世界分配不等访问次数时对隐藏世界重加权，且部分动作可能仅在世界子集被访问，同时影响深搜排序、VoI `q_ref` 与未来 Completed-Q 归因。 | 先用固定战斗根反例量化“按访问加权 vs 按已访问世界等权均值”及独立验证世界动作覆盖的偏差量级，再决定是否修改跨世界汇总口径并过回归测试。 |
| `V2-PPO-RANKWEIGHT` | `ppo.py:763` 开启 `--group-by-prefix` 按房间成组后各 rank 组行数浮动，主体 PPO 先各自除本 rank `denom` 再四卡等权平均梯度 | 2026-12-04 架构全面审计源码定位：当各 rank 单组行数不等时，各样本行实际权重随所在 rank 组大小微小浮动（Student exit 已显式用跨 rank 均值 `denom` 对齐）。缩小 `global_batch` 时相对偏差可能放大。 | 在缩减 `global_batch` 实验前先统计各 rank 房间组行数与阶段构成波动，并与单进程合并梯度对照；如偏差显著则改为跨 rank 同步有效行数 `denom`。 |
| `V2-OBS24-SCHEMA`（含 `V2-OBS24-POTION-SLOT` / `HEART-OUTLIER` / `SEARCHNET-NORM`） | 下版 `obs_v24` / 模型契约升级清单（不破坏 `obs_v23` 现役存档）：① `obs_v21.h:790` 心脏 `INVINCIBLE=200`（`/10=20` → `enemy=1.82`）与 `BodySlam 999`（`act_flt=7.77`）及高叠毒等极端大标量改用对数/百倍压缩；② `upper_obs_v21.h:146,269` 清零上层药水（`kind==17`）`obj_flt[0]=i/5` 槽位泄漏并移除 `TeacherV2.pot_slot_act_emb`（回归已建严格 xfail：`test_obs1015_6_upper_drinkable_potion_slot_invariance_v24`）；③ `SearchNetV2` `rcounter_act/pile_entry_act` 去 bias + `1/sqrt(N)` 归一、`project_static_kv` 对 `s_hidden` 补 `RMSNorm` 并接入 `card_meta_dim`；④ `TeacherV2` 清理 `final_norm` 与头层双 RMSNorm 冗余。 | 2026-12-08 深度代码与 25+ token RMS 审计 + `gpt-6.2-astra` 复审确认（其中不破契约的 `SearchNetV2` HL-Gauss 对齐与 `_to_autocast_dtype`、`SearchNet/fusion_blocks` `res_scale`、`load_v2_checkpoint_agent` 128-bin/Stage2 兼容、`ppo.py` 上层熵缩放与 `test_v2_model_and_train` 破损单测已即刻修净并过 `122/122` 单测）。 | 随下次 `obs_v24` 版本升级一次性发布，将 `test_obs1015_6_upper_drinkable_potion_slot_invariance_v24` 转为正常通过断言并全量复验 `O(1)` RMS 与旧档隔离。 |

*(注：前序已定位并修完合入 `main` 的 `Cards.h::getEnergyCost()` 370 卡 Oracle 对齐、`V2-SELECT-CAP96`、`V2-DOME`、`V2-ACTIONS`、`V2-STALL-GAMMA`、以及本次即刻修完的 `V2-COMPAT-DIAG-LOADER` [`upper_eval/probes` 统一 `load_v2_checkpoint_agent` 兼容 `v21 120/22` 存档] 与 `V2-DIAG-MULTICHAR` [`upper_eval/probes` 透传 `character` 与按角色解析初始打击/防御卡] 下轮自动生效。)*

### 二、当前有嫌疑的设计、潜在能力损耗项与模型内科缺陷（下轮前实验机 A/B 验证或取舍）

| ID | 嫌疑项与代码位置 | 怀疑依据与潜在损耗 | `C48259` 验证 / 取舍方案 |
|---|---|---|---|
| `V2-SUSP-ADAPTIVE` | 自主搜索预算分配（Adaptive Budget / Wish 1）是否真有净收益（`sts2/v2/rollout.py:920-1047`） | **`R750` 22 臂严格等算力实测已显著证实预算头有效（不再怀疑预算头本身失效）**：在固定 `W4×M16 vl=2`、仅花 `~19.6 ev/elig`（全搜 1/3 算力）下，`alloc_learned_psearch_35` 达 **`32/256 (12.50%), rew=0.6329`**，**显著胜同预算随机 `alloc_random_35`（`dRew=+0.0509 [+0.0041,+0.0978]`）**，方向一致领先 `prior_entropy / margin / uniform_small / boss_elite`，且几乎追平 2.87× 算力的 100% 全搜（`0.6309`）；模型自发学出 `Act 1→4: 18.2%→30.2%→42.9%→82.9%` 的风险斜坡与 2× 改判精准度。此前 `evaluate.py --mode adaptive` 偏弱实为阈值错配（`V2-MRI-BUDGETVOI`）。 | 保留自主预算方向；先修 `V2-MRI-BUDGETVOI`（评测侧独立阈值/期望算力校准 + 训练侧修 `V2-MRI-BUDGETSNAP` 真实档位与无偏 `q_ref`），并在下一版自主搜索中进一步演进为连续/按波次停机策略。 |
| `V2-SUSP-ROBUSTQ` | 线上一关 `robust_q_norm = False` 导致致命分支 `Q=0` 压扁存活招式精度（`src/v2/mcts.h:475-487`） | **`R750` 零重训双读出交叉实测已分离 OOD 效应**：在 `W2×M32 (vl=2)` 下，`robQ + Fusion` 掉点（`rew 0.6366→0.6069, HW 28→25`），但 `robQ + rawN` 微正持平（`0.6128→0.6199, A3 41.4%→43.0%`），表明零重训负效应主要源于 `Fusion` 未在 `robQ` 特征分布上训练。 | 禁止对未在 `robQ` 下训练的现役权重热开 `robQ + Fusion`；下一代从头训练时将 `robust_q_norm=True` 与 Completed-Q / Gumbel 根选择一并做干净 A/B。 |
| `V2-SUSP-DISTILL` | `prior_logits` 与 `fusion` 梯度耦合及 `no-search` / Student 蒸馏滞后（`sts2/v2/ppo.py:1107-1150`、`sts2/v2/model.py:1204`） | `post_logits = prior_logits + any_seen * delta` 使 PPO 梯度与熵正则穿过 `post` 直接打到 `prior_logits`，同时 `prior_distill_weight=0.25` 偏弱；`R700` `no-search` 碎心率仅 `2.34%` vs `fixed-mcts 7.42%`，且 `R600→R728` 曾出现 `pKL +51% / sKL +46%` 上漂（`R742` 仍为 `0.232/0.208`）。 | `C48259` A/B 测试 `prior_logits.detach()` 入 `fusion`（解耦 Prior 蒸馏与 Fusion 残差）+ 调整 `prior_distill_weight` 与搜索后验蒸馏目标，验收 `no-search` 胜率、Student policy KL 与 MCTS 胜率同步提升。 |
| `V2-SUSP-MAPPROJ` | `teacher.map_act_proj (384,384)` 有效秩仅 `4.2%`（全网第二低，仅次于药水 Bug）（`sts2/v2/model.py:574-580, 888`） | `||W||=1.79, s_max=0.94`；**`R750` `upper_eval audit`（64 seeds, `n=711`）实测确认 `MAP` 界面 Critic-vs-Actor 差距偏大（`agree=67.5%, mean_regret=0.0050, p90=0.0178`），约为选牌界面（`0.0012–0.0017`）的 3–4 倍**，仅次于 `NEOW (0.0145)`、`BOSS_RELIC (0.0085)` 与 `SHOP (0.0084)`。 | 下代优先核查 `MapDAGEncoderV2` 路线表示、`map_act_proj` 初始化与 `MAP` 步优势传播，用 `upper_eval audit` 的 `MAP regret` 下降验收。 |
| `V2-MRI-SYNERGY` | 复杂长程体系与高门槛遗物被 Critic 严重低估（`Runic Pyramid -0.052`、`Corruption+DeadBranch/FNP/DE DoD ≈ 0`） | `R700` 对抗探针实测 Critic 偏爱简单能量+力量流（`Fusion Hammer +0.096, Philo +0.087, Snecko +0.076`），严重低估需多回合规划的手牌/消耗引擎；疑似由浅搜（`vl_batch=8`）+ 探索多样性不足 + 上层稀疏信号共同导致。 | 先跑 `R750` `upper_eval.py` 分清 Actor Lag vs Critic 盲区，再结合 `V2-MRI-MCTS-DEPTH` + `V2-AMBER-COMPLIANT`（低预算 Gumbel/Completed-Q + 抗 Value Memorization）做下代综合验证，用 `V2-MRI-ADVPROBE` 量化验收。 |
