# sts-rl-2

用模拟器训练 Ironclad 打整局。可以回放战斗、从固定种子评估策略、从 COMBAT49 第 501 轮开始做四机 PPO，也可以从新仓自己保存的任一完整代续训。四机启动见[四机训练和普通恢复](#四机训练和普通恢复)。

| 一轮训练中发生什么 | 实现 |
|---|---|
| 推进游戏、列出合法动作、恢复未打完的局 | game、sts2/game 和 sts2/session.py |
| 上层决策用冻结策略，战斗动作在相同随机世界中比较 | sts2/decision 和 sts2/search |
| 按房间回报和战斗退出价值算目标，更新策略及 Adam | sts2/learning 和 sts2/train.py |
| 校验所有分片、保存一代，在四台间同步 | sts2/checkpoint.py、sts2/learning/save.py 和 cluster.py |

旧仓保留历史实验、其他训练路线和真实游戏界面。两仓共用的外部材料按摘要辨认，私有机器参数放在本机。

战斗退出锚点评估胜利或逃跑后、奖励结算前的整局续局价值。训练和搜索在这个出口把仅属于上一回合或上一场战斗的遗物进度归零，百年积木按下一场可触发计入。钢笔尖、香炉、日晷等跨战斗遗物继续使用各分支的实际计数。出牌时读取本场战斗中的实时进度。

## 战斗回放

需要 C++17 和 CMake 3.19 或更新版本。在仓库根目录运行以下命令。测试会用固定种子打出升级战吼，抽牌、选牌、执行余下效果，再结束回合。每一步比对原模拟器记录的合法动作、牌的实体编号、六条随机流和后继状态。

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
build/sts-replay tests/warcry.json
```

## 转换 501

使用 Python 3.11。准备四个经过投影的 v1 存档目录，形如 INPUT/rank0/step-000394002432，其中包含 manifest.json、model.zip、learner.pt 和 environment.pt。转换器逐一校验原文件的 SHA-256，仅在所有分片完成校验后发布新目录。输出目录须为新路径。

```sh
uv sync --extra migration
uv run python -m tools.convert501 INPUT OUTPUT
```

四台机器相同的策略和 Adam 只存一份。每个 rank 分别保存在途游戏、观察、局内与学习器随机流、每槽计数和训练进度。读取使用 `sts2.checkpoint.load_rank` 与 `load_parameters`。按训练提交和节点保存的专用材料放在 Git 之外。

## 来源

CPU 游戏核心和动作编码取自 sts-rl 的 1deabe92，保留原 MIT 声明。回放器仅使用游戏规则和战斗动作枚举。移除了十处诊断里对退役搜索器的栈打印，并修正了一个头文件保护宏。JSON 头文件保留 nlohmann 的 MIT 声明。

## 恢复游戏与冻结评估

```sh
uv sync --frozen --extra build --extra migration
.venv/bin/cmake -S . -B build -DSTS_PYTHON=ON -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE="$PWD/.venv/bin/python" -Dpybind11_DIR="$(.venv/bin/python -m pybind11 --cmakedir)"
.venv/bin/cmake --build build --parallel
PYTHONPATH=.:build .venv/bin/python -m tools.check501 OUTPUT
PYTHONPATH=.:build .venv/bin/python -m sts2.evaluate OUTPUT --seed 27182818 --max-actions 6000
```

check501 对每个环境重放原动作历史，核对实际状态产生的观察、合法掩码和第一次策略选择，同时加载 Adam。参照数据是四台旧运行器对同一批环境的结果。evaluate 从新种子开始，用冻结策略在合法动作中选择概率最大的动作，记录自然终局和预算截断。

## GPU 战斗回放

四台 SM120 机器上的原参照内核是 rule-0.cubin，SHA-256 为 b56b79a81260af08b32579d65e316ae399441cd9a8dc5afc8a037f1666d4f32b。以下命令比对全部状态字、每步的合法动作及余下效果的队列长度。

```sh
python -m sts2.gpu_replay /path/to/rule-0.cubin tests/warcry_gpu.json
```

## 重建 GPU 内核

从空检出开始，先把本机 SSH 配置里的四个别名按 rank 排好。下面两条命令分别取回已核验的 501 原料和 CUDA 生成源码，每个文件都有 SHA-256 校验。存档可在 Mac 上转换。规则和观测内核在 Linux 上使用 NVRTC 13.2，输入打包内核使用 CUDA 12.8 的 nvcc，目标设备是 SM120。

```sh
.venv/bin/python -m tools.fetch_inputs round501 runs/local/source501 rank0 rank1 rank2 rank3
.venv/bin/python -m tools.fetch_inputs cuda runs/local/cuda-input rank0
python -m tools.build_cuda runs/local/cuda-input runs/local/kernels "$NVRTC_LIBRARY" "$CUDA_HOME/bin/nvcc"
python -m sts2.gpu_replay runs/local/kernels tests/warcry_gpu.json
```

同一份动作编码供 CPU 和 GPU 使用。要在 CPU 上检查传给 GPU 的战斗状态，在上文 Python 构建命令加上 `-DSTS_FULL480=ON -DSTS_CUDA_INPUTS="$PWD/runs/local/cuda-input"`，编译后运行 `ctest --test-dir build --output-on-failure`。测试把游戏中的局面转成 GPU 输入，逐字比对参照，包括选牌途中剩下的效果。

训练用规则模块的实验构建入口是 `tests/integration/build_training_program_gpu.py`。使用 `--flat --plain --sampler rules --decision-batch` 时，`packed_select_events` 只抽取一次策略动作，从动作开始前的状态生成分组键，并打开选牌或药水动作。`packed_player_actions` 从原牌的规则生成有序指令，直接结算已支持的牌、监听效果、伤害、抽牌和移牌。每次写入前核对队列容量，未识别的效果及其操作数保留在队首。

分支进入敌方回合时，`packed_turn_actions` 接手原动作和原生循环位置。显式或强制的结束回合在这里开始，选牌内部恢复的回合从尚未执行的事件继续。`packed_resume_turns` 处理需要完整引擎的效果与敌方招式。各入口共享同一分支的状态、随机流和动作深度，每个策略动作只计量一次。遇到真正的下一次选择、搜索边界或终局后才发布结果。观察正常回合的规则和观测构建均带 `--normal-turns`。旧模块由各自导出的入口选择对应队列布局。

普通出牌的实验构建可在规则和观测两侧同时加 `--flat --plain --normal-turns --policy-turns`，观测侧另加 `--scalar-buttons`。规则公布的第 3 版布局为每条搜索分支附加 96 字节。前 16 字节描述可选动作、目标和可见槽位，后面保存手牌和药水的公开字段。普通单段攻击或格挡结算时，分支同步更新手牌顺序、能量限制及「交锋」条件。选择目标沿用该记录，复杂效果在下一个正常决策处重建。学生读取同一份记录编码手牌、药水和待选目标的来源。回执中的 `policy_source_builds` 统计构建向量写入调用的次数。

采样回执中的 `turn_worker_rows`、`general_worker_rows` 分别计入进入敌方回合队列、完整规则队列的行数。同一行可以先后进入两个队列。`player_to_turn` 统计在已选玩家动作内部进入敌方回合的行，`player_to_general` 统计玩家执行器直接转给完整规则的行。后者在原生玩家事件中遇到敌方回合时另计 `native_player_to_turn`。`turns_after_player_action` 和 `consecutive_end_turns` 按前一个动作统计强制结束回合，两者之和等于 `fused_end_turns`。`forced_ends_in_cold` 是其中在完整规则入口内触发的次数。上述计数只在一帧成功提交后累计。

规则和观测构建同时加 `--owned-piles` 后，一条分支的抽牌、弃牌和消耗堆共用该分支私有的 64 个牌位。牌位用满后，对应牌堆可继续扩容。根、兄弟分支和恢复出的存档各自拥有可写的牌和牌序。存档保留三个牌堆的逻辑顺序，载入器在启动采样前核对规则和观测模块报告的实际布局。

用 `python tests/integration/check_training_container_gpu.py <冻结输入目录> <NVRTC 库> --owned-piles` 可在当前 GPU 上验证牌堆扩容、引用同堆牌插入、复制和兄弟分支独立性，覆盖 1 至 257 张牌。

用 `python tools/sampler_timeline.py trace.sqlite sampler_steps_65_80` 读取 Nsight Systems 导出的同名 NVTX 窗口。`--device` 选择设备，默认 0。占用时间按被跟踪进程在该设备各流上的内核、传输和清零区间取并集，裁到窗口边界。规则与后继输入的联合占比以 GPU 活跃时间为分母，所有流空闲的占比以窗口墙钟为分母。`--host-range` 可重复指定主机区间，输出期间与 GPU 活跃、空闲的重叠时间。输出逐个保留内核名称和用时，学生内核单列。实模型与固定分数回放分别采集，独立保存同窗未开分析器的墙钟和原轨迹的字段、终局及工作量。

## 用 501 的真实局面检查整次搜索

在 5090 上使用 Python 3.11、PyTorch 2.12.0+cu132 和 Triton 3.7.0，加载上文构建的原生模块及三个内核。也可以从任意一台保管机器取回完整的转换产物。

```sh
python -m tools.fetch_inputs generation runs/local/round501 rank0
PYTHONPATH=.:build python -m tools.check_search runs/local/round501 runs/local/kernels
```

check_search 读取 rank 0 的第一个环境。五个动作共用 51 个随机世界，每个动作的访问次数和返回值都和旧运行器单独恢复原档后的结果逐项比对。四机验收结果见 [worklog](worklog/2026-11-18.md)。

## 四机训练和普通恢复

四卡入口 `tools.run_cluster --slots N` 将每台的环境数传给 `sts2.train`。普通恢复需要存档含有至少 N 个游戏。每机 128 个游戏、每局 768 步时，一轮用 12,288 行的组做八次 Adam。若最后一组不足整组，按实际行数计算损失和梯度。四机交换梯度后各自保存完整一代，任意一台都能提供恢复所需的全部文件。

训练与冻结整局共用 `sts2.search.split_service.search_service_type`。有 MPS 校准时，两个搜索进程按环境编号的奇偶分工，每个进程最多同时搜索 64 个根。单个环境或未配置 MPS 时用一个搜索进程，最多同时搜索 128 个根。超出的请求按提交顺序等待。每个请求保留原环境编号、随机世界和完整搜索预算。图上的环境动作数、搜索根数、搜索叶数按各自的实际完成量计数。

四机 PPO 默认每个物理小批 512 行，每个 Adam 组累积 24 次反向计算。单机默认 256 行。两种入口都可用 `--microbatch` 指定物理行数。

训练时可用 `--upper-temperature 0.5` 统一调整全部非战斗决策的采样温度。采样器记录实际抽中动作的对数概率，PPO 用相同温度计算概率比和熵。战斗沿用原搜索与策略。普通续训继承分片模型中的 `training_upper_temperature`，旧存档取 1.0，也可显式指定 1.0 回温。冻结评估的 `--upper-temperature` 独立设置，因此能在同一温度下比较两种训练得到的权重。

四台已配置的机器使用 /root/autodl-tmp/sts-rl-2。下例在每台各执行一次，使用相同的运行名和空输出目录。仓库外的 cluster.json 是本机的 SSH 环形连接配置，包含 rank、下一台的 SSH user/host/port、key 文件路径、监听起始 port 和 streams。Python 和依赖的精确版本见 cuda/runtime-linux.json。四机的 runtime311、plans 和 kernels-ab2d99b 都在 STS2_HOME 下。可用环境变量 STS2_HOME 指定其他安装位置。

```sh
base=/root/autodl-tmp/sts-rl-2
cd "$base/current"
tools/run_rank.sh "$base/round501" "$base/my-run" my-run --rounds 2 --seconds 1600
tools/run_rank.sh "$base/my-run/round-503" "$base/my-next" my-next --rounds 1 --seconds 900
```

从干净检出安装机器时，使用前文的 CMake 命令构建两个 Python 模块，打开 STS_FULL480。CUDA 编译材料保存在 materials/cuda-input.tgz，构建结果放到 kernels-ab2d99b。每台的校准库可以用仓内源代码和该卡的实测计划重建。固定回放用同一台的私有录制文件。以下命令在仓库根目录执行，RANK 为该机的 0 到 3 编号。

```sh
base=/root/autodl-tmp/sts-rl-2
runtime="$base/runtime311"
py="$runtime/cpython-3.11.15-linux-x86_64-gnu/bin/python3.11"
export PYTHONPATH="$PWD:$PWD/build:$runtime/site-packages"
cuda="$runtime/site-packages/nvidia/cu13"
"$py" -m tools.build_calibration --rank "$RANK" --include "$cuda/include" --lib "$cuda/lib" "$base/plans"
"$py" -m tools.mps --plans "$base/plans" -- "$py" -m tools.fixed_search "$base/round501" "$base/kernels-ab2d99b" "$base/materials" --rank "$RANK"
"$py" -m tools.check_resume "$base/my-run/round-503" --rank "$RANK"
```

在本地也可以一条命令启动四台。先确认四个 SSH 别名可以免交互登录。安装时保存在本机 runs/local/ssh_config 的配置可供下例使用；机器重启或 SSH 会话失效后，先用各机现有的登录方式重新建立连接。

```sh
python3 -m tools.run_cluster /root/autodl-tmp/sts-rl-2/round501 my-run \
  rank0 rank1 rank2 rank3 --ssh-config runs/local/ssh_config --rounds 2
```

命令等待四台结束，各机日志在本地 runs/local/cluster/my-run。四机各保存一份 /root/autodl-tmp/sts-rl-2/my-run/round-503。恢复时用这个路径作为第一个参数并换一个运行名。固定回放录制文件也可以单独取回，例如 python -m tools.fetch_inputs fixed runs/local/replay-rank0 rank0 --rank 0 --ssh-config runs/local/ssh_config。

同目录的 `timing.json` 保存从启动四条 SSH 命令到全部退出的总秒数、四卡配置，以及每轮采样、更新、保存与整轮各自第二慢的秒数。每个分项独立排序。每轮的 `global_rows` 是全组实际环境动作，`adam_steps` 是同步优化器更新，两者都取一次。`search_roots`、`search_leaves` 和 `simulator_transitions` 分别将四卡已完成的搜索根、叶和搜索模拟器 transition 相加。旧版日志只提供搜索根数。四台退出码、轮次、来源、学习率或工作量有异常时，报告列出原因并将 `complete` 设为 false。

诊断 MPS 校准覆盖率时，可在每台设置 `STS2_PROFILE_LINEAR_MISSES=1`。训练输出中的 `linear-misses-<pid>.json` 按搜索工作进程、激活函数和矩阵形状记录回落到原生线性算子的次数。`graph_capture` 区分捕获 CUDA Graph 时的调用与普通调用。`listed` 表示该形状已列在校准表中但缺少可用计划。这里记录执行到 Python 封装的调用次数，CUDA Graph 重放次数由图执行器记录。

战斗回放按上文步骤在本地运行。具备 Python 原生模块的机器用下面的命令检查全部本地契约。

```sh
ctest --test-dir build --output-on-failure --no-tests=error
PYTHONPATH=.:build .venv/bin/python -m unittest discover -s tests -p 'test_*.py'
PYTHONPATH=.:build .venv/bin/python tests/context_replay.py runs/local/round501
```

本次已验证的现成材料位于四台机器的同一个安装目录。round501 是转换结果，context-full/round-503 是两轮训练的结果，verified-resume-504/round-504 是用上面的四机命令再续一轮得到的存档。

四机每台每代约占 466 MiB。默认保留所有代。长跑可给启动命令加 `--keep-last 2`，留出至少三代的空间。每次先写完新代，等四台都确认发布，再清理本次命令写出的最早一代。起始存档和其他运行各自保留。

四机训练可用 `--action-value-tolerance 0.005` 改变战斗出牌。搜索先保留与最高 Q 相差不超过该值的合法动作，策略再从中选分数最高的动作。从原 501 开始满预算训练时默认用 0.005。普通恢复会继承存档已写明的值。从先前使用 0.05 的 504 或 515 切到窄容差，需要显式传这个参数。训练日志分别记录每轮自然结束、获胜和截断的局数。用同一批种子比较两个冻结模型时，可将四个 rank 的整局 summary.json 分别传给 `python -m tools.compare_cohorts --before ... --after ...`，查看逐种子的胜负变化和配对区间。

要改变训练步长，可传 `--learning-rate 2.5e-5`。它会保留 Adam 的动量和步数，并把新学习率写进优化器和模型配置。后续恢复会继续使用该值。

在已装好 CUDA 内核的机器，evaluate 也可以用训练时的完整战斗搜索打新种子。示例读取第 501 轮，在一张卡上评估 128 个游戏。四台分别传自己的 rank，起始 seed 错开 128，同时保留同一 policy-seed 即可比较两份模型。输出记录首局胜负、自然结束数、未完成数和实际搜索的战斗决策数。

```sh
base=/root/autodl-tmp/sts-rl-2
rt=$base/runtime311
py=$rt/cpython-3.11.15-linux-x86_64-gnu/bin/python3.11
export PYTHONPATH="$PWD:$PWD/build:$rt/site-packages" LD_LIBRARY_PATH="$PWD/build"
"$py" -m tools.mps --plans "$base/plans" -- "$py" -m sts2.evaluate "$base/round501" \
  --kernels "$base/kernels-ab2d99b" --games 128 --rank 0 --seed 2027110000 \
  --policy-seed 2027111234 --max-actions 2304 --action-value-tolerance 0.005 \
  --upper-temperature 0.5 --output frozen-rank0.json
```

## 已验证的整局策略

四台机器的日常对局入口为 `/root/autodl-tmp/sts-rl-2/play-default/checkpoint`，已随回档指向 501。旧高温分支的 539 和 515 曾参加 2,048 个独立配对游戏，分别赢 935 和 865 局。这组冻结对局使用上层温度 0.5、战斗容差 0.005，普通战、精英战和 Boss 的搜索预算分别为 256、256、1024。[逐批成绩和存档](worklog/2026-11-19.md#高温-539-通过独立确认并发布)

冻结搜索评测为每个初始种子记录第一个游戏，结束后停止该槽位。结果中的 `environment_actions` 是实际执行的环境动作数，`search_roots` 是触发战斗搜索的实际决策数。`search_leaves` 和 `simulator_transitions` 分别记录搜索服务完成的模拟数及其中实际推进的模拟器 transition。超过每槽动作预算的游戏计入 `unfinished`。

冻结评测默认用学习到的战斗出口锚点。添加 `--combat-exit-evaluator hp-boss-win` 可单独替换出口评分。普通战和精英战取战后剩余 HP（最低为零）除以搜索根的最大 HP，逃跑也按剩余 HP 计。Boss 战获胜得 1 分，其余结局得 0 分。到达搜索深度上限仍在战斗的分支沿用原战斗价值估计。回执记录 `combat_exit_evaluator`、实际用人工公式结算的 `manual_exit_leaves` 和 `depth_cutoffs`。人工评分模式下，后两项之和等于 `search_leaves`。

`--combat-exit-evaluator learned-hp-only` 使用同一组学习到的锚点权重。当前 HP 和最大 HP 取每个分支的战斗出口值。金币、药水、遗物及其计数、钥匙和静态上下文都取该场战斗首次可见时的值，跨采样段保留同一份快照。胜利和逃跑共用胜利出口标记，死亡记零，到达深度上限的分支使用原战斗价值头。此规则也应用于 Boss 战。回执里的 `hp_only_anchor_leaves`、`hp_only_deaths` 与 `depth_cutoffs` 之和等于 `search_leaves`，`masked_fights` 记录建立开战快照的场数。

当前对照使用原 501 的四份完整训练存档，每机 256 个环境，每轮 768 步，学习率 0.00005。以原训练器 `rl.training.distributed_sb3` 续训到 563。四机的 `/root/autodl-tmp/sts-rl-2/training-default/checkpoint` 是兼容新训练器的 501 转换件，每机包含 128 个环境。原 256 环境对照的输入与运行名记录在当日日志中。[满预算对照的输入与配置](worklog/2026-11-19.md#从原-501-以满预算训练到-563)

## 训练曲线

8773 的“最近 60 轮”和“最近 30 轮”以当前训练最新完成的一轮为右端，所有勾选的历史曲线共用这个窗口。累计轴按累计轮次比较，分支轴按各自分支后的相对轮次比较。例如当前完成第 933 轮时，累计轴的最近 60 轮是第 874–933 轮。

`sts2.token_train` 可以在命名分支上设置 `--entropy` 和 `--value-clip`。后者指定采样时价值预测周围的裁剪半径，单位与训练回报相同。价值损失逐行取原始平方误差与裁剪预测的平方误差中较大的一项。8773 的“价值裁剪比例”按四机实际参与优化的行数加权。第一条线统计裁剪后的平方误差严格更大的行，第二条统计新旧估值之差的绝对值超过阈值的行。图例列出两条线各自的次数和共同的分母。旧训练记录在这项指标上留空。

Python 训练入口 `sts2.token_train --combat-return dual-gae` 支持用 `--outer-lambda` 单设上层 λ。省略时两个时钟都取 `--room-lambda`。上层 λ 为 1 时，一局内的上层目标保留余下的真实奖励。采样窗口在局中结束时，仍用末状态价值补尾。

`sts2.token_train --ascension 20 --fork-from RUN:ROUND` 从指定轮的教师、学生和优化器状态转入 A20。难度取 0–20，旧存档按 A0 读取。切换难度时，每个槽位从新对局开始，完成局数和近期胜率从新难度的首局算起，训练轮次接续父存档。同难度恢复会继续上次保存的对局。每轮在更新前核对所有训练样本的难度，并将难度写入回执。

`--upper-smooth-hot` 在上层有至少两个合法动作时启用随机高温。设常温下最可能的合法动作概率为 $c$，$x=\mathrm{clip}((c-0.99)/0.01,0,1)$，则本次用温度 30 的概率为 $0.05x^2(3-2x)$，其余用温度 1。所有上层屏幕共用这条规则。战斗、退出锚点和单选用常温。每个样本保存抽到的温度和该温度下的动作对数概率。PPO 在该样本的固定温度下重算新概率，按新旧之比更新。开关和 λ 都写入存档签名。

逐轮回执的 `upper_multi` 是上层多选机会数，`upper_hot_expected` 是逐次触发概率之和，`upper_hot` 是实际触发数，`upper_hot_other` 是触发后抽中常温首选以外动作的次数。8773 用四机总次数计算触发率。满血且能休息、能敲牌的营火另外记录机会数、常温与所抽温度下的敲牌概率之和，以及实际敲牌次数。现有原生采样格式缺少逐行温度，随机高温实验使用 Python 采样入口。

同一入口加 `--trace-full-hp-smith` 可以在共同存档处启用逐例记录。逐轮回执中的 `full_hp_smith_trace` 对本轮所有符合条件的营火，分别用更新前后的权重重算同一局面的常温敲牌概率。每次实际敲牌另记训练目标、采样时估值、原始优势、四机共同标准化后的 PPO 优势和实际温度。

对每个这样的样本，训练器从该步 Adam、Muon 及四机平均梯度复制出两次单步更新。第一份保留全部梯度以核对真实更新，第二份只减去该样本按全局优化批量折算的策略梯度，然后重新做梯度范数裁剪。回执中的 `cold_after`、`control`、`without_sample_policy` 是同一状态的常温敲牌对数概率。8773 用前两者核验副本，再显示实际概率相对第二份的变化，以及整轮前后的概率变化。若显存不足以复核该步，表格标记“未复核”。训练进程照常保存正式更新。

主线从第 1 轮按累计轮次排列，第 502 轮起追加原 501 满预算对照的日志。胜率和平均楼层沿用原训练器的窗口，每台取最近 100 个完成局，四台按局数加权。第 70 轮原日志缺少胜率。旧高温分支 502–563 可单独勾选对照。[8773 实时曲线](http://127.0.0.1:8773/) · [数据来源](worklog/original-501-full-budget.json)

金币、药水、奖励遗物和火堆分别绘制实际选择率和当时模型给该动作的概率。解释方差展示整体、战斗内、战斗外和战斗退出锚点四条曲线，纵轴固定在 0–1。PPO 损失、KL、熵和各幕通关率与胜率共用轮次轴。页面底部的“主线其他指标”可以绘制其余已记录的数值字段，`/api/curves` 保留训练器逐轮上报的原值。

“能休息时的敲牌概率”取每次营火决策采样前模型给敲牌的概率，按当轮各训练机的实际机会数加权。第一条曲线涵盖所有能休息的营火，敲牌不可选时计 0。第二条只涵盖休息和敲牌都可选的营火。图例直接显示该轮的平均概率、实际敲牌次数和机会数。原始字段以 `upper/campfire_smith_when_rest_` 和 `upper/campfire_smith_when_both_` 开头。缺少任一机器的联合计数时该轮留空，机会数为零时平均概率留空。

本机监守在任一训练机的系统盘或数据盘可用空间低于 25% 时发出 `disk` 提醒。机器断连、快照过期或缺少读数时，`disk_monitor` 表示当前采集不完整，已有的低空间提醒继续有效。仍可读取的磁盘照常报告余量。所有机器的两块盘在同一次有效采集中都达到 25% 后，下一次跌破阈值会重新报警。

## Stage 2 续训启动检查

单机四卡的 `sts2.v2.wmt_stage2` 续训可以在原有机器启动脚本中复用最终展开的 trainer 参数数组，替换启动 torchrun 的那一行。以下入口先在 CPU 上读取所有 rank 存档，检查通过才创建 torchrun。加 `--check-only` 可只做验收。运行目录和环境应与实际训练一致。

```bash
export STS2_PARENT_SOURCE=/path/to/parent/wmt_stage2.py
export STS2_PARENT_CONFIG=/path/to/parent-launch.json
export STS2_PARENT_HISTORY=/path/to/parent/rounds.jsonl
export STS2_RESUME_POLICY=/path/to/reviewed-changes.json
python -m sts2.v2.stage2_launch --nproc-per-node 4 \
  --report "$report_path" --manifest-out "$new_manifest_path" -- "${trainer_args[@]}"
```

- 父记录需包含 `first_round`、`last_round` 和该段真实的 `argv`（trainer 字符串数组），或完整解析后的 `args`。父源码可从真实训练版本用 `git show REV:sts2/v2/wmt_stage2.py` 导出。同目录续训可能保留过时的 `history.json["args"]`。新启动的 `--manifest-out` 保存可供下一段使用的独立记录，仅新建文件。
- 默认策略拒绝全部 CLI 差异。策略的 `changes` 按字段指定准确的 `[旧值, 新值]`，含路径、预算等差异。缺席字段写成 `{"absent":true}`。可另设 `"curves":{"reward":0.002}` 允许奖励倍率从上一轮实际值开始、每轮最多变化 0.002。即使批准修改相关参数，首轮起点跳变也会拦截。普通断点则对齐原调度的下一轮。
- 检查使用各 rank 优化器组、checkpoint 的退火器状态、末轮训练日志和两版源码。默认只允许 PyTorch 的受限反序列化。旧文件确需完整 pickle 时，仅对自有可信存档设置 `STS2_TRUSTED_CHECKPOINT=1`。独立离线分析入口为 `python -m sts2.v2.resume_preflight --help`。训练启动器只接受实际 rank 文件。
- 单机 launcher 固定本次选中的 checkpoint 轮号。各 worker 在初始化 DDP 前校验本次参数、环境、源码和分片文件标识。已有直接调用 `torchrun -m sts2.v2.wmt_stage2` 的启动脚本也会在 trainer 内强制检查，缺少父证据会退出。直接多 rank 模式须显式传 `--resume-round`，每个 worker 独立核对全部 rank。新训练和 eval-only 沿用原入口。
