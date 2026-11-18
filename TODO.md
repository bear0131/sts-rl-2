# 当前工作

四机 Ironclad 训练从 COMBAT49 第 501 轮接入。CPU/GPU 战斗回放、四分片转换、固定搜索、冻结评估、PPO、发布和普通恢复的入口见 [README](README.md)。验收数据见 [迁移记录](worklog/2026-11-18.md)。

| 待办 | 何时做 | 怎么验收 |
|---|---|---|
| PERF-1 重叠梯度传输和反向计算 | 下一次需要缩短四机训练耗时时。新仓每轮更新约 55–70 秒，原运行器同硬件约 37–53 秒。先计八次梯度同步各占多少，再决定是否引入后台通信。 | 同一份 501 和原搜索预算重跑两轮。比较全组时间、第二慢机器和更新分项，同时检查固定输入的梯度、每轮 8 次 Adam、四机存档和 503 恢复。旧版复测 495.56 秒，历史最好 465.06 秒。 |

PERF-1 已测得八次同步每轮每卡合计 7.65～11.37 秒。以实际整轮约 234 秒计，即使完全隐藏也不足 5%。分组搬运已完成两轮对照，其他候选的效果和边界见[部署核对和 PPO 数据搬运](worklog/2026-11-18.md#perf-1-四机部署核对和-ppo-数据搬运)。继续追踪整轮 10% 目标时，应同时检查采样主路径。

现役四机 PPO 基线已通过 512 行物理小批的两轮与 503 恢复验收，四机墙钟 476.79 秒，第二慢更新 51.69 / 54.94 秒。后续 PERF-1 从这套更新配置比较。见[512 行四机记录](worklog/2026-11-18.md#512-行物理小批的四机验收与正式接续)。

当前训练的旧端参照来自已校验的 best-repo-runtime。采样在 rl/algorithms/full480.py，战斗请求在 rl/search/full480/full_seeded.py，行为选择在 env/search/action_selection.py，监督目标在 rl/algorithms/search_auxiliary.py，更新和梯度同步在 rl/algorithms/packed_ppo.py、rl/training/ppo_overlap.py。专用编译材料按 cuda/inputs.json 核对，501 各原档按 tests/round501/sources.json 核对。
