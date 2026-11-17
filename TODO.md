# 现役训练

起点是第 501 轮、全局步数 394002432。v1 的原始分片每台有 256 槽，本次接手的是已验证的前 128 槽投影。每轮四台各走 128 环境 × 768 步，共 393216 行，再做 8 次 Adam 更新。

| 工作 | 参照与验收 |
|---|---|
| 四机战斗决策 | 5090 的两个 MPS 搜索进程使用同一版冻结权重。普通、精英、Boss 分别给 256、256、1024 的目标预算，各候选分到相同数量的共享随机世界。保留搜索覆盖率 100%、Runic Dome 等原有例外和 Q 值容差 0.05。逐项核对固定输入的动作、Q、教师及随机状态。 |
| PPO 更新及普通恢复 | 从转换后的 501 采样，沿原有房间回报、战斗退出价值和搜索监督完成 502、503。每轮四个 rank 的权重与 Adam 摘要一致。从 503 用正常入口继续采样，故意中断一次保存后还能打开上一代。 |
| 性能与切换 | 与旧版同四台机器、同配置比较。历史最佳两轮墙钟 465.06 秒，已有复测 495.56 秒。分别记录启动、采样、更新和保存，确认差异来自哪里，再切换正式入口。 |

旧版实际运行包中，采样入口为 rl/algorithms/full480.py，战斗请求进 rl/search/full480/full_seeded.py，行为选择用 env/search/action_selection.py，搜索监督用 rl/algorithms/search_auxiliary.py。更新使用 rl/algorithms/packed_ppo.py 和 rl/training/ppo_overlap.py。接手时按各机 best-repo-final-sources.json 核对源文件；固定运行包位于 best-repo-runtime，与旧仓分支上的部分文件不同。

新仓游戏在 game 和 sts2/game，策略在 sts2/decision，存档读取在 sts2/checkpoint.py。材料位置及实际运行命令见 README。旧学习目标、其他搜索算法、GUI、真实游戏客户端和旧实验记录保存在 sts-rl。
