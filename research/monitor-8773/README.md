# 在 agy 报告页接入 8773 实时训练监控

请在现有报告站的导航加「训练监控」，从报告可进入对应实验，点返回能回到原报告。首次打开时选最新在跑的训练。北京当前主线的运行目录名是 `stage2_ddp4_v24_hlgauss_pure_ppo`。历史对照优先放北京 v22 四卡纯 PPO 和 v23 Softplus，开封与其他已有训练按实际数据列出。换线后沿用真实开训时间和运行状态选默认项。

[桌面多实验对照](desktop.png) · [手机界面](mobile.png)。两图截自 8773 的较早运行，用来对照交互。图中的轮次和当时的活跃实验随时间变化。

## 已移入 main 的实现

| 打开哪里 | 可以直接沿用什么 |
|---|---|
| [北京纯 PPO 读数](../../tools/stage2_monitor.py) · [开封读数](../../tools/kaifeng_monitor.py) · [旧 V2](../../tools/v2_monitor.py) | 从现有训练产物还原每轮指标。北京的 `read_remote` 和 `project` 对应读取与字段映射，合并 history.json、rounds.jsonl 和 train.log，处理重启、回滚、日志精度和缺项。 |
| [跨实验快照](../../tools/monitor_lineage.py) · [快照保存](../../tools/monitor_snapshot.py) | 汇合正在训练的运行与归档，提供每轮 rows、稳定的 run_id、来源和运行状态。顶层和 comparisons 都可能承载被选中的训练。 |
| [图表定义和统计口径](../../tools/v2_monitor_dashboard.js) · [工作区](../../tools/monitor_web/workspace.js) · [对照顺序](../../tools/monitor_web/run_order.js) · [样式](../../tools/monitor_web/workspace.css) | 查看每张图的指标键、分母、单位、图例、时间线及「最近 60 轮」的窗口计算。8773 的入口 [token_monitor.py](../../tools/token_monitor.py) 会把这些逻辑装入本机页面模板，报告站可用自身组件重建。 |
| [存档中的卡组、遗物](../../tools/stage2_inventories.py) · [对局与图鉴](../../tools/v2_trajectories.py) · [详情页交互](../../tools/monitor_web/inventory.js) | 按 run、存档轮次、rank、环境定位。区分进行中快照和已结束对局。详情要显示楼层、结局、生命、卡牌升级与数量、遗物。 |
| [浏览器回归](../../tests/monitor_workspace_browser.mjs) · [训练数据回归](../../tests/test_stage2_monitor.py) · [开封](../../tests/test_kaifeng_monitor.py) · [状态](../../tests/test_monitor_lineage.py) · [卡组快照](../../tests/test_stage2_inventories.py) | 用现有断言核对多线切换、同轮窗口、缺失值、回滚后的续写及卡组归属。浏览器脚本的选择器属于 8773，报告站可复用场景。 |

## 读图时要保留的含义

- 手动排序后，第一条选中训练同时决定页头、已完成轮次、累计结束局数和「最近 60 轮」。例如基准在 R811，所有曲线都取 R752–811，历史数据不足的线留空。各线图例带进阶难度、简称及颜色。
- 按真实开训时间排列时间线。「最新开训」和「运行中」分别标记。运行、已停、排队、未知各用不同形状，手机也能区分。区分最后记录的数据轮次与最近一次成功检查时间；沿用 8773 的 180 秒状态有效期时，超时显示「待确认」并保留最近数据。
- 首页优先展示各幕通过率、碎心率和每局回报。第三幕通关只占一条线；浮层给出成功局数和分母。Stage 2 训练胜率取 training_wins / training_games，累计结束局数取 v2/completed_total（自 R1 累积，含截断局）。其他训练按各自可核实的统计范围标注。
- 冻结评测单列，在有评测的轮次画点并显示 v2/eval_games。训练每局回报取 v2/mean_return，冻结续打取 v2/eval_return。无记录显示缺失，保留真实的 0；只在各自有数据的轮次显示数值。
- 分组保留上层与战斗策略熵、价值损失、解释方差、KL、梯度、学习率，以及采样、更新、同步、显存和行为计数。游戏动作、采样行、搜索节点、优化器更新各用自己的单位。新旧线指标覆盖不同时注明从哪一轮有记录。

## 给报告站的数据与交互

1. 在能读训练日志的机器定时生成公共快照，通过鉴权写入报告站，浏览器从报告站同源只读接口获取数据。现有 [报告发布器](../../tools/agy_session_reports.py) 的 PUT /api/report 处理文字报告；训练数据可以单独发布、独立缓存。访客应当可以在 8773 本机关闭时继续看北京训练。
2. 对外只发布运行标签、轮次、时间戳、经筛选的指标、状态及按需加载的对局摘要。保留采集配置、凭据、原始错误与内部路径在本机。曲线更新整批生效，数据源断开时显示最后一次成功同步；卡组和遗物按 run 及对局加载。个别遗物缺图时仍显示名称。
3. 请 agy 自行优化：让手机首屏就看清「哪条线、在不在跑、第几轮、最新碎心表现」；桌面对照时缩短重复图例，把分母、耗时分项和完整运行名放进浮层。点开卡组再返回，保留选择、排序、最近 60 轮窗口和滚动位置。

## 上线回执

请在 [TODO 待回复区](../../TODO.md) 对应的 USER 编号下回复公开入口，写出在报告页实际看到的 run_id、前后两次自动刷新的已完成轮次、同轮对照结果，以及仍缺哪些指标或卡组数据。请用桌面和手机宽度各打开一次，核对运行状态、详情返回与数据来源，再把入口贴回工作日志。

## 独立训练监控站与 bigfish 维护

[打开训练曲线](https://sts-rl-2-training-metrics.bear0131188746.chatgpt.site)。站点对外公开，访客无需登录，Sites project_id 为 `appgprj_6b15772768448191adfbbef534dff11d`。bigfish 的 agy 主会话负责在每次既有训练巡检时核对主线、最近采集时间、最新训练和冻结评测轮次，以及当下最有诊断价值的曲线。换训练、换机或字段变更时更新数据映射和图表首屏，在手机宽度及多实验同轮窗口验收。缺少分母或来源的指标留空，采集中断保留最后读数与时间。

- **实时曲线**由 `sts-training-metrics.timer` 在上一轮完成 45 秒后启动 `publish_site.py --live`。每轮检查配置首项和缓存中仍运行的训练，保留历史对照；新增首项缺失启动时间时仅为其补查一次 `training_start_bjt`，避免默认主线排序偏移。首项采集失败时保留站点上次快照。`--live` 跳过未变背包的磁盘重写与二次读盘，并与 `--history` 通过 `flock` 互斥防背包状态闪烁。站点仍接收一份完整 gzip 曲线，45 秒是两次任务之间的等待时间。注意上传带宽。
- **历史与背包**由 `sts-training-metrics-history.timer` 在上一轮完成 10 分钟后运行 `--history`，刷新 `history-cache`，仅向站点写入有变化的背包。新增训练应放在 `DEFAULT_BEIJING_RUNS` 首位。手动触发历史任务可提前发现其他训练重启。两个任务共用 `tools/report_monitor_publisher.py` 的映射、脱敏和分支拼接，写入凭据仅在 bigfish 私有配置目录。
- **部署**在 bigfish 同步已审查代码和本目录的两对 systemd 单元到对应位置，执行 `systemctl daemon-reload`。已有 `snapshot/curves.json` 可直接过渡。新安装先运行 `systemctl start sts-training-metrics-history.service` 生成缓存。用 `systemctl enable --now sts-training-metrics-history.timer sts-training-metrics.timer` 启用，已运行的定时器需重新加载调度。用 `journalctl -u sts-training-metrics.service -u sts-training-metrics-history.service` 核对分段耗时、两次发布的轮次及站点状态。站点需要完整回灌时，在两组任务空闲时运行 `publish_site.py --existing`，强制重传本地曲线及背包。回退时停用新增的历史定时器并恢复旧代码及原服务、定时器。
- **图表更新**在 GitHub 的 `tools/v2_monitor_dashboard.js`、`tools/monitor_web/` 或对应指标转换器完成。由 agy 从 bigfish 运行 `codex exec`，传入当前 GitHub 提交、需要上线的修改、上述 project_id 和验收条件。Codex 使用 Sites 插件打开同一项目的最新源码，运行 `python3 scripts/build.py --repo /root/my/sts-rl-2` 更新前端，按 Sites workflow 保存源码、打包并用 `save_site_version` 和 `deploy_site_version` 部署到原公开 URL，返回版本、提交和 succeeded 回执。站点源码包含原版宿主模板。每次从当前线上源码开始。bigfish 已通过 Sites source helper 打开真实源码，检出目录为 `/root/my/sts-rl-2/runs/local/training-metrics-site/.sites-checkout`。使用 helper 返回的 `checkout_path`；Codex 的部署环境需能访问该项目的 Git 源站。
- **验收**从线上首页和 `/api/curves` 核对默认 run、轮次、每条曲线最后成功采集时间，并间隔两个采集周期复读。检查同轮对照、冻结样本数、卡组返回状态和移动端首屏。维护者记录对应来源、验证时间和回执。
