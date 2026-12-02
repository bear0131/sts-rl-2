// Injected into the 8773 chart template before the chart elements are created.
specs.splice(2, 0,
  ['V2 通关进度', ['v2/act3_clear_rate', 'v2/act4_entry_rate', 'v2/heart_win_rate'], ['通过第三幕', '进入第四幕', '击败心脏'], true, [0, 1]],
  ['V2 每局回报', ['v2/mean_return'], ['本轮全部结束局的平均累计奖励'], false],
  ['V2 资源探针 · 机器 1',
    ['v2/probe_hp_plus10_mean', 'v2/probe_hp250_vs_200_mean', 'v2/probe_gold_plus100_mean', 'v2/probe_potion_gain_mean',
      'v2/probe_pen_nib_9_vs_0_mean', 'v2/probe_lizard_tail_diff_mean', 'v2/probe_potion_slot_max_err'],
    ['生命 +10', '生命 250 对 200', '金币 +100', '获得药水', '钢笔尖计数 9 对 0', '蜥蜴尾巴状态差', '药水槽位置最大误差'], false],
  ['V2 搜索叶估值次数', ['v2/search_mid_leaves', 'v2/search_exit_leaves'], ['战斗中途', '战斗出口'], false],
  ['V2 采样速度', ['v2/sampling_rows_per_sec'], ['四机采样行 / 整轮秒数（含出口锚点）'], false],
  ['每局平均钥匙', ['v2/mean_keys'], ['结束时持有'], false],
  ['每局平均采样步数', ['v2/mean_episode_steps'], ['本轮结束局'], false],
  ['奖励领取率', ['v2/gold_taken_rate', 'v2/potion_taken_rate', 'v2/relic_taken_rate'], ['金币', '药水', '遗物'], true],
  ['奖励跳过率', ['v2/card_skipped_rate', 'v2/boss_relic_skipped_rate'], ['选牌', 'Boss 遗物'], true],
  ['营火敲牌率', ['v2/camp_both_smith_rate', 'v2/camp_fullhp_smith_rate'], ['休息和敲牌均可选', '满血且两者均可选'], true],
  ['搜索根数', ['v2/combat_multi_roots', 'v2/searched_roots'], ['多选战斗根', '实际搜索根'], false],
  ['搜索预算使用比例', ['v2/tier0_rate', 'v2/tier1_rate', 'v2/tier2_rate'], ['不搜索', '浅搜', '深搜'], true],
  ['更新前价值解释方差 · 机器 1', ['v2/rank0_ev_all', 'v2/rank0_ev_combat', 'v2/rank0_ev_upper', 'v2/rank0_ev_exit'], ['全体', '战斗', '上层', '战斗出口'], false],
  ['PPO 损失 · 机器 1', ['v2/rank0_policy_loss', 'v2/rank0_value_loss'], ['策略', '价值分布'], false],
  ['策略熵 · 机器 1', ['v2/rank0_entropy_upper', 'v2/rank0_entropy_combat'], ['上层', '战斗'], false],
  ['PPO 更新 · 机器 1', ['v2/rank0_approx_kl', 'v2/rank0_clip_frac'], ['近似 KL', '裁剪比例'], false],
  ['学习率', ['v2/rank0_lr', 'v2/rank0_muon_lr'], ['Adam', 'Muon'], false],
  ['蒸馏损失 · 机器 1', ['v2/rank0_student_policy_kl', 'v2/rank0_prior_distill_kl', 'v2/rank0_student_value_loss', 'v2/rank0_budget_loss'], ['学生策略 KL', '战斗先验 KL', '学生价值', '搜索预算'], false],
  ['估值误差 · 机器 1', ['v2/rank0_val_mae', 'v2/rank0_val_bias', 'v2/rank0_student_exit_vmae_vs_teacher'], ['平均绝对误差', '偏差', '出口学生与教师的平均绝对差'], false],
  ['梯度范数 · 机器 1', ['v2/rank0_teacher_grad_norm_mean', 'v2/rank0_student_grad_norm_mean'], ['教师', '学生'], false],
  ['各阶段耗时 · 四机各项最大值', ['v2/round_wall_sec', 'v2/update_sec', 'v2/max_env_sec', 'v2/max_nn_sec', 'v2/max_mcts_sec'], ['整轮', '优化器更新（含同步）', '环境推进', '网络', '搜索'], false],
  ['显存峰值', ['v2/peak_vram_gb'], ['四机最大值 · GB'], false],
  ['资源探针正向比例 · 机器 1', ['v2/probe_hp_plus10_pos_rate','v2/probe_gold_plus100_pos_rate'], ['生命 +10', '金币 +100'], true],
  ['实战动作与采样行', ['v2/game_actions','v2/exit_anchors','v2/sampling_rows'], ['真实局内动作','战斗出口锚点','全部采样行'], false]
);

const v2MetricColors = ['#f58f56', '#56baf0', '#b09af9', '#55d3ac', '#f5bc69', '#f28cb9', '#cad6e7'];

function ascensionLabel(run) {
  const name = run.label || run.run_id;
  const explicit = /^A(20|1\d|[0-9])\b\s*[·-]?\s*/.exec(name);
  const fallback = run.ascension ?? (explicit ? Number(explicit[1]) : null);
  const changes = [];
  for (const row of run.rows || []) {
    const level = row.ascension ?? fallback;
    if (!changes.length || changes.at(-1).level !== level) changes.push({level, round: row.rollout_round});
  }
  const levelName = n => Number.isInteger(n) ? 'A' + n : '进阶未记录';
  const levels = changes.length > 1
    ? changes.map(c => levelName(c.level) + '（第 ' + c.round + ' 轮起）').join(' → ')
    : levelName(changes.length ? changes[0].level : fallback);
  return levels + ' · ' + (explicit ? name.slice(explicit[0].length) : name);
}

let monitorPayload;
function completedV2Games(rows) {
  let total = 0;
  for (const [index, row] of rows.entries()) {
    if (row.rollout_round !== index + 1 || !Number.isSafeInteger(row.training_games) || row.training_games < 0)
      return null;
    total += row.training_games;
  }
  return total;
}

function focusMonitor(payload) {
  monitorPayload = payload;
  const {comparisons = [], ...base} = payload;
  const main = {...base, label: ascensionLabel(base)};
  const peers = comparisons.map(run => ({...run, label: ascensionLabel(run)}));
  const live = [main, ...peers.filter(run => run.monitor_kind === 'v2')];
  const picker = document.getElementById('monitor-run');
  const requested = new URL(location.href).searchParams.get('run');
  const focus = live.find(run => run.run_id === requested)
    || live.find(run => run.run_id === payload.default_monitor_run) || main;
  picker.parentElement.hidden = live.length < 2;
  const signature = JSON.stringify(live.map(run => [run.run_id, run.label]));
  if (picker.dataset.signature !== signature) {
    picker.replaceChildren(...live.map(run => new Option(run.label, run.run_id)));
    picker.dataset.signature = signature;
  }
  picker.value = focus.run_id;
  picker.onchange = () => {
    const url = new URL(location.href);
    url.searchParams.set('run', picker.value);
    history.replaceState(history.state, '', url);
    focusMonitor(monitorPayload);
  };
  state = {...focus, comparisons: focus === main ? peers : [main, ...peers.filter(run => run !== focus)]};
  render();
}

function renderV2Summary() {
  const trajectory = document.querySelector('header a[href^="/trajectories"]');
  if (trajectory && monitorPayload?.default_monitor_run)
    trajectory.href = '/trajectories?run=' + encodeURIComponent(state.run_id);
  const gamesNote = $('games').nextElementSibling;
  const latest = state.rows.at(-1);
  $('games-label').textContent = '累计结束局数';
  if (state.monitor_kind !== 'v2') {
    const total = latest?.completed_full_games_global;
    $('games').textContent = Number.isSafeInteger(total) && total >= 0 ? total.toLocaleString('zh-CN') : '—';
    gamesNote.textContent = Number.isSafeInteger(total) && total >= 0 ? '训练日志累计的完整对局' : '训练日志尚无累计记录';
    return;
  }
  $('run').textContent = state.label + ' · ' + state.run_id;
  $('source-note').hidden = false;
  $('source-note').textContent = '胜率和平均楼层按四台机器本轮全部结束局汇总，包含截断局。V2 以击败心脏为胜；第三幕通关与进入第四幕另列。';
  $('win-label').textContent = '本轮心脏胜率';
  $('floor-label').textContent = '本轮平均楼层';
  $('win').textContent = fmt(latest?.training_win_rate, true);
  $('floor').textContent = fmt(latest?.['game/floor_mean']);
  const completed = completedV2Games(state.rows);
  $('games').textContent = completed === null ? '—' : completed.toLocaleString('zh-CN');
  gamesNote.textContent = completed === null ? '缺少完整历史' : '自第 1 轮起 · 含截断局';
  $('winavg').textContent = latest ? latest.training_wins + ' 胜 / ' + latest.training_games + ' 局' : '等待四机同轮回执';
  $('seconds').textContent = latest ? '整轮 ' + fmt(latest.iteration_wall_sec) + ' 秒 · 四机最慢值' : '—';
  if (!latest) {
    $('round').textContent = '—';
    $('ongoing').textContent = '等待首轮回执';
  }
  state.ranks.forEach((rank, i) => {
    const card = $('ranks').children[i];
    if (rank.ssh_port) card.append(' · SSH ' + rank.ssh_port);
    if (rank.reported_round != null) card.append(' · 已上报 ' + rank.reported_round + ' 轮');
  });
  if (state.poll_error) {
    $('connection').className = 'bad';
    $('connection').textContent += ' · 四机回执校验失败：' + state.poll_error;
  }
}
