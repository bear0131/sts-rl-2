// Injected into the 8773 chart template before the chart elements are created.
specs.splice(2, 0,
  ['冻结评测 (EMA) · 各幕通关率与碎心率', ['v2/eval_ema_act1_clears_rate', 'v2/eval_ema_act2_clears_rate', 'v2/eval_ema_act3_clears_rate', 'v2/eval_ema_heart_wins_rate'], ['第一幕', '第二幕', '第三幕', '碎心'], true],
  ['冻结评测 (EMA) · 楼层', ['v2/eval_ema_floor','v2/eval_ema_floor_p50'], ['平均','中位数'], false],
  ['冻结评测 (EMA) · 每局回报', ['v2/eval_ema_return'], ['EMA 零搜索'], false],
  ['冻结评测 (RAW) · 各幕通关率与碎心率', ['v2/eval_act1_clears_rate', 'v2/eval_act2_clears_rate', 'v2/eval_act3_clears_rate', 'v2/eval_heart_wins_rate'], ['第一幕', '第二幕', '第三幕', '碎心'], true],
  ['冻结评测 (RAW) · 楼层', ['v2/eval_floor','v2/eval_floor_p50'], ['平均','中位数'], false],
  ['训练 · 每局回报', ['v2/mean_return'], ['本轮全部结束局的平均累计奖励'], false],
  ['训练 · 本轮碎心次数（1楼起 vs 中途池 vs 合计）', ['v2/stage2_total_ep_hw', 'training_wins', 'v2/stage2_mid_ep_hw'], ['合计碎心', '1楼起完整局', '中途池'], false],
  ['累计结束局数', ['v2/completed_total'], ['含截断局'], false],
  ['冻结评测 (RAW) · 每局回报', ['v2/eval_return'], ['RAW 零搜索'], false],
  ['冻结评测（带搜索 / WMT）· 各幕通关率与碎心率', ['v2/eval_search_act1_clears_rate', 'v2/eval_search_act2_clears_rate', 'v2/eval_search_act3_clears_rate', 'v2/eval_search_heart_wins_rate'], ['第一幕', '第二幕', '第三幕', '碎心'], true],
  ['冻结评测（带搜索 / WMT）· 楼层与回报', ['v2/eval_search_floor', 'v2/eval_search_return'], ['平均楼层', '每局回报'], false],
  ['冻结评测（自适应搜索）· 各幕通关率与碎心率', ['v2/eval_adaptive_act1_clears_rate', 'v2/eval_adaptive_act2_clears_rate', 'v2/eval_adaptive_act3_clears_rate', 'v2/eval_adaptive_heart_wins_rate'], ['第一幕', '第二幕', '第三幕', '碎心'], true],
  ['冻结评测（自适应搜索）· 楼层与回报', ['v2/eval_adaptive_floor', 'v2/eval_adaptive_return'], ['平均楼层', '每局回报'], false],
  ['中途奖励倍率', ['v2/stage2_shaping_scale', 'v2/stage2_shaping_a1', 'v2/stage2_shaping_a2', 'v2/stage2_shaping_a3'], ['综合/楼层/钥匙', '一幕', '二幕', '三幕'], false],
  ['冻结评测 · 退火门控移动平均', ['v2/eval_a2_ema', 'v2/eval_a3_ema', 'v2/eval_hw_ema'], ['二幕门控(退一幕)', '三幕门控(退二幕)', '碎心门控(退三幕)'], true],
  ['采样与更新耗时（秒）', ['v2/stage2_col_s', 'v2/stage2_upd_s'], ['采样', '更新（含同步）'], false],
  ['采样吞吐量（行/秒）', ['v2/stage2_sps','v2/stage2_collect_sps'], ['含更新','仅采样'], false],
  ['采样耗时明细（秒）', ['v2/stage2_c_enc_s','v2/stage2_c_pref_s','v2/stage2_c_u_s','v2/stage2_c_c_s','v2/stage2_c_e_s','v2/stage2_c_step_s'], ['编码','前缀','上层','战斗','战斗出口','环境推进'], false],
  ['更新耗时明细（秒）', ['v2/stage2_flat_s','v2/stage2_upper_s','v2/stage2_combat_s','v2/stage2_exit_s','v2/stage2_sync_s','v2/stage2_opt_s'], ['整理样本','上层','战斗','战斗出口','同步','优化器步进'], false],
  ['冻结评测 · 耗时（秒）', ['v2/eval_wall_s'], ['整批评测'], false],
  ['在途卡组与遗物', ['v2/inventory_deck','v2/inventory_upgraded','v2/inventory_relics'], ['卡牌','其中已升级','遗物'], false],
  ['在途生命', ['v2/inventory_hp','v2/inventory_max_hp'], ['当前','上限'], false],
  ['在途金币', ['v2/inventory_gold'], ['每局平均'], false],
  ['在途钥匙', ['v2/inventory_keys'], ['每局平均'], false],
  ['在途累计回报', ['v2/inventory_current_return'], ['截至存档'], false],
  ['在途楼层', ['v2/inventory_floor'], ['每局平均'], false],
  ['在途实战动作数', ['v2/inventory_actions'], ['每局平均'], false],
  ['纯 PPO 策略熵', ['v2/stage2_ent_u', 'v2/stage2_ent_c'], ['上层', '战斗'], false],
  ['纯 PPO 价值解释方差（symlog 空间）', ['v2/stage2_ev_sym_u', 'v2/stage2_ev_sym_c', 'v2/stage2_ev_sym_e'], ['上层', '战斗', '战斗出口'], false],
  ['GMAC SR(λ) 双峰与中间区质量（已按幕次/剩余奖励校准 · 仅入选行条件均值）',
    ['v2/stage2_dist_cal_hw_row_tgt_hw', 'v2/stage2_dist_cal_hw_row_pred_hw', 'v2/stage2_dist_cal_hw_row_tgt_mid', 'v2/stage2_dist_cal_hw_row_pred_mid'],
    ['目标高区(条件均值)', '预测高区(条件均值)', '目标中间区(条件均值)', '预测中间区(条件均值)'], true],
  ['GMAC SR(λ) 入选决策行占比 vs 自然开局真实碎心率（已校准分界）',
    ['v2/stage2_dist_cal_hw_row_frac', 'v2/heart_win_rate'],
    ['入选决策行占比(目标高区≥5%)', '自然开局真实碎心率(1楼起完局)'], true],
  ['GMAC SR(λ) 动态校准分界阈值（按幕次与剩余可获奖励）',
    ['v2/stage2_dist_cal_hw_thr_mean', 'v2/stage2_dist_cal_mid_lo_mean', 'v2/stage2_dist_cal_hw_thr_a1', 'v2/stage2_dist_cal_hw_thr_a3', 'v2/stage2_dist_cal_hw_thr_a4'],
    ['全局均值高区阈值', '全局均值中间区下界', '一幕高区阈值', '三幕高区阈值', '四幕高区阈值'], false],
  ['GMAC SR(λ) 分布双峰与中间区质量 [旧口径全局阈值 · 仅入选行条件均值]',
    ['v2/stage2_hw_row_tgt_hw', 'v2/stage2_hw_row_pred_hw', 'v2/stage2_hw_row_tgt_mid', 'v2/stage2_hw_row_pred_mid'],
    ['目标高区[旧口径条件均值]', '预测高区[旧口径条件均值]', '目标中间区[旧口径条件均值]', '预测中间区[旧口径条件均值]'], true],
  ['GMAC SR(λ) 入选决策行占比 [旧口径全局阈值·非碎心率] vs 自然开局真实碎心率',
    ['v2/stage2_hw_row_frac', 'v2/heart_win_rate'],
    ['入选决策行占比[旧全局阈值·含跨档阶跃]', '自然开局真实碎心率(1楼起完局)'], true],
  ['GMAC SR(λ) 旧口径全局分界阈值（退火跨档参考 · 不与校准版拼接）',
    ['v2/stage2_legacy_hw_thr', 'v2/stage2_legacy_mid_lo'],
    ['旧全局高区阈值(整档截断)', '旧全局中间区下界'], false],
  ['GMAC SR(λ) 分布均值与标量 GAE 误差', ['v2/stage2_dist_mean_mae'], ['|E[p_SR] - G_GAE|'], false],
  ['纯 PPO 价值解释方差（原始线性空间）', ['v2/stage2_ev_u', 'v2/stage2_ev_c', 'v2/stage2_ev_e'], ['上层', '战斗', '战斗出口'], false],
  ['纯 PPO 优势归一化尺度（L1 EMA vs L2）', ['v2/stage2_u_adv_scale', 'v2/stage2_c_adv_scale', 'v2/stage2_u_adv_std', 'v2/stage2_c_adv_std'], ['上层 L1 EMA', '战斗 L1 EMA', '上层 L2 std', '战斗 L2 std'], false],
  ['纯 PPO 更新', ['v2/stage2_approx_kl', 'v2/stage2_clip_frac', 'v2/stage2_kl_u', 'v2/stage2_kl_c', 'v2/stage2_clip_u', 'v2/stage2_clip_c'], ['近似 KL', '裁剪比例', '上层 KL', '战斗 KL', '上层裁剪', '战斗裁剪'], false],
  ['纯 PPO 价值损失', ['v2/stage2_u_vf', 'v2/stage2_c_vf', 'v2/stage2_e_vf'], ['上层', '战斗', '战斗出口'], false],
  ['纯 PPO 策略损失', ['v2/stage2_u_pg', 'v2/stage2_c_pg'], ['上层','战斗'], false],
  ['估值误差', ['v2/stage2_val_mae','v2/stage2_val_bias'], ['平均绝对误差','平均偏差'], false],
  ['策略熵系数', ['v2/stage2_ent_coef'], ['训练系数'], false],
  ['纯 PPO 梯度范数与裁剪', ['v2/stage2_grad_norm', 'v2/stage2_adam_grad_norm', 'v2/stage2_muon_grad_norm', 'v2/stage2_grad_clip_frac'], ['总范数', 'Adam', 'Muon', '裁剪触发率'], false],
  ['独立测试准确率（同分布新局）· 执行动作格挡变化', ['v2/rollout_block_raw_acc','v2/rollout_block_ema_acc'], ['RAW · 同分布新局','EMA · 同分布新局'], true],
  ['独立测试准确率（同分布新局）· 未打出手牌反事实格挡变化', ['v2/rollout_block_cf_raw_acc','v2/rollout_block_cf_ema_acc'], ['RAW · 同分布新局','EMA · 同分布新局'], true],
  ['独立测试准确率（同分布新局）· 血量与目标血变化（执行 vs 未打出手牌）', ['v2/rollout_pred91_raw_php_acc','v2/rollout_pred91_ema_php_acc','v2/rollout_pred91_raw_thp_acc','v2/rollout_pred91_ema_thp_acc','v2/rollout_pred91_cf_raw_thp_acc','v2/rollout_pred91_cf_ema_thp_acc'], ['RAW 执行血量','EMA 执行血量','RAW 执行目标血','EMA 执行目标血','RAW 未出牌目标血','EMA 未出牌目标血'], true],
  ['独立测试误差（同分布新局）· 格挡变化 MAE（执行 vs 未打出手牌）', ['v2/rollout_block_raw_mae','v2/rollout_block_ema_mae','v2/rollout_block_cf_raw_mae','v2/rollout_block_cf_ema_mae'], ['RAW 执行动作','EMA 执行动作','RAW 未打出手牌','EMA 未打出手牌'], false],
  ['独立测试样本量（同分布新局）· 格挡变化行数', ['v2/rollout_block_n','v2/rollout_block_cf_n'], ['执行动作变化行','未打出手牌变化行'], false],
  ['训练时准确率（训练批）· 执行动作变化样本', ['v2/stage2_pred91_blk_acc', 'v2/stage2_pred91_hp_acc'], ['执行格挡变化（训练批）', '执行血量变化（训练批）'], true],
  ['训练时准确率（训练批）· 未打出手牌反事实变化样本', ['v2/stage2_pred91_cf_blk_acc', 'v2/stage2_pred91_cf_thp_acc'], ['未打出手牌格挡变化（训练批）', '未打出手牌目标血变化（训练批）'], true],
  ['训练时损失（训练批）· 91 项执行动作 vs 未打出手牌反事实 Loss', ['v2/stage2_pred91_loss', 'v2/stage2_pred91_cf_loss'], ['执行动作 Loss（训练批）', '未打出手牌 CF Loss（训练批）'], false],
  ['纯 PPO 学习率', ['v2/stage2_lr','v2/stage2_muon_lr'], ['AdamW','Muon'], false],
  ['Wave-WMT 控制器损失与熵', ['v2/wmt_pg_loss', 'v2/wmt_vf_loss', 'v2/wmt_qf_loss', 'v2/wmt_ent'], ['策略(per-root)', '价值(per-wave)', 'Q_tree', '策略熵'], false],
  ['Wave-WMT 搜索树统计', ['v2/wmt_nodes', 'v2/wmt_waves', 'v2/wmt_pct_zero', 'v2/wmt_flip_pct'], ['平均节点', '平均波次', '零搜索率(%)', '改判率(%)'], false],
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

// Evaluations are sparse checkpoints. Limit both the line and its hover targets to measured rounds.
if (typeof plot === 'function') {
  const plotTrainingRows = plot;
  plot = function(i, sets, spec = specs[i]) {
    if (spec[1][0] === 'rollout_sec') {
      sets = sets.filter(run => !run.rows.some(row => row['v2/stage2']));
    }
    if (spec[1][0].startsWith('v2/rollout_block_') || spec[1][0].startsWith('v2/rollout_pred91_')) {
      sets = sets.map(run => ({...run, rows:run.rows.filter(row=>spec[1].some(k=>Number.isFinite(row[k])))}));
    } else if (spec[1][0].startsWith('v2/inventory_')) {
      sets = sets.map(run => ({...run, rows:run.rows.filter(row => row['v2/inventory_slots'] > 0)}));
    } else if (spec[1][0].startsWith('v2/eval_search_')) {
      sets = sets.map(run => ({...run, rows: run.rows.filter(row => row['v2/eval_search_games'] > 0)}));
    } else if (spec[1][0].startsWith('v2/eval_adaptive_')) {
      sets = sets.map(run => ({...run, rows: run.rows.filter(row => row['v2/eval_adaptive_games'] > 0)}));
    } else if (spec[1][0].startsWith('v2/eval_ema_')) {
      sets = sets.map(run => ({...run, rows: run.rows.filter(row => row['v2/eval_ema_games'] > 0)}));
    } else if (spec[1][0].startsWith('v2/eval_')) {
      sets = sets.map(run => ({...run, rows: run.rows.filter(row => row['v2/eval_games'] > 0)}));
    } else if (spec[1][0] === 'v2/stage2_dist_cal_hw_row_frac' || spec[1][0] === 'v2/stage2_hw_row_frac') {
      const gateKey = spec[1][0];
      sets = sets.map(run => ({...run, rows: run.rows.filter(row => Number.isFinite(row[gateKey]))}));
    }
    if (spec[1][0] === 'v2/mean_return' && i >= 0) {
      const svg = document.getElementById('chart' + i);
      svg.style.removeProperty('display');
      const current = sets.find(run => run.rows.some(row => row['v2/stage2']));
      if (current && !current.rows.some(row => Number.isFinite(row['v2/mean_return']))) {
        const message = '所选轮次没有训练回报记录。可在「冻结评测」查看评测回报。';
        if (sets.some(run => run.rows.some(row => Number.isFinite(row['v2/mean_return'])))) {
          plotTrainingRows(i, sets, spec);
          if (svg.parentElement.dataset.filtered !== 'true') {
            const note = document.createElement('div');
            note.textContent = message;
            svg.previousElementSibling.prepend(note);
          }
          return;
        }
        svg.parentElement.hidden = false;
        svg.replaceChildren();
        svg.onpointermove = svg.onpointerleave = null;
        svg.style.display = 'none';
        svg.previousElementSibling.textContent = message;
        return;
      }
    }
    if (i >= 0 && !sets.some(run => run.rows.some(row => spec[1].some(k => Number.isFinite(row[k]))))) {
      const emptySvg = document.getElementById('chart' + i);
      if (emptySvg?.parentElement) emptySvg.parentElement.hidden = true;
      return;
    }
    return plotTrainingRows(i, sets, spec);
  };
}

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

let monitorPayload, comparisonContext;
let recentStarts = [], newestRunId = null;

function trainingIdentity(run) {
  const start = /^\d{4}-\d{2}-\d{2}(T\d{2}(:\d{2})?)?$/.test(run.training_start_bjt) ? run.training_start_bjt : null;
  const shortName = run.training_short_name;
  const archiveDate = run.run_id.match(/-(20\d{2})([01]\d)([0-3]\d)$/);
  return {...run, label:ascensionLabel(run), shortName, start,
    archiveDate:archiveDate ? archiveDate.slice(1).join('-') : null};
}

function compactRunName(run) {
  return run.shortName ? (Number.isInteger(run.ascension) ? 'A'+run.ascension+' · ' : '')+run.shortName : run.label;
}

function startCaption(start) {
  const [day, time] = start.split('T');
  return day.slice(5).replace('-', '/') + (time ? ' ' + time + (time.length === 2 ? '时' : '') : '');
}

function updateChronology(runs) {
  recentStarts = runs.filter(run=>run.start).sort((a,b)=>a.start.localeCompare(b.start)).slice(-5);
  const newest = recentStarts.at(-1);
  newestRunId = newest && newest.start !== recentStarts.at(-2)?.start ? newest.run_id : null;
}

const loadedRunCurves = new Map();
const pendingRunCurves = new Map();

function runCurveCacheKey(run) {
  return run.run_id + ':' + (run.rows_rev || '');
}

function hydrateRunCurves(run) {
  if (!run?.rows_deferred) return run;
  const cached = loadedRunCurves.get(runCurveCacheKey(run));
  if (!cached) return run;
  return {
    ...run,
    rows: cached.rows,
    rows_deferred: false,
    _rowsLoaded: true,
    branch_round: cached.branch_round ?? run.branch_round,
    branch_step: cached.branch_step ?? run.branch_step,
    row_count: cached.row_count ?? run.row_count,
  };
}

function requestRunCurves(runs) {
  if (typeof fetch !== 'function') return;
  const missing = runs.filter(r => {
    if (!r || !r.rows_deferred) return false;
    const key = runCurveCacheKey(r);
    return !loadedRunCurves.has(key) && !pendingRunCurves.has(key);
  });
  if (!missing.length) return;
  const note = typeof $ === 'function' ? $('section-note') : null;
  if (note && !note.textContent) note.textContent = '正在按需加载对比曲线…';
  for (const run of missing) {
    const rid = run.run_id;
    const key = runCurveCacheKey(run);
    const revQuery = run.rows_rev ? '&rev=' + encodeURIComponent(run.rows_rev) : '';
    const req = fetch('/api/run-curves?run=' + encodeURIComponent(rid) + revQuery, {cache: 'no-cache'})
      .then(res => { if (!res.ok) throw Error(res.status); return res.json(); })
      .then(data => {
        if (Array.isArray(data?.rows) && data.rows.length) {
          loadedRunCurves.set(key, data);
          if (monitorPayload) focusMonitor(monitorPayload);
        }
      })
      .catch(() => {})
      .finally(() => { pendingRunCurves.delete(key); });
    pendingRunCurves.set(key, req);
  }
}

function completedV2Games(rows) {
  if (!rows.length) return 0;
  const last = rows.at(-1);
  if (rows[0].rollout_round === 1 && Number.isSafeInteger(last?.['v2/completed_total']) && last['v2/completed_total'] >= 0) {
    return last['v2/completed_total'];
  }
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
  const main = trainingIdentity(hydrateRunCurves(base));
  const peers = comparisons.map(run => trainingIdentity(hydrateRunCurves(run)));
  updateChronology([main, ...peers]);
  const live = [main, ...peers.filter(run => run.monitor_kind === 'v2')];
  const picker = document.getElementById('monitor-run');
  const params = new URL(location.href).searchParams;
  const requested = params.get('compare') || params.get('run');
  const focus = live.find(run => run.run_id === requested || run.run_aliases?.includes(requested))
    || live.find(run => run.run_id === payload.default_monitor_run) || main;
  picker.parentElement.hidden = live.length < 2;
  const signature = JSON.stringify(live.map(run => [run.run_id, run.label, run.shortName, run.start, run.run_id===newestRunId]));
  if (picker.dataset.signature !== signature) {
    const byDate = [...live].sort((a,b)=>(b.start || b.archiveDate || '').localeCompare(a.start || a.archiveDate || ''));
    picker.replaceChildren(...byDate.map(run => {
      const label = compactRunName(run);
      const option = new Option((run.run_id===newestRunId?'最新 · ':'') + label, run.run_id);
      option.title = run.label;
      return option;
    }));
    picker.dataset.signature = signature;
  }
  picker.value = focus.run_id;
  picker.onchange = () => {
    const url = new URL(location.href);
    url.searchParams.set('run', picker.value);
    url.searchParams.delete('compare');
    history.replaceState(history.state, '', url);
    focusMonitor(monitorPayload);
  };
  let comparisonRuns = focus === main ? peers : [main, ...peers.filter(run => run !== focus)];
  if (focus.rows?.at(-1)?.['v2/stage2']) {
    const jointIronclad = /^autoresearch_ironclad_v\d+_pred91_cf$/.test(focus.run_id);
    const defaultPeer = focus.default_peer || (jointIronclad ? 'autoresearch_astra_v2_18m_b256' : null);
    comparisonRuns = comparisonRuns.map(run => ({...run, default_visible: Boolean(defaultPeer && run.run_id === defaultPeer)}));
    if (defaultPeer && !params.get('axis') && !window.__wsUserPickedAxis && $('axis')?.querySelector('option[value="steps"]')) {
      $('axis').value = 'steps';
    }
  }
  comparisonContext = {...focus, comparisons: comparisonRuns};
  renderSelectedRuns();
}

function renderSelectedRuns() {
  const ordered = orderedComparisonRuns(displayRuns());
  const selected = ordered.filter(isSelected);
  requestRunCurves(selected);
  const first = selected[0];
  state = first || {run_id:comparisonContext.run_id, label:'请选择要展示的训练', rows:[], ranks:[]};
  for (const id of ['cards','run','connection','machine-panel']) $(id).hidden = !first;
  $('window-trend').hidden = true;
  if (!state.rows.length) {
    for (const id of ['round','win','games','floor']) $(id).textContent = '—';
    for (const id of ['ongoing','winavg','seconds']) $(id).textContent = '';
  }
  render();
}

function renderV2Summary() {
  const trajectory = document.querySelector('header a[href^="/trajectories"]');
  if (trajectory && monitorPayload?.default_monitor_run) {
    trajectory.href = '/trajectories?run=' + encodeURIComponent(state.run_id);
    trajectory.hidden = !state.curveKey || state.inventory_available === false ||
      ![...$('monitor-run').options].some(option => option.value === state.run_id);
  }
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
  const anyEvalGames = latest && (latest['v2/eval_games'] || latest['v2/eval_search_games'] || latest['v2/eval_adaptive_games']);
  const milestoneOnly = latest && !Number.isFinite(latest.training_games) && Number.isFinite(anyEvalGames);
  $('source-note').textContent = milestoneOnly
    ? '本归档当前仅含工作日志核实的独立测点或冻结评测（按零搜索 / 带搜索 / 自适应各自独立口径记录），完整说明见下方「历史数据与统计说明」。'
    : '胜率和平均楼层按本轮全部结束局汇总，包含截断局。各幕通关率分别统计第一、二、三幕，心脏胜率统计击败心脏的对局。';
  $('win-label').textContent = '本轮心脏胜率';
  $('floor-label').textContent = '本轮平均楼层';
  $('win').textContent = fmt(latest?.training_win_rate, true);
  $('floor').textContent = fmt(latest?.['game/floor_mean']);
  const completed = completedV2Games(state.rows);
  $('games').textContent = completed === null ? '—' : completed.toLocaleString('zh-CN');
  gamesNote.textContent = completed === null ? '缺少完整历史' : '自第 1 轮起 · 含截断局';
  $('winavg').textContent = !latest ? '等待四机同轮回执'
    : (Number.isFinite(latest.training_wins) && Number.isFinite(latest.training_games))
      ? latest.training_wins + ' 胜 / ' + latest.training_games + ' 局'
      : Number.isFinite(latest.training_games)
        ? '本轮结束 ' + latest.training_games + ' 局'
        : Number.isFinite(latest['v2/eval_games'])
          ? '零搜索冻结评测 · 最近 ' + latest['v2/eval_games'] + ' 局'
          : Number.isFinite(latest['v2/eval_search_games'])
            ? '带搜索冻结评测 · 最近 ' + latest['v2/eval_search_games'] + ' 局'
            : Number.isFinite(latest['v2/eval_adaptive_games'])
              ? '自适应冻结评测 · 最近 ' + latest['v2/eval_adaptive_games'] + ' 局'
              : '本轮无逐轮训练汇总';
  $('seconds').textContent = (latest && Number.isFinite(latest.iteration_wall_sec))
    ? '整轮 ' + fmt(latest.iteration_wall_sec) + ' 秒 · 四机最慢值' : '—';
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
  if (latest?.['v2/stage2']) {
    const measured = state.rows.find(row => Number.isFinite(row['v2/mean_return']));
    const behavior = state.rows.find(row=>Number.isFinite(row['v2/card_opportunities']));
    const inventoryNote = state.inventory_available === false ? '当前数据源未接入卡组和遗物。' : '卡组和遗物按共同存档更新。';
    $('source-note').textContent = '训练通关率按本轮全部结束局汇总。耗时来自 rank 0，吞吐量分子是全体采样行（含战斗出口锚点）。' + inventoryNote +
      (measured ? '训练每局回报从第 ' + measured.rollout_round + ' 轮有记录。' : '当前训练日志缺少每局回报。') +
      (behavior ? '选牌、奖励领取和营火计数从第 ' + behavior.rollout_round + ' 轮起记录。'
                : '当前逐轮日志缺少选牌、奖励领取和营火计数。');
    $('seconds').textContent = (latest && Number.isFinite(latest.iteration_wall_sec))
      ? '采样与更新 ' + fmt(latest.iteration_wall_sec) + ' 秒' : '—';
    state.ranks.forEach((rank, i) => {
      const card = $('ranks').children[i];
      const status = rank.alive == null ? '通过训练日志同步' : rank.alive ? '运行中' : '已停止';
      if (rank.alive == null) card.classList.remove('bad');
      card.textContent = '进程 rank ' + rank.rank + ' · ' + status + ' · 已保存 ' + rank.saved_round + ' 轮';
      if (rank.device) {
        const d = rank.device;
        card.textContent += ' · GPU '+d.gpu+'  '+d.util_pct+'% · '+(d.used_mib/1024).toFixed(1)+' / '+(d.total_mib/1024).toFixed(1)+' GiB（轮询时）';
      }
    });
    if (state.ranks.length && state.ranks.every(rank => rank.alive == null))
      $('ongoing').textContent = '日志已记录至第 ' + latest.rollout_round + ' 轮';
    if (state.poll_error) $('connection').textContent = '训练日志读取失败 · ' + state.poll_error;
  }
}
