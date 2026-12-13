// Ordered comparison runs for the 8773 selector, legend and recent-round window.
let comparisonOrders;
try {
  comparisonOrders = new Map(Object.entries(JSON.parse(localStorage.getItem(selectionKey + '.order') || '{}')));
} catch { comparisonOrders = new Map(); }

function orderedComparisonRuns(runs) {
  const saved = comparisonOrders.get(comparisonContext.run_id);
  const priorities = new Map((Array.isArray(saved) ? saved : []).map((key, index) => [key, index]));
  return [...runs].reverse().sort((a, b) =>
    Number(isSelected(b)) - Number(isSelected(a)) ||
    (priorities.get(a.curveKey) ?? Infinity) - (priorities.get(b.curveKey) ?? Infinity) ||
    (isSelected(a) ? 0 : (b.start || b.archiveDate || '').localeCompare(a.start || a.archiveDate || '')));
}

function saveComparisonOrder(keys) {
  comparisonOrders.set(comparisonContext.run_id, keys);
  try { localStorage.setItem(selectionKey + '.order', JSON.stringify(Object.fromEntries(comparisonOrders))); } catch {}
}

function chartAxisMode() {
  const val = $('axis')?.value;
  return val === 'relative' || val === 'steps' ? val : 'absolute';
}

function chartXValue(run, row, mode = chartAxisMode()) {
  if (mode === 'steps') {
    if (finite(row?.global_timesteps)) return row.global_timesteps;
    const round = chartRound(run, row, false);
    const stepSize = finite(run?.iteration_steps) && run.iteration_steps > 0 ? run.iteration_steps : 0;
    if (!finite(round) || !stepSize) return NaN;
    if (finite(run?.branch_step) && finite(run?.branch_round) && round >= run.branch_round) {
      return run.branch_step + (round - run.branch_round) * stepSize;
    }
    return round * stepSize;
  }
  return chartRound(run, row, mode === 'relative');
}

function formatEnvSteps(value, span = 0) {
  if (!finite(value)) return '—';
  if (value === 0) return '0';
  const abs = Math.abs(value), step = Math.abs(span) / 4;
  let unit = 1, suffix = '';
  if (abs >= 1e9 || step >= 2.5e8) { unit = 1e9; suffix = 'B'; }
  else if (abs >= 1e6 || step >= 2.5e5) { unit = 1e6; suffix = 'M'; }
  else if (abs >= 1e3 || step >= 250) { unit = 1e3; suffix = 'k'; }
  else return String(Math.round(value));
  let digits;
  if (step > 0) {
    const ratio = step / unit;
    digits = ratio >= 10 ? 0 : Math.max(0, Math.min(4, Math.ceil(-Math.log10(ratio)) + (ratio < 0.25 ? 1 : 0)));
  } else {
    const scaled = abs / unit;
    digits = scaled >= 100 ? 0 : scaled >= 10 ? 1 : 2;
  }
  return Number((value / unit).toFixed(digits)) + suffix;
}

function binaryClosestIndex(arr, target, getX) {
  let lo = 0, hi = arr.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (getX(arr[mid]) < target) lo = mid + 1;
    else hi = mid;
  }
  if (lo > 0 && Math.abs(getX(arr[lo - 1]) - target) <= Math.abs(getX(arr[lo]) - target)) return lo - 1;
  return lo;
}

function decimatePlotRows(rows, xFn, key, maxPoints) {
  const n = rows.length;
  if (n <= maxPoints || maxPoints < 8) return rows;
  // Split into contiguous finite segments so missing-value gaps are never bridged.
  const segments = [];
  let seg = null;
  for (let i = 0; i < n; i++) {
    const r = rows[i];
    if (finite(r[key])) {
      if (!seg) { seg = []; segments.push(seg); }
      seg.push(r);
    } else if (seg) {
      segments.push([r]); // single non-finite gap sentinel
      seg = null;
    }
  }
  let validCount = 0;
  for (const s of segments) if (finite(s[0]?.[key])) validCount += s.length;
  if (validCount <= maxPoints) return rows;
  const out = [];
  for (const s of segments) {
    if (!finite(s[0]?.[key])) { out.push(s[0]); continue; }
    const m = s.length;
    const budget = Math.max(4, Math.round(maxPoints * m / validCount));
    if (m <= budget) { out.push(...s); continue; }
    const buckets = Math.max(2, Math.floor((budget - 2) / 2));
    out.push(s[0]);
    const inner = m - 2;
    for (let b = 0; b < buckets; b++) {
      const start = 1 + Math.floor(b * inner / buckets);
      const end = 1 + Math.floor((b + 1) * inner / buckets);
      if (start >= end) continue;
      let minI = start, maxI = start;
      let minV = s[start][key], maxV = minV;
      for (let i = start + 1; i < end; i++) {
        const v = s[i][key];
        if (v < minV) { minV = v; minI = i; }
        if (v > maxV) { maxV = v; maxI = i; }
      }
      if (minI === maxI) out.push(s[minI]);
      else if (minI < maxI) out.push(s[minI], s[maxI]);
      else out.push(s[maxI], s[minI]);
    }
    out.push(s[m - 1]);
  }
  return out;
}

function nearestRowAtX(run, targetX, span, bySteps, keys = null) {
  const rows = run?.rows;
  if (!rows?.length) return undefined;
  const hasFilter = Array.isArray(keys) && keys.length > 0;
  const pool = hasFilter
    ? rows.filter(r => keys.some(k => finite(r[k])))
    : rows;
  if (!pool.length) return undefined;
  // Check fast monotonic path (O(log N)) for sorted runs.
  const n = pool.length;
  const x0 = run.x(pool[0]), xLast = run.x(pool[n - 1]);
  if (finite(x0) && finite(xLast) && (n <= 2 || (x0 <= xLast && run.x(pool[n >> 1]) >= x0 && run.x(pool[n >> 1]) <= xLast))) {
    const idx = binaryClosestIndex(pool, targetX, r => run.x(r));
    const best = pool[idx];
    const bx = run.x(best);
    if (!bySteps) {
      if (bx === targetX) return best;
      return pool.find(r => run.x(r) === targetX);
    }
    const localGap = n > 1 && xLast > x0 ? (xLast - x0) / (n - 1) : 0;
    const tol = localGap > 0 ? localGap * 0.65 : Math.max(Math.abs(span) * 0.015, 1);
    return Math.abs(bx - targetX) <= tol && targetX >= x0 - tol && targetX <= xLast + tol ? best : undefined;
  }
  if (!bySteps) return pool.find(r => run.x(r) === targetX);
  let best = null, bestDist = Infinity;
  let minX = Infinity, maxX = -Infinity, lastX = null, gapSum = 0, gapCount = 0;
  for (const row of pool) {
    const rx = run.x(row);
    if (!finite(rx)) continue;
    if (rx < minX) minX = rx;
    if (rx > maxX) maxX = rx;
    if (lastX !== null && rx > lastX) { gapSum += rx - lastX; gapCount++; }
    lastX = rx;
    const dist = Math.abs(rx - targetX);
    if (dist < bestDist) { bestDist = dist; best = row; }
  }
  if (!best) return undefined;
  const localGap = gapCount ? gapSum / gapCount : 0;
  const tol = localGap > 0 ? localGap * 0.65 : Math.max(Math.abs(span) * 0.015, 1);
  return bestDist <= tol && targetX >= minX - tol && targetX <= maxX + tol ? best : undefined;
}

function comparisonWindow(reference, relativeOrMode, limit) {
  const rows = reference?.rows;
  if (!limit || !rows?.length) return null;
  if (relativeOrMode === 'steps') {
    const valid = rows.filter(r => finite(chartXValue(reference, r, 'steps')));
    if (!valid.length) return null;
    const first = valid.at(Math.max(0, valid.length - limit));
    const last = valid.at(-1);
    return [chartXValue(reference, first, 'steps'), chartXValue(reference, last, 'steps')];
  }
  const last = rows.at(-1);
  const relative = relativeOrMode === true || relativeOrMode === 'relative';
  const end = chartRound(reference, last, relative);
  return finite(end) ? [Math.max(relative ? 0 : 1, end - limit + 1), end] : null;
}

function renderSelector(runs) {
  const ordered = orderedComparisonRuns(runs);
  const selected = ordered.filter(isSelected);
  const signature = JSON.stringify(ordered.map(r => [r.curveKey, r.label, r.shortName, r.start, r.active, r.color, isSelected(r), r.run_id===newestRunId]));
  $('run-count').textContent = selected.length + ' / ' + runs.length + ' 已选';
  if (signature === optionSignature) return;
  optionSignature = signature;
  const box = $('run-options');
  const previous = box.contains(document.activeElement) ? document.activeElement : null;
  box.replaceChildren();
  checkboxes.clear();
  for (const [index, run] of ordered.entries()) {
    const row = document.createElement('div');
    row.className = 'ws-run-option';
    const label = document.createElement('label');
    const input = document.createElement('input');
    input.type = 'checkbox';
    input.checked = isSelected(run);
    input.style.accentColor = run.color;
    input.dataset.key = run.curveKey;
    input.onchange = () => {
      const keys = selected.map(r => r.curveKey).filter(k => k !== run.curveKey);
      if (input.checked) keys.push(run.curveKey);
      saveComparisonOrder(keys);
      selection.set(run.curveKey, input.checked);
      saveSelection();
      renderSelectedRuns();
    };
    const name = run.label || run.run_id;
    label.append(input, compactRunName(run) || name);
    label.title = name + (run.start ? ' · 开训 '+run.start.replace('T',' ')+'（北京时间）' :
      run.archiveDate ? ' · 档案日期 '+run.archiveDate : ' · 开训日期未记录');
    if (run.run_id === newestRunId) {
      const badge = document.createElement('small');
      badge.className = 'ws-newest'; badge.textContent = '最新';
      label.append(badge);
    }
    row.append(label);
    checkboxes.set(run.curveKey, input);
    if (input.checked) {
      const controls = document.createElement('div');
      controls.className = 'ws-run-controls';
      if (index === 0) {
        const marker = document.createElement('small');
        marker.textContent = '顶部概览 · 范围基准';
        controls.append(marker);
      }
      if (selected.length > 1) {
        for (const [offset, title, symbol] of [[-1, '上移', '↑'], [1, '下移', '↓']]) {
          const next = index + offset;
          const button = document.createElement('button');
          button.type = 'button';
          button.textContent = symbol;
          button.dataset.move = String(offset);
          button.dataset.key = run.curveKey;
          button.title = title + ' ' + name;
          button.setAttribute('aria-label', button.title);
          button.disabled = next < 0 || next >= selected.length;
          button.onclick = () => {
            const keys = selected.map(r => r.curveKey);
            [keys[index], keys[next]] = [keys[next], keys[index]];
            saveComparisonOrder(keys);
            renderSelectedRuns();
          };
          controls.append(button);
        }
      }
      row.append(controls);
    }
    box.append(row);
  }
  if (previous) {
    const match = [...box.querySelectorAll('[data-key]')].find(el =>
      el.dataset.key === previous.dataset.key && el.dataset.move === previous.dataset.move && !el.disabled);
    (match || checkboxes.get(previous.dataset.key))?.focus({preventScroll:true});
  }
}
