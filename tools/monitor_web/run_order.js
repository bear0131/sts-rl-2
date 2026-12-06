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

function comparisonWindow(reference, relative, limit) {
  const last = reference?.rows.at(-1);
  if (!limit || !last) return null;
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
