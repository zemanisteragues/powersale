'use strict';

const $ = (s) => document.querySelector(s);
const $$ = (s) => Array.from(document.querySelectorAll(s));
const esc = (v) =>
  String(v).replace(
    /[&<>"']/g,
    (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c],
  );
const paths = {
  overview: 'M4 4h6v7H4zM14 4h6v4h-6zM4 15h6v5H4zM14 12h6v8h-6z',
  spark: 'M10 3q1.5 8 9 9-7.5 1-9 9-1.5-8-9-9 7.5-1 9-9ZM19 2v6m-3-3h6m-2 11v4m-2-2h4',
  plus: 'M12 5v14M5 12h14',
  attach: 'm20 11-9 9a6 6 0 0 1-8-8l10-10a4 4 0 1 1 6 6L9 18a2 2 0 1 1-3-3l9-9',
  pulse: 'M2 12h5l3-9 4 18 3-9h5',
  history: 'M3 5v5h5M3 10a9 9 0 1 1 1.7 8M12 7v5l3 2',
  moon: 'M21 13A9 9 0 0 1 11 3a9 9 0 1 0 10 10Z',
  sun: 'M17 12a5 5 0 1 1-10 0 5 5 0 0 1 10 0M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M19 5l-1.5 1.5m-11 11L5 19',
  download: 'M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5',
  play: 'M6 4l13 8-13 8z',
  calendar: 'M5 5h14q2 0 2 2v12q0 2-2 2H5q-2 0-2-2V7q0-2 2-2M7 3v4m10-4v4M3 10h18',
  down: 'm6 9 6 6 6-6',
  right: 'm9 6 6 6-6 6',
  sort: 'M8 4v16m-4-12 4-4 4 4m4 12V4m-4 12 4 4 4-4',
  up: 'M12 20V4M5 11l7-7 7 7',
  desc: 'M12 4v16m-7-7 7 7 7-7',
  check: 'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M8 12l3 3 5-6',
  error: 'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M9 9l6 6m0-6-6 6',
  target: 'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0M12 12h.01',
  clock: 'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M12 7v5l3 2',
  speed: 'M3 18a10 10 0 1 1 18 0H3zM12 14l5-6M5 12h1m12 0h1M12 5v1',
  layers: 'm3 7 9-5 9 5-9 5zM3 12l9 5 9-5M3 17l9 5 9-5',
  box: 'M12 2l9 5v10l-9 5-9-5V7zM3 7l9 5 9-5m-9 5v10M7.5 4.5l9 5',
  code: 'm7 7-5 5 5 5m10-10 5 5-5 5M14 4l-4 16',
  filter:
    'M3 6h3m4 0h11M3 12h11m4 0h3M3 18h5m4 0h9M10 6a2 2 0 1 1-4 0 2 2 0 1 1 4 0m8 6a2 2 0 1 1-4 0 2 2 0 1 1 4 0m-6 6a2 2 0 1 1-4 0 2 2 0 1 1 4 0',
  search: 'M17.5 10.5a7 7 0 1 1-14 0 7 7 0 1 1 14 0M16 16l5 5',
  close: 'M6 6l12 12M6 18 18 6',
  copy: 'M9 9h11v12H9zM5 15H3V3h12v2',
  spinner: 'M12 3a9 9 0 1 1-9 9',
};
function icon(name, size = 17) {
  return `<svg class="ico i-${name}" aria-hidden="true" width="${size}" height="${size}" viewBox="0 0 24 24" fill="${name === 'play' ? 'currentColor' : 'none'}" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="${paths[name]}"/></svg>`;
}
$$('[data-icon]').forEach((el) => (el.innerHTML = icon(el.dataset.icon)));
function theme(dark) {
  document.documentElement.dataset.theme = dark ? 'dark' : 'light';
  $('#theme').innerHTML = icon(dark ? 'sun' : 'moon', 19);
  $('#theme').title = dark ? 'Light mode' : 'Dark mode';
  try {
    localStorage.setItem('powersale-theme', dark ? 'dark' : 'light');
  } catch {}
}
try {
  theme(localStorage.getItem('powersale-theme') === 'dark');
} catch {
  theme(false);
}
$('#theme').onclick = () => theme(document.documentElement.dataset.theme !== 'dark');

let data = JSON.parse($('#state').textContent);
if (data.live) $('nav a[href="#assistant"]').hidden = false;
else $('nav a[href="#assistant"]').remove();
let view,
  current,
  sortKey,
  direction,
  connectionLost = false;
const choices = {};
const panel = $('#panel');
const metric = (n) => Number(n).toLocaleString('en-US', { maximumFractionDigits: 2 });
const pct = (n, d) => metric((100 * n) / d) + '%';
const date = (time) =>
  new Date(time).toLocaleString('en-US', {
    month: 'short',
    day: 'numeric',
    year: 'numeric',
    hour: 'numeric',
    minute: '2-digit',
    second: '2-digit',
  });
const first = (task) => task.attempts[0].passed;
const passed = (task) => task.attempts.some((a) => a.passed);
const sum = (list) => list.reduce((a, b) => a + b, 0);
const tokens = (t) => sum(t.attempts.map((a) => a.tokens));
const status = (t) => (first(t) ? 'first' : passed(t) ? 'retry' : 'failed');
const statusLabels = { first: 'First pass', retry: 'Retry pass', failed: 'Failed' };
const suites = [
  { id: 'all', label: 'All', count: 30 },
  { id: 'extra', label: 'Extra', count: 20 },
  { id: 'core', label: 'Core', count: 10 },
];
const suiteOf = (run) => suites.find((s) => s.id === (run.suite || 'core')) || suites[2];
const suiteLabel = (run) => `${suiteOf(run).label} · ${run.tasks.length} tasks`;
const suiteOptions = suites
  .map((s) => `<option value="${s.id}">${s.label} · ${s.count} tasks</option>`)
  .join('');
function updatePicker(runs) {
  $('#date').innerHTML = runs
    .map((r) => {
      const prefix = r.kind === 'coding' ? suiteOf(r).label + ' · ' : '';
      return `<option value="${r.timestamp}" ${r.timestamp === current.timestamp ? 'selected' : ''}>${prefix}${date(r.timestamp)}</option>`;
    })
    .join('');
}
const key = (label, color) =>
  `<span class="key"><i class="swatch" style="background:var(--${color})"></i>${label}</span>`;
const pill = (ok) => `<span class="pill ${ok ? '' : 'fail'}">${ok ? 'Passed' : 'Failed'}</span>`;
const outcome = (a) =>
  a
    ? `<span class="state ${a.passed ? 'ok' : 'fail'}">${icon(a.passed ? 'check' : 'error', 16)}${a.passed ? 'Passed' : 'Failed'}</span>`
    : '<span class="note" aria-label="No retry">—</span>';
const stat = (label, value, caption, art, color = '', unit = '') =>
  `<div class="card stat"><div class="card-head">${label}<span class="stat-art ${color}">${icon(art, 19)}</span></div>
  <div class="val">${value}${unit ? `<small>${unit}</small>` : ''}</div><div class="note">${caption}</div></div>`;

function grid(ticks) {
  return ticks
    .map(
      (label, i) =>
        `<div class="gridline ${i === 0 ? 'base' : ''}" style="bottom:${(100 * i) / (ticks.length - 1)}%"><span>${label}</span></div>`,
    )
    .join('');
}
function tooltip(element, title, lines) {
  const tip = $('#tooltip');
  const show = () => {
    tip.innerHTML =
      `<b>${esc(title)}</b>` +
      lines.map(([k, v]) => `<div class="split"><span>${k}</span><b>${esc(v)}</b></div>`).join('');
    tip.hidden = false;
    const box = element.getBoundingClientRect();
    tip.style.left =
      Math.max(10, Math.min(innerWidth - tip.offsetWidth - 10, box.x + (box.width - tip.offsetWidth) / 2)) +
      'px';
    tip.style.top = Math.max(8, box.y - tip.offsetHeight + 2) + 'px';
  };
  element.onmouseenter = element.onfocus = show;
  element.onmouseleave = element.onblur = hideTip;
}
function hideTip() {
  $('#tooltip').hidden = true;
}
window.addEventListener('scroll', hideTip, { passive: true });

let chartSizer;
function barChart(tasks) {
  const max = Math.max(...tasks.map(tokens));
  const step = Math.max(10, Math.ceil(max / 40) * 10);
  const label = (
    t,
    i,
  ) => `<button class="plain column" data-task="${i}" style="min-width:${Math.max(60, t.name.length * 7 + 10)}px" aria-label="${esc(t.name)}, ${tokens(t)} tokens">
    ${t.attempts.map((a, j) => `<span class="bar ${j ? 'retry' : ''}" style="height:${(a.tokens * 25) / step}%"></span>`).join('')}
    <small class="axislabel">${esc(t.name)}</small></button>`;
  return `<section class="card chart token-chart"><div class="chart-head"><h2>Tokens by task</h2>
    <div class="keys">${key('First attempt', 'violet')}${key('Retry', 'lav')}
    <div id="bar-controls" hidden>
      <button id="bar-prev" type="button" aria-label="Previous tasks">${icon('right', 14)}</button>
      <button id="bar-next" type="button" aria-label="Next tasks">${icon('right', 14)}</button>
    </div></div></div>
    <div class="plot">${grid([0, step, 2 * step, 3 * step, 4 * step])}
      <div id="bar-window" role="group" aria-label="Task token counts"><div class="bars">${tasks.map(label).join('')}</div></div>
    </div></section>`;
}
function setupBarScrolling() {
  const area = $('#bar-window');
  const previous = $('#bar-prev'),
    next = $('#bar-next');
  function update() {
    const max = area.scrollWidth - area.clientWidth;
    $('#bar-controls').hidden = max <= 1;
    previous.disabled = area.scrollLeft <= 1;
    next.disabled = area.scrollLeft >= max - 1;
  }
  previous.onclick = () => area.scrollBy(-area.clientWidth * 0.8, 0);
  next.onclick = () => area.scrollBy(area.clientWidth * 0.8, 0);
  area.onscroll = () => {
    hideTip();
    update();
  };
  chartSizer = new ResizeObserver(update);
  chartSizer.observe(area);
  update();
}
function ringChart(tasks) {
  const segments = [
    ['first', 'mint'],
    ['retry', 'violet'],
    ['failed', 'red'],
  ];
  let at = 0,
    arcs = '',
    legends = '';
  for (const [id, color] of segments) {
    const count = tasks.filter((t) => status(t) === id).length;
    const size = (100 * count) / tasks.length;
    const visible = size === 100 ? 100 : Math.max(size - 0.8, 0);
    if (count)
      arcs += `<circle cx="50" cy="50" r="41" pathLength="100" stroke="var(--${color})" stroke-dasharray="${visible} ${100 - visible}" stroke-dashoffset="${-at}" data-outcome="${id}"><title>${statusLabels[id]} · ${count}</title></circle>`;
    at += size;
    legends += `<li><button type="button" class="plain" data-outcome="${id}">${key(statusLabels[id], color)}</button><b>${count}</b></li>`;
  }
  return `<section class="card chart"><div class="chart-head"><h2>Task outcomes</h2></div>
    <div class="ring-group"><div class="ring"><svg viewBox="0 0 100 100" aria-hidden="true">${arcs}</svg>
      <div class="center"><b>${tasks.length}</b>Total tasks</div></div><ul class="legend">${legends}</ul></div></section>`;
}

const columns = [
  ['Task', 'name', (t) => t.name],
  ['Checks', 'checks', (t) => t.checks],
  ['First attempt', 'first', (t) => +first(t)],
  ['Retry', 'retry', (t) => (t.attempts[1] ? +t.attempts[1].passed : -1)],
  ['Tokens', 'tokens', tokens],
  ['Result', 'result', (t) => +passed(t)],
];
function groupScores(tasks) {
  const groups = ['Core', 'Algorithms', 'Practical']
    .map((name) => [name, tasks.filter((t) => data.groups[name].includes(t.name))])
    .filter(([, group]) => group.length);
  if (groups.length < 2) return '';
  return `<div id="group-scores" role="group" aria-label="Filter results by task group">
    ${[['All', tasks], ...groups]
      .map(
        ([name, group]) =>
          `<button type="button" class="plain" data-group="${name}" aria-pressed="${name === 'All'}">${name} <b>${group.filter(passed).length}/${group.length}</b></button>`,
      )
      .join('')}
    </div>`;
}
function selectGroup(group) {
  for (const button of $$('[data-group]'))
    button.setAttribute('aria-pressed', button.dataset.group === group);
}
function renderRows() {
  const text = $('#search').value.trim().toLowerCase();
  const filter = $('#filter').value;
  const group = data.groups[$('[data-group][aria-pressed="true"]')?.dataset.group];
  const tasks = current.tasks
    .map((t, i) => ({ t, i }))
    .filter(
      ({ t }) =>
        (!group || group.includes(t.name)) &&
        t.name.toLowerCase().includes(text) &&
        (!filter || filter === status(t) || (filter === 'passed' && passed(t))),
    );
  if (sortKey) {
    const val = columns.find((c) => c[1] === sortKey)[2];
    tasks.sort((a, b) => direction * (val(a.t) > val(b.t) ? 1 : val(a.t) < val(b.t) ? -1 : 0));
  }
  $('#number').textContent = tasks.length;
  $('#taskTable').innerHTML = `<thead><tr>${columns
    .map(
      ([name, k]) =>
        `<th aria-sort="${k === sortKey ? (direction === 1 ? 'ascending' : 'descending') : 'none'}"><button class="plain" data-sort="${k}">${name}${icon(k === sortKey ? (direction === 1 ? 'up' : 'desc') : 'sort', 13)}</button></th>`,
    )
    .join('')}<th></th></tr></thead>
    <tbody>${
      tasks
        .map(
          ({ t, i }) => `<tr class="row" data-task="${i}">
    <td><button class="plain rowname mono">${icon('code', 16)}${esc(t.name)}</button></td>
    <td>${t.checks}</td><td>${outcome(t.attempts[0])}</td><td>${outcome(t.attempts[1])}</td>
    <td>${metric(tokens(t))}</td><td>${pill(passed(t))}</td><td class="chev">${icon('right')}</td></tr>`,
        )
        .join('') ||
      '<tr><td colspan="7" class="empty">No matching tasks. <button class="plain" id="clear">Clear filters</button></td></tr>'
    }</tbody>`;
}
function coding(run) {
  const tasks = run.tasks,
    n = tasks.filter(passed).length,
    total = tasks.length;
  const retries = tasks.filter((t) => t.attempts.length > 1).length;
  const answers = sum(tasks.map((t) => t.attempts.length));
  $('#content').innerHTML = `<section class="stats">
    ${stat('Pass rate', pct(n, total), `${n} of ${total} tasks passed`, 'target', 'green')}
    ${stat('Throughput', run.tps == null ? '—' : run.tps.toFixed(2), 'After the first token', 'speed', '', 'tok/s')}
    ${stat('Output tokens', metric(sum(tasks.map(tokens))), `Across ${answers} responses`, 'layers', 'blue')}
    ${stat('Duration', run.seconds.toFixed(2), 'Excludes model loading', 'clock', 'orange', 's')}
    </section><div class="charts">${barChart(tasks)}${ringChart(tasks)}</div>
    <section class="card results">
      <div class="table-head"><h2>Task results <span id="number" class="count"></span></h2>
        <div class="filters">
          <label class="search">${icon('search', 16)}<input id="search" type="search" aria-label="Search tasks" placeholder="Search tasks…"></label>
          <label class="select"><span>${icon('filter', 15)}</span><select id="filter" aria-label="Filter by outcome">
            <option value="">All tasks</option><option value="passed">Passed</option>
            <option value="first">First pass</option><option value="retry">Retry pass</option><option value="failed">Failed</option>
          </select><span>${icon('down', 15)}</span></label>
        </div>
      </div>
      ${groupScores(tasks)}
      <div class="table-scroll"><table id="taskTable" aria-label="Coding task results"></table></div>
    </section>
    <div class="note foot">Rust const fn checks · ${sum(tasks.map((t) => t.checks))} assertions · ${retries} ${retries === 1 ? 'retry' : 'retries'} · Greedy decoding</div>`;
  $('#search').oninput = $('#filter').onchange = renderRows;
  renderRows();
  setupBarScrolling();
  $$('.column').forEach((el, i) => {
    const t = tasks[i];
    tooltip(el, t.name, [
      ['First attempt', t.attempts[0].tokens],
      ['Retry', t.attempts[1]?.tokens ?? '—'],
      ['Total tokens', tokens(t)],
    ]);
  });
}

function training(run) {
  const display = (n) => (n == null ? '—' : n.toLocaleString('en-US', { maximumSignificantDigits: 5 }));
  const v = run.loss.at(-1).validation;
  const metrics = [
    ['train', 'violet'],
    ['validation', 'mint'],
  ];
  // A logarithmic y axis keeps late checkpoints legible after a steep initial fall.
  const valid = run.loss.flatMap((x) => [x.train, x.validation]).filter((x) => x > 0);
  const low = valid.length ? Math.floor(Math.log10(Math.min(...valid))) : -1;
  const high = Math.max(low + 1, ...valid.map((x) => Math.ceil(Math.log10(x))));
  const axisStep = Math.ceil((high - low) / 6);
  const count = Math.ceil((high - low) / axisStep);
  const ticks = Array.from({ length: count + 1 }, (_, i) => display(10 ** (low + i * axisStep)));
  const x = (p) => (100 * p.step) / (run.steps || 1),
    y = (v) => (100 * (Math.log10(v) - low)) / (count * axisStep);
  let lines = '',
    points = '';
  metrics.forEach(([field, color]) => {
    const records = run.loss.filter((p) => p[field] > 0);
    lines += `<polyline fill="none" stroke="var(--${color})" stroke-width="2.5" stroke-linejoin="round" vector-effect="non-scaling-stroke" points="${records.map((p) => x(p) + ',' + (100 - y(p[field]))).join(' ')}"/>`;
    points += records
      .map(
        (p) =>
          `<span tabindex="0" class="marker" data-step="${p.step}" aria-label="Step ${p.step}, ${field} loss ${display(p[field])}" style="left:${x(p)}%;bottom:${y(p[field])}%;background:var(--${color})"></span>`,
      )
      .join('');
  });
  const config = [
    ['Layers', run.layers],
    ['Width', run.width],
    ['Heads', run.heads],
    ['Context', run.context + ' bytes'],
    ['Learning rate', run.lr],
    ['Batch size', run.batch],
    ['Seed', run.seed],
    ['Optimizer', 'AdamW'],
  ];
  $('#content').innerHTML = `<section class="stats">
    ${stat('Exact match', pct(run.correct, run.validation), `${run.correct} of ${run.validation} held-out examples`, 'target', 'green')}
    ${stat('Validation loss', display(v), 'Final checkpoint · nats', 'pulse')}
    ${stat('Parameters', metric(run.parameters), `${metric(run.training)} training examples`, 'layers', 'blue')}
    ${stat('Training time', run.seconds.toFixed(2), `${metric(run.steps)} optimizer steps`, 'clock', 'orange', 's')}
    </section><div class="charts training-grid">
    <section class="card chart"><div class="chart-head"><h2>Loss by step</h2><div class="keys">${key('Training', 'violet')}${key('Validation', 'mint')}</div></div>
    <div class="plot loss-chart">${grid(ticks)}<svg viewBox="0 0 100 100" preserveAspectRatio="none" width="100%" height="100%" aria-hidden="true">${lines}</svg>
    ${points}${run.loss.map((p) => `<span class="axislabel" style="left:${x(p)}%">${metric(p.step)}</span>`).join('')}</div>
    <p class="note">Loss in nats on a logarithmic scale. Only positive values are plotted.</p></section>
    <section class="card chart"><h2>Training configuration</h2><dl class="config">${config.map(([name, value]) => `<div><dt>${name}</dt><dd>${esc(value ?? '—')}</dd></div>`).join('')}</dl></section></div>
    <section class="card samples"><div class="split"><h2>Sample completions</h2></div>
    <div class="snippets">${run.examples.map((e) => `<pre><span>${esc(e.prompt.trimEnd())}</span>\n<code>${esc(e.answer.trimEnd())}</code></pre>`).join('')}</div></section>
    <section class="card results"><div class="table-head"><h2>Checkpoints</h2></div><div class="table-scroll"><table><thead><tr><th>Step</th><th>Training loss</th><th>Validation loss</th><th>Elapsed time</th></tr></thead>
    <tbody>${run.loss.map((p) => `<tr><td>${metric(p.step)}</td><td>${display(p.train)}</td><td>${display(p.validation)}</td><td>${p.seconds == null ? '—' : Number(p.seconds).toFixed(2) + ' s'}</td></tr>`).join('')}</tbody></table></div></section>
    <p class="note foot">The demo measures three Rust expression templates across held-out identifier pairs. The coding benchmark uses a separate pretrained model.</p>`;
  $$('.marker').forEach((el) => {
    const p = run.loss.find((x) => x.step === Number(el.dataset.step));
    tooltip(el, 'Step ' + p.step, [
      ['Training', display(p.train)],
      ['Validation', display(p.validation)],
    ]);
  });
}

function historyView() {
  $('#content').innerHTML =
    `<section class="card results history"><div class="table-head"><h2>All runs <span class="count">${data.runs.length}</span></h2>
      <label class="select"><select id="kind" aria-label="Filter runs"><option value="">All types</option><option value="coding">Rust coding</option>${suiteOptions}<option value="demo">Training</option></select><span>${icon('down')}</span></label></div>
      <div class="table-scroll"><table><thead><tr><th>Completed</th><th>Run type</th><th>Model</th><th>Score</th><th>Throughput</th><th>Duration</th><th></th></tr></thead>
      <tbody>${data.runs
        .map((run, i) => {
          const code = run.kind === 'coding';
          const score = code
            ? pct(run.tasks.filter(passed).length, run.tasks.length)
            : pct(run.correct, run.validation);
          return `<tr data-record="${i}" data-type="${run.kind}" data-suite="${code ? suiteOf(run).id : ''}" class="row">
          <td><button class="plain rowname">${date(run.timestamp)}</button></td>
          <td>${key(code ? 'Rust · ' + suiteLabel(run) : 'Training', code ? 'violet' : 'mint')}</td><td>${esc(run.model)}</td>
          <td>${score} ${code ? 'passed' : 'exact'}</td>
          <td>${run.tps != null ? run.tps.toFixed(2) + ' tok/s' : '—'}</td><td>${run.seconds.toFixed(2)} s</td>
          <td class="chev">${icon('right')}</td></tr>`;
        })
        .join('')}</tbody></table></div></section>`;
  $('#kind').onchange = (e) => {
    const filter = e.target.value;
    const rows = $$('[data-record]');
    for (const row of rows) row.hidden = !!filter && ![row.dataset.type, row.dataset.suite].includes(filter);
    $('.history .count').textContent = rows.filter((row) => !row.hidden).length;
    $('#no-runs').hidden = rows.some((row) => !row.hidden);
  };
  $('.history').insertAdjacentHTML(
    'beforeend',
    '<p class="empty note" id="no-runs" hidden>No runs match this filter.</p>',
  );
}

function render() {
  chartSizer?.disconnect();
  hideTip();
  sortKey = null;
  view = $$('nav a').some((a) => a.hash === location.hash) ? location.hash.slice(1) : 'coding';
  const assistant = view === 'assistant';
  const title = {
    coding: 'Benchmark overview',
    assistant: 'Coding assistant',
    demo: 'Training overview',
    history: 'Run history',
  }[view];
  $('#heading').textContent = title;
  document.title = title + ' · PowerSale';
  $('main').classList.toggle('chat-view', assistant);
  $('#chat').hidden = $('#chat-new').hidden = !assistant;
  $('#content').hidden = $('#export').hidden = assistant;
  $$('nav a').forEach((a) => {
    if (a.hash === '#' + view) a.setAttribute('aria-current', 'page');
    else a.removeAttribute('aria-current');
  });
  const runs = data.runs.filter((r) => r.kind === view);
  current = runs.find((r) => r.timestamp === choices[view]) || runs[0];
  $('#pick').hidden = !current;
  updatePicker(runs);
  $('#meta').innerHTML = assistant
    ? `<span>${icon('box', 15)}Qwen2.5-1.5B-Instruct</span><i></i><span id="chat-context"></span>`
    : current
      ? `<span>${icon('box', 15)}${esc(current.model)}</span><i></i><span>${icon('code', 15)}${view === 'demo' ? 'Rust expressions' : 'Rust · ' + suiteLabel(current)}</span>${view === 'coding' ? '<span class="chip">Q4_K_M</span>' : ''}`
      : 'Open a completed run to inspect its results.';
  updateStatus();
  if (assistant) {
    chat.resize();
    return;
  }
  if (view === 'coding') coding(current);
  else if (view === 'demo') training(current);
  else historyView();
}
$('#date').onchange = (e) => {
  choices[view] = Number(e.target.value);
  render();
};
window.addEventListener('hashchange', () => {
  panel.close();
  render();
  window.scrollTo(0, 0);
});

function showPanel(title, body, drawer = false) {
  hideTip();
  panel.className = drawer ? 'drawer' : '';
  panel.innerHTML = `<div class="dialog-head"><h2 id="dialog-title">${esc(title)}</h2><button type="button" class="square plain" aria-label="Close" id="close">${icon('close', 20)}</button></div>${body}`;
  $('#close').onclick = () => panel.close();
  if (!panel.open) panel.showModal();
}
panel.addEventListener('click', (e) => {
  if (e.target !== panel) return;
  const r = panel.getBoundingClientRect();
  if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) panel.close();
});
function inspect(index, which) {
  const t = current.tasks[index];
  const chosen = which ?? t.attempts.length - 1;
  const a = t.attempts[chosen];
  // Model responses may include an explanation before or after the Rust block.
  const fenced = a.code.match(/```(?:rust|rs)?[ \t]*\r?\n([\s\S]*?)(?:```|$)/i);
  const code = (fenced?.[1] ?? a.code).trimEnd();
  const debug = data.live && !a.passed;
  const showPrompt = typeof a.prompt === 'string' && a.prompt.trim();
  const duration = Number.isFinite(a.firstToken) ? ` · ${a.firstToken.toFixed(2)} s to first token` : '';
  showPanel(
    t.name,
    `<p>${esc(t.requirement)}</p><code class="signature">${esc(t.signature)}</code>
    <div class="tabbar">${t.attempts.map((_, j) => `<button class="plain" data-attempt="${j}" aria-pressed="${j === chosen}">${j ? 'Retry' : 'First attempt'}</button>`).join('')}</div>
    <div class="split verdict">${pill(a.passed)}<span class="note">${a.tokens} tokens${duration}</span></div>
    ${a.error ? `<pre class="diagnostic">${esc(a.error)}</pre>` : ''}
    ${debug ? `<button type="button" id="debug-assistant">${icon('spark')}Debug in assistant</button>` : ''}
    <div class="snippet"><div class="split"><span>Generated Rust</span><button class="plain" id="copy">${icon('copy', 15)} Copy</button></div><pre><code>${esc(code)}</code></pre></div>
    <details><summary>Verification checks (${t.checks})</summary>
      <p class="note">The task must pass every compile-time assertion in the supported Rust subset.</p>
      <ul>${Array.isArray(t.assertions) ? t.assertions.map((s) => `<li><code>${esc(s)}</code></li>`).join('') : ''}</ul>
    </details>
    ${
      showPrompt
        ? `<button type="button" class="plain" id="show-prompt" aria-expanded="false" aria-controls="attempt-prompt">${icon('right', 14)}Benchmark prompt</button>
      <pre id="attempt-prompt" hidden>${esc(a.prompt)}</pre>`
        : ''
    }`,
    true,
  );
  if (showPrompt) {
    $('#show-prompt').onclick = (event) => {
      const prompt = $('#attempt-prompt');
      prompt.hidden = !prompt.hidden;
      event.currentTarget.setAttribute('aria-expanded', String(!prompt.hidden));
    };
  }
  if (debug) {
    $('#debug-assistant').onclick = () => {
      const draft = [
        'Explain why this Rust solution failed and correct it. Keep the exact signature.',
        t.requirement,
        t.signature,
        '',
        '```rust',
        code,
        '```',
        '',
        'Verification error',
        a.error || 'The verifier returned no diagnostic.',
      ].join('\n');
      panel.close();
      chat.prefill(draft);
      location.hash = 'assistant';
    };
  }
  $$('[data-attempt]').forEach(
    (btn) =>
      (btn.onclick = () => {
        inspect(index, Number(btn.dataset.attempt));
        $('#panel [aria-pressed="true"]').focus();
      }),
  );
  $('#copy').onclick = async () => {
    try {
      await navigator.clipboard.writeText(code);
      $('#copy').textContent = 'Copied';
    } catch {
      const selection = getSelection();
      selection.selectAllChildren($('#panel .snippet code'));
      $('#copy').textContent = 'Selected';
    }
  };
}
$('#content').onclick = (e) => {
  const el = e.target.closest('[data-task],[data-outcome],[data-sort],[data-record],[data-group],#clear');
  if (!el) return;
  if (el.hasAttribute('data-task')) inspect(+el.dataset.task);
  else if (el.hasAttribute('data-record')) {
    const run = data.runs[el.dataset.record];
    choices[run.kind] = run.timestamp;
    location.hash = run.kind;
  } else if (el.dataset.group) {
    selectGroup(el.dataset.group);
    renderRows();
  } else if (el.dataset.sort) {
    direction = sortKey === el.dataset.sort ? -direction : 1;
    sortKey = el.dataset.sort;
    renderRows();
    $(`[data-sort="${sortKey}"]`).focus({ preventScroll: true });
  } else {
    selectGroup('All');
    $('#filter').value = el.dataset.outcome || '';
    $('#search').value = '';
    renderRows();
    $('.results').scrollIntoView({ block: 'nearest' });
  }
};

$('#export').onclick = () => {
  const records = current || data.runs;
  const link = document.createElement('a');
  const url = URL.createObjectURL(
    new Blob([JSON.stringify(records, null, 2) + '\n'], { type: 'application/json' }),
  );
  link.href = url;
  link.download = `powersale-${view}-${current?.timestamp ?? Date.now()}.json`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
};
$('#export').title = 'Export JSON';

function updateStatus() {
  const label = $('#connection');
  const offline = connectionLost || !data.live;
  label.textContent = connectionLost ? 'Disconnected' : data.live ? 'Local CPU' : 'Snapshot';
  label.classList.toggle('off', offline);
  const action = $('#run');
  action.disabled = data.running || connectionLost || chat.pending;
  action.hidden = view === 'demo' || view === 'assistant';
  action.innerHTML = data.running
    ? icon('spinner') + 'Running…'
    : data.live
      ? icon('play', 16) + 'Run benchmark'
      : icon('code') + 'Run locally';
  const message =
    view === 'assistant'
      ? connectionLost
        ? 'Connection lost. Reconnecting to the local assistant…'
        : data.running
          ? 'A benchmark is running. You can send a message when it finishes.'
          : ''
      : connectionLost
        ? 'Connection lost. Showing the last available results and reconnecting.'
        : data.running
          ? 'Benchmark in progress. Results will appear here when the run finishes.'
          : data.error;
  $('#notice').textContent = message || '';
  $('#notice').hidden = !message;
  $('#notice').classList.toggle('error', connectionLost || !!data.error);
  chat.update();
}
let timer,
  requestId = 0;
function pollLater() {
  clearTimeout(timer);
  if (data.live) timer = setTimeout(refresh, data.running ? 1400 : 10000);
}
async function refresh() {
  const id = ++requestId;
  try {
    const res = await fetch('/api/data', { cache: 'no-store' });
    if (!res.ok) throw Error('No data');
    const next = await res.json();
    if (id !== requestId) return;
    const changed =
      next.runs.length !== data.runs.length || next.runs[0].timestamp !== data.runs[0].timestamp;
    const done = data.running && !next.running && !next.error;
    connectionLost = false;
    data = next;
    if (done) {
      delete choices.coding;
      if (view === 'coding' && !panel.open) render();
      notify('Benchmark complete. Results saved to run history.');
    }
    if (changed && !panel.open && view === 'history') render();
    if (changed && current) {
      const runs = data.runs.filter((r) => r.kind === view);
      updatePicker(runs);
      if (!done && !panel.open && runs[0].timestamp !== current.timestamp && !choices[view]) render();
    }
  } catch {
    if (id === requestId) connectionLost = true;
  }
  if (id === requestId) {
    updateStatus();
    pollLater();
  }
}
let toastTimer;
function notify(text) {
  clearTimeout(toastTimer);
  $('#toast').textContent = text;
  $('#toast').hidden = false;
  toastTimer = setTimeout(() => ($('#toast').hidden = true), 4800);
}
$('#run').onclick = () => {
  if (!data.live) {
    showPanel(
      'Run locally',
      `<p>This file is a snapshot. From the PowerSale project directory, start the dashboard to run new benchmarks.</p>
      <pre class="command">cargo run --release -- dashboard</pre><p>Then open <a href="http://127.0.0.1:7878/">127.0.0.1:7878</a> in your browser.</p>`,
    );
    return;
  }
  showPanel(
    'Run benchmark',
    `<p>Test Qwen2.5-1.5B-Instruct on Rust coding tasks using the local CPU.</p>
    <form id="options">
    <div class="suite-picker">
      <label for="suite">Benchmark suite</label>
      <div class="select"><select id="suite" name="suite">${suiteOptions}</select><span>${icon('down')}</span></div>
    </div>
    <label><input type="radio" name="attempts" value="1"><span><b>One attempt</b><small>Generate one answer for each task.</small></span></label>
    <label><input type="radio" name="attempts" value="2" checked><span><b>Retry failed tasks</b><small>Give each failed task a second prompt.</small></span></label>
    <div class="actions"><button id="cancel" type="button">Cancel</button><button class="primary" type="submit">${icon('play', 15)}Start run</button></div></form>`,
  );
  $('#cancel').onclick = () => panel.close();
  $('#options').onsubmit = async (e) => {
    e.preventDefault();
    const options = new FormData(e.target);
    const attempts = options.get('attempts');
    const suite = options.get('suite');
    panel.close();
    clearTimeout(timer);
    requestId++;
    data.running = true;
    data.error = null;
    updateStatus();
    try {
      const response = await fetch(`/api/run/${suite}/${attempts}`, {
        method: 'POST',
        headers: { 'X-PowerSale': '1' },
      });
      const result = await response.json();
      if (!response.ok) throw Error(result.error);
      if (view === 'history') location.hash = 'coding';
    } catch (error) {
      data.running = false;
      data.error = error.message;
      updateStatus();
    }
    pollLater();
  };
};
// Only formatting markers are interpreted. Source text, including generated HTML,
// is always rendered as text and cannot create elements or event handlers.
function chatHTML(text) {
  return text
    .replace(/\r\n/g, '\n')
    .split('```')
    .map((piece, i) => {
      if (i % 2 === 0) {
        const prose = esc(piece.trim())
          .replace(/`([^`\n]+)`/g, '<code>$1</code>')
          .replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>');
        return prose ? `<div class="chat-text">${prose}</div>` : '';
      }
      const language = piece.match(/^([\w#+.-]{0,25})[ \t]*\n/);
      const code = piece.slice(language?.[0].length || 0).replace(/\n$/, '');
      const label = language?.[1] || 'Code';
      return `<div class="snippet">
      <div class="split"><span>${esc(label)}</span>
        <button class="plain chat-copy" type="button">${icon('copy', 15)} Copy</button>
      </div><pre><code>${esc(code)}</code></pre></div>`;
    })
    .join('');
}

// Newlines and multibyte characters can cross network chunk boundaries.
async function readChat(response, onEvent) {
  if (!response.ok) {
    const message = (await response.json().catch(() => null))?.error;
    throw Error(
      message ||
        (response.status === 409 ? 'The model is busy. Try again shortly.' : 'Assistant request failed.'),
    );
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  while (true) {
    const { value, done } = await reader.read();
    buffer += decoder.decode(value, { stream: !done });
    const lines = buffer.split('\n');
    buffer = done ? '' : lines.pop();
    for (const line of lines) {
      if (!line.trim()) continue;
      const event = JSON.parse(line);
      if (event.error) throw Error(event.error);
      if (event.done) return event;
      onEvent(event);
    }
    if (done) throw Error('The response was interrupted. Your question is ready to retry.');
  }
}

function createChat() {
  const log = $('#chat-messages');
  const scroll = $('#chat-scroll');
  const form = $('#chat-form');
  const input = $('#chat-input');
  const file = $('#chat-file');
  const send = $('#chat-send');
  const messages = [];
  let attachment = null,
    pending = false,
    reading = false;
  const bytes = (text) => new TextEncoder().encode(text).length;

  function update() {
    const context = $('#chat-context');
    if (context) {
      context.textContent = data.workspace ? 'Project context on' : 'Project context off';
      context.title = data.workspace
        ? 'Relevant Rust source lines from the local project can be included.'
        : 'Paste code or attach a Rust file to provide context.';
    }
    $('#chat-new').disabled = $('#chat-remove').disabled = pending || reading;
    $('#chat-attach').disabled = pending || reading || !!attachment;
    $('#chat-attachment').hidden = !attachment;
    $('#chat-filename').textContent = attachment?.name || '';
    input.readOnly = pending;
    send.disabled = pending || reading || !input.value.trim() || connectionLost || data.running;
    $('#chat-start').hidden = pending || messages.length > 0;
  }

  function resize() {
    input.style.height = 'auto';
    input.style.height = input.scrollHeight + 'px';
  }

  function error(message = '') {
    $('#chat-error').textContent = message;
    $('#chat-error').hidden = !message;
  }

  input.oninput = () => {
    error();
    resize();
    update();
  };
  input.onkeydown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      if (!send.disabled) form.requestSubmit();
    }
  };
  $('#chat-new').onclick = () => {
    messages.length = 0;
    log.replaceChildren();
    input.value = '';
    attachment = null;
    input.oninput();
    input.focus();
  };
  $$('.chat-starters button').forEach((button) => {
    button.onclick = () => {
      input.value = button.dataset.prompt;
      input.oninput();
      input.focus();
    };
  });
  $('#chat-attach').onclick = () => file.click();
  $('#chat-remove').onclick = () => {
    attachment = null;
    error();
    update();
    input.focus();
  };
  file.onchange = async () => {
    const source = file.files[0];
    file.value = '';
    if (!source || reading || pending) return;
    error();
    if (!/\.rs$/i.test(source.name) || !source.size || source.size > 32768)
      return error('Choose a nonempty .rs file up to 32 KiB.');
    reading = true;
    update();
    try {
      const content = new TextDecoder('utf-8', { fatal: true }).decode(await source.arrayBuffer());
      if (/[\x00-\x08\x0b\x0c\x0e-\x1f]/.test(content)) throw Error();
      attachment = { name: source.name, content };
    } catch {
      error('The file must contain UTF-8 source text.');
    } finally {
      reading = false;
      update();
    }
  };
  log.onclick = async (event) => {
    const button = event.target.closest('.chat-copy');
    if (!button) return;
    const code = button.closest('.snippet').querySelector('code');
    try {
      await navigator.clipboard.writeText(code.textContent);
      notify('Code copied');
    } catch {
      getSelection().selectAllChildren(code);
      notify('Code selected. Use your keyboard to copy it.');
    }
  };

  form.onsubmit = async (event) => {
    event.preventDefault();
    if (send.disabled || !data.live) return;
    if (!['127.0.0.1', 'localhost'].includes(location.hostname))
      return error('Open the assistant on localhost to send messages.');
    error();
    const draft = input.value;
    const source = attachment;
    const content = source
      ? [draft.trim(), '', 'File ' + source.name, '```rust', source.content, '```'].join('\n')
      : draft.trim();
    const user = { role: 'user', content };
    const body = JSON.stringify({ messages: [...messages, user] });
    if (bytes(content) > 48 * 1024) return error('Shorten your message and attachment to 48 KiB or less.');
    if (messages.length >= 64 || bytes(body) > 256 * 1024)
      return error('This conversation has reached its limit. Start a new chat to continue.');
    pending = true;
    attachment = null;
    input.value = '';
    resize();
    updateStatus();
    const turn = document.createElement('article');
    turn.className = 'chat-turn';
    turn.innerHTML = `<div class="chat-user">${esc(draft.trim())}${source ? `<div class="chat-source-file">${icon('attach', 14)}${esc(source.name)}</div>` : ''}</div>
      <div class="chat-answer" aria-busy="true">
        <div class="chat-identity"><span class="chat-mark">${icon('spark', 17)}</span>Qwen2.5
          <span class="note chat-progress">${icon('spinner', 14)} Preparing response…</span>
        </div>
        <div class="chat-reply"></div>
        <div class="chat-sources" hidden></div>
      </div>`;
    log.append(turn);
    const reply = turn.querySelector('.chat-reply');
    const progress = turn.querySelector('.chat-progress');
    const citations = turn.querySelector('.chat-sources');
    scroll.scrollTop = scroll.scrollHeight;
    let answer = '';
    try {
      const response = await fetch('/api/chat', {
        method: 'POST',
        mode: 'same-origin',
        redirect: 'error',
        headers: { 'Content-Type': 'application/json', 'X-PowerSale': '1' },
        body,
      });
      const result = await readChat(response, (part) => {
        const follow = scroll.scrollHeight - scroll.clientHeight - scroll.scrollTop < 60;
        if (Array.isArray(part.sources) && part.sources.length) {
          citations.hidden = false;
          citations.innerHTML =
            'Project sources' + part.sources.map((s) => `<code>${esc(s)}</code>`).join('');
        }
        if (typeof part.text === 'string') {
          if (!answer) progress.innerHTML = icon('spinner', 14) + ' Generating…';
          answer += part.text;
          reply.innerHTML = chatHTML(answer);
        }
        if (follow) scroll.scrollTop = scroll.scrollHeight;
      });
      if (!answer.trim()) throw Error('The model returned an empty response. Try rephrasing your question.');
      messages.push(user, { role: 'assistant', content: answer });
      progress.textContent = Number.isFinite(result.tokens) ? metric(result.tokens) + ' tokens' : '';
      if (result.truncated) {
        const follow = scroll.scrollHeight - scroll.clientHeight - scroll.scrollTop < 60;
        const warning = document.createElement('p');
        warning.className = 'chat-limit';
        warning.textContent = 'Response reached the token limit. Ask for the rest in a follow-up.';
        reply.append(warning);
        if (follow) scroll.scrollTop = scroll.scrollHeight;
      }
      turn.querySelector('.chat-answer').setAttribute('aria-busy', 'false');
    } catch (e) {
      turn.remove();
      input.value = draft;
      attachment = source;
      resize();
      error(
        e instanceof TypeError
          ? 'Could not reach the local assistant. Check the dashboard server and retry.'
          : e.message,
      );
    } finally {
      pending = false;
      updateStatus();
    }
  };
  return {
    resize,
    update,
    prefill(draft) {
      if (pending || reading) {
        notify('The assistant is busy. Open the failed task again when it finishes.');
        return;
      }
      if (input.value || attachment) {
        notify('Your draft and attachments were kept. Clear them before importing a failed task.');
        return;
      }
      input.value = draft;
      input.oninput();
      window.addEventListener(
        'hashchange',
        () => {
          input.focus();
          input.setSelectionRange(0, 0);
          input.scrollTop = 0;
        },
        { once: true },
      );
    },
    get pending() {
      return pending;
    },
  };
}
const chat = createChat();
render();
pollLater();
