const main = document.querySelector('#main');
const search = document.querySelector('#search');
const status = document.querySelector('#status');
const sections = [...document.querySelectorAll('.rail nav a')];
const categories = ['기본 문서', '연구', '지식'];
const paths = {
  home: 'README.md', research: 'RESEARCH_INDEX.md', roadmap: 'ROADMAP.md',
  experiments: 'research/experiments.md', result: 'research/fixtures/recorded-result.json',
};
let docs = new Map();
let revision;
let graphFocus = paths.research;
let graphLayout;

function element(tag, className, ...children) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  node.append(...children);
  return node;
}

function link(label, href, className) {
  const node = element('a', className, label);
  node.href = href;
  return node;
}

function docRoute(id, anchor = '') {
  return '#doc/' + encodeURIComponent(id) + (anchor ? '/' + encodeURIComponent(anchor) : '');
}

const sourceLink = (id, label = docs.get(id)?.title ?? id) => link(label, docRoute(id));
const count = (number) => new Intl.NumberFormat('ko').format(number);
const sub = (title, description, section) => element('header', 'page-head',
  element('p', 'eyebrow', section),
  element('h1', '', title),
  element('p', 'lede', description));
const cardTitle = (title, action) => element('div', 'section-head', element('h2', '', title), ...(action ? [action] : []));

function article(doc) {
  const body = element('article', 'prose');
  if (doc.html !== undefined) {
    body.innerHTML = doc.html;
  } else {
    body.append(element('h1', '', doc.title));
    if (doc.jsonError) body.append(element('p', 'notice', 'JSON 형식을 읽을 수 없어 원문을 표시합니다.'));
    body.append(element('pre', '', doc.jsonError ? doc.text : JSON.stringify(doc.json, null, 2)));
  }
  return body;
}

function shortTitle(doc) {
  if (doc.id === paths.home) return 'RENAT AI';
  return doc.title;
}

function overview() {
  const readme = docs.get(paths.home);
  const intro = readme?.text.split(/\r?\n/).slice(1).find((line) => line.trim()) ?? '';
  const hero = element('section', 'hero',
    element('div', 'hero-copy',
      element('p', 'eyebrow', 'RENAT AI  /  RESEARCH'),
      element('h1', '', '연구 개요'),
      element('p', '', intro),
      element('div', 'hero-actions',
        link('연구 문서 둘러보기 ↗', '#library', 'action primary'),
        link('로드맵 보기 →', '#roadmap', 'action'))),
    homeDiagram());
  const edgeCount = [...docs.values()].reduce((sum, doc) => sum + doc.links.length, 0);
  const result = docs.get(paths.result)?.json;
  const metricData = [
    [docs.size, '연구 자료', '#library'],
    [edgeCount, '문서 간 연결', '#graph'],
    [result?.passed ?? '—', '합성 재현 통과', '#experiments'],
  ];
  const metrics = element('div', 'metrics', ...metricData.map(([value, label, href]) =>
    link('', href, 'metric')));
  [...metrics.children].forEach((node, i) => {
    const [value, label] = metricData[i];
    node.append(element('strong', '', typeof value === 'number' ? count(value) : value),
      element('span', '', label), element('span', 'metric-arrow', '↗'));
  });

  const table = docs.get(paths.research)?.tables?.[0];
  const active = element('section', 'surface overview-index',
    cardTitle('연구 진행 상황', sourceLink(paths.research, '연구 인덱스 →')));
  if (table) {
    const source = docs.get(paths.research);
    for (const [id, label, state, next] of table.rows.filter(([id]) => /^(RI|RAI)-/.test(id))) {
      const target = source.links.find((candidate) => candidate.toLowerCase().includes(id.toLowerCase()));
      active.append(element('div', 'research-row',
        element('code', '', id),
        element('div', 'research-title', target ? sourceLink(target, label) : document.createTextNode(label), element('p', '', next)),
        element('span', 'badge', state)));
    }
  }
  const sources = element('section', 'surface source-panel', cardTitle('연구 기반'),
    ...[
      ['VISION.md', '방향과 원칙'],
      ['ARCHITECTURE.md', '공통 작품 표현과 네 지식 층'],
      ['CREATIVITY.md', '초학제적 창작과 실험'],
      ['EVALUATION.md', '창작·재현 평가 기준'],
    ].filter(([id]) => docs.has(id)).map(([id, note]) =>
      element('div', 'source-row', sourceLink(id), element('span', '', note))));
  main.append(hero, metrics, element('div', 'overview-grid', active, sources));
}

function homeDiagram() {
  const map = element('div', 'hero-map',
    element('div', 'map-caption', element('span', '', '문서 연결'), link('그래프 열기 ↗', '#graph')));
  const core = docs.get(paths.research);
  if (!core) return map;
  const neighbors = core.links.filter((id) => docs.has(id)).slice(0, 5);
  const diagram = element('div', 'map-diagram');
  const hub = link('연구 인덱스', docRoute(core.id), 'map-hub');
  diagram.append(hub, element('span', 'map-trunk'));
  diagram.append(element('div', 'map-leaves', ...neighbors.map((id) =>
    link(shortTitle(docs.get(id)).replace(/^(RI|RAI)-[\w]+\s*·\s*/, ''), docRoute(id), 'map-leaf'))));
  map.append(diagram);
  return map;
}

function library() {
  main.append(sub('연구 문서', '프로젝트 방향, 지식 기반, 가설과 검증 기록을 찾아보세요.', 'ARCHIVE'));
  const grid = element('div', 'library-grid');
  for (const name of categories) {
    const group = [...docs.values()].filter((doc) => doc.category === name);
    grid.append(element('section', 'surface library-group',
      cardTitle(name, element('span', 'quiet', count(group.length))),
      ...group.map((doc) => element('div', 'library-row', sourceLink(doc.id), element('small', '', doc.id)))));
  }
  main.append(grid);
}

function renderDocument(id) {
  const doc = docs.get(id);
  if (!doc) {
    main.append(sub('문서를 찾을 수 없습니다', id, 'ARCHIVE'), link('문서 목록으로', '#library', 'action'));
    return;
  }
  const related = [...docs.values()].filter((item) => item.links.includes(id));
  const contents = (doc.toc ?? []).filter((heading) => heading.depth > 1);
  const sidebar = element('aside', 'doc-sidebar');
  if (contents.length) sidebar.append(element('section', 'surface',
    cardTitle('이 문서에서'), ...contents.map(({ title, anchor }) => link(title, docRoute(id, anchor)))));
  if (related.length || doc.links.length) sidebar.append(element('section', 'surface',
    cardTitle('연결된 문서'), ...[...new Set([...doc.links, ...related.map((item) => item.id)])].map((target) => sourceLink(target))));
  main.append(element('div', 'breadcrumb', link('연구 문서', '#library'), ' / ' + doc.id),
    element('div', 'doc-grid', article(doc), sidebar));
}

function graph(keepFocus) {
  graphLayout = null;
  if (!docs.has(graphFocus)) graphFocus = docs.keys().next().value;
  main.append(sub('연결 그래프', '문서를 선택하면 참조하는 문서와 이 문서를 인용한 문서가 강조됩니다.', 'KNOWLEDGE GRAPH'));
  if (!graphFocus) return;
  const selected = docs.get(graphFocus);
  const incoming = [...docs.values()].filter((doc) => doc.links.includes(graphFocus));
  const neighbors = new Set([graphFocus, ...selected.links, ...incoming.map((doc) => doc.id)]);
  const canvas = element('canvas', 'graph-lines');
  canvas.setAttribute('aria-hidden', 'true');
  const board = element('div', 'graph-board', canvas);
  const nodes = new Map();
  for (const name of categories) {
    const lane = element('div', 'graph-lane', element('h3', '', name));
    for (const doc of docs.values()) {
      if (doc.category !== name) continue;
      const node = element('button', 'graph-node' + (neighbors.has(doc.id) ? ' related' : ''), shortTitle(doc));
      node.type = 'button';
      node.setAttribute('aria-pressed', String(doc.id === graphFocus));
      node.addEventListener('click', () => {
        graphFocus = doc.id;
        render({ graphFocus: true });
      });
      nodes.set(doc.id, node);
      lane.append(node);
    }
    board.append(lane);
  }
  const graphScroll = element('div', 'graph-scroll', board);
  graphScroll.tabIndex = 0;
  graphScroll.setAttribute('aria-label', '문서 그래프. 가로로 스크롤할 수 있습니다.');
  const details = element('section', 'surface graph-details',
    element('div', 'section-head', element('h2', '', selected.title), link('문서 열기 →', docRoute(selected.id), 'action')),
    element('div', 'relation-grid',
      element('div', '', element('h3', '', '참조 ' + selected.links.length),
        ...selected.links.map((id) => sourceLink(id))),
      element('div', '', element('h3', '', '역링크 ' + incoming.length),
        ...incoming.map((doc) => sourceLink(doc.id)))));
  main.append(element('div', 'surface graph-surface', graphScroll), details);
  graphLayout = { canvas, board, nodes, neighbors };
  drawGraph();
  if (keepFocus) nodes.get(graphFocus)?.focus({ preventScroll: true });
}

function canvasContext(canvas) {
  const { width, height } = canvas.getBoundingClientRect();
  if (!width || !height) return;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  const ctx = canvas.getContext('2d');
  ctx.scale(ratio, ratio);
  return { ctx, width, height };
}

function drawGraph() {
  if (!graphLayout) return;
  const { canvas, board, nodes } = graphLayout;
  const drawing = canvasContext(canvas);
  if (!drawing) return;
  const { ctx } = drawing;
  const origin = board.getBoundingClientRect();
  const points = new Map([...nodes].map(([id, node]) => {
    const rect = node.getBoundingClientRect();
    return [id, { left: rect.left - origin.left, right: rect.right - origin.left, y: rect.top - origin.top + rect.height / 2 }];
  }));
  const edges = [...docs.values()].flatMap((doc) => doc.links.map((to) => [doc.id, to]));
  for (const active of [false, true]) {
    for (const [from, to] of edges) {
      if ((from === graphFocus || to === graphFocus) !== active) continue;
      const a = points.get(from);
      const b = points.get(to);
      if (!a || !b) continue;
      const sameLane = a.left === b.left;
      const x1 = sameLane || a.left < b.left ? a.right : a.left;
      const x2 = sameLane || a.left > b.left ? b.right : b.left;
      const middle = sameLane ? x1 + 31 : (x1 + x2) / 2;
      ctx.beginPath();
      ctx.moveTo(x1, a.y);
      ctx.bezierCurveTo(middle, a.y, middle, b.y, x2, b.y);
      ctx.strokeStyle = active ? '#81d4a0' : '#38564b';
      ctx.lineWidth = active ? 1.7 : 0.85;
      ctx.stroke();
    }
  }
}

function roadmap() {
  main.append(sub('로드맵', '관찰 가능한 증거를 기준으로 단계별 진입·완료 조건을 추적합니다.', 'MILESTONES'));
  const doc = docs.get(paths.roadmap);
  if (!doc) return;
  const table = doc.tables[0];
  if (table?.headers.join('|') === '단계|핵심 산출물|진입·완료 기준|현재') {
    const list = element('ol', 'timeline');
    for (const [name, output, criterion, state] of table.rows) {
      const [phase, ...label] = name.split(' ');
      list.append(element('li', 'surface milestone',
        element('span', 'phase', phase),
        element('div', '', element('h2', '', label.join(' ') || phase), element('p', '', output)),
        element('div', '', element('h3', '', '검증 기준'), element('p', '', criterion)),
        element('div', '', element('h3', '', '현재 근거'), element('p', 'state-text', state))));
    }
    main.append(list);
  }
  main.append(element('details', 'surface original', element('summary', '', '로드맵 원문'), article(doc)));
}

let waveform;
function experiments() {
  main.append(sub('실험실', '실험 기록과 합성 재현 결과를 살펴보세요.', 'EXPERIMENTS'));
  const result = docs.get(paths.result)?.json;
  if (result) {
    const panel = element('section', 'surface trace',
      cardTitle('합성 재현 파형', sourceLink(paths.result, '결과 JSON →')),
      element('p', 'quiet', 'RI-001 합성 fixture · 원본 출력 샘플'));
    const signal = result.output;
    if (Array.isArray(signal) && signal.length > 1 && signal.every(Number.isFinite)) {
      const canvas = element('canvas', 'waveform');
      canvas.setAttribute('role', 'img');
      canvas.setAttribute('aria-label', '합성 파형 샘플 ' + signal.join(', '));
      waveform = { canvas, signal };
      panel.append(canvas);
    }
    panel.append(element('p', 'trace-meta', ['통과 ' + (result.passed ?? '—'), '모델 호출 ' + (result.modelCalls ?? '—')].join('  ·  ')));
    if (Array.isArray(result.tests)) panel.append(element('details', 'tests',
      element('summary', '', '시험 항목 보기'), element('ul', '', ...result.tests.map((test) => element('li', '', String(test))))));
    main.append(panel);
  }
  const record = docs.get(paths.experiments);
  if (record) {
    const body = article(record);
    const title = body.querySelector('h1');
    if (title) {
      const heading = element('h2', '', title.textContent);
      heading.id = title.id;
      title.replaceWith(heading);
    }
    main.append(element('section', 'surface experiment-log', body));
  }
  drawWaveform();
}

function drawWaveform() {
  if (!waveform) return;
  const { canvas, signal } = waveform;
  const drawing = canvasContext(canvas);
  if (!drawing) return;
  const { ctx, width, height } = drawing;
  const low = Math.min(...signal, 0);
  const high = Math.max(...signal, 1);
  const margin = 31;
  const x = (i) => margin + i / (signal.length - 1) * (width - margin * 2);
  const y = (sample) => height - 26 - (sample - low) / (high - low) * (height - 49);
  ctx.font = '11px monospace';
  for (const sample of new Set([high, 0, low])) {
    ctx.strokeStyle = '#38564b';
    ctx.beginPath();
    ctx.moveTo(margin, y(sample));
    ctx.lineTo(width - margin, y(sample));
    ctx.stroke();
    ctx.fillStyle = '#b1c9ba';
    ctx.fillText(String(sample), 8, y(sample) + 4);
  }
  ctx.beginPath();
  for (const [i, sample] of signal.entries()) {
    if (i === 0) ctx.moveTo(x(i), y(sample));
    else ctx.lineTo(x(i), y(sample));
  }
  ctx.strokeStyle = '#a4ecb8';
  ctx.lineWidth = 2;
  ctx.stroke();
  ctx.fillStyle = '#a4ecb8';
  for (const [i, sample] of signal.entries()) {
    ctx.beginPath();
    ctx.arc(x(i), y(sample), 3, 0, 2 * Math.PI);
    ctx.fill();
  }
}

function searchResults() {
  const query = search.value.trim().normalize('NFC').toLowerCase();
  const keywords = query.split(/\s+/);
  const matches = [...docs.values()].filter((doc) => {
    const haystack = [doc.title, doc.id, doc.text].join('\n').normalize('NFC').toLowerCase();
    return keywords.every((word) => haystack.includes(word));
  });
  main.append(sub('검색 결과', '‘' + search.value.trim() + '’ · ' + count(matches.length) + '개 문서', 'SEARCH'));
  const list = element('div', 'surface results');
  for (const doc of matches) {
    const line = doc.text.split(/\r?\n/).find((line) => line.normalize('NFC').toLowerCase().includes(keywords[0]));
    list.append(element('div', 'library-row', sourceLink(doc.id),
      element('small', '', doc.id), ...(line ? [element('p', '', line.trim().slice(0, 220))] : [])));
  }
  if (!matches.length) list.append(element('p', 'quiet', '일치하는 자료가 없습니다.'));
  main.append(list);
}

function currentRoute() {
  const [view, ...parts] = location.hash.slice(1).split('/');
  try { return { view: view || 'home', id: decodeURIComponent(parts[0] ?? ''), anchor: decodeURIComponent(parts[1] ?? '') }; }
  catch { return { view: 'home' }; }
}

function render({ graphFocus: keepFocus = false } = {}) {
  if (!revision) return;
  const { view, id, anchor } = currentRoute();
  main.replaceChildren();
  graphLayout = null;
  waveform = null;
  const searching = Boolean(search.value.trim());
  for (const section of sections) {
    const active = section.hash === '#' + (view === 'doc' ? 'library' : view) && !searching;
    if (active) section.setAttribute('aria-current', 'page');
    else section.removeAttribute('aria-current');
  }
  if (searching) searchResults();
  else if (view === 'doc') renderDocument(id);
  else if (view === 'library') library();
  else if (view === 'graph') graph(keepFocus);
  else if (view === 'roadmap') roadmap();
  else if (view === 'experiments') experiments();
  else overview();
  document.title = (main.querySelector('h1')?.textContent ?? '연구') + ' · RENAT Research Wiki';
  if (!searching && anchor) document.getElementById(anchor)?.scrollIntoView();
}

function setStatus(label, offline = false) {
  status.replaceChildren(element('span', offline ? 'offline' : ''), label);
}

async function refresh() {
  try {
    const response = await fetch('/api/wiki', { headers: revision ? { 'If-None-Match': revision } : {} });
    if (response.status !== 304) {
      if (!response.ok) throw new Error('Wiki unavailable');
      const payload = await response.json();
      docs = new Map(payload.docs.map((doc) => [doc.id, doc]));
      const active = document.activeElement;
      const editingSearch = active === search;
      const oldHref = active instanceof HTMLAnchorElement && main.contains(active) ? active.getAttribute('href') : null;
      revision = response.headers.get('ETag');
      render({ graphFocus: active?.matches('.graph-node') });
      if (!editingSearch && oldHref) [...main.querySelectorAll('a')].find((a) => a.getAttribute('href') === oldHref)?.focus({ preventScroll: true });
    }
    setStatus('로컬 원본 연결');
  } catch {
    setStatus('로컬 연결 끊김', true);
    if (!revision) main.replaceChildren(element('p', 'notice', '로컬 원본을 읽지 못했습니다. 연결되면 자동으로 다시 불러옵니다.'));
  } finally {
    setTimeout(refresh, 3000);
  }
}

search.addEventListener('input', () => render());
window.addEventListener('hashchange', () => {
  search.value = '';
  window.scrollTo(0, 0);
  main.focus({ preventScroll: true });
  render();
});
document.addEventListener('click', (event) => {
  const anchor = event.target.closest('a');
  if (!anchor?.hash || anchor.origin !== location.origin) return;
  if (anchor.classList.contains('skip')) {
    event.preventDefault();
    main.focus();
    return;
  }
  if (anchor.hash !== location.hash) return;
  event.preventDefault();
  search.value = '';
  main.focus({ preventScroll: true });
  render();
});
document.addEventListener('keydown', (event) => {
  if (event.key === '/' && !event.ctrlKey && !event.metaKey && !event.altKey && !event.target.closest('input, textarea, [contenteditable]')) {
    event.preventDefault();
    search.focus();
  }
  if (event.key === 'Escape' && document.activeElement === search) {
    search.value = '';
    render();
  }
});
window.addEventListener('resize', () => {
  drawGraph();
  drawWaveform();
});
refresh();
