import { createHash } from 'node:crypto';
import { execFile } from 'node:child_process';
import { readFile, realpath, stat } from 'node:fs/promises';
import { createServer } from 'node:http';
import path from 'node:path';
import { promisify } from 'node:util';
import { Marked, TextRenderer } from './vendor/marked.mjs';

const git = promisify(execFile);
const wiki = import.meta.dirname;
const root = await realpath(path.dirname(wiki));
const port = Number(process.env.RENAT_WIKI_PORT ?? 4637);
const host = '127.0.0.1';
const assets = new Map([
  ['/', ['index.html', 'text/html']],
  ['/style.css', ['style.css', 'text/css']],
  ['/app.js', ['app.js', 'text/javascript']],
]);

const escape = (value) => String(value).replace(/[&<>"']/g, (character) => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
})[character]);
const slug = (value) => value.toLowerCase().trim().replace(/[^\p{L}\p{N}\s_-]/gu, '').replace(/\s/g, '-');
const route = (id, anchor = '') => '#doc/' + encodeURIComponent(id) + (anchor ? '/' + encodeURIComponent(anchor) : '');
const decode = (value) => {
  try { return decodeURIComponent(value); } catch { return value; }
};
const plain = (parser, tokens) => parser.parseInline(tokens, new TextRenderer());
const titleForJson = {
  'knowledge/manifest.json': '지식 문서 해시',
  'research/fixtures/recorded-result.json': '합성 재현 결과',
};

function resolveLink(source, href, ids) {
  if (/^https?:\/\//i.test(href)) {
    try { return { href: new URL(href).href }; } catch { return {}; }
  }
  if (/^[\w+.-]+:|^[/\\]|[\\\u0000-\u001f]/.test(href)) return {};
  const [relative, heading] = href.split('#');
  const id = relative
    ? path.posix.normalize(path.posix.join(path.posix.dirname(source), decode(relative)))
    : source;
  return ids.has(id) ? { id, href: route(id, decode(heading ?? '')) } : {};
}

function markdown(id, source, ids) {
  const links = new Set();
  const toc = [];
  const tables = [];
  const used = new Set();
  const parser = new Marked({ gfm: true, renderer: {
    html({ text }) {
      return escape(text);
    },
    image({ text }) {
      return escape(text);
    },
    link({ href, tokens }) {
      const link = resolveLink(id, href, ids);
      const label = this.parser.parseInline(tokens);
      if (link.id && link.id !== id) links.add(link.id);
      return link.href ? '<a href="' + escape(link.href) + '">' + label + '</a>' : label;
    },
    heading({ depth, tokens }) {
      const title = plain(this.parser, tokens);
      const base = slug(title) || 'section';
      let anchor = base;
      for (let count = 1; used.has(anchor); count++) anchor = base + '-' + count;
      used.add(anchor);
      toc.push({ title, depth, anchor });
      return '<h' + depth + ' id="' + escape(anchor) + '">' + this.parser.parseInline(tokens) + '</h' + depth + '>';
    },
    table(token) {
      const cell = ({ tokens }) => plain(this.parser, tokens);
      tables.push({ headers: token.header.map(cell), rows: token.rows.map((row) => row.map(cell)) });
      const header = this.tablerow({ text: token.header.map((item) => this.tablecell(item)).join('') });
      const body = token.rows.map((row) => this.tablerow({ text: row.map((item) => this.tablecell(item)).join('') })).join('');
      return '<div class="table-scroll" role="region" aria-label="표" tabindex="0"><table><thead>' + header + '</thead><tbody>' + body + '</tbody></table></div>';
    },
  } });
  const html = parser.parse(source);
  return { html, title: toc[0]?.title ?? id, toc, tables, links: [...links] };
}

async function readSource(id) {
  try {
    const filename = await realpath(path.resolve(root, id));
    const relative = path.relative(root, filename).split(path.sep).join('/');
    const canonical = process.platform === 'win32' ? relative.toLowerCase() : relative;
    const expected = process.platform === 'win32' ? id.toLowerCase() : id;
    if (canonical !== expected) return null;
    const info = await stat(filename);
    if (!info.isFile()) return null;
    return [id, (await readFile(filename, 'utf8')).replace(/^\uFEFF/, '')];
  } catch (error) {
    if (error.code === 'ENOENT') return null;
    throw error;
  }
}

let cached;
async function snapshot() {
  const { stdout } = await git('git', ['ls-files', '-z', '--cached', '--others', '--exclude-standard'], { cwd: root });
  const ids = [...new Set(stdout.split('\0'))]
    .filter((id) => /\.(md|json)$/i.test(id) && !id.startsWith('wiki/') && !id.split('/').some((part) => part.startsWith('.')))
    .sort();
  const sources = (await Promise.all(ids.map(readSource))).filter(Boolean);
  const revision = '"' + createHash('sha256').update(JSON.stringify(sources)).digest('hex') + '"';
  if (cached?.revision === revision) return cached;

  const available = new Set(sources.map(([id]) => id));
  const docs = sources.map(([id, text]) => {
    const category = id.startsWith('knowledge/') ? '지식' : id.startsWith('research/') ? '연구' : '기본 문서';
    if (id.toLowerCase().endsWith('.md')) return { id, category, text, ...markdown(id, text, available) };
    let json;
    let jsonError = false;
    try { json = JSON.parse(text); } catch { jsonError = true; }
    const links = id === 'knowledge/manifest.json' && json && typeof json === 'object'
      ? Object.keys(json).filter((target) => available.has(target)) : [];
    return { id, category, text, title: titleForJson[id] ?? id, links, json, jsonError };
  });
  cached = { revision, body: JSON.stringify({ docs }) };
  return cached;
}

const headers = {
  'Content-Security-Policy': "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
  'X-Content-Type-Options': 'nosniff',
  'Referrer-Policy': 'no-referrer',
  'Cache-Control': 'no-cache',
};
const server = createServer(async (request, response) => {
  function send(status, body, type = 'text/plain', extra = {}) {
    response.writeHead(status, { ...headers, 'Content-Type': type + '; charset=utf-8', ...extra });
    response.end(request.method === 'HEAD' ? undefined : body);
  }
  if (request.headers.host !== host + ':' + server.address().port) return send(403, 'Local access only');
  if (!['GET', 'HEAD'].includes(request.method)) return send(405, 'Read only', 'text/plain', { Allow: 'GET, HEAD' });
  try {
    if (request.url === '/api/wiki') {
      const { revision, body } = await snapshot();
      if (request.headers['if-none-match'] === revision) return send(304, undefined, 'application/json', { ETag: revision });
      return send(200, body, 'application/json', { ETag: revision });
    }
    if (request.url === '/favicon.ico') return send(204);
    const asset = assets.get(request.url);
    if (!asset) return send(404, 'Not found');
    const [name, type] = asset;
    send(200, await readFile(path.join(wiki, name)), type);
  } catch (error) {
    console.error(error);
    send(500, '연구 위키를 읽지 못했습니다.');
  }
});

server.on('error', (error) => {
  console.error(error.code === 'EADDRINUSE' ? '연구 위키 주소가 이미 사용 중입니다.' : error);
  process.exitCode = 1;
});
server.listen(port, host, () => {
  const address = 'http://' + host + ':' + server.address().port;
  console.log('RENAT Research Wiki · ' + address);
  if (process.argv.includes('--open') && process.platform === 'win32') {
    execFile('rundll32.exe', ['url.dll,FileProtocolHandler', address]);
  }
});
