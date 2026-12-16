// Serveur de développement : fichiers statiques, et TypeScript servi sans étape de compilation
// (les types sont retirés à la volée, le navigateur reçoit du JavaScript).

import fs from 'node:fs';
import http from 'node:http';
import { stripTypeScriptTypes } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const PUBLIC = ['web', 'data', path.join('src', 'core')].map((d) => path.join(ROOT, d));
// Windows réserve parfois des plages de ports (EACCES) : on essaie alors les suivants, puis un port libre.
const PORTS = [...(process.env.PORT ? [Number(process.env.PORT)] : []), 8080, 3000, 5173, 4321, 0];
const TYPES: Record<string, string> = {
  '.html': 'text/html', '.css': 'text/css', '.js': 'text/javascript', '.mjs': 'text/javascript', '.ts': 'text/javascript',
  '.json': 'application/json', '.svg': 'image/svg+xml', '.png': 'image/png', '.ico': 'image/x-icon', '.woff2': 'font/woff2',
};

const server = http.createServer((req, res) => {
  const reply = (status: number, type: string, body: string | Buffer) => {
    res.writeHead(status, { 'Content-Type': `${type}; charset=utf-8`, 'Cache-Control': 'no-cache' });
    res.end(body);
  };
  try {
    const url = decodeURIComponent(new URL(req.url ?? '/', 'http://localhost').pathname);
    if (url === '/' || url === '/web') { res.writeHead(302, { Location: '/web/' }); res.end(); return; }
    const file = path.join(ROOT, url.endsWith('/') ? `${url}index.html` : url);
    if (!PUBLIC.some((d) => file.startsWith(d + path.sep))) { reply(403, 'text/plain', 'interdit'); return; }
    const type = TYPES[path.extname(file)] ?? 'application/octet-stream', body = fs.readFileSync(file);
    reply(200, type, file.endsWith('.ts') ? stripTypeScriptTypes(body.toString('utf8')) : body);
  } catch (e) {
    reply((e as NodeJS.ErrnoException).code === 'ENOENT' ? 404 : 500, 'text/plain', (e as Error).message);
  }
});

let attempt = 0;
const listen = () => server.listen(PORTS[attempt], '127.0.0.1');
server.on('error', (e: NodeJS.ErrnoException) => {
  if ((e.code !== 'EACCES' && e.code !== 'EADDRINUSE') || ++attempt >= PORTS.length) throw e;
  listen();
});
server.on('listening', () => {
  const address = server.address();
  if (address && typeof address === 'object') console.log(`Vivarium : ouvre http://localhost:${address.port}/web/`);
});
listen();
