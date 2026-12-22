// Serveur de développement : le TypeScript est servi sans compilation, les types retirés au passage.
// `node v2/serve.ts --build` écrit le site statique dans v2/dist.

import fs from 'node:fs';
import http from 'node:http';
import { stripTypeScriptTypes } from 'node:module';
import path from 'node:path';

const ROOT = import.meta.dirname, FOLDERS = ['web', 'sim'];
const TYPES: Record<string, string> = { '.html': 'text/html', '.css': 'text/css', '.ts': 'text/javascript', '.json': 'application/json' };

if (process.argv.includes('--build')) {
  const out = path.join(ROOT, 'dist');
  fs.rmSync(out, { recursive: true, force: true });
  for (const folder of FOLDERS) {
    fs.mkdirSync(path.join(out, folder), { recursive: true });
    for (const name of fs.readdirSync(path.join(ROOT, folder))) {
      const from = path.join(ROOT, folder, name), to = path.join(out, folder, name.replace(/\.ts$/, '.js'));
      if (!/\.(ts|html)$/.test(name)) { fs.copyFileSync(from, to); continue; }
      const text = fs.readFileSync(from, 'utf8');
      fs.writeFileSync(to, (name.endsWith('.ts') ? stripTypeScriptTypes(text) : text).replace(/(['"])([\w./-]+)\.ts\1/g, '$1$2.js$1'));
    }
  }
  fs.writeFileSync(path.join(out, 'index.html'), '<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0; url=web/"><title>Vivarium</title>\n');
  console.log('Site prêt dans v2/dist');
} else {
  const ports = [Number(process.env.PORT) || 4321, 3000, 5173, 0];
  const server = http.createServer((req, res) => {
    const url = decodeURIComponent(new URL(req.url ?? '/', 'http://localhost').pathname);
    if (url === '/') { res.writeHead(302, { Location: '/web/' }).end(); return; }
    const file = path.join(ROOT, url.endsWith('/') ? `${url}index.html` : url);
    if (!FOLDERS.some((d) => file.startsWith(path.join(ROOT, d) + path.sep)) || !fs.existsSync(file)) { res.writeHead(404).end(); return; }
    const type = TYPES[path.extname(file)] ?? 'application/octet-stream';
    res.writeHead(200, { 'Content-Type': `${type}; charset=utf-8`, 'Cache-Control': 'no-cache' });
    res.end(file.endsWith('.ts') ? stripTypeScriptTypes(fs.readFileSync(file, 'utf8')) : fs.readFileSync(file));
  });
  server.on('error', () => { ports.shift(); if (ports.length) server.listen(ports[0], '127.0.0.1'); });
  server.on('listening', () => console.log(`Vivarium : http://localhost:${(server.address() as { port: number }).port}/`));
  server.listen(ports[0], '127.0.0.1');
}
