// `npm run build` : produit dist/, un site 100 % statique (GitHub Pages ou tout hébergeur).
// Les types sont retirés et les imports `.ts` deviennent `.js`. Aucune dépendance, aucun bundle.

import fs from 'node:fs';
import { stripTypeScriptTypes } from 'node:module';
import path from 'node:path';

const OUT = 'dist';
const SOURCES = ['web', 'data', path.join('src', 'core')];
const SKIP = new Set(['tsconfig.json', 'README.md']);

function copy(from: string): void {
  if (fs.statSync(from).isDirectory()) {
    for (const name of fs.readdirSync(from)) if (!SKIP.has(name)) copy(path.join(from, name));
    return;
  }
  const to = path.join(OUT, from).replace(/\.ts$/, '.js'), extension = path.extname(from);
  fs.mkdirSync(path.dirname(to), { recursive: true });
  if (extension !== '.ts' && extension !== '.html') { fs.copyFileSync(from, to); return; }
  const text = fs.readFileSync(from, 'utf8');
  const code = extension === '.ts' ? stripTypeScriptTypes(text) : text;
  fs.writeFileSync(to, code.replace(/(['"])((?:\.\.?\/|src\/)[^'"\n]*)\.ts\1/g, '$1$2.js$1'));
}

fs.rmSync(OUT, { recursive: true, force: true });
SOURCES.forEach(copy);
fs.writeFileSync(path.join(OUT, 'index.html'), '<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0; url=web/"><title>Vivarium</title>\n');
fs.writeFileSync(path.join(OUT, '.nojekyll'), '');
console.log(`Site statique prêt dans ${OUT}/`);
