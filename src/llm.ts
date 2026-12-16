// `npm run llm` : démarre l'API LLM avec le premier Python utilisable de la machine.
// (Sous Windows, `python` est souvent un simple raccourci vers le Microsoft Store.)

import { spawn, spawnSync } from 'node:child_process';

const args = process.argv.slice(2);
const python = ['py', 'python3', 'python'].find((c) => spawnSync(c, ['-c', 'import sys; assert sys.version_info >= (3, 10)']).status === 0);
if (!python) {
  console.error('Python 3.10 ou plus récent est introuvable : https://www.python.org/downloads/');
  process.exit(1);
}
spawn(python, ['-m', 'llm', ...(args.length ? args : ['serve'])], { stdio: 'inherit', env: { ...process.env, PYTHONUTF8: '1', PYTHONUNBUFFERED: '1' } })
  .on('exit', (code) => process.exit(code ?? 1));
