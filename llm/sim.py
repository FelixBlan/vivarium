"""Accès au moteur physique (src/core, en TypeScript) depuis Python.

Un seul processus Node reste ouvert et répond à des requêtes JSON ligne par ligne
(voir `bridge/sim.mjs`) : pas de coût de démarrage à chaque évaluation.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any

from .config import LLM_DIR, ROOT, Settings

BRIDGE = LLM_DIR / "bridge" / "sim.mjs"


class SimError(RuntimeError):
    pass


def _node_flags(node: str) -> list[str]:
    """Node < 23.6 a besoin d'un drapeau pour importer directement du TypeScript."""
    try:
        out = subprocess.run([node, "--version"], capture_output=True, text=True, timeout=10).stdout.strip()
        major, minor = (int(x) for x in out.lstrip("v").split(".")[:2])
    except Exception:  # noqa: BLE001
        return ["--experimental-strip-types", "--no-warnings"]
    if (major, minor) >= (23, 6):
        return ["--no-warnings"]
    return ["--experimental-strip-types", "--no-warnings"]


class Simulator:
    def __init__(self, node: str | None = None, timeout: float = 600.0):
        node = node or Settings.from_env().node
        if not shutil.which(node):
            raise SimError(f"Node introuvable ({node}). Installe Node 22+ ou règle NODE_BIN.")
        self.cmd = [node, *_node_flags(node), str(BRIDGE)]
        self.timeout = timeout
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._next = 0
        self._limits: dict | None = None

    def _start(self) -> subprocess.Popen:
        if self._proc is None or self._proc.poll() is not None:
            self._proc = subprocess.Popen(
                self.cmd, cwd=str(ROOT), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, encoding="utf-8", bufsize=1,
            )
        return self._proc

    def call(self, cmd: str, **args: Any) -> Any:
        with self._lock:
            proc = self._start()
            self._next += 1
            req = {"id": self._next, "cmd": cmd, **args}
            result: dict = {}

            def read():
                line = proc.stdout.readline()
                result["line"] = line

            try:
                proc.stdin.write(json.dumps(req) + "\n")
                proc.stdin.flush()
            except (BrokenPipeError, OSError) as e:
                err = proc.stderr.read() if proc.stderr else ""
                self.close()
                raise SimError(f"le simulateur s'est arrêté : {e} {err[-800:]}") from None
            reader = threading.Thread(target=read, daemon=True)
            reader.start()
            reader.join(self.timeout)
            if reader.is_alive():
                self.close()  # boucle infinie probable dans une récompense : on relance au prochain appel
                raise SimError(f"le simulateur n'a pas répondu en {self.timeout:.0f} s à « {cmd} »")
            line = result.get("line", "")
            if not line:
                err = proc.stderr.read() if proc.stderr else ""
                self.close()
                raise SimError(f"le simulateur s'est arrêté : {err[-1500:]}")
            resp = json.loads(line)
            if not resp.get("ok"):
                raise SimError(resp.get("error", "erreur inconnue"))
            return resp["result"]

    # Raccourcis ----------------------------------------------------------------------

    @property
    def limits(self) -> dict:
        if self._limits is None:
            self._limits = self.call("limits")
        return self._limits

    def check(self, genome: dict) -> dict:
        return self.call("check", genome=genome)

    def evaluate(self, genome: dict, seconds: float = 10) -> dict:
        return self.call("evaluate", genome=genome, seconds=seconds)

    def compile_reward(self, code: str) -> None:
        self.call("compileReward", code=code)

    def rollout(self, genome: dict, code: str | None = None, **kw) -> dict:
        return self.call("rollout", genome=genome, code=code, **kw)

    def optimize(self, genome: dict, code: str, **kw) -> dict:
        return self.call("optimize", genome=genome, code=code, **kw)

    def match(self, creatures: list[dict], **kw) -> dict:
        return self.call("match", creatures=creatures, **kw)

    def close(self) -> None:
        if self._proc is not None:
            try:
                self._proc.kill()
                self._proc.wait(timeout=5)
            except (OSError, subprocess.TimeoutExpired):
                pass
            for stream in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
                try:
                    if stream:
                        stream.close()
                except OSError:
                    pass
            self._proc = None

    def __enter__(self) -> "Simulator":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def round_genome(g: Any, digits: int = 5) -> Any:
    if isinstance(g, float):
        return round(g, digits)
    if isinstance(g, list):
        return [round_genome(v, digits) for v in g]
    if isinstance(g, dict):
        return {k: round_genome(v, digits) for k, v in g.items()}
    return g


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))
