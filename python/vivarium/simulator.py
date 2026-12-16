"""Pont vers le simulateur TypeScript : un processus Node par cœur, dialogue en JSON par lignes."""

from __future__ import annotations

import base64
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WORKERS = max(1, (os.cpu_count() or 2) - 2)


def encode(array) -> str:
    return base64.b64encode(np.asarray(array, dtype="<f4").tobytes()).decode("ascii")


def decode(text: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(text), dtype="<f4")


class Simulator:
    """Groupe de processus de simulation. Utilisable avec ``with``."""

    def __init__(self, workers: int = DEFAULT_WORKERS):
        command = ["node", str(ROOT / "src" / "train" / "rollout.ts")]
        self.processes = [
            subprocess.Popen(command, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                             encoding="utf-8")
            for _ in range(workers)
        ]
        self._threads = ThreadPoolExecutor(workers)

    def __len__(self):
        return len(self.processes)

    def call(self, worker: int, request: dict) -> dict:
        process = self.processes[worker]
        process.stdin.write(json.dumps(request) + "\n")
        process.stdin.flush()
        line = process.stdout.readline()
        if not line:
            raise RuntimeError("le simulateur s'est arrêté")
        response = json.loads(line)
        if "error" in response:
            raise RuntimeError(f"simulateur : {response['error']}")
        return response

    def call_all(self, requests) -> list[dict]:
        """Une requête par processus : une liste, ou une fonction de l'indice du processus."""
        if callable(requests):
            requests = [requests(i) for i in range(len(self))]
        return list(self._threads.map(self.call, range(len(requests)), requests))

    def close(self):
        for process in self.processes:
            process.stdin.close()
        for process in self.processes:
            process.wait(timeout=10)
        self._threads.shutdown()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
