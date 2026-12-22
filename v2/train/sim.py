"""Un processus Node par coeur, qui échange des flottants bruts."""

import os
import subprocess
from pathlib import Path

import numpy as np

from brain import FRAME, MAX_DOFS

def full_speed(handle=-1):
    """Windows ralentit les processus en arrière plan (EcoQoS) : on demande à y échapper."""
    if os.name != "nt":
        return
    import ctypes

    state = (ctypes.c_ulong * 3)(1, 1, 0)
    kernel = ctypes.WinDLL("kernel32")
    kernel.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
    kernel.SetProcessInformation(handle, 4, state, ctypes.sizeof(state))


ROOT = Path(__file__).resolve().parents[1]


class Sim:
    def __init__(self, count, seed, bodies=None, wildness=0.25):
        command = ["node", str(ROOT / "sim" / "worker.ts"), str(count), str(seed)] + ([str(bodies)] if bodies else [])
        self.count = count
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        env={**os.environ, "WILD": str(wildness)})
        if os.name == "nt":
            full_speed(int(self.process._handle))
        self.frame = self._read()

    def _read(self):
        data = self.process.stdout.read(4 * self.count * FRAME)
        if len(data) < 4 * self.count * FRAME:
            raise RuntimeError("le simulateur s'est arreté")
        return np.frombuffer(data, "<f4").reshape(self.count, FRAME)

    def step(self, actions):
        assert actions.shape == (self.count, MAX_DOFS + 1)
        self.process.stdin.write(actions.astype("<f4").tobytes())
        self.process.stdin.flush()
        self.frame = self._read()
        return self.frame

    def close(self):
        self.process.stdin.close()
        self.process.wait(timeout=10)
