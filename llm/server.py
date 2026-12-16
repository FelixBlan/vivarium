"""API HTTP (bibliothèque standard seulement) pour brancher la couche LLM sur l'arène web.

  GET  /api/health                     fournisseur, modèle, compteurs d'appels
  GET  /api/creatures                  créatures dessinées par le LLM (llm/out/creatures)
  POST /api/design      {prompt, tune?}                          -> créature (format data/creatures)
  POST /api/commentary  {creatures:[c,c], mode?, seed?, seconds?, style?}  -> répliques horodatées
  POST /api/live        {frames, creatures, mode?, style?, said?}          -> une réplique ou null
  POST /api/eureka      {objective, creature?, mode?, iterations?, samples?, evaluations?} -> {job}
  GET  /api/jobs/<id>                  état d'un travail long (journal + résultat)

CORS limité à localhost pour que la page servie par `npm start` puisse appeler ce port (8765).
"""

from __future__ import annotations

import json
import threading
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from .commentator import commentate, live_line
from .config import OUT_DIR, Settings
from .designer import design, save_creature
from .providers import make_llm
from .sim import Simulator

MAX_BODY = 4 << 20


class App:
    def __init__(self, provider=None, model=None):
        self.settings = Settings.from_env(provider=provider, model=model)
        self.llm = make_llm(self.settings)
        self.sim = Simulator()
        self.jobs: dict[str, dict] = {}

    def job(self, target, *args) -> str:
        jid = uuid.uuid4().hex[:10]
        job = {"id": jid, "status": "running", "log": [], "result": None, "error": None}
        self.jobs[jid] = job

        def run():
            try:
                job["result"] = target(*args, log=lambda m: job["log"].append(str(m)))
                job["status"] = "done"
            except Exception as e:  # noqa: BLE001
                job["status"], job["error"] = "failed", f"{type(e).__name__}: {e}"
                traceback.print_exc()

        threading.Thread(target=run, daemon=True).start()
        return jid

    def eureka(self, body, log):
        from .eureka import Eureka, save_report
        creature = body.get("creature")
        with Simulator() as sim:
            if not creature:
                from .cli import _creature
                creature = _creature(None, sim)
            e = Eureka(make_llm(self.settings), sim, objective=body["objective"], genome=creature["genome"],
                       mode=body.get("mode", "run"), iterations=int(body.get("iterations", 2)), samples=int(body.get("samples", 2)),
                       evaluations=int(body.get("evaluations", 120)), seed=int(body.get("seed", 1)), log=log,
                       opponent=creature if body.get("mode") == "sumo" else None)
            report = e.run()
        save_report(report)
        return report

    # Routes ---------------------------------------------------------------------------

    def get(self, path):
        if path == "/api/health":
            return {"provider": self.settings.provider, "model": self.llm.model, "stats": self.llm.stats.as_dict()}
        if path == "/api/creatures":
            folder = OUT_DIR / "creatures"
            items = sorted(folder.glob("*.json")) if folder.is_dir() else []
            return {"creatures": [json.loads(p.read_text(encoding="utf-8")) for p in items]}
        if path.startswith("/api/jobs/"):
            job = self.jobs.get(path.rsplit("/", 1)[-1])
            if not job:
                raise KeyError("travail inconnu")
            return job
        raise KeyError(path)

    def post(self, path, body):
        if path == "/api/design":
            prompt = str(body.get("prompt", "")).strip()[:500]
            if not prompt:
                raise ValueError("prompt vide")
            creature = design(prompt, self.llm, self.sim, tune=int(body.get("tune", 100)), seed=int(body.get("seed", 1)), log=lambda m: None)
            save_creature(creature)
            return creature
        if path == "/api/commentary":
            creatures = body["creatures"]
            match = self.sim.match(creatures, mode=body.get("mode", "sumo"), seed=int(body.get("seed", 1)), seconds=float(body.get("seconds", 30)))
            return commentate(match, self.llm, style=body.get("style", "sport"))
        if path == "/api/live":
            return {"line": live_line(body["frames"], body["creatures"], body.get("mode", "sumo"), self.llm,
                                      style=body.get("style", "sport"), said=body.get("said"))}
        if path == "/api/eureka":
            if not body.get("objective"):
                raise ValueError("objective manquant")
            return {"job": self.job(self.eureka, body)}
        raise KeyError(path)


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code, payload):
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            # Seules les pages servies par cette machine peuvent utiliser l'API (et donc la clé LLM).
            origin = self.headers.get("Origin", "")
            if urlsplit(origin).hostname in ("localhost", "127.0.0.1"):
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_OPTIONS(self):  # noqa: N802
            self._send(204, {})

        def _handle(self, fn):
            try:
                self._send(200, fn())
            except KeyError as e:
                self._send(404, {"error": f"introuvable : {e}"})
            except (ValueError, TypeError) as e:
                self._send(400, {"error": str(e)})
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                self._send(500, {"error": f"{type(e).__name__}: {e}"})

        def do_GET(self):  # noqa: N802
            self._handle(lambda: app.get(self.path.split("?")[0]))

        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY:
                return self._send(413, {"error": "requête trop grosse"})
            raw = self.rfile.read(length) if length else b"{}"

            def run():
                body = json.loads(raw.decode("utf-8") or "{}")
                if not isinstance(body, dict):
                    raise ValueError("un objet JSON est attendu")
                return app.post(self.path.split("?")[0], body)

            self._handle(run)

        def log_message(self, fmt, *args):
            print(f"[api] {self.address_string()} {fmt % args}")

    return Handler


def serve(host="127.0.0.1", port=8765, provider=None, model=None):
    app = App(provider, model)
    server = ThreadingHTTPServer((host, port), make_handler(app))
    print(f"API LLM sur http://{host}:{port}  ·  {app.settings.describe()}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.sim.close()
