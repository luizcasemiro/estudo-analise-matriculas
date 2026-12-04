#!/usr/bin/env python3
"""Interface web para o pipeline OCR + visao LLM.

- upload de PDF
- acompanhamento (etapa, progresso, log)
- resultado: resumo, JSON, analise, recortes e arquivos
"""

from __future__ import annotations

import base64
import hmac
import json
import os
import queue
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent
JOBS = ROOT / "web" / "jobs"
JOBS.mkdir(parents=True, exist_ok=True)
MAX_BYTES = 80 * 1024 * 1024

sys.path.insert(0, str(ROOT))
from pipeline import load_env  # noqa: E402

load_env()
WEB_USER = os.getenv("WEB_USER", "admin")
WEB_PASS = os.getenv("WEB_PASS", "")

app = FastAPI(title="Extrator de Matrículas")


# --------------------------------------------------------------------------- #
# Auth
# --------------------------------------------------------------------------- #
@app.middleware("http")
async def basic_auth(request: Request, call_next):
    if not WEB_PASS or request.url.path == "/health":
        return await call_next(request)
    auth = request.headers.get("authorization", "")
    if auth.startswith("Basic "):
        try:
            user, _, pwd = base64.b64decode(auth[6:]).decode().partition(":")
        except Exception:
            user, pwd = "", ""
        if hmac.compare_digest(user, WEB_USER) and hmac.compare_digest(pwd, WEB_PASS):
            return await call_next(request)
    return Response("autenticacao necessaria", status_code=401,
                    headers={"WWW-Authenticate": 'Basic realm="extrator"'})


# --------------------------------------------------------------------------- #
# Jobs
# --------------------------------------------------------------------------- #
class Job:
    def __init__(self, jid: str, name: str):
        self.id = jid
        self.name = name
        self.status = "queued"
        self.progress = 0
        self.stage = "na fila"
        self.error = ""
        self.created = time.time()
        self.started = 0.0
        self.finished = 0.0
        self.log: list[str] = []
        self.dir = JOBS / jid
        self.out = self.dir / "out"
        self.pages = 0

    def meta(self) -> dict:
        return {
            "id": self.id, "name": self.name, "status": self.status,
            "progress": self.progress, "stage": self.stage, "error": self.error,
            "created": self.created, "started": self.started, "finished": self.finished,
        }

    def save(self) -> None:
        (self.dir / "meta.json").write_text(
            json.dumps(self.meta(), ensure_ascii=False), encoding="utf-8"
        )

    def log_line(self, line: str) -> None:
        self.log.append(line.rstrip())
        if len(self.log) > 600:
            self.log = self.log[-600:]
        with (self.dir / "run.log").open("a", encoding="utf-8") as f:
            f.write(line)

    def summary(self) -> dict:
        res = {"files": [], "crops": [], "counts": {}, "alerts": [], "meta": {}}
        if not self.out.exists():
            return res
        js = list((self.out / "json").glob("*.json"))
        js = [p for p in js if p.parent.name == "json"]
        if js:
            try:
                doc = json.loads(sorted(js)[0].read_text(encoding="utf-8"))
            except ValueError:
                doc = {}
            ev = doc.get("_evidencias") or {}
            for e in ev.values():
                res["counts"][e.get("match", "?")] = res["counts"].get(e.get("match", "?"), 0) + 1
            res["alerts"] = doc.get("_alertas") or []
            res["meta"] = doc.get("_meta") or {}
            res["fields"] = len(ev)
            res["titular"] = [p.get("nome") for p in
                              (doc.get("titularidade_atual", {}).get("proprietarios") or [])]

        man = self.out / "crops" / "manifest.json"
        if man.exists():
            try:
                for item in json.loads(man.read_text(encoding="utf-8")):
                    item["url"] = f"/files/{self.id}/out/crops/{item['arquivo']}"
                    res["crops"].append(item)
            except ValueError:
                pass

        for rel in ("relatorio.html", f"{self.name}.pdf", f"{self.name}-limpo.pdf",
                    f"json/{self.name}.json", "analise/analise.md"):
            p = self.out / rel
            if p.exists():
                res["files"].append({"name": p.name, "path": rel,
                                     "url": f"/files/{self.id}/out/{rel}",
                                     "size": p.stat().st_size})
        return res


class Manager:
    def __init__(self) -> None:
        self.jobs: dict[str, Job] = {}
        self.q: queue.Queue[Job] = queue.Queue()
        self.lock = threading.Lock()
        self._load()
        threading.Thread(target=self._worker, daemon=True).start()

    def _load(self) -> None:
        for meta in JOBS.glob("*/meta.json"):
            try:
                m = json.loads(meta.read_text(encoding="utf-8"))
            except ValueError:
                continue
            job = Job(m["id"], m["name"])
            job.status = m.get("status", "error")
            job.progress = m.get("progress", 0)
            job.stage = m.get("stage", "")
            job.error = m.get("error", "")
            job.created = m.get("created", time.time())
            if job.status in ("queued", "running"):
                job.status = "error"
                job.error = "interrompido por reinicio do servidor"
                job.save()
            self.jobs[job.id] = job

    def create(self, name: str) -> Job:
        jid = uuid.uuid4().hex[:12]
        job = Job(jid, name)
        job.dir.mkdir(parents=True, exist_ok=True)
        (job.dir / "out").mkdir(exist_ok=True)
        job.save()
        with self.lock:
            self.jobs[jid] = job
        return job

    def submit(self, job: Job, pdf: Path) -> None:
        job.pdf = pdf
        self.q.put(job)

    def _worker(self) -> None:
        while True:
            job = self.q.get()
            try:
                self._run(job)
            except Exception as exc:  # noqa: BLE001
                job.status = "error"
                job.error = str(exc)
                job.save()
            finally:
                self.q.task_done()

    def _run(self, job: Job) -> None:
        job.status = "running"
        job.started = time.time()
        job.progress = 2
        job.stage = "iniciando"
        job.save()
        cmd = [sys.executable, "-u", str(ROOT / "exportar.py"), str(job.pdf),
               "-o", str(job.out), "--name", job.name]
        proc = subprocess.Popen(
            cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
        )
        assert proc.stdout
        for line in proc.stdout:
            job.log_line(line)
            parse_progress(job, line)
        code = proc.wait()
        job.finished = time.time()
        if code == 0 and (job.out / "json").exists():
            job.status = "done"
            job.progress = 100
            job.stage = "concluído"
        else:
            job.status = "error"
            job.error = f"processo terminou com código {code}"
        job.save()


def parse_progress(job: Job, line: str) -> None:
    def up(val: int, stage: str | None = None) -> None:
        if val > job.progress:
            job.progress = min(val, 99)
        if stage:
            job.stage = stage

    m = re.search(r"pagina[s]? (\d+)", line) or re.search(r"(\d+) pagina", line)
    if m:
        job.pages = int(m.group(1))
    m = re.search(r"\[(\d)/6\]", line)
    if m:
        idx = int(m.group(1))
        up({1: 4, 2: 6, 3: 10, 4: 18, 5: 38, 6: 86}[idx],
           {1: "copiando PDF", 2: "removendo camadas", 3: "pré-processamento",
            4: "OCR", 5: "visão LLM", 6: "consolidando"}[idx])
    if "pag " in line and "chars" in line:
        m = re.search(r"pag (\d+):", line)
        if m and job.pages:
            up(18 + int(18 * int(m.group(1)) / job.pages), f"OCR página {m.group(1)}")
    m = re.search(r"pag (\d+)/(\d+)\.\.\.", line)
    if m:
        up(38 + int(45 * int(m.group(1)) / max(1, int(m.group(2)))),
           f"visão LLM página {m.group(1)}/{m.group(2)}")
    if "[medido] 6b" in line:
        up(86, "grounding no OCR")
    if "[medido] 6c" in line:
        up(90, "re-OCR localizado")
    if "[medido] 6d" in line:
        up(93, "checagens de domínio")
    if "[medido] 7" in line:
        up(96, "análise da IA")
    if "[medido] 8" in line:
        up(99, "gerando relatório")
    if line.startswith("ERRO"):
        job.stage = "erro"


manager = Manager()


# --------------------------------------------------------------------------- #
# Rotas
# --------------------------------------------------------------------------- #
@app.get("/health")
def health():
    return {"ok": True, "jobs": len(manager.jobs)}


@app.get("/", response_class=HTMLResponse)
def index():
    return (ROOT / "web" / "index.html").read_text(encoding="utf-8")


@app.post("/api/jobs")
async def create_job(file: UploadFile = File(...)):
    name = Path(file.filename or "documento.pdf").name
    if not name.lower().endswith(".pdf"):
        raise HTTPException(400, "envie um PDF")
    stem = re.sub(r"[^A-Za-z0-9_-]+", "-", Path(name).stem).strip("-") or "documento"
    job = manager.create(stem)
    dest = job.dir / f"{stem}.pdf"
    total = 0
    with dest.open("wb") as f:
        while chunk := await file.read(1024 * 1024):
            total += len(chunk)
            if total > MAX_BYTES:
                shutil.rmtree(job.dir, ignore_errors=True)
                raise HTTPException(413, "arquivo maior que 80 MB")
            f.write(chunk)
    manager.submit(job, dest)
    return {"id": job.id}


@app.get("/api/jobs")
def list_jobs():
    return [j.meta() for j in sorted(manager.jobs.values(), key=lambda x: -x.created)][:50]


@app.get("/api/jobs/{jid}")
def get_job(jid: str):
    job = manager.jobs.get(jid)
    if not job:
        raise HTTPException(404, "job não encontrado")
    data = job.meta()
    data["log"] = job.log[-120:]
    if job.status == "done":
        data["summary"] = job.summary()
    return JSONResponse(data)


@app.get("/files/{jid}/{path:path}")
def get_file(jid: str, path: str):
    job = manager.jobs.get(jid)
    if not job:
        raise HTTPException(404, "job não encontrado")
    base = job.out.resolve()
    target = (base / path).resolve()
    if base not in target.parents and target != base:
        raise HTTPException(403, "caminho inválido")
    if not target.exists() or not target.is_file():
        raise HTTPException(404, "arquivo não encontrado")
    return FileResponse(target)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("WEB_PORT", "8000")),
                log_level="warning")
