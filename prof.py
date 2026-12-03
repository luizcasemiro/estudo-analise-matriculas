#!/usr/bin/env python3
"""Medidor de tempo, CPU e RAM por etapa do pipeline."""

from __future__ import annotations

import csv
import json
import os
import platform
import resource
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import psutil


def _tree_cpu_rss(proc: psutil.Process) -> tuple[float, int]:
    """Soma CPU (s) e RSS (bytes) do processo + filhos."""
    procs = [proc]
    try:
        procs += proc.children(recursive=True)
    except psutil.Error:
        pass
    cpu = 0.0
    rss = 0
    for p in procs:
        try:
            t = p.cpu_times()
            cpu += t.user + t.system
            rss += p.memory_info().rss
        except psutil.Error:
            continue
    return cpu, rss


def _gpu_env() -> dict:
    """Confirma que o pipeline roda em CPU (sem CUDA/OpenCL)."""
    info = {"opencl_habilitado": None, "cuda_no_build": None, "gpu_local": None,
            "libs_gpu": []}
    try:
        import cv2
        info["opencl_habilitado"] = bool(cv2.ocl.useOpenCL())
        info["cuda_no_build"] = "CUDA:                        YES" in cv2.getBuildInformation()
    except Exception:
        pass
    try:
        info["gpu_local"] = bool(subprocess.run(["nvidia-smi", "-L"],
                                                capture_output=True, timeout=5).returncode == 0)
    except Exception:
        info["gpu_local"] = False
    for mod in ("torch", "onnxruntime", "cupy", "tensorflow", "paddle"):
        try:
            __import__(mod)
            info["libs_gpu"].append(mod)
        except Exception:
            continue
    return info


class Profiler:
    def __init__(self, outdir: Path, interval: float = 0.05):
        self.outdir = Path(outdir)
        self.outdir.mkdir(parents=True, exist_ok=True)
        self.interval = interval
        self.proc = psutil.Process()
        self.stages: list[dict] = []
        self.samples: list[tuple] = []
        self._cur: dict | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.t0 = 0.0
        self.peak_rss = 0

    # ------------------------------------------------------------------ #
    def start(self) -> None:
        self.t0 = time.perf_counter()
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    @contextmanager
    def stage(self, name: str):
        self._begin(name)
        try:
            yield
        finally:
            self._end()

    # ------------------------------------------------------------------ #
    def _begin(self, name: str) -> None:
        self_ru = resource.getrusage(resource.RUSAGE_SELF)
        child_ru = resource.getrusage(resource.RUSAGE_CHILDREN)
        self._cur = {
            "name": name,
            "t0": time.perf_counter(),
            "wall0": time.time(),
            "cpu_self0": self_ru.ru_utime + self_ru.ru_stime,
            "cpu_child0": child_ru.ru_utime + child_ru.ru_stime,
            "rss": [],
            "pct": [],
        }

    def _end(self) -> None:
        cur = self._cur
        if not cur:
            return
        dur = time.perf_counter() - cur["t0"]
        self_ru = resource.getrusage(resource.RUSAGE_SELF)
        child_ru = resource.getrusage(resource.RUSAGE_CHILDREN)
        cpu_self = (self_ru.ru_utime + self_ru.ru_stime) - cur["cpu_self0"]
        cpu_child = (child_ru.ru_utime + child_ru.ru_stime) - cur["cpu_child0"]
        peak = max(cur["rss"]) if cur["rss"] else 0
        stage = {
            "etapa": cur["name"],
            "inicio": time.strftime("%H:%M:%S", time.localtime(cur["wall0"])),
            "duracao_s": round(dur, 3),
            "cpu_self_s": round(cpu_self, 3),
            "cpu_filhos_s": round(cpu_child, 3),
            "cpu_total_s": round(cpu_self + cpu_child, 3),
            "cpu_pct_medio": round(sum(cur["pct"]) / len(cur["pct"]), 1) if cur["pct"] else 0.0,
            "ram_pico_mb": round(peak / 1048576, 1),
        }
        self.stages.append(stage)
        self.peak_rss = max(self.peak_rss, peak)
        self._cur = None
        print(f"      [medido] {stage['etapa']}: {stage['duracao_s']:.1f}s | "
              f"CPU {stage['cpu_total_s']:.1f}s | RAM pico {stage['ram_pico_mb']:.0f}MB")

    # ------------------------------------------------------------------ #
    def _sample_loop(self) -> None:
        last_t = time.perf_counter()
        last_cpu = _tree_cpu_rss(self.proc)[0]
        while not self._stop.wait(self.interval):
            now = time.perf_counter()
            cpu, rss = _tree_cpu_rss(self.proc)
            dt = now - last_t
            pct = ((cpu - last_cpu) / dt * 100.0) if dt > 0 else 0.0
            last_t, last_cpu = now, cpu
            with self._lock:
                name = self._cur["name"] if self._cur else "(meta)"
                self.samples.append((round(now - self.t0, 3), name, round(rss / 1048576, 1), round(pct, 1)))
                if self._cur is not None:
                    self._cur["rss"].append(rss)
                    self._cur["pct"].append(pct)
                self.peak_rss = max(self.peak_rss, rss)

    # ------------------------------------------------------------------ #
    def write(self, meta: dict | None = None) -> Path:
        total_wall = time.perf_counter() - self.t0
        self_ru = resource.getrusage(resource.RUSAGE_SELF)
        child_ru = resource.getrusage(resource.RUSAGE_CHILDREN)
        total_cpu = (self_ru.ru_utime + self_ru.ru_stime) + (child_ru.ru_utime + child_ru.ru_stime)

        with (self.outdir / "samples.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["t_s", "etapa", "ram_mb", "cpu_pct"])
            w.writerows(self.samples)

        dados = {
            "ambiente": {
                "python": platform.python_version(),
                "plataforma": platform.platform(),
                "cpus": os.cpu_count(),
                "ram_total_mb": round(psutil.virtual_memory().total / 1048576, 0),
                "carga_inicio": [round(x, 2) for x in os.getloadavg()],
                **_gpu_env(),
            },
            "meta": meta or {},
            "total": {
                "duracao_s": round(total_wall, 2),
                "cpu_self_s": round(self_ru.ru_utime + self_ru.ru_stime, 2),
                "cpu_filhos_s": round(child_ru.ru_utime + child_ru.ru_stime, 2),
                "cpu_total_s": round(total_cpu, 2),
                "cpu_pct_medio": round(total_cpu / total_wall * 100, 1) if total_wall else 0,
                "ram_pico_mb": round(self.peak_rss / 1048576, 1),
            },
            "etapas": self.stages,
        }
        (self.outdir / "benchmark.json").write_text(
            json.dumps(dados, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        linhas = [
            "# Medições do pipeline",
            "",
            f"- **Duração total:** {dados['total']['duracao_s']:.2f} s",
            f"- **CPU total (self + filhos):** {dados['total']['cpu_total_s']:.2f} s"
            f" ({dados['total']['cpu_pct_medio']:.0f}% de 1 núcleo em média)",
            f"- **RAM pico (processo + filhos):** {dados['total']['ram_pico_mb']:.0f} MB",
            "",
            "| # | Etapa | Tempo (s) | CPU self (s) | CPU filhos (s) | CPU % médio | RAM pico (MB) |",
            "|---|-------|-----------|--------------|----------------|-------------|----------------|",
        ]
        for i, s in enumerate(self.stages, 1):
            linhas.append(
                f"| {i} | {s['etapa']} | {s['duracao_s']:.2f} | {s['cpu_self_s']:.2f} | "
                f"{s['cpu_filhos_s']:.2f} | {s['cpu_pct_medio']:.0f}% | {s['ram_pico_mb']:.0f} |"
            )
        linhas.append("")
        linhas.append("Amostras brutas (50 ms): `samples.csv`. Dados completos: `benchmark.json`.")
        (self.outdir / "benchmark.md").write_text("\n".join(linhas), encoding="utf-8")
        return self.outdir / "benchmark.md"
