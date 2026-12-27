from __future__ import annotations

import asyncio
import os
import socket
from pathlib import Path
from typing import Optional

import httpx

from .openai_compat import OpenAICompatModel


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class LlamaCppServer:
    """Context manager for a local llama.cpp server with vision (and optional video)."""

    def __init__(
        self,
        binary: str,
        model_path: str,
        mmproj_path: Optional[str] = None,
        ctx_size: int = 8192,
        threads: int = 2,
        n_gpu_layers: int = 0,
        extra_args: Optional[list[str]] = None,
        startup_timeout_s: float = 180.0,
        log_path: str = "/tmp/corollary_llama_server.log",
    ):
        self.binary = binary
        self.model_path = model_path
        self.mmproj_path = mmproj_path
        self.ctx_size = ctx_size
        self.threads = threads
        self.n_gpu_layers = n_gpu_layers
        self.extra_args = list(extra_args) if extra_args is not None else ["-b", "4096", "-ub", "4096", "--reasoning-budget", "0", "--video-fps", "4"]
        self.startup_timeout_s = startup_timeout_s
        self.log_path = log_path
        self.port = find_free_port()
        self.proc: Optional[asyncio.subprocess.Process] = None
        self._log_file = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def client(self, **kw) -> OpenAICompatModel:
        # Prefer client-side deterministic PIL resize before encoding to bounding box pixel hints.
        # Keeping min/max pixels off by default maximizes compatibility with llama.cpp/vLLM endpoints.
        kw.setdefault("stream", True)
        kw.setdefault("timeout_s", 180.0)
        return OpenAICompatModel(self.base_url, model="local-gguf", **kw)

    async def start(self) -> "LlamaCppServer":
        if not os.path.isfile(self.binary):
            raise FileNotFoundError(f"llama-server binary not found at {self.binary}. Set COROLLARY_LLAMA_BIN or run scripts/setup_local_models.py")
        if not os.path.isfile(self.model_path):
            raise FileNotFoundError(f"GGUF model not found at {self.model_path}. Set COROLLARY_QWEN_GGUF or run scripts/setup_local_models.py")
        cmd = [
            self.binary,
            "-m", self.model_path,
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "-c", str(self.ctx_size),
            "-t", str(self.threads),
            "-ngl", str(self.n_gpu_layers),
        ]
        if self.mmproj_path:
            cmd += ["--mmproj", self.mmproj_path]
        cmd += self.extra_args
        self._log_file = open(self.log_path, "w")
        self.proc = await asyncio.create_subprocess_exec(
            *cmd, stdout=self._log_file, stderr=self._log_file,
        )
        t0 = asyncio.get_running_loop().time()
        async with httpx.AsyncClient(timeout=3.0) as client:
            while asyncio.get_running_loop().time() - t0 < self.startup_timeout_s:
                if self.proc.returncode is not None:
                    txt = Path(self.log_path).read_text(errors="ignore")[-2000:]
                    raise RuntimeError(f"llama-server exited early rc={self.proc.returncode}:\n{txt}")
                try:
                    r = await client.get(f"http://127.0.0.1:{self.port}/health")
                    if r.status_code == 200:
                        return self
                except Exception:
                    pass
                await asyncio.sleep(0.5)
        raise TimeoutError(f"llama-server did not become healthy within {self.startup_timeout_s}s")

    async def stop(self) -> None:
        if self.proc and self.proc.returncode is None:
            self.proc.terminate()
            try:
                await asyncio.wait_for(self.proc.wait(), timeout=8.0)
            except asyncio.TimeoutError:
                self.proc.kill()
                await self.proc.wait()
        self.proc = None
        if self._log_file:
            self._log_file.close()
            self._log_file = None

    async def __aenter__(self) -> "LlamaCppServer":
        return await self.start()

    async def __aexit__(self, *exc) -> None:
        await self.stop()
