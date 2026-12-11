from __future__ import annotations

import importlib
import json
import os
import subprocess
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

# datasets/gradio read these at import time; keep test caches out of $HOME.
_CACHE = Path(tempfile.mkdtemp(prefix="vg-test-cache-"))
os.environ["HF_DATASETS_CACHE"] = str(_CACHE / "datasets")
os.environ["GRADIO_TEMP_DIR"] = str(_CACHE / "gradio")

import pytest  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
PROMPTS = REPO / "trainning" / "prompts"
BASE_MODEL = Path("/mnt/sdh1/tienpq/projects/qwen/models/Qwen3-VL-2B-Instruct")

IMPLS = tuple(name.strip() for name in os.environ.get("VG_IMPLS", "legacy,refactor").split(",") if name.strip())


@pytest.fixture(params=IMPLS)
def impl(request):
    """The same contract, served by trainning/*.py and by the vision_guard package."""
    return importlib.import_module(f"impls.{request.param}")


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return path


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def touch(path: Path, data: bytes = b"") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


class VllmStub:
    """OpenAI-style /v1/chat/completions on localhost. ``reply`` maps a request payload to content."""

    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.reply = lambda payload: '{"violation": false}'
        self.status = 200
        self._lock = threading.Lock()
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                payload = json.loads(self.rfile.read(length))
                with stub._lock:
                    stub.requests.append(payload)
                if stub.status != 200:
                    body = b"boom"
                    self.send_response(stub.status)
                else:
                    content = stub.reply(payload)
                    body = json.dumps(
                        {
                            "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                        }
                    ).encode()
                    self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def vllm():
    stub = VllmStub()
    yield stub
    stub.close()


@pytest.fixture(scope="session")
def real_clip(tmp_path_factory) -> Path:
    """A 4 second 64x64 H.264 clip for code that runs ffprobe/ffmpeg."""
    path = tmp_path_factory.mktemp("clip") / "src.mp4"
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=duration=4:size=64x64:rate=10",
            "-pix_fmt", "yuv420p", str(path),
        ],
        check=True,
    )
    return path
