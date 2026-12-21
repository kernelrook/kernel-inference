"""Kernel-inference web console: live engine dashboard + chat playground.

Proxies the local `ki serve` engine (OpenAI-compatible) and serves the
static console. Engine traffic stays on loopback.

Run:
    ./web/start.sh
    # or, from the repo root:
    .venv/bin/uvicorn web.app:app --host 0.0.0.0 --port 8090
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import httpx2
from fastapi import FastAPI, Query, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .benchmarks import (
    BENCHMARK_PROTOCOL,
    benchmark_catalog,
    benchmark_run_summary,
    get_benchmark,
    list_benchmark_runs,
    load_benchmark_run,
    save_benchmark_run,
)

# Official default is 1919; 30000 is used by some local serve scripts.
_DEFAULT_PORTS = (1919, 30000)
BENCH_DIR = Path(os.environ.get("FT_BENCH_DIR", "~/.cache/freetoken/benchbw")).expanduser()
BENCHMARK_RUN_DIR = Path(
    os.environ.get("FT_BENCHMARK_RUN_DIR", "~/.cache/freetoken/benchmark-runs")
).expanduser()
ROOT = Path(__file__).resolve().parent
ASSETS = ROOT.parent / "assets"
STATIC = ROOT / "static"

app = FastAPI(title="Kernel-inference Web Console", version="0.1.0")
client = httpx2.AsyncClient(timeout=httpx2.Timeout(300.0, connect=2.0))
_engine_url: str | None = None


def engine_candidates() -> list[str]:
    urls: list[str] = []
    env = os.environ.get("FT_ENGINE_URL", "").strip().rstrip("/")
    if env:
        urls.append(env)
    ports = os.environ.get("FT_ENGINE_PORTS", "")
    port_list = [p.strip() for p in ports.split(",") if p.strip()] if ports else [str(p) for p in _DEFAULT_PORTS]
    for port in port_list:
        urls.append(f"http://127.0.0.1:{port}")
    seen: set[str] = set()
    out: list[str] = []
    for url in urls:
        if url not in seen:
            seen.add(url)
            out.append(url)
    return out


async def _probe(url: str) -> bool:
    try:
        r = await client.get(f"{url}/health")
        return r.status_code < 500
    except Exception:
        return False


async def resolve_engine() -> str | None:
    """Return a live engine origin, probing FT_ENGINE_URL then known ports."""
    global _engine_url
    ordered: list[str] = []
    if _engine_url:
        ordered.append(_engine_url)
    for url in engine_candidates():
        if url not in ordered:
            ordered.append(url)
    for url in ordered:
        if await _probe(url):
            _engine_url = url
            return url
    _engine_url = None
    return None


def _down(extra: dict | None = None, status: int = 502) -> JSONResponse:
    body = {"error": "engine unreachable", "tried": engine_candidates()}
    if extra:
        body.update(extra)
    return JSONResponse(body, status_code=status)


async def _engine_json(path: str) -> JSONResponse:
    url = await resolve_engine()
    if not url:
        return _down()
    try:
        r = await client.get(f"{url}{path}")
        data = r.json()
        if isinstance(data, dict):
            data.setdefault("engine_url", url)
        return JSONResponse(data, status_code=r.status_code)
    except Exception as e:
        return _down({"error": str(e), "engine_url": url})


@app.get("/api/status")
async def api_status():
    tried = engine_candidates()
    url = await resolve_engine()
    if not url:
        return {"ok": False, "engine_url": None, "tried": tried, "health": None}
    try:
        r = await client.get(f"{url}/health")
        health = r.json()
        st = health.get("status")
        return {
            "ok": r.status_code == 200 and st in ("ok", "loading"),
            "engine_url": url,
            "tried": tried,
            "health": health,
        }
    except Exception as e:
        return {"ok": False, "engine_url": url, "tried": tried, "health": None, "error": str(e)}


@app.get("/api/health")
async def api_health():
    return await _engine_json("/health")


@app.get("/api/models")
async def api_models():
    return await _engine_json("/v1/models")


@app.get("/api/stats")
async def api_stats():
    return await _engine_json("/v1/stats")


@app.get("/api/requests")
async def api_requests(since: int = Query(0), limit: int = Query(50)):
    limit = max(1, min(limit, 200))
    return await _engine_json(f"/v1/requests?since={since}&limit={limit}")


@app.get("/api/cache")
async def api_cache():
    return await _engine_json("/v1/cache/status")


@app.post("/api/cache/rebuild")
async def api_cache_rebuild(request: Request):
    url = await resolve_engine()
    if not url:
        return _down()
    body = await request.json()
    try:
        r = await client.post(
            f"{url}/v1/cache/rebuild",
            json=body,
            timeout=httpx2.Timeout(360.0, connect=5.0),
        )
        data = r.json()
        if isinstance(data, dict):
            data.setdefault("engine_url", url)
        return JSONResponse(data, status_code=r.status_code)
    except Exception as e:
        return _down({"error": str(e), "engine_url": url})


@app.get("/api/benchmarks")
async def api_benchmarks():
    return {
        "count": len(benchmark_catalog()),
        "protocol": dict(BENCHMARK_PROTOCOL),
        "prompts": benchmark_catalog(),
    }


@app.post("/api/benchmarks/runs", status_code=201)
async def api_save_benchmark_run(request: Request):
    try:
        body = await request.json()
    except (json.JSONDecodeError, UnicodeDecodeError):
        return JSONResponse({"error": "request body must be valid JSON"}, status_code=400)
    if not isinstance(body, dict):
        return JSONResponse({"error": "request body must be a JSON object"}, status_code=400)
    try:
        document = save_benchmark_run(body, BENCHMARK_RUN_DIR)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=422)
    except OSError as exc:
        return JSONResponse({"error": f"could not save benchmark run: {exc}"}, status_code=500)

    summary = benchmark_run_summary(document)
    summary["directory"] = str(BENCHMARK_RUN_DIR)
    return JSONResponse(summary, status_code=201)


@app.get("/api/benchmarks/runs")
async def api_list_benchmark_runs():
    runs = list_benchmark_runs(BENCHMARK_RUN_DIR)
    return {
        "directory": str(BENCHMARK_RUN_DIR),
        "count": len(runs),
        "runs": runs,
    }


@app.get("/api/benchmarks/runs/{run_id}")
async def api_get_benchmark_run(run_id: str):
    try:
        return load_benchmark_run(run_id, BENCHMARK_RUN_DIR)
    except ValueError as exc:
        return JSONResponse({"error": str(exc), "run_id": run_id}, status_code=422)
    except FileNotFoundError:
        return JSONResponse({"error": "benchmark run not found", "run_id": run_id}, status_code=404)
    except (OSError, json.JSONDecodeError) as exc:
        return JSONResponse({"error": f"could not read benchmark run: {exc}"}, status_code=500)


@app.post("/api/benchmarks/{benchmark_id}/start")
async def api_start_benchmark(benchmark_id: str, request: Request):
    benchmark = get_benchmark(benchmark_id)
    if benchmark is None:
        return JSONResponse(
            {"error": "unknown benchmark", "benchmark_id": benchmark_id},
            status_code=404,
        )

    url = await resolve_engine()
    if not url:
        return _down({"benchmark_id": benchmark_id})

    try:
        body = await request.json()
    except (json.JSONDecodeError, UnicodeDecodeError):
        body = {}
    if not isinstance(body, dict):
        return JSONResponse({"error": "request body must be a JSON object"}, status_code=400)

    model = body.get("model", "model")
    if not isinstance(model, str) or not model.strip():
        return JSONResponse({"error": "model must be a non-empty string"}, status_code=400)

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": benchmark.prompt}],
        "stream": True,
        **BENCHMARK_PROTOCOL,
    }
    target = f"{url}/v1/chat/completions"

    async def gen():
        async with client.stream(
            "POST",
            target,
            json=payload,
            headers={"Content-Type": "application/json"},
        ) as response:
            async for chunk in response.aiter_bytes():
                yield chunk

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Benchmark-ID": benchmark.id,
            "X-Benchmark-Label": benchmark.label,
        },
    )


@app.get("/api/bench")
async def api_bench():
    results = []
    for f in sorted(BENCH_DIR.glob("*.json")):
        try:
            results.append(json.loads(f.read_text()))
        except Exception as e:
            results.append({"file": f.name, "error": str(e)})
    return {"bench_dir": str(BENCH_DIR), "runs": results}


@app.post("/api/chat")
async def api_chat(request: Request):
    url = await resolve_engine()
    if not url:
        return _down()
    body = await request.json()
    stream = bool(body.get("stream", True))
    body["stream"] = stream
    headers = {"Content-Type": "application/json"}
    target = f"{url}/v1/chat/completions"
    try:
        if stream:
            async def gen():
                async with client.stream("POST", target, json=body, headers=headers) as r:
                    async for chunk in r.aiter_bytes():
                        yield chunk

            return StreamingResponse(gen(), media_type="text/event-stream")
        r = await client.post(target, json=body, headers=headers)
        return JSONResponse(r.json(), status_code=r.status_code)
    except Exception as e:
        return _down({"error": str(e), "engine_url": url})


if ASSETS.is_dir():
    app.mount("/assets", StaticFiles(directory=ASSETS), name="assets")
app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
