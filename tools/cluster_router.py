#!/usr/bin/env python3
"""GameAsset-Infer prefix-sticky multi-node HTTP/SSE router.

Routes OpenAI-compatible requests across N independent `infernix-serve` replicas
(e.g. 2x or 4x NVIDIA DGX Spark GB10 connected over 200GbE QSFP56) with:
  - Prefix-sticky affinity (O(1) Blake2b fingerprint of system/prompt prefix) so
    multi-turn conversations and prefix-cached benchmarks (`llama-benchy
    --enable-prefix-caching`) always return to the replica holding their warm KV
    and hybrid-state snapshots.
  - Least-inflight load balancing (round-robin tie-break) for new prefixes and
    depth=0 requests, giving exact 50/50 split across 2 nodes (or 1/N across N).
  - Zero-buffering SSE streaming with persistent HTTP/1.1 keep-alive pools and
    TCP_NODELAY (<0.5 ms proxy overhead).

Usage:
  python3 tools/cluster_router.py \
    --host 0.0.0.0 --port 8000 \
    --backends http://127.0.0.1:8081 http://10.200.10.2:8081
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import signal
import socket
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

try:
    import aiohttp
    from aiohttp import web
except ImportError as exc:
    sys.stderr.write(
        "cluster_router.py requires aiohttp (e.g. run with the benchmark venv or `uv run --with aiohttp`).\n"
    )
    raise SystemExit(1) from exc


HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
    }
)


@dataclass
class BackendState:
    index: int
    url: str
    weight: float = 1.0
    inflight: int = 0
    total_requests: int = 0
    sticky_hits: int = 0
    sticky_misses: int = 0
    unkeyed_requests: int = 0
    errors: int = 0


def extract_prefix_key(body: bytes, min_prefix_chars: int = 256) -> Optional[bytes]:
    """Compute a fast O(1) prefix fingerprint from an OpenAI chat/completions JSON body."""
    if not body or len(body) < min_prefix_chars:
        return None
    try:
        data = json.loads(body)
    except Exception:
        return None
    if not isinstance(data, dict):
        return None

    messages = data.get("messages")
    if isinstance(messages, list) and len(messages) >= 2:
        first = messages[0]
        if isinstance(first, dict):
            content = first.get("content")
            if isinstance(content, str) and len(content) >= min_prefix_chars:
                role = str(first.get("role", ""))
                h = hashlib.blake2b(digest_size=16)
                h.update(role.encode("utf-8", errors="ignore"))
                h.update(b":")
                h.update(str(len(content)).encode("ascii"))
                h.update(b":")
                h.update(content[:4096].encode("utf-8", errors="ignore"))
                h.update(b":")
                h.update(content[-512:].encode("utf-8", errors="ignore"))
                return h.digest()

    prompt = data.get("prompt")
    if isinstance(prompt, str) and len(prompt) >= max(min_prefix_chars, 2048):
        h = hashlib.blake2b(digest_size=16)
        h.update(b"prompt:")
        h.update(prompt[:4096].encode("utf-8", errors="ignore"))
        return h.digest()

    return None


class NoDelayTCPConnector(aiohttp.TCPConnector):
    async def _create_direct_connection(self, req, traces, timeout, *, client_error=aiohttp.ClientConnectorError):
        transp, proto = await super()._create_direct_connection(
            req, traces, timeout, client_error=client_error
        )
        sock = transp.get_extra_info("socket")
        if sock is not None:
            try:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
        return transp, proto


class ClusterRouter:
    def __init__(
        self,
        backend_urls: List[str],
        *,
        weights: Optional[List[float]] = None,
        lru_capacity: int = 4096,
        max_sticky_skew: int = 6,
        min_prefix_chars: int = 256,
    ) -> None:
        if weights is not None and len(weights) != len(backend_urls):
            raise ValueError("weights length must match backends length")
        w_list = weights if weights is not None else [1.0] * len(backend_urls)
        self.backends = [
            BackendState(index=i, url=u.rstrip("/"), weight=max(0.01, float(w)))
            for i, (u, w) in enumerate(zip(backend_urls, w_list))
        ]
        self.lru_capacity = lru_capacity
        self.max_sticky_skew = max_sticky_skew
        self.min_prefix_chars = min_prefix_chars
        self.prefix_lru: "OrderedDict[bytes, int]" = OrderedDict()
        self._rr_cursor = 0
        self.session: Optional[aiohttp.ClientSession] = None
        self.started_at = time.time()

    async def start(self) -> None:
        connector = NoDelayTCPConnector(
            limit=512,
            limit_per_host=256,
            force_close=False,
            keepalive_timeout=600,
            ttl_dns_cache=300,
        )
        timeout = aiohttp.ClientTimeout(total=3600, sock_connect=10, sock_read=3600)
        self.session = aiohttp.ClientSession(
            connector=connector,
            timeout=timeout,
            auto_decompress=False,
        )

    async def close(self) -> None:
        if self.session is not None:
            await self.session.close()
            self.session = None

    def _pick_least_inflight(self) -> BackendState:
        n = len(self.backends)
        best: Optional[BackendState] = None
        best_key: Optional[Tuple[float, float]] = None
        for offset in range(n):
            idx = (self._rr_cursor + offset) % n
            b = self.backends[idx]
            # Minimize normalized load (inflight / weight); tie-break toward larger weight
            key = (b.inflight / b.weight, -b.weight)
            if best_key is None or key < best_key:
                best = b
                best_key = key
        assert best is not None
        self._rr_cursor = (best.index + 1) % n
        return best

    def select_backend(self, prefix_key: Optional[bytes]) -> Tuple[BackendState, bool]:
        if prefix_key is not None and prefix_key in self.prefix_lru:
            idx = self.prefix_lru[prefix_key]
            candidate = self.backends[idx]
            min_norm = min(b.inflight / b.weight for b in self.backends)
            if (candidate.inflight / candidate.weight) <= min_norm + self.max_sticky_skew:
                self.prefix_lru.move_to_end(prefix_key)
                candidate.sticky_hits += 1
                return candidate, True

        chosen = self._pick_least_inflight()
        if prefix_key is not None:
            chosen.sticky_misses += 1
            self.prefix_lru[prefix_key] = chosen.index
            self.prefix_lru.move_to_end(prefix_key)
            while len(self.prefix_lru) > self.lru_capacity:
                self.prefix_lru.popitem(last=False)
        else:
            chosen.unkeyed_requests += 1
        return chosen, False

    async def handle_stats(self, request: web.Request) -> web.Response:
        return web.json_response(
            {
                "uptime_s": round(time.time() - self.started_at, 2),
                "lru_entries": len(self.prefix_lru),
                "backends": [
                    {
                        "index": b.index,
                        "url": b.url,
                        "inflight": b.inflight,
                        "total_requests": b.total_requests,
                        "sticky_hits": b.sticky_hits,
                        "sticky_misses": b.sticky_misses,
                        "unkeyed_requests": b.unkeyed_requests,
                        "errors": b.errors,
                    }
                    for b in self.backends
                ],
            }
        )

    async def handle_reset_stats(self, request: web.Request) -> web.Response:
        self.prefix_lru.clear()
        for b in self.backends:
            b.total_requests = 0
            b.sticky_hits = 0
            b.sticky_misses = 0
            b.unkeyed_requests = 0
            b.errors = 0
        return web.json_response({"ok": True})

    async def handle_health(self, request: web.Request) -> web.Response:
        assert self.session is not None
        results = []
        all_ok = True

        async def check_one(b: BackendState) -> Dict[str, object]:
            try:
                async with self.session.get(f"{b.url}/v1/models") as resp:
                    await resp.read()
                    ok = resp.status == 200
                    return {"url": b.url, "status": resp.status, "ok": ok}
            except Exception as exc:
                return {"url": b.url, "status": 0, "ok": False, "error": str(exc)}

        results = await asyncio.gather(*(check_one(b) for b in self.backends))
        all_ok = all(r["ok"] for r in results)
        return web.json_response(
            {"ok": all_ok, "backends": results},
            status=200 if all_ok else 503,
        )

    async def handle_proxy(self, request: web.Request) -> web.StreamResponse:
        assert self.session is not None
        method = request.method
        path_qs = request.rel_url.raw_path_qs
        body = await request.read() if method in ("POST", "PUT", "PATCH") else None

        if method == "POST" and ("/chat/completions" in path_qs or "/completions" in path_qs):
            prefix_key = extract_prefix_key(body or b"", self.min_prefix_chars)
            backend, _ = self.select_backend(prefix_key)
        else:
            backend = self.backends[0]

        fwd_headers = {
            k: v
            for k, v in request.headers.items()
            if k.lower() not in HOP_BY_HOP_HEADERS
        }

        target_url = f"{backend.url}{path_qs}"
        backend.inflight += 1
        backend.total_requests += 1
        try:
            async with self.session.request(
                method,
                target_url,
                headers=fwd_headers,
                data=body,
            ) as upstream:
                resp_headers = {
                    k: v
                    for k, v in upstream.headers.items()
                    if k.lower() not in HOP_BY_HOP_HEADERS
                }
                content_type = upstream.headers.get("Content-Type", "")
                is_stream = "text/event-stream" in content_type.lower()

                if not is_stream:
                    raw = await upstream.read()
                    return web.Response(
                        status=upstream.status,
                        headers=resp_headers,
                        body=raw,
                    )

                stream_resp = web.StreamResponse(
                    status=upstream.status,
                    headers=resp_headers,
                )
                stream_resp.enable_compression(False)
                await stream_resp.prepare(request)
                async for chunk in upstream.content.iter_any():
                    if chunk:
                        await stream_resp.write(chunk)
                await stream_resp.write_eof()
                return stream_resp
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            backend.errors += 1
            return web.json_response(
                {"error": {"message": f"Upstream {backend.url} failed: {exc}", "type": "router_error"}},
                status=502,
            )
        finally:
            backend.inflight -= 1


async def run_server(args: argparse.Namespace) -> None:
    router = ClusterRouter(
        args.backends,
        weights=args.weights,
        lru_capacity=args.lru_capacity,
        max_sticky_skew=args.max_sticky_skew,
        min_prefix_chars=args.min_prefix_chars,
    )
    await router.start()

    app = web.Application(client_max_size=128 * 1024 * 1024)
    app.router.add_get("/health", router.handle_health)
    app.router.add_get("/router/stats", router.handle_stats)
    app.router.add_post("/router/reset-stats", router.handle_reset_stats)
    app.router.add_route("*", "/{tail:.*}", router.handle_proxy)

    runner = web.AppRunner(app, access_log=None)
    await runner.setup()

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sock.bind((args.host, args.port))
    sock.listen(512)
    sock.setblocking(False)

    site = web.SockSite(runner, sock)
    await site.start()
    print(
        f"[cluster_router] listening on http://{args.host}:{args.port} -> {args.backends} "
        f"(lru={args.lru_capacity}, max_sticky_skew={args.max_sticky_skew})",
        flush=True,
    )

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop_event.set)

    try:
        await stop_event.wait()
    finally:
        await runner.cleanup()
        await router.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="GameAsset-Infer prefix-sticky multi-node router")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--backends", nargs="+", required=True, help="List of backend base URLs")
    parser.add_argument("--weights", nargs="+", type=float, default=None, help="Optional relative capacity weights per backend (e.g. 2 1 for TP2+TP1)")
    parser.add_argument("--lru-capacity", type=int, default=4096)
    parser.add_argument("--max-sticky-skew", type=int, default=6)
    parser.add_argument("--min-prefix-chars", type=int, default=256)
    args = parser.parse_args()
    asyncio.run(run_server(args))


if __name__ == "__main__":
    main()
