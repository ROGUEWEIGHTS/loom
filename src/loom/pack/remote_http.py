# Depends on: __future__, concurrent.futures, hashlib, http.client, json, os, pathlib, ssl, struct, threading, time, typing, urllib.{error,parse}.
# Provides: Pure-CPU stdlib `RemoteRangeClient` for Hugging Face & generic HTTP(S) byte-range safetensors streaming with persistent TLS keep-alive pooling, cached CDN redirect resolution, header caching, retries, and parallel range fetches.
"""Pure-CPU HTTP(S) byte-range client with keep-alive pooling & CDN redirect caching."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import http.client
import json
import os
from pathlib import Path
import ssl
import struct
import threading
import time
from typing import Any, Callable, Sequence
import urllib.error
import urllib.parse

_DEFAULT_HF_HOST = "https://huggingface.co"
_CDN_TTL_S = 900.0


def resolve_hf_token(explicit: str | None = None) -> str | None:
    """Resolve an optional Hugging Face token from explicit arg, env vars, or local token file."""
    if explicit:
        return explicit.strip()
    for env_k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = os.environ.get(env_k)
        if val and val.strip():
            return val.strip()
    tok_p = Path.home() / ".cache" / "huggingface" / "token"
    if tok_p.is_file():
        txt = tok_p.read_text(encoding="utf-8").strip()
        if txt:
            return txt
    return None


def resolve_repo_base_url(repo_or_url: str, *, revision: str = "main") -> str:
    """Turn a Hugging Face repo ID (`org/name`) or raw HTTP(S) base URL into a file base URL."""
    s = str(repo_or_url).strip().rstrip("/")
    if s.startswith(("http://", "https://")):
        return s
    parts = [urllib.parse.quote(p, safe="") for p in s.split("/") if p]
    if len(parts) < 2:
        raise ValueError(f"Expected HF repo_id 'org/name' or http(s):// URL, got {repo_or_url!r}")
    rev_q = urllib.parse.quote(str(revision), safe="")
    return f"{_DEFAULT_HF_HOST}/{'/'.join(parts)}/resolve/{rev_q}"


class RemoteRangeClient:
    """Thread-safe HTTP(S) Range client with keep-alive pooling, CDN redirect cache, and header cache."""

    def __init__(
        self,
        repo_or_url: str,
        *,
        revision: str = "main",
        token: str | None = None,
        timeout: float = 60.0,
        max_retries: int = 5,
        cache_dir: Path | None = None,
    ):
        self.repo_or_url = str(repo_or_url)
        self.revision = str(revision)
        self.base_url = resolve_repo_base_url(repo_or_url, revision=revision)
        self.token = resolve_hf_token(token)
        self.timeout = float(timeout)
        self.max_retries = max(1, int(max_retries))
        self.cache_dir = Path(cache_dir).expanduser() if cache_dir is not None else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._ssl_ctx = ssl.create_default_context()
        self._lock = threading.Lock()
        self._max_idle_per_host: int = 16
        self._pool: dict[tuple[str, str, int | None], list[http.client.HTTPConnection]] = {}
        self._live_conns: set[http.client.HTTPConnection] = set()
        self._hdr_cache: dict[str, tuple[int, dict[str, Any]]] = {}
        self._resolved_urls: dict[str, tuple[str, float]] = {}
        self.bytes_fetched: int = 0
        self.n_requests: int = 0

    def file_url(self, rel_path: str) -> str:
        rel_clean = "/".join(urllib.parse.quote(p, safe="") for p in rel_path.lstrip("/").split("/"))
        return f"{self.base_url}/{rel_clean}"

    def _get_conn(self, scheme: str, host: str, port: int | None) -> http.client.HTTPConnection:
        key = (scheme, host, port)
        with self._lock:
            bucket = self._pool.get(key)
            if bucket:
                return bucket.pop()
        if scheme == "https":
            conn: http.client.HTTPConnection = http.client.HTTPSConnection(host, port, timeout=self.timeout, context=self._ssl_ctx)
        else:
            conn = http.client.HTTPConnection(host, port, timeout=self.timeout)
        with self._lock:
            self._live_conns.add(conn)
        return conn

    def _return_conn(self, scheme: str, host: str, port: int | None, conn: http.client.HTTPConnection) -> None:
        key = (scheme, host, port)
        close_it = False
        with self._lock:
            bucket = self._pool.setdefault(key, [])
            if len(bucket) < self._max_idle_per_host and conn in self._live_conns:
                bucket.append(conn)
            else:
                self._live_conns.discard(conn)
                close_it = True
        if close_it:
            try:
                conn.close()
            except Exception:
                pass

    def _discard_conn(self, conn: http.client.HTTPConnection) -> None:
        with self._lock:
            self._live_conns.discard(conn)
        try:
            conn.close()
        except Exception:
            pass

    def close(self) -> None:
        with self._lock:
            conns = list(self._live_conns)
            self._live_conns.clear()
            self._pool.clear()
        for c in conns:
            try:
                c.close()
            except Exception:
                pass

    def _http_once(
        self, url: str, *, method: str = "GET", headers: dict[str, str], max_200_bytes: int | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        p = urllib.parse.urlparse(url)
        scheme, host, port = p.scheme.lower(), p.hostname or "", p.port
        path = p.path + (f"?{p.query}" if p.query else "")
        req_hdrs = {"User-Agent": "rogueweights-loom-remote-stream/1.1", "Connection": "keep-alive", **headers}
        host_l = host.lower()
        if self.token and scheme == "https" and (host_l == "huggingface.co" or host_l.endswith(".huggingface.co")) and "Authorization" not in req_hdrs:
            req_hdrs["Authorization"] = f"Bearer {self.token}"
        for tried_fresh in (False, True):
            conn = self._get_conn(scheme, host, port)
            try:
                conn.request(method, path, headers=req_hdrs)
                resp = conn.getresponse()
                resp_hdrs = {k.lower(): v for k, v in resp.getheaders()}
                if int(resp.status) == 200 and max_200_bytes is not None:
                    cl = resp_hdrs.get("content-length")
                    if cl is not None and cl.isdigit() and int(cl) > max_200_bytes:
                        self._discard_conn(conn)
                        raise RuntimeError(f"Server ignored Range header (HTTP 200, Content-Length={cl} > {max_200_bytes})")
                body = resp.read()
                if resp_hdrs.get("connection", "").lower() == "close":
                    self._discard_conn(conn)
                else:
                    self._return_conn(scheme, host, port, conn)
                return int(resp.status), resp_hdrs, body
            except (http.client.HTTPException, OSError):
                self._discard_conn(conn)
                if tried_fresh:
                    raise
        raise RuntimeError(f"Unreachable HTTP error for {url}")

    def _resolve_url(self, rel_path: str, *, force_refresh: bool = False) -> str:
        now = time.monotonic()
        if not force_refresh:
            with self._lock:
                hit = self._resolved_urls.get(rel_path)
            if hit is not None and now - hit[1] < _CDN_TTL_S:
                return hit[0]
        url = self.file_url(rel_path)
        cur = url
        for _ in range(6):
            status, hdrs, _ = self._http_once(cur, method="HEAD", headers={})
            if status in (301, 302, 303, 307, 308) and "location" in hdrs:
                cur = urllib.parse.urljoin(cur, hdrs["location"])
                continue
            if status == 404:
                raise urllib.error.HTTPError(cur, 404, "Not Found", hdrs, None)  # type: ignore[arg-type]
            if status in (200, 206):
                with self._lock:
                    self._resolved_urls[rel_path] = (cur, now)
                return cur
            break
        return url

    def fetch_bytes(
        self,
        rel_path: str,
        *,
        start: int | None = None,
        end_inclusive: int | None = None,
    ) -> bytes:
        """Fetch full file or exact inclusive byte range `[start, end_inclusive]` with keep-alive & retries."""
        expected = None if (start is None or end_inclusive is None) else (int(end_inclusive) - int(start) + 1)
        hdrs: dict[str, str] = {}
        if start is not None:
            hdrs["Range"] = f"bytes={int(start)}-" if end_inclusive is None else f"bytes={int(start)}-{int(end_inclusive)}"

        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                cur = self._resolve_url(rel_path, force_refresh=(attempt > 0)) if start is not None else self.file_url(rel_path)
                for _ in range(6):
                    status, rh, raw = self._http_once(
                        cur, method="GET", headers=hdrs,
                        max_200_bytes=(64 * 1024 * 1024 if start is not None else None),
                    )
                    if status in (301, 302, 303, 307, 308) and "location" in rh:
                        cur = urllib.parse.urljoin(cur, rh["location"])
                        continue
                    break
                if status in (401, 403, 404):
                    if status in (401, 403) and start is not None and attempt == 0:
                        with self._lock:
                            self._resolved_urls.pop(rel_path, None)
                        continue
                    raise urllib.error.HTTPError(cur, status, f"HTTP {status}", rh, None)  # type: ignore[arg-type]
                if status not in (200, 206):
                    raise IOError(f"HTTP {status} for {rel_path}")
                if start is not None and status == 206 and "content-range" in rh:
                    cr = rh["content-range"].strip()
                    if cr.startswith("bytes ") and "-" in cr:
                        cr_start = int(cr.split()[1].split("-")[0])
                        if cr_start != int(start):
                            raise IOError(f"Mismatched Content-Range start {cr_start} != {start} for {rel_path}")
                if start is not None and status == 200:
                    if end_inclusive is not None:
                        if len(raw) > expected:
                            raw = raw[int(start) : int(end_inclusive) + 1]
                    elif int(start) > 0:
                        raw = raw[int(start) :]
                if expected is not None and len(raw) != expected:
                    raise IOError(f"Short range read for {rel_path}[{start}:{end_inclusive}]: got {len(raw)} != {expected}")
                with self._lock:
                    self.bytes_fetched += len(raw)
                    self.n_requests += 1
                return raw
            except urllib.error.HTTPError as e:
                if e.code == 404 or (e.code in (401, 403) and attempt > 0):
                    raise
                last_err = e
            except (http.client.HTTPException, urllib.error.URLError, TimeoutError, IOError, OSError) as e:
                last_err = e
            if attempt + 1 < self.max_retries:
                time.sleep(min(10.0, 0.4 * (2**attempt)))
        raise RuntimeError(f"Failed fetching {rel_path} ({start}..{end_inclusive}) after {self.max_retries} attempts: {last_err}")

    def fetch_optional_bytes(self, rel_path: str) -> bytes | None:
        try:
            return self.fetch_bytes(rel_path)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            raise

    def fetch_json(self, rel_path: str) -> dict[str, Any]:
        return json.loads(self.fetch_bytes(rel_path).decode("utf-8"))

    def fetch_safetensors_header(self, shard_name: str) -> tuple[int, dict[str, Any]]:
        """Fetch ONLY the 8-byte header length + JSON metadata of a remote safetensors shard."""
        with self._lock:
            cached = self._hdr_cache.get(shard_name)
        if cached is not None:
            return cached

        cache_fp: Path | None = None
        if self.cache_dir is not None:
            ns = hashlib.sha256(f"{self.base_url}|{shard_name}".encode("utf-8")).hexdigest()[:16]
            cache_fp = self.cache_dir / f"{ns}__{shard_name.replace('/', '__')}.hdr.json"
            if cache_fp.is_file():
                obj = json.loads(cache_fp.read_text(encoding="utf-8"))
                res = (int(obj["data_base"]), obj["header"])
                with self._lock:
                    self._hdr_cache[shard_name] = res
                return res

        len_raw = self.fetch_bytes(shard_name, start=0, end_inclusive=7)
        hdr_len = int(struct.unpack("<Q", len_raw)[0])
        if hdr_len <= 0 or hdr_len > 256 * 1024 * 1024:
            raise ValueError(f"Invalid safetensors header length {hdr_len} for {shard_name}")
        hdr_raw = self.fetch_bytes(shard_name, start=8, end_inclusive=8 + hdr_len - 1)
        hdr = json.loads(hdr_raw.decode("utf-8"))
        res = (8 + hdr_len, hdr)
        if cache_fp is not None:
            cache_fp.write_text(json.dumps({"data_base": res[0], "header": hdr}), encoding="utf-8")
        with self._lock:
            self._hdr_cache[shard_name] = res
        return res

    def fetch_many_ranges(
        self,
        items: Sequence[tuple[Any, str, int, int]],
        *,
        max_workers: int = 12,
        on_done: Callable[[Any, bytes], None] | None = None,
    ) -> dict[Any, bytes]:
        """Fetch `(tag, rel_path, start, end_inclusive)` ranges concurrently over keep-alive sockets."""
        out: dict[Any, bytes] = {}
        workers = max(1, min(int(max_workers), max(1, len(items))))
        if workers == 1:
            for tag, rel_path, s, e in items:
                raw = self.fetch_bytes(rel_path, start=s, end_inclusive=e)
                if on_done is not None:
                    on_done(tag, raw)
                else:
                    out[tag] = raw
            return out

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(self.fetch_bytes, rel_path, start=s, end_inclusive=e): tag for tag, rel_path, s, e in items}
            for fut in as_completed(futs):
                tag = futs[fut]
                raw = fut.result()
                if on_done is not None:
                    on_done(tag, raw)
                else:
                    out[tag] = raw
        return out

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {"n_requests": int(self.n_requests), "bytes_fetched": int(self.bytes_fetched), "mb_fetched": round(self.bytes_fetched / 1e6, 2)}
