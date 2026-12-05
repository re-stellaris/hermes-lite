"""Network tool. Deferred by default: egress is a high-risk action."""

from __future__ import annotations

import ipaddress
import socket
import urllib.error
import urllib.parse
import urllib.request

from ..risk import Risk
from .spec import ToolContext, ToolResult, ToolSpec, object_schema

MAX_BODY = 200_000


def _is_private_host(host: str) -> bool:
    lowered = host.lower().strip("[]")
    if lowered in {"localhost", "127.0.0.1", "::1", "0.0.0.0"} or lowered.endswith(".local"):
        return True
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        return False
    for info in infos:
        address = info[4][0]
        try:
            ip = ipaddress.ip_address(address)
        except ValueError:
            continue
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            return True
    return False


def http_get(args: dict, ctx: ToolContext) -> ToolResult:
    url = str(args.get("url") or "").strip()
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return ToolResult.failure("url must be absolute http(s)")
    if _is_private_host(parsed.hostname):
        return ToolResult.failure("refusing to fetch private/loopback hosts (SSRF guard)")
    timeout = min(60.0, max(1.0, float(args.get("timeout_s") or 20)))
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "hermes-lite/0.1 (+local agent)", "Accept": "*/*"},
        method="GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            body = resp.read(MAX_BODY + 1)
            charset = resp.headers.get_content_charset() or "utf-8"
            content_type = resp.headers.get("Content-Type", "")
            status = resp.status
    except urllib.error.HTTPError as exc:
        return ToolResult.failure(f"HTTP {exc.code} for {url}")
    except (urllib.error.URLError, socket.timeout, TimeoutError, OSError) as exc:
        return ToolResult.failure(f"fetch failed: {exc}")
    try:
        text = body[:MAX_BODY].decode(charset, errors="replace")
    except LookupError:
        text = body[:MAX_BODY].decode("utf-8", errors="replace")
    truncated = len(body) > MAX_BODY
    if not any(t in content_type.lower() for t in ("text", "json", "xml", "javascript")):
        return ToolResult.failure(f"unsupported content-type {content_type!r}; only text-like bodies are returned")
    header = f"HTTP {status} · {content_type} · {len(body)} bytes"
    suffix = "\n[body truncated]" if truncated else ""
    return ToolResult.success(f"{header}\n{url}\n\n{text}{suffix}")


def tools() -> list[ToolSpec]:
    return [
        ToolSpec(
            name="http_get",
            description=(
                "Fetch an http(s) URL and return its text body. Deferred: search for it with tool_search. "
                "Private/loopback hosts are refused. Do not use it for anything the user did not ask you to fetch."
            ),
            parameters=object_schema(
                {
                    "url": {"type": "string"},
                    "timeout_s": {"type": "number", "minimum": 1, "maximum": 60},
                },
                ["url"],
            ),
            handler=http_get,
            risk=Risk.HIGH,
            toolset="net",
            deferred=True,
            timeout_s=45.0,
        )
    ]
