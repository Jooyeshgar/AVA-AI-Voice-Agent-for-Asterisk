from __future__ import annotations

import asyncio
import copy
import json
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import structlog
from prometheus_client import Counter, Histogram, Gauge

from src.config import MCPConfig, MCPServerConfig, MCPToolConfig
from src.mcp.naming import make_exposed_tool_name, is_provider_safe_tool_name
from src.mcp.stdio_client import MCPStdioClient
from src.mcp.streamable_http_client import MCPStreamableHTTPClient
from src.tools.mcp_tool import MCPTool, MCPToolBehavior

logger = structlog.get_logger(__name__)

_MCP_TOOL_CALLS_TOTAL = Counter(
    "ai_agent_mcp_tool_calls_total",
    "Total MCP tool calls",
    labelnames=("server", "tool", "status"),
)
_MCP_TOOL_LATENCY_SECONDS = Histogram(
    "ai_agent_mcp_tool_latency_seconds",
    "MCP tool call latency (seconds)",
    labelnames=("server", "tool"),
)
_MCP_SERVER_UP = Gauge(
    "ai_agent_mcp_server_up",
    "Whether an MCP server is up (1) or down (0)",
    labelnames=("server",),
)


@dataclass(frozen=True)
class _DiscoveredTool:
    name: str
    description: str
    input_schema: Optional[Dict[str, Any]]


_PREFETCHABLE_MCP_TOOLS = frozenset({"search-suppliers", "search-faqs"})
_MCP_CACHE_TTL_SEC = 120.0
_MCP_CACHE_MAX = 256


class MCPClientManager:
    """Owns MCP server clients and registers MCP tools into the ToolRegistry."""

    def __init__(self, config: MCPConfig):
        self.config = config
        self._clients: Dict[str, MCPStdioClient | MCPStreamableHTTPClient] = {}
        self._discovered: Dict[str, Dict[str, _DiscoveredTool]] = {}
        self._tool_routes: Dict[str, Tuple[str, str]] = {}  # exposed_name -> (server_id, tool_name)
        self._server_up: Dict[str, bool] = {}
        self._server_errors: Dict[str, str] = {}
        self._cache: OrderedDict[Tuple[str, str, str], Tuple[float, Dict[str, Any]]] = OrderedDict()
        self._inflight: Dict[Tuple[str, str, str], asyncio.Task] = {}
        self._prefetch_tasks: set[asyncio.Task] = set()
        self._started = False

    async def start(self) -> None:
        if self._started:
            return
        self._started = True
        await self._start_servers_and_discover()

    async def stop(self) -> None:
        inflight_tasks = [t for t in self._inflight.values() if not t.done()]
        all_tasks = list(self._prefetch_tasks) + inflight_tasks
        for task in all_tasks:
            if not task.done():
                task.cancel()
        if all_tasks:
            await asyncio.gather(*all_tasks, return_exceptions=True)
        self._prefetch_tasks.clear()
        self._inflight.clear()
        self._cache.clear()
        for client in list(self._clients.values()):
            try:
                await client.stop()
            except Exception:
                logger.debug("Failed stopping MCP client", server=client.server_id, exc_info=True)
        self._clients.clear()
        self._discovered.clear()
        self._tool_routes.clear()
        for server_id in list(self._server_up.keys()):
            self._server_up[server_id] = False
            _MCP_SERVER_UP.labels(server_id).set(0)
        self._started = False

    def is_enabled(self) -> bool:
        return bool(self.config and self.config.enabled)

    @staticmethod
    def _cache_key(server_id: str, tool_name: str, arguments: Dict[str, Any]) -> Tuple[str, str, str]:
        from src.pipelines.jev_routes import normalize as _jev_norm

        norm_args: Dict[str, Any] = {}
        for k, v in sorted((arguments or {}).items()):
            norm_args[k] = _jev_norm(v) if isinstance(v, str) else v
        return (server_id, tool_name, json.dumps(norm_args, ensure_ascii=False, sort_keys=True))

    def _get_cached(self, key: Tuple[str, str, str]) -> Optional[Dict[str, Any]]:
        hit = self._cache.get(key)
        if hit is None:
            return None
        ts, payload = hit
        if (time.monotonic() - ts) > _MCP_CACHE_TTL_SEC:
            self._cache.pop(key, None)
            return None
        self._cache.move_to_end(key)
        return copy.deepcopy(payload)

    def _put_cached(self, key: Tuple[str, str, str], result: Dict[str, Any]) -> None:
        if not isinstance(result, dict) or result.get("isError") or result.get("is_error"):
            return
        self._cache[key] = (time.monotonic(), copy.deepcopy(result))
        self._cache.move_to_end(key)
        while len(self._cache) > _MCP_CACHE_MAX:
            self._cache.popitem(last=False)

    @staticmethod
    def _consume_task_exception(task: asyncio.Task) -> None:
        if not task.cancelled():
            task.exception()

    @staticmethod
    def _slice_cached_result(payload: Any, limit: int) -> Optional[Dict[str, Any]]:
        if not isinstance(payload, dict) or payload.get("isError") or payload.get("is_error"):
            return None
        sc = payload.get("structuredContent")
        if not isinstance(sc, dict):
            return None
        list_key = None
        items = None
        for candidate_key in ("results", "faqs"):
            val = sc.get(candidate_key)
            if isinstance(val, list):
                list_key = candidate_key
                items = val
                break
        if list_key is None or items is None or len(items) < limit:
            return None
        out = copy.deepcopy(payload)
        out["structuredContent"][list_key] = out["structuredContent"][list_key][:limit]
        content = out.get("content")
        if isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text" and isinstance(item.get("text"), str):
                    try:
                        parsed = json.loads(item["text"])
                    except Exception:
                        continue
                    if isinstance(parsed, dict) and isinstance(parsed.get(list_key), list):
                        parsed[list_key] = parsed[list_key][:limit]
                        item["text"] = json.dumps(parsed, ensure_ascii=False)
        return out

    async def _execute_uncached(
        self,
        *,
        server_id: str,
        tool_name: str,
        arguments: Dict[str, Any],
        timeout_ms: Optional[int],
        cache_key: Optional[Tuple[str, str, str]] = None,
    ) -> Dict[str, Any]:
        client = self._clients.get(server_id)
        if not client:
            raise RuntimeError(f"Unknown MCP server: {server_id}")
        start = time.perf_counter()
        try:
            result = await client.call_tool(name=tool_name, arguments=arguments or {}, timeout_ms=timeout_ms)
            outcome = "error" if result.get("isError") or result.get("is_error") else "success"
            _MCP_TOOL_CALLS_TOTAL.labels(server_id, tool_name, outcome).inc()
            if cache_key is not None and outcome == "success":
                self._put_cached(cache_key, result)
            return result
        except Exception:
            _MCP_TOOL_CALLS_TOTAL.labels(server_id, tool_name, "error").inc()
            raise
        finally:
            if cache_key is not None and self._inflight.get(cache_key) is asyncio.current_task():
                self._inflight.pop(cache_key, None)
            try:
                _MCP_TOOL_LATENCY_SECONDS.labels(server_id, tool_name).observe(max(0.0, time.perf_counter() - start))
            except Exception:
                pass

    async def call_tool(self, *, server_id: str, tool_name: str, arguments: Dict[str, Any], timeout_ms: Optional[int]) -> Dict[str, Any]:
        if tool_name not in _PREFETCHABLE_MCP_TOOLS:
            return await self._execute_uncached(
                server_id=server_id,
                tool_name=tool_name,
                arguments=arguments or {},
                timeout_ms=timeout_ms,
            )

        async def _await_shielded(t: asyncio.Task) -> Any:
            if timeout_ms is not None and timeout_ms > 0:
                return await asyncio.wait_for(asyncio.shield(t), timeout=timeout_ms / 1000.0)
            return await asyncio.shield(t)

        key = self._cache_key(server_id, tool_name, arguments or {})
        cached = self._get_cached(key)
        if cached is not None:
            logger.info("MCP tool cache hit", server=server_id, tool=tool_name)
            return cached

        if (
            isinstance(arguments, dict)
            and set(arguments.keys()) == {"query", "limit"}
            and type(arguments.get("limit")) is int
            and arguments["limit"] > 0
        ):
            req_limit = arguments["limit"]
            base_key = self._cache_key(server_id, tool_name, {"query": arguments["query"]})
            base_cached = self._get_cached(base_key)
            if base_cached is not None:
                sliced = self._slice_cached_result(base_cached, req_limit)
                if sliced is not None:
                    logger.info("MCP tool cache hit", server=server_id, tool=tool_name)
                    return sliced
            base_inflight = self._inflight.get(base_key)
            if base_inflight is not None and not base_inflight.done():
                base_res = await _await_shielded(base_inflight)
                sliced = self._slice_cached_result(base_res, req_limit)
                if sliced is not None:
                    logger.info("MCP tool reusing inflight request", server=server_id, tool=tool_name)
                    return sliced

        inflight = self._inflight.get(key)
        if inflight is not None and not inflight.done():
            logger.info("MCP tool reusing inflight request", server=server_id, tool=tool_name)
            result = await _await_shielded(inflight)
            return copy.deepcopy(result) if isinstance(result, dict) else result

        task = asyncio.create_task(
            self._execute_uncached(
                server_id=server_id,
                tool_name=tool_name,
                arguments=arguments or {},
                timeout_ms=timeout_ms,
                cache_key=key,
            )
        )
        task.add_done_callback(self._consume_task_exception)
        self._inflight[key] = task
        result = await _await_shielded(task)
        return copy.deepcopy(result) if isinstance(result, dict) else result

    def prefetch_tool(
        self,
        *,
        server_id: str,
        tool_name: str,
        arguments: Dict[str, Any],
        timeout_ms: Optional[int] = None,
    ) -> bool:
        """Speculatively run allowlisted read-only search tools in the background."""
        if tool_name not in _PREFETCHABLE_MCP_TOOLS or server_id not in self._clients:
            return False
        key = self._cache_key(server_id, tool_name, arguments or {})
        if self._get_cached(key) is not None:
            return False
        inflight = self._inflight.get(key)
        if inflight is not None and not inflight.done():
            return False

        async def _runner() -> None:
            try:
                await self.call_tool(
                    server_id=server_id,
                    tool_name=tool_name,
                    arguments=arguments or {},
                    timeout_ms=timeout_ms,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug("Speculative MCP prefetch failed cleanly", server=server_id, tool=tool_name, error=str(exc))

        bg = asyncio.create_task(_runner())
        self._prefetch_tasks.add(bg)
        bg.add_done_callback(self._prefetch_tasks.discard)
        return True

    def register_tools(self, tool_registry: Any) -> List[str]:
        """Register MCP tools into the shared ToolRegistry.

        Returns the list of exposed tool names registered.
        """
        registered: List[str] = []
        for server_id, server_cfg in (self.config.servers or {}).items():
            if not getattr(server_cfg, "enabled", True):
                continue
            discovered = self._discovered.get(server_id, {})
            if not discovered:
                logger.warning("No tools discovered for MCP server", server=server_id)
                continue

            tool_cfgs = server_cfg.tools or []
            if tool_cfgs:
                for cfg in tool_cfgs:
                    t = discovered.get(cfg.name)
                    if not t:
                        logger.warning("Configured MCP tool not found in discovery", server=server_id, tool=cfg.name)
                        continue
                    exposed_name, tool_obj = self._build_tool(server_id, server_cfg, t, cfg)
                    if tool_registry.has(exposed_name):
                        logger.error("MCP tool name collision; skipping", server=server_id, tool=t.name, exposed=exposed_name)
                        continue
                    tool_registry.register_instance(tool_obj)
                    self._tool_routes[exposed_name] = (server_id, t.name)
                    registered.append(exposed_name)
            else:
                for t in discovered.values():
                    exposed_name, tool_obj = self._build_tool(server_id, server_cfg, t, None)
                    if tool_registry.has(exposed_name):
                        logger.error("MCP tool name collision; skipping", server=server_id, tool=t.name, exposed=exposed_name)
                        continue
                    tool_registry.register_instance(tool_obj)
                    self._tool_routes[exposed_name] = (server_id, t.name)
                    registered.append(exposed_name)

        logger.info("Registered MCP tools", count=len(registered), tools=registered)
        return registered

    def unregister_tools(self, tool_registry: Any) -> int:
        """Unregister MCP tools previously registered by this manager."""
        removed = 0
        for exposed_name in list(self._tool_routes.keys()):
            try:
                if hasattr(tool_registry, "unregister"):
                    if tool_registry.unregister(exposed_name):
                        removed += 1
            except Exception:
                logger.debug("Failed to unregister MCP tool", tool=exposed_name, exc_info=True)
        self._tool_routes.clear()
        return removed

    def get_status(self) -> Dict[str, Any]:
        """Return a safe-to-expose status snapshot (no secret env values)."""
        servers: Dict[str, Any] = {}
        for server_id, server_cfg in (self.config.servers or {}).items():
            discovered = self._discovered.get(server_id, {})
            registered = [name for name, (sid, _t) in self._tool_routes.items() if sid == server_id]
            servers[server_id] = {
                "enabled": bool(getattr(server_cfg, "enabled", True)),
                "transport": getattr(server_cfg, "transport", "stdio"),
                "command": list(getattr(server_cfg, "command", []) or []) if server_cfg.transport == "stdio" else [],
                "cwd": getattr(server_cfg, "cwd", None) if server_cfg.transport == "stdio" else None,
                "up": bool(self._server_up.get(server_id, False)),
                "last_error": self._server_errors.get(server_id),
                "discovered_tools": sorted(list(discovered.keys())),
                "registered_tools": sorted(registered),
                "configured_tools": [t.name for t in (getattr(server_cfg, "tools", None) or [])],
            }
        return {
            "enabled": bool(self.config and self.config.enabled),
            "servers": servers,
            "tool_routes": {k: {"server": v[0], "tool": v[1]} for k, v in self._tool_routes.items()},
        }

    async def test_server(self, server_id: str) -> Dict[str, Any]:
        if not self.is_enabled():
            return {"ok": False, "error": "MCP disabled"}
        server_cfg = (self.config.servers or {}).get(server_id)
        if not server_cfg:
            return {"ok": False, "error": f"Unknown server: {server_id}"}
        if not getattr(server_cfg, "enabled", True):
            return {"ok": False, "error": f"Server '{server_id}' is disabled"}
        client = self._clients.get(server_id)
        if not client:
            # Start it on-demand using the same start path.
            await self._start_servers_and_discover()
            client = self._clients.get(server_id)
        if not client:
            return {"ok": False, "error": "Failed to create client"}
        try:
            tools = await client.list_tools()
            names = []
            for t in tools:
                if isinstance(t, dict) and t.get("name"):
                    names.append(str(t["name"]))
            return {"ok": True, "tools": sorted(names)}
        except Exception as exc:
            error = str(exc) if server_cfg.transport == "stdio" else type(exc).__name__
            return {"ok": False, "error": error}

    async def _start_servers_and_discover(self) -> None:
        if not self.is_enabled():
            return

        async def start_one(server_id: str, server_cfg: MCPServerConfig) -> None:
            self._server_errors.pop(server_id, None)
            if not getattr(server_cfg, "enabled", True):
                self._server_up[server_id] = False
                _MCP_SERVER_UP.labels(server_id).set(0)
                return
            transport = (server_cfg.transport or "stdio").strip().lower().replace("-", "_")
            try:
                if transport == "stdio":
                    if not server_cfg.command:
                        raise ValueError("Missing command")
                    client = MCPStdioClient(
                        server_id=server_id,
                        command=server_cfg.command,
                        cwd=server_cfg.cwd,
                        env=server_cfg.env,
                        restart_enabled=server_cfg.restart.enabled,
                        max_restarts=server_cfg.restart.max_restarts,
                        backoff_ms=server_cfg.restart.backoff_ms,
                        default_timeout_ms=server_cfg.defaults.timeout_ms,
                    )
                elif transport == "streamable_http":
                    client = MCPStreamableHTTPClient(
                        server_id=server_id,
                        url=server_cfg.url or "",
                        headers=server_cfg.headers,
                        default_timeout_ms=server_cfg.defaults.timeout_ms,
                    )
                else:
                    raise ValueError("Unsupported transport")
                self._clients[server_id] = client
                await client.start()
                tools = await client.list_tools()
                _MCP_SERVER_UP.labels(server_id).set(1)
                self._server_up[server_id] = True
                discovered: Dict[str, _DiscoveredTool] = {}
                for raw in tools:
                    if not isinstance(raw, dict):
                        continue
                    name = str(raw.get("name") or "").strip()
                    if not name:
                        continue
                    discovered[name] = _DiscoveredTool(
                        name=name,
                        description=str(raw.get("description") or "").strip(),
                        input_schema=raw.get("inputSchema") if isinstance(raw.get("inputSchema"), dict) else None,
                    )
                self._discovered[server_id] = discovered
                logger.info("Discovered MCP tools", server=server_id, count=len(discovered), tools=list(discovered.keys()))
            except Exception as exc:
                _MCP_SERVER_UP.labels(server_id).set(0)
                self._server_up[server_id] = False
                self._server_errors[server_id] = str(exc) if transport == "stdio" else type(exc).__name__
                logger.warning("Failed to start/discover MCP server", server=server_id, transport=transport, error_type=type(exc).__name__)
                failed_client = self._clients.pop(server_id, None)
                if failed_client:
                    try:
                        await failed_client.stop()
                    except Exception:
                        logger.debug("Failed stopping MCP client after discovery error", server=server_id)

        await asyncio.gather(*(start_one(sid, scfg) for sid, scfg in (self.config.servers or {}).items()))

    def _build_tool(
        self,
        server_id: str,
        server_cfg: MCPServerConfig,
        discovered: _DiscoveredTool,
        tool_cfg: Optional[MCPToolConfig],
    ) -> Tuple[str, MCPTool]:
        exposed = None
        description = discovered.description
        behavior = MCPToolBehavior(
            speech_field=None,
            speech_template=None,
            timeout_ms=server_cfg.defaults.timeout_ms,
            slow_response_threshold_ms=server_cfg.defaults.slow_response_threshold_ms,
            slow_response_message=server_cfg.defaults.slow_response_message,
        )

        if tool_cfg:
            if tool_cfg.expose_as:
                exposed = tool_cfg.expose_as.strip()
            if tool_cfg.description:
                description = tool_cfg.description.strip()
            behavior = MCPToolBehavior(
                speech_field=tool_cfg.speech_field,
                speech_template=tool_cfg.speech_template,
                internal_extensions=tool_cfg.internal_extensions,
                timeout_ms=tool_cfg.timeout_ms or server_cfg.defaults.timeout_ms,
                slow_response_threshold_ms=tool_cfg.slow_response_threshold_ms if tool_cfg.slow_response_threshold_ms is not None else server_cfg.defaults.slow_response_threshold_ms,
                slow_response_message=tool_cfg.slow_response_message or server_cfg.defaults.slow_response_message,
            )

        if not exposed:
            exposed = make_exposed_tool_name(server_id, discovered.name)

        if not is_provider_safe_tool_name(exposed):
            raise ValueError(f"Invalid exposed MCP tool name '{exposed}' (must match [A-Za-z0-9_]+)")

        # Ensure schema is object-shaped; OpenAI/Deepgram expect object params
        input_schema = discovered.input_schema
        if isinstance(input_schema, dict) and input_schema.get("type") is None:
            input_schema = {"type": "object", **input_schema}

        tool_type = MCPTool
        if server_id == "jooyeshgar":
            from src.tools.jooyeshgar_mcp import JooyeshgarBuyOffer, JooyeshgarCallerLookup

            tool_type = {
                "get-caller": JooyeshgarCallerLookup,
                "create-buy-offer": JooyeshgarBuyOffer,
            }.get(discovered.name, MCPTool)
        tool = tool_type(
            exposed_name=exposed,
            server_id=server_id,
            mcp_tool_name=discovered.name,
            description=description,
            input_schema=input_schema,
            manager=self,
            behavior=behavior,
        )
        return exposed, tool
