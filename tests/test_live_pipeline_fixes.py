import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from src.config import AppConfig
from src.core.models import CallSession
from src.core.no_input_watchdog import NoInputPolicy, NoInputWatchdog
from src.engine import Engine, _PipelinePlaybackInterrupted
from src.pipelines.base import LLMComponent, LLMResponse, STTComponent, TTSComponent
from src.pipelines.live_turn import SpokenPlayback
from src.tools.base import Tool, ToolCategory, ToolDefinition
from src.tools.registry import ToolRegistry


class _ResultStreamingStubSTT(STTComponent):
    supports_streaming = True

    def __init__(self):
        self.started = asyncio.Event()
        self.results = asyncio.Queue()

    async def start_stream(self, call_id, options, *, sample_rate_hz, fmt):
        self.started.set()

    async def send_audio(self, call_id, audio, *, fmt="pcm16_16k"):
        return

    async def iter_results(self, call_id):
        while True:
            item = await self.results.get()
            if item is None:
                return
            yield item

    async def stop_stream(self, call_id):
        self.results.put_nowait(None)

    async def transcribe(self, call_id, audio_pcm16, sample_rate_hz, options):
        return ""


class _FakePlaybackManager:
    def __init__(self):
        self.active_streams = {}
        self._counter = 0

    def is_stream_active(self, call_id, stream_id=None):
        info = self.active_streams.get(call_id)
        if not info:
            return False
        if stream_id is None:
            return True
        return info.get("stream_id") == stream_id

    async def start_streaming_playback(self, call_id, queue, **kwargs):
        self._counter += 1
        sid = f"stream-{self._counter}"
        self.active_streams[call_id] = {"stream_id": sid, "queue": queue, **kwargs}
        return sid

    async def stop_streaming_playback(self, call_id, *, drain=False):
        info = self.active_streams.get(call_id)
        if not info:
            return False
        if drain:
            q = info["queue"]
            while True:
                item = await asyncio.wait_for(q.get(), timeout=2.0)
                if item is None:
                    break
                part = getattr(item, "spoken_part", None)
                if part is not None:
                    if part.playback is None:
                        part.playback = SpokenPlayback(sent_bytes=0)
                    part.converted_source_bytes += len(item)
                    part.output_end += len(item)
                    part.playback.sent_bytes = max(part.playback.sent_bytes, part.output_end)
        self.active_streams.pop(call_id, None)
        return True


class _StubResolution:
    def __init__(
        self,
        *,
        stt_adapter,
        llm_adapter,
        tts_adapter,
        stt_options=None,
        llm_options=None,
        tts_options=None,
    ):
        self.stt_adapter = stt_adapter
        self.llm_adapter = llm_adapter
        self.tts_adapter = tts_adapter
        self.stt_options = stt_options or {}
        self.llm_options = llm_options or {}
        self.tts_options = tts_options or {}
        self.prepared = True

    def component_summary(self):
        return {"stt": "stub", "llm": "stub", "tts": "stub"}


class _DummyTool(Tool):
    def __init__(self, name: str, result_payload=None):
        self._name = name
        self._result = result_payload

    @property
    def definition(self):
        return ToolDefinition(
            name=self._name,
            description=self._name,
            category=ToolCategory.BUSINESS,
        )

    async def execute(self, parameters, context):
        if self._result is not None:
            return dict(self._result)
        return {"status": "success", "message": "ok"}


def _build_engine(monkeypatch, *, overlap: bool = True) -> Engine:
    cfg = AppConfig(
        default_provider="local",
        providers={"local": {"enabled": True}},
        asterisk={"host": "127.0.0.1", "username": "u", "password": "p", "app_name": "test"},
        llm={"initial_greeting": "", "prompt": "Test prompt"},
        pipelines={"p10": {}},
        active_pipeline="p10",
        audio_transport="audiosocket",
        downstream_mode="stream",
        streaming={"pipeline_streaming_overlap": overlap},
        tools={"hangup_call": {"policy": {"markers": {"end_call": ["خداحافظ", "بدرود"]}}}},
    )
    engine = Engine(cfg)
    engine.pipeline_orchestrator._started = True
    engine.ari_client.set_channel_var = AsyncMock(return_value=True)
    monkeypatch.setattr(engine, "_persist_call_history", AsyncMock())
    monkeypatch.setattr(engine, "_persist_abandoned_call_history", AsyncMock())
    return engine


@pytest.mark.asyncio
async def test_no_input_processing_cleared_when_turn_returns_early(monkeypatch):
    engine = _build_engine(monkeypatch, overlap=False)
    watchdog = NoInputWatchdog(
        announce=AsyncMock(return_value=True),
        hangup=AsyncMock(),
    )
    engine.no_input_watchdog = watchdog

    stt = _ResultStreamingStubSTT()
    llm_called = asyncio.Event()

    class _EmptyLLM(LLMComponent):
        async def generate(self, call_id, transcript, context, options):
            llm_called.set()
            return LLMResponse(text="", tool_calls=[])

    class _DummyTTS(TTSComponent):
        async def synthesize(self, call_id, text, options):
            yield b"\xff" * 160

    res = _StubResolution(
        stt_adapter=stt,
        llm_adapter=_EmptyLLM(),
        tts_adapter=_DummyTTS(),
        stt_options={"streaming": True},
    )
    monkeypatch.setattr(engine.pipeline_orchestrator, "get_pipeline", lambda *a, **k: res)
    monkeypatch.setattr(
        engine.transport_orchestrator,
        "get_context_config",
        lambda *a, **k: SimpleNamespace(prompt=None, greeting=None, tools=[], disable_global_in_call_tools=[]),
    )

    call_id = "fix-no-input-clear"
    session = CallSession(call_id=call_id, caller_channel_id=call_id)
    session.pipeline_name = "p10"
    session.context_name = "receptionist"
    await engine.session_store.upsert_call(session)
    await watchdog.register(call_id, NoInputPolicy(initial_timeout_sec=30.0), is_outbound=False)
    await watchdog.mark_ready(call_id)

    try:
        await engine._ensure_pipeline_runner(session, forced=True)
        await asyncio.wait_for(stt.started.wait(), timeout=2.0)
        await stt.results.put("سلام وقت بخیر")
        await asyncio.wait_for(llm_called.wait(), timeout=2.0)
        for _ in range(30):
            snap = watchdog.snapshot(call_id)
            if snap and snap["processing"] is False:
                break
            await asyncio.sleep(0.01)
        assert watchdog.snapshot(call_id)["processing"] is False
    finally:
        await watchdog.stop(call_id)
        await engine._cleanup_call(call_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("allow_tool", [False, True])
@pytest.mark.parametrize("final", [False, True])
async def test_speculative_mcp_prefetch_respects_agent_tool_allowlist(monkeypatch, allow_tool, final):
    engine = _build_engine(monkeypatch, overlap=True)
    partial_done = asyncio.Event()

    class _BufferedPartialSTT(STTComponent):
        supports_streaming = False

        def __init__(self):
            self._last_partial_by_call = {}
            self.calls = 0

        async def transcribe(self, call_id, audio_pcm16, sample_rate_hz, options):
            self.calls += 1
            if self.calls == 1:
                partial_done.set()
                if final:
                    return "کلسیم کلراید دارین؟"
                self._last_partial_by_call[call_id] = "کلسیم کلراید دارین؟"
            return ""

        def pop_partial(self, call_id):
            return self._last_partial_by_call.pop(call_id, "")

    class _DummyLLM(LLMComponent):
        supports_streaming = True

        async def generate(self, call_id, transcript, context, options):
            return LLMResponse(text="", tool_calls=[])

        async def generate_stream(self, call_id, transcript, context, options):
            if False:
                yield ""

    class _DummyTTS(TTSComponent):
        async def synthesize(self, call_id, text, options):
            yield b"\xff" * 160

    registry = ToolRegistry.isolated()
    registry.register_instance(_DummyTool("mcp_jooyeshgar_search_suppliers"))

    call_id = f"fix-prefetch-{allow_tool}"
    session = CallSession(call_id=call_id, caller_channel_id=call_id)
    session.pipeline_name = "p10"
    session.context_name = "custom-agent"
    session.tool_runtime_registry = registry
    session.allowed_tools = ["mcp_jooyeshgar_search_suppliers"] if allow_tool else []

    engine.mcp_manager = SimpleNamespace(
        _tool_routes={"mcp_jooyeshgar_search_suppliers": ("jooyeshgar", "search-suppliers")},
        prefetch_tool=Mock(return_value=True),
    )

    res = _StubResolution(
        stt_adapter=_BufferedPartialSTT(),
        llm_adapter=_DummyLLM(),
        tts_adapter=_DummyTTS(),
        stt_options={"streaming": False, "telephone_live_turns": True, "chunk_ms": 20},
        llm_options={"jev_fast_faq": {"search": True, "catalog_aliases": True}},
    )
    monkeypatch.setattr(engine.pipeline_orchestrator, "get_pipeline", lambda *a, **k: res)
    monkeypatch.setattr(
        engine.transport_orchestrator,
        "get_context_config",
        lambda *a, **k: SimpleNamespace(
            prompt=None,
            greeting=None,
            tools=["mcp_jooyeshgar_search_suppliers"] if allow_tool else [],
            disable_global_in_call_tools=[],
            tool_wait_ux=None,
        ),
    )
    await engine.session_store.upsert_call(session)
    engine._pipeline_forced[call_id] = True
    engine._pipeline_queues[call_id] = asyncio.Queue(maxsize=32)

    runner = asyncio.create_task(engine._pipeline_runner(call_id))
    try:
        await engine._pipeline_queues[call_id].put(b"\x00" * 2560)
        await asyncio.wait_for(partial_done.wait(), timeout=2.0)
        await engine._pipeline_queues[call_id].put(None)
        await asyncio.wait_for(runner, timeout=2.0)
        if allow_tool:
            engine.mcp_manager.prefetch_tool.assert_called_once()
        else:
            engine.mcp_manager.prefetch_tool.assert_not_called()
    finally:
        if not runner.done():
            runner.cancel()
            await asyncio.gather(runner, return_exceptions=True)


@pytest.mark.asyncio
async def test_multi_tool_turn_does_not_reuse_closed_early_ack_tail(monkeypatch):
    engine = _build_engine(monkeypatch, overlap=True)
    engine.streaming_playback_manager = _FakePlaybackManager()
    monkeypatch.setattr(
        engine,
        "_load_local_audio_frames",
        lambda *a, **k: [b"\xff" * 160] * 20,
    )

    stt = _ResultStreamingStubSTT()
    done_ev = asyncio.Event()

    class _MultiToolLLM(LLMComponent):
        supports_streaming = True

        def __init__(self):
            self._pending_tool_calls_by_call = {}
            self.cont_calls = 0

        async def generate(self, call_id, transcript, context, options):
            return LLMResponse(text="", tool_calls=[])

        async def generate_stream(self, call_id, transcript, context, options):
            if transcript:
                await asyncio.sleep(0.15)  # Allow early_ack to start before tool calls return
                self._pending_tool_calls_by_call[call_id] = [
                    {"id": "c1", "name": "mcp_jooyeshgar_search_suppliers", "parameters": {"query": "الف"}},
                    {"id": "c2", "name": "mcp_jooyeshgar_search_faqs", "parameters": {"query": "ب"}},
                ]
                if False:
                    yield ""
                return
            self.cont_calls += 1
            if self.cont_calls == 1:
                yield "پاسخ اول. "
            else:
                yield "پاسخ دوم. "
                done_ev.set()

    class _FastTTS(TTSComponent):
        async def synthesize(self, call_id, text, options):
            yield b"\xfe" * 320

    registry = ToolRegistry.isolated()
    registry.register_instance(_DummyTool("mcp_jooyeshgar_search_suppliers"))
    registry.register_instance(_DummyTool("mcp_jooyeshgar_search_faqs"))

    call_id = "fix-multi-tool-ack"
    session = CallSession(call_id=call_id, caller_channel_id=call_id)
    session.pipeline_name = "p10"
    session.context_name = "receptionist"
    session.tool_runtime_registry = registry

    res = _StubResolution(
        stt_adapter=stt,
        llm_adapter=_MultiToolLLM(),
        tts_adapter=_FastTTS(),
        stt_options={"streaming": True, "telephone_live_turns": True},
        llm_options={"jev_fast_faq": {"search": True}},
    )
    monkeypatch.setattr(engine.pipeline_orchestrator, "get_pipeline", lambda *a, **k: res)
    monkeypatch.setattr(
        engine.transport_orchestrator,
        "get_context_config",
        lambda *a, **k: SimpleNamespace(
            prompt=None,
            greeting=None,
            tools=["mcp_jooyeshgar_search_suppliers", "mcp_jooyeshgar_search_faqs"],
            disable_global_in_call_tools=[],
            tool_wait_ux={
                "filler_enabled": True,
                "typing_enabled": False,
                "search_tools": ["mcp_jooyeshgar_search_suppliers"],
                "early_ack": {"delay_ms": 100, "wavs": ["/tmp/cue.wav"]},
            },
        ),
    )

    await engine.session_store.upsert_call(session)
    engine._pipeline_forced[call_id] = True
    engine._pipeline_queues[call_id] = asyncio.Queue(maxsize=32)
    engine._pipeline_transcript_queues[call_id] = asyncio.Queue(maxsize=8)

    runner = asyncio.create_task(engine._pipeline_runner(call_id))
    try:
        await asyncio.wait_for(stt.started.wait(), timeout=2.0)
        await stt.results.put("کلسیم کلراید دارید؟")
        await asyncio.wait_for(done_ev.wait(), timeout=3.0)
        await engine._pipeline_queues[call_id].put(None)
        await asyncio.wait_for(runner, timeout=3.0)
        asst = [m["content"] for m in session.conversation_history if m.get("role") == "assistant"]
        assert asst == ["پاسخ اول.", "پاسخ دوم."]
        assert len(session.turn_latencies_ms) == 1
    finally:
        if not runner.done():
            runner.cancel()
            await asyncio.gather(runner, return_exceptions=True)


@pytest.mark.asyncio
async def test_tool_continuation_records_latency_and_live_farewell_sets_agent_hangup(monkeypatch):
    engine = _build_engine(monkeypatch, overlap=True)
    engine.streaming_playback_manager = _FakePlaybackManager()
    terminate_mock = AsyncMock(return_value=True)
    monkeypatch.setattr(engine, "_terminate_call_after_audio", terminate_mock)

    stt = _ResultStreamingStubSTT()

    class _ToolThenHangupLLM(LLMComponent):
        supports_streaming = True

        def __init__(self):
            self._pending_tool_calls_by_call = {}

        async def generate(self, call_id, transcript, context, options):
            return LLMResponse(text="", tool_calls=[])

        async def generate_stream(self, call_id, transcript, context, options):
            if transcript == "کلسیم کلراید":
                self._pending_tool_calls_by_call[call_id] = [
                    {"id": "t1", "name": "mcp_jooyeshgar_search_suppliers", "parameters": {"query": "کلسیم کلراید"}},
                ]
                if False:
                    yield ""
                return
            if transcript == "خداحافظ":
                self._pending_tool_calls_by_call[call_id] = [
                    {"id": "t2", "name": "hangup_call", "parameters": {"farewell_message": "خدانگهدار."}},
                ]
                if False:
                    yield ""
                return
            yield "نتیجه پیدا شد. "

    class _FastTTS(TTSComponent):
        async def synthesize(self, call_id, text, options):
            yield b"\xfe" * 320

    from src.tools.telephony.hangup import HangupCallTool

    registry = ToolRegistry.isolated()
    registry.register_instance(_DummyTool("mcp_jooyeshgar_search_suppliers"))
    registry.register_instance(HangupCallTool())

    call_id = "fix-latency-outcome"
    session = CallSession(call_id=call_id, caller_channel_id=call_id)
    session.pipeline_name = "p10"
    session.context_name = "receptionist"
    session.tool_runtime_registry = registry

    res = _StubResolution(
        stt_adapter=stt,
        llm_adapter=_ToolThenHangupLLM(),
        tts_adapter=_FastTTS(),
        stt_options={"streaming": True, "telephone_live_turns": True},
    )
    monkeypatch.setattr(engine.pipeline_orchestrator, "get_pipeline", lambda *a, **k: res)
    monkeypatch.setattr(
        engine.transport_orchestrator,
        "get_context_config",
        lambda *a, **k: SimpleNamespace(
            prompt=None,
            greeting=None,
            tools=["mcp_jooyeshgar_search_suppliers", "hangup_call"],
            disable_global_in_call_tools=[],
            tool_wait_ux=None,
        ),
    )

    await engine.session_store.upsert_call(session)
    engine._pipeline_forced[call_id] = True
    engine._pipeline_queues[call_id] = asyncio.Queue(maxsize=32)
    engine._pipeline_transcript_queues[call_id] = asyncio.Queue(maxsize=8)

    runner = asyncio.create_task(engine._pipeline_runner(call_id))
    try:
        await asyncio.wait_for(stt.started.wait(), timeout=2.0)
        await stt.results.put("کلسیم کلراید")
        for _ in range(50):
            if session.turn_latencies_ms:
                break
            await asyncio.sleep(0.02)
        assert len(session.turn_latencies_ms) == 1
        assert session.turn_latencies_ms[0] >= 0

        await stt.results.put("خداحافظ")
        for _ in range(50):
            if terminate_mock.await_count:
                break
            await asyncio.sleep(0.02)
        terminate_mock.assert_awaited_once()
        assert terminate_mock.await_args.kwargs["call_outcome"] == "agent_hangup"

        await engine._pipeline_queues[call_id].put(None)
        await asyncio.wait_for(runner, timeout=2.0)
    finally:
        if not runner.done():
            runner.cancel()
            await asyncio.gather(runner, return_exceptions=True)


@pytest.mark.asyncio
async def test_serial_fallback_interruption_does_not_duplicate_user_history(monkeypatch):
    engine = _build_engine(monkeypatch, overlap=False)
    engine.streaming_playback_manager = _FakePlaybackManager()
    interrupted_done = asyncio.Event()

    async def fake_put(cid, sid, queue, chunk):
        if chunk is not None:
            interrupted_done.set()
            raise _PipelinePlaybackInterrupted("Caller barged in")

    monkeypatch.setattr(engine, "_put_pipeline_stream_chunk", fake_put)

    stt = _ResultStreamingStubSTT()

    class _SerialLLM(LLMComponent):
        async def generate(self, call_id, transcript, context, options):
            return LLMResponse(text="پاسخ طولانی که قطع شد", tool_calls=[])

    class _SerialTTS(TTSComponent):
        async def synthesize(self, call_id, text, options):
            yield b"\xfe" * 320

    call_id = "fix-serial-dedup"
    session = CallSession(call_id=call_id, caller_channel_id=call_id)
    session.pipeline_name = "p10"
    session.context_name = "receptionist"

    res = _StubResolution(
        stt_adapter=stt,
        llm_adapter=_SerialLLM(),
        tts_adapter=_SerialTTS(),
        stt_options={"streaming": True, "telephone_live_turns": True},
    )
    monkeypatch.setattr(engine.pipeline_orchestrator, "get_pipeline", lambda *a, **k: res)
    monkeypatch.setattr(
        engine.transport_orchestrator,
        "get_context_config",
        lambda *a, **k: SimpleNamespace(
            prompt=None, greeting=None, tools=[], disable_global_in_call_tools=[], tool_wait_ux=None,
        ),
    )

    await engine.session_store.upsert_call(session)
    engine._pipeline_forced[call_id] = True
    engine._pipeline_queues[call_id] = asyncio.Queue(maxsize=32)
    engine._pipeline_transcript_queues[call_id] = asyncio.Queue(maxsize=8)

    runner = asyncio.create_task(engine._pipeline_runner(call_id))
    try:
        await asyncio.wait_for(stt.started.wait(), timeout=2.0)
        await stt.results.put("سوال آزمایشی")
        await asyncio.wait_for(interrupted_done.wait(), timeout=2.0)
        await engine._pipeline_queues[call_id].put(None)
        await asyncio.wait_for(runner, timeout=2.0)
        assert session.conversation_history == [
            {**session.conversation_history[0], "role": "user", "content": "سوال آزمایشی"}
        ]
    finally:
        if not runner.done():
            runner.cancel()
            await asyncio.gather(runner, return_exceptions=True)


@pytest.mark.asyncio
async def test_agent_replace_hangup_policy_guards_jev_quick_farewell(monkeypatch):
    engine = _build_engine(monkeypatch, overlap=False)
    engine.streaming_playback_manager = _FakePlaybackManager()
    terminate_mock = AsyncMock(return_value=True)
    monkeypatch.setattr(engine, "_terminate_call_after_audio", terminate_mock)

    stt = _ResultStreamingStubSTT()
    retry_called = asyncio.Event()

    class _JevFarewellLLM(LLMComponent):
        def __init__(self):
            self.calls = 0

        async def generate(self, call_id, transcript, context, options):
            self.calls += 1
            if options.get("tools_enabled", True) is False:
                retry_called.set()
                return LLMResponse(text="در خدمتم.", tool_calls=[])
            return LLMResponse(
                text="",
                tool_calls=[
                    {"id": "jf-1", "name": "hangup_call", "parameters": {}, "origin": "jev_quick_farewell"}
                ],
            )

    class _FastTTS(TTSComponent):
        async def synthesize(self, call_id, text, options):
            yield b"\xfe" * 320

    from src.tools.telephony.hangup import HangupCallTool

    registry = ToolRegistry.isolated()
    registry.register_instance(HangupCallTool())

    call_id = "fix-agent-replace-policy"
    session = CallSession(call_id=call_id, caller_channel_id=call_id)
    session.pipeline_name = "p10"
    session.context_name = "strict-agent"
    session.tool_runtime_registry = registry
    session.hangup_marker_policy = {
        "source": "agent_replace",
        "strategy": "replace",
        "count": 1,
        "digest": "custom",
    }
    session.tool_runtime_config = {
        "tools": {
            "hangup_call": {
                "policy": {
                    "mode": "normal",
                    "markers": {"end_call": ["خداحافظ نهایی"]},
                }
            }
        }
    }

    res = _StubResolution(
        stt_adapter=stt,
        llm_adapter=_JevFarewellLLM(),
        tts_adapter=_FastTTS(),
        stt_options={"streaming": True, "telephone_live_turns": True},
    )
    monkeypatch.setattr(engine.pipeline_orchestrator, "get_pipeline", lambda *a, **k: res)
    monkeypatch.setattr(
        engine.transport_orchestrator,
        "get_context_config",
        lambda *a, **k: SimpleNamespace(
            prompt=None, greeting=None, tools=["hangup_call"], disable_global_in_call_tools=[], tool_wait_ux=None,
        ),
    )

    await engine.session_store.upsert_call(session)
    engine._pipeline_forced[call_id] = True
    engine._pipeline_queues[call_id] = asyncio.Queue(maxsize=32)
    engine._pipeline_transcript_queues[call_id] = asyncio.Queue(maxsize=8)

    runner = asyncio.create_task(engine._pipeline_runner(call_id))
    try:
        await asyncio.wait_for(stt.started.wait(), timeout=2.0)
        await stt.results.put("بدرود")
        await asyncio.wait_for(retry_called.wait(), timeout=2.0)
        await engine._pipeline_queues[call_id].put(None)
        await asyncio.wait_for(runner, timeout=2.0)
        terminate_mock.assert_not_awaited()
        assert any(
            m.get("role") == "assistant" and m.get("content") == "در خدمتم."
            for m in session.conversation_history
        )
    finally:
        if not runner.done():
            runner.cancel()
            await asyncio.gather(runner, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_continuation", [False, True])
async def test_soft_barge_finishes_only_the_audible_sentence(monkeypatch, tool_continuation):
    engine = _build_engine(monkeypatch)
    engine.config.barge_in.pipeline_live_finish_sentence_on_barge = True
    playback = engine.streaming_playback_manager = _FakePlaybackManager()
    stt = _ResultStreamingStubSTT()
    tts_started = asyncio.Event()
    release_tts = asyncio.Event()

    class SentenceLLM(LLMComponent):
        supports_streaming = True

        def __init__(self):
            self._pending_tool_calls_by_call = {}

        async def generate(self, call_id, transcript, context, options):
            return LLMResponse(text="", tool_calls=[])

        async def generate_stream(self, call_id, transcript, context, options):
            if tool_continuation and transcript:
                self._pending_tool_calls_by_call[call_id] = [
                    {"id": "t1", "name": "mcp_jooyeshgar_search_suppliers", "parameters": {"query": "الف"}},
                ]
                return
            yield "جمله اول. جمله دوم. "
            await asyncio.Future()

    class SentenceTTS(TTSComponent):
        async def synthesize(self, call_id, text, options):
            if "اول" in text:
                yield b"prefix"
                tts_started.set()
                await release_tts.wait()
                yield b"tail"
            else:
                yield b"next sentence"

    call_id = "soft-barge-sentence"
    session = CallSession(call_id=call_id, caller_channel_id=call_id)
    session.pipeline_name = "p10"
    session.context_name = "receptionist"
    session.tool_runtime_registry = ToolRegistry.isolated()
    session.tool_runtime_registry.register_instance(_DummyTool("mcp_jooyeshgar_search_suppliers"))
    res = _StubResolution(
        stt_adapter=stt, llm_adapter=SentenceLLM(), tts_adapter=SentenceTTS(),
        stt_options={"streaming": True, "telephone_live_turns": True},
    )
    monkeypatch.setattr(engine.pipeline_orchestrator, "get_pipeline", lambda *a, **k: res)
    monkeypatch.setattr(engine.transport_orchestrator, "get_context_config", lambda *a, **k: SimpleNamespace(
        prompt=None, greeting=None, tools=["mcp_jooyeshgar_search_suppliers"],
        disable_global_in_call_tools=[], tool_wait_ux=None,
    ))
    await engine.session_store.upsert_call(session)
    engine._pipeline_forced[call_id] = True
    engine._pipeline_queues[call_id] = asyncio.Queue()
    engine._pipeline_transcript_queues[call_id] = asyncio.Queue()

    runner = asyncio.create_task(engine._pipeline_runner(call_id))
    try:
        async with asyncio.timeout(3):
            await stt.started.wait()
            await stt.results.put("درخواست آزمایشی")
            await tts_started.wait()
            assert "pipeline_active_sentence" not in session.vad_state
            if not tool_continuation:
                assert playback.active_streams[call_id]["queue"].empty()
            release_tts.set()
            while "pipeline_active_sentence" not in session.vad_state:
                await asyncio.sleep(0.01)
            queue = playback.active_streams[call_id]["queue"]
            first = await queue.get()
            assert first == b"prefixtail"
            assert queue.empty()
            part = first.spoken_part
            part.playback = SpokenPlayback(sent_bytes=6)
            part.converted_source_bytes = len(first)
            part.output_end = len(first)
            assert part.started() and not part.heard()

            session.vad_state["pipeline_barge_soft_draining"] = True
            session.vad_state["pipeline_barge_epoch"] = 1
            session.vad_state["pipeline_barge_event"].set()
            with pytest.raises(asyncio.TimeoutError):
                await asyncio.wait_for(queue.get(), timeout=0.05)
            part.playback.sent_bytes = len(first)
            while call_id in playback.active_streams:
                await asyncio.sleep(0)
            await engine._pipeline_queues[call_id].put(None)
            await runner
        assert [m["content"] for m in session.conversation_history if m["role"] == "assistant"] == ["جمله اول."]
        assert "pipeline_active_sentence" not in session.vad_state
        assert "pipeline_barge_soft_draining" not in session.vad_state
    finally:
        if not runner.done():
            release_tts.set()
            stt.results.put_nowait(None)
            engine._pipeline_queues[call_id].put_nowait(None)
            runner.cancel()
            await asyncio.gather(runner, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("exact_lookup", [False, True])
async def test_supplier_followup_uses_ordinals_only_for_verified_spoken_order(monkeypatch, streaming, exact_lookup):
    engine = _build_engine(monkeypatch, overlap=streaming)
    engine.streaming_playback_manager = _FakePlaybackManager()
    stt = _ResultStreamingStubSTT()
    detail_routed_to_llm = asyncio.Event()
    search = "کلسیم کلراید دارید؟" if exact_lookup else "درخواست آزمایشی"
    detail = "قیمت اولی چنده؟"
    heard_order = "فروشنده الف و فروشنده ب" if exact_lookup else "فروشنده ب و فروشنده الف"
    heard_price = "۱۰ هزار" if exact_lookup else "بیست هزار"
    tool_name = "mcp_jooyeshgar_search_suppliers"

    class ReorderingLLM(LLMComponent):
        supports_streaming = streaming

        def __init__(self):
            self._pending_tool_calls_by_call = {}

        async def generate(self, call_id, transcript, context, options):
            if transcript == search:
                return LLMResponse(text="", tool_calls=[
                    {"id": "t1", "name": tool_name, "parameters": {"query": "کلسیم کلراید"}},
                ])
            if transcript == detail:
                detail_routed_to_llm.set()
                return LLMResponse(text="قیمت ثبت‌شده بیست هزار تومان است.", tool_calls=[])
            return LLMResponse(text="فروشنده ب و فروشنده الف. ", tool_calls=[])

        async def generate_stream(self, call_id, transcript, context, options):
            answer = await self.generate(call_id, transcript, context, options)
            if answer.tool_calls:
                self._pending_tool_calls_by_call[call_id] = answer.tool_calls
            if answer.text:
                yield answer.text

    class FastTTS(TTSComponent):
        async def synthesize(self, call_id, text, options):
            yield b"\xfe" * 320

    registry = ToolRegistry.isolated()
    registry.register_instance(_DummyTool(tool_name, {
        "status": "success",
        "result": {"structuredContent": {
            "query": "کلسیم کلراید",
            "results": [
                {"title": "کلسیم کلراید", "seller": "فروشنده الف", "price": "۱۰ هزار تومان"},
                {"title": "کلسیم کلراید", "seller": "فروشنده ب", "price": "۲۰ هزار تومان"},
            ],
        }},
    }))
    session = CallSession(call_id="ranked-suppliers", caller_channel_id="ranked-suppliers")
    call_id = session.call_id
    session.pipeline_name = "p10"
    session.context_name = "receptionist"
    session.tool_runtime_registry = registry
    res = _StubResolution(
        stt_adapter=stt, llm_adapter=ReorderingLLM(), tts_adapter=FastTTS(),
        stt_options={"streaming": True, "telephone_live_turns": True},
        llm_options={"jev_fast_faq": {"search": True, "direct_sellers": True}},
    )
    monkeypatch.setattr(engine.pipeline_orchestrator, "get_pipeline", lambda *a, **k: res)
    monkeypatch.setattr(engine.transport_orchestrator, "get_context_config", lambda *a, **k: SimpleNamespace(
        prompt=None, greeting=None, tools=[tool_name],
        disable_global_in_call_tools=[], tool_wait_ux=None,
    ))
    await engine.session_store.upsert_call(session)
    engine._pipeline_forced[call_id] = True
    engine._pipeline_queues[call_id] = asyncio.Queue()
    engine._pipeline_transcript_queues[call_id] = asyncio.Queue()

    runner = asyncio.create_task(engine._pipeline_runner(call_id))
    try:
        async with asyncio.timeout(3):
            await stt.started.wait()
            await stt.results.put(search)
            while not any(heard_order in (m["content"] or "") for m in session.conversation_history):
                await asyncio.sleep(0.01)
            await stt.results.put(detail)
            while not any(heard_price in (m["content"] or "") for m in session.conversation_history):
                await asyncio.sleep(0.01)
            await engine._pipeline_queues[call_id].put(None)
            await runner
        assert detail_routed_to_llm.is_set() is not exact_lookup
    finally:
        if not runner.done():
            stt.results.put_nowait(None)
            engine._pipeline_queues[call_id].put_nowait(None)
            runner.cancel()
            await asyncio.gather(runner, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(("partial", "allow_lookup", "expect_cue"), [
    ("خیلی خوب باشه دستت درد نکنه", True, False),
    ("خدافظ", True, False),
    ("بدرود", True, False),
    ("آیا کلسیم کلراید دارید؟", False, False),
    ("آیا کلسیم کلراید دارید؟", True, True),
])
async def test_pending_stt_cue_requires_an_authorized_search(monkeypatch, partial, allow_lookup, expect_cue):
    engine = _build_engine(monkeypatch)
    engine.streaming_playback_manager = _FakePlaybackManager()
    cue_played = asyncio.Event()
    packets = asyncio.Queue()
    tool_name = "mcp_jooyeshgar_search_suppliers"

    class PendingSTT(STTComponent):
        def __init__(self):
            self.partial = partial

        async def transcribe(self, call_id, audio_pcm16, sample_rate_hz, options):
            packets.put_nowait(None)
            return ""

        def pop_partial(self, call_id):
            value, self.partial = self.partial, ""
            return value

        def has_pending_final(self, call_id):
            return True

    async def play_cue(*args, **kwargs):
        cue_played.set()
        return True

    cue = AsyncMock(side_effect=play_cue)
    monkeypatch.setattr(engine, "_play_pipeline_early_ack", cue)
    registry = ToolRegistry.isolated()
    registry.register_instance(_DummyTool(tool_name))
    call_id = "pending-search-cue"
    session = CallSession(call_id=call_id, caller_channel_id=call_id)
    session.pipeline_name = "p10"
    session.audio_capture_enabled = True
    session.context_name = "receptionist"
    session.tool_runtime_registry = registry
    session.allowed_tools = [tool_name] if allow_lookup else []

    class SilentLLM(LLMComponent):
        async def generate(self, call_id, transcript, context, options):
            return LLMResponse(text="", tool_calls=[])

    class SilentTTS(TTSComponent):
        async def synthesize(self, call_id, text, options):
            return
            yield b""

    resolution = _StubResolution(
        stt_adapter=PendingSTT(), llm_adapter=SilentLLM(), tts_adapter=SilentTTS(),
        stt_options={"streaming": False, "telephone_live_turns": True, "chunk_ms": 80},
        llm_options={"jev_fast_faq": {"search": True, "search_ack": {"pending_wavs": ["/tmp/cue.wav"]}}},
    )
    monkeypatch.setattr(engine.pipeline_orchestrator, "get_pipeline", lambda *a, **k: resolution)
    monkeypatch.setattr(engine.transport_orchestrator, "get_context_config", lambda *a, **k: SimpleNamespace(
        prompt=None, greeting=None, tools=session.allowed_tools,
        disable_global_in_call_tools=[], tool_wait_ux={"filler_enabled": True, "search_tools": [tool_name]},
    ))
    await engine.session_store.upsert_call(session)
    input_queue = engine._pipeline_queues[call_id] = asyncio.Queue()
    engine._pipeline_forced[call_id] = True
    runner = asyncio.create_task(engine._pipeline_runner(call_id))
    try:
        async with asyncio.timeout(2):
            await input_queue.put(bytes(2560))
            await packets.get()
            await asyncio.sleep(0.18)
            await input_queue.put(bytes(2560))
            await packets.get()
            if expect_cue:
                await cue_played.wait()
            else:
                await asyncio.sleep(0.05)
            await input_queue.put(None)
            await runner
        assert cue.await_count == int(expect_cue)
    finally:
        if not runner.done():
            runner.cancel()
            await asyncio.gather(runner, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(("results", "expected"), [
    ([{"title": "داستانک‌های شاهنامه", "seller": "کتاب‌فروش"}], "فروشنده‌ای پیدا نکردم"),
    ([{"title": "Digital Oscilloscope DHO 804", "seller": "فروشنده ابزار"}], "این محصول رو آگهی کرده"),
    (None, "نتونستم نتیجه"),
])
async def test_supplier_search_reports_evidence_without_stock_claims(monkeypatch, results, expected):
    from src.pipelines.jev_routes import SUPPLIERS, search_candidate

    engine = _build_engine(monkeypatch, overlap=False)
    engine.streaming_playback_manager = _FakePlaybackManager()
    stt = _ResultStreamingStubSTT()
    spoken = asyncio.Queue()
    requested = []
    query = "اسیلوسکوپ"

    class SearchLLM(LLMComponent):
        async def generate(self, call_id, transcript, context, options):
            if not transcript:
                return LLMResponse(text="بله موجوده، دوباره جست‌وجو می‌کنم.", tool_calls=[])
            tool, product = search_candidate(transcript, catalog_aliases=True)
            requested.append(product)
            return LLMResponse(text="", tool_calls=[{
                "id": "test-supplier", "name": tool, "parameters": {"query": product},
                "origin": "jev_quick_search",
            }])

    class CaptureTTS(TTSComponent):
        async def synthesize(self, call_id, text, options):
            spoken.put_nowait(text)
            yield bytes(320)

    tool_result = {"status": "timeout"} if results is None else {
        "status": "success", "result": {"structuredContent": {"query": query, "results": results}},
    }
    registry = ToolRegistry.isolated()
    registry.register_instance(_DummyTool(SUPPLIERS, tool_result))
    call_id = "verified-supplier-answer"
    session = CallSession(call_id=call_id, caller_channel_id=call_id)
    session.pipeline_name = "p10"
    session.context_name = "receptionist"
    session.tool_runtime_registry = registry
    session.allowed_tools = [SUPPLIERS]
    resolution = _StubResolution(
        stt_adapter=stt, llm_adapter=SearchLLM(), tts_adapter=CaptureTTS(),
        stt_options={"streaming": True, "telephone_live_turns": True},
        llm_options={"jev_fast_faq": {"search": True, "catalog_aliases": True, "direct_sellers": True}},
    )
    monkeypatch.setattr(engine.pipeline_orchestrator, "get_pipeline", lambda *a, **k: resolution)
    monkeypatch.setattr(engine.transport_orchestrator, "get_context_config", lambda *a, **k: SimpleNamespace(
        prompt=None, greeting=None, tools=[SUPPLIERS], disable_global_in_call_tools=[], tool_wait_ux=None,
    ))
    await engine.session_store.upsert_call(session)
    input_queue = engine._pipeline_queues[call_id] = asyncio.Queue()
    engine._pipeline_forced[call_id] = True
    runner = asyncio.create_task(engine._pipeline_runner(call_id))
    try:
        async with asyncio.timeout(3):
            await stt.started.wait()
            await stt.results.put("ممنون، منم خوبم اوسیلوسکوپ دارین؟")
            answer = await spoken.get()
            await input_queue.put(None)
            await runner
        assert requested == [query]
        assert expected in answer
        assert all(word not in answer for word in ("بله", "موجوده", "نداریم", "کتاب‌فروش"))
    finally:
        if not runner.done():
            runner.cancel()
            await asyncio.gather(runner, return_exceptions=True)
