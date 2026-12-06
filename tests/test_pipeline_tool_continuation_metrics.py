from pathlib import Path
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src import engine as eng_mod
from src.config import AppConfig
from src.core.models import CallSession
from src.pipelines.base import LLMComponent, LLMResponse, STTComponent, TTSComponent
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
        return bool(info) and (stream_id is None or info.get("stream_id") == stream_id)

    def cleanup_call(self, call_id):
        self.active_streams.pop(call_id, None)

    async def start_streaming_playback(self, call_id, queue, **kwargs):
        self._counter += 1
        sid = f"stream-{self._counter}"
        self.active_streams[call_id] = {"stream_id": sid, "queue": queue}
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
        self.active_streams.pop(call_id, None)
        return True


class _DummyTool(Tool):
    def __init__(self, name: str, result_payload=None):
        self._name = name
        self._result = result_payload

    @property
    def definition(self):
        return ToolDefinition(name=self._name, description=self._name, category=ToolCategory.BUSINESS)

    async def execute(self, parameters, context):
        return dict(self._result or {"status": "success", "message": "ok"})


class _StubResolution:
    def __init__(self, *, stt_adapter, llm_adapter, tts_adapter):
        self.stt_adapter = stt_adapter
        self.llm_adapter = llm_adapter
        self.tts_adapter = tts_adapter
        self.stt_options = {"streaming": True}
        self.llm_options = {}
        self.tts_options = {}
        self.prepared = True

    def component_summary(self):
        return {"stt": "stub", "llm": "stub", "tts": "stub"}


@pytest.mark.asyncio
async def test_tool_continuation_records_latency_and_hangup_sets_agent_hangup(monkeypatch):
    assert Path(eng_mod.__file__).resolve().is_relative_to(Path(__file__).resolve().parents[1])

    cfg = AppConfig(
        default_provider="local",
        providers={"local": {"enabled": True}},
        asterisk={"host": "127.0.0.1", "username": "u", "password": "p", "app_name": "test"},
        llm={"initial_greeting": "", "prompt": "Test prompt"},
        pipelines={"p1": {}},
        active_pipeline="p1",
        audio_transport="audiosocket",
        downstream_mode="stream",
        streaming={"pipeline_streaming_overlap": True},
    )
    engine = eng_mod.Engine(cfg)
    engine.pipeline_orchestrator._started = True
    engine.streaming_playback_manager = _FakePlaybackManager()
    async def play_audio(*args, playback_id=None, **kwargs):
        await engine._on_playback_finished({"playback": {"id": playback_id, "state": "done"}})
        return playback_id

    engine.playback_manager.play_audio = AsyncMock(side_effect=play_audio)
    engine.playback_manager.on_playback_finished = AsyncMock()
    engine.ari_client.set_channel_var = AsyncMock(return_value=True)
    engine.ari_client.hangup_channel = AsyncMock(return_value=True)
    monkeypatch.setattr(engine, "_persist_call_history", AsyncMock())
    monkeypatch.setattr(engine, "_persist_abandoned_call_history", AsyncMock())
    terminate_mock = AsyncMock(return_value=True)
    monkeypatch.setattr(engine, "_terminate_call_after_audio", terminate_mock)

    registry = ToolRegistry.isolated()
    registry.register_instance(_DummyTool("lookup_item", {"status": "success", "item": "ok"}))
    registry.register_instance(_DummyTool("hangup_call", {"will_hangup": True, "message": "Goodbye!"}))

    stt = _ResultStreamingStubSTT()

    class _ToolThenHangupLLM(LLMComponent):
        async def generate(self, call_id, transcript, context, options):
            prior = context.get("prior_messages") or []
            if not transcript and any(m.get("role") == "tool" for m in prior):
                return LLMResponse(text="Found your item.", tool_calls=[])
            if transcript == "check inventory":
                return LLMResponse(text="", tool_calls=[{"id": "t1", "name": "lookup_item", "parameters": {"q": "a"}}])
            return LLMResponse(text="", tool_calls=[{"id": "t2", "name": "hangup_call", "parameters": {"farewell_message": "Goodbye!"}}])

    class _DummyTTS(TTSComponent):
        async def synthesize(self, call_id, text, options):
            yield b"\xff" * 160

    res = _StubResolution(stt_adapter=stt, llm_adapter=_ToolThenHangupLLM(), tts_adapter=_DummyTTS())
    monkeypatch.setattr(engine.pipeline_orchestrator, "get_pipeline", lambda *a, **k: res)
    monkeypatch.setattr(
        engine.transport_orchestrator,
        "get_context_config",
        lambda *a, **k: SimpleNamespace(
            prompt=None,
            greeting=None,
            tools=["lookup_item", "hangup_call"],
            disable_global_in_call_tools=[],
        ),
    )

    call_id = "fix-tool-metrics"
    session = CallSession(call_id=call_id, caller_channel_id=call_id)
    session.pipeline_name = "p1"
    session.context_name = "receptionist"
    session.tool_runtime_registry = registry
    await engine.session_store.upsert_call(session)

    try:
        await engine._ensure_pipeline_runner(session, forced=True)
        await asyncio.wait_for(stt.started.wait(), timeout=2.0)

        await stt.results.put("check inventory")
        for _ in range(50):
            latest = await engine.session_store.get_by_call_id(call_id)
            if latest and latest.turn_latencies_ms:
                break
            await asyncio.sleep(0.02)
        latest = await engine.session_store.get_by_call_id(call_id)
        assert len(latest.turn_latencies_ms) == 1

        await stt.results.put("okay goodbye now")
        for _ in range(50):
            if terminate_mock.await_count >= 1:
                break
            await asyncio.sleep(0.02)
        assert terminate_mock.await_count == 1
        assert terminate_mock.await_args.kwargs.get("call_outcome") == "agent_hangup"
        assert terminate_mock.await_args.kwargs["audio_drain_confirmed"] is True
        assert terminate_mock.await_args.kwargs["expected_session"] is session
    finally:
        await engine._cleanup_call(call_id)
