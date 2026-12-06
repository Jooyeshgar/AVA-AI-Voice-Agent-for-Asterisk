from pathlib import Path
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src.config import AppConfig
from src.core.models import CallSession
from src.core.no_input_watchdog import NoInputPolicy, NoInputWatchdog
from src.engine import Engine
from src.pipelines.base import LLMComponent, LLMResponse, STTComponent, TTSComponent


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


class _StubResolution:
    def __init__(self, *, stt_adapter, llm_adapter, tts_adapter, stt_options=None):
        self.stt_adapter = stt_adapter
        self.llm_adapter = llm_adapter
        self.tts_adapter = tts_adapter
        self.stt_options = stt_options or {}
        self.llm_options = {}
        self.tts_options = {}
        self.prepared = True

    def component_summary(self):
        return {"stt": "stub", "llm": "stub", "tts": "stub"}


@pytest.mark.asyncio
async def test_no_input_processing_cleared_when_pipeline_turn_returns_early(monkeypatch):
    import src.engine as eng_mod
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
    )
    engine = Engine(cfg)
    engine.pipeline_orchestrator._started = True
    engine.ari_client.set_channel_var = AsyncMock(return_value=True)
    monkeypatch.setattr(engine, "_persist_call_history", AsyncMock())
    monkeypatch.setattr(engine, "_persist_abandoned_call_history", AsyncMock())

    watchdog = NoInputWatchdog(announce=AsyncMock(return_value=True), hangup=AsyncMock())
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
    session.pipeline_name = "p1"
    await engine.session_store.upsert_call(session)
    await watchdog.register(call_id, NoInputPolicy(initial_timeout_sec=30.0), is_outbound=False)
    await watchdog.mark_ready(call_id)

    try:
        await engine._ensure_pipeline_runner(session, forced=True)
        await asyncio.wait_for(stt.started.wait(), timeout=2.0)
        await stt.results.put("hello there caller")
        await asyncio.wait_for(llm_called.wait(), timeout=2.0)
        for _ in range(40):
            snap = watchdog.snapshot(call_id)
            if snap and snap["processing"] is False:
                break
            await asyncio.sleep(0.01)
        assert watchdog.snapshot(call_id)["processing"] is False
    finally:
        await watchdog.stop(call_id)
        await engine._cleanup_call(call_id)
