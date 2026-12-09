import asyncio
import base64
import json
import wave
from io import BytesIO
from unittest.mock import MagicMock

import pytest

from src.audio.resampler import convert_pcm16le_to_target_format
from src.config import AppConfig, OpenAIProviderConfig
from src.pipelines.base import ProductClarification
from src.pipelines.openai import OpenAISTTAdapter, OpenAILLMAdapter, OpenAITTSAdapter
from src.pipelines.orchestrator import PipelineOrchestrator
from src.tools.base import ToolPhase


def _build_app_config() -> AppConfig:
    providers = {
        "openai": {
            "api_key": "test-key",
            "organization": "test-org",
            "project": "test-project",
            "realtime_base_url": "wss://api.openai.com/v1/realtime",
            "chat_base_url": "https://api.openai.com/v1",
            "tts_base_url": "https://api.openai.com/v1/audio/speech",
            "realtime_model": "gpt-realtime",
            "chat_model": "gpt-4o-mini",
            "tts_model": "gpt-4o-mini-tts",
            "voice": "alloy",
            "default_modalities": ["text"],
            "input_encoding": "linear16",
            "input_sample_rate_hz": 8000,
            "target_encoding": "mulaw",
            "target_sample_rate_hz": 8000,
            "chunk_size_ms": 20,
            "response_timeout_sec": 2.0,
        }
    }
    pipelines = {
        "openai_stack": {
            "stt": "openai_stt",
            "llm": "openai_llm",
            "tts": "openai_tts",
            "options": {
                "stt": {},
                "llm": {"use_realtime": False, "temperature": 0.5},
                "tts": {"format": {"encoding": "mulaw", "sample_rate": 8000}},
            },
        }
    }
    return AppConfig(
        default_provider="openai",
        providers=providers,
        asterisk={"host": "127.0.0.1", "username": "ari", "password": "secret"},
        llm={"initial_greeting": "hi", "prompt": "prompt", "model": "gpt-4o"},
        audio_transport="audiosocket",
        downstream_mode="stream",
        pipelines=pipelines,
        active_pipeline="openai_stack",
    )


class _MockWebSocket:
    def __init__(self):
        self.sent = []
        self._queue: asyncio.Queue = asyncio.Queue()
        self.closed = False

    async def send(self, data):
        self.sent.append(data)

    async def recv(self):
        return await self._queue.get()

    async def close(self):
        self.closed = True

    def push(self, message):
        self._queue.put_nowait(message)


class _FakeResponse:
    def __init__(self, body: bytes, status: int = 200):
        self._body = body
        self.status = status

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def read(self):
        return self._body

    async def text(self):
        return self._body.decode("utf-8", errors="ignore")


class _FakeSession:
    def __init__(self, body: bytes, status: int = 200):
        self._body = body
        self._status = status
        self.requests = []
        self.closed = False

    def post(self, url, json=None, data=None, headers=None, timeout=None):
        self.requests.append({"url": url, "json": json, "data": data, "headers": headers, "timeout": timeout})
        return _FakeResponse(self._body, status=self._status)

    async def close(self):
        self.closed = True


class _TimeoutStream:
    def __aiter__(self):
        return self

    async def __anext__(self):
        raise asyncio.TimeoutError("simulated first-token timeout")


class _FakeStreamingResponse(_FakeResponse):
    def __init__(self, content, status: int = 200):
        super().__init__(b"", status=status)
        self.content = content


class _FakeStreamingSession(_FakeSession):
    def __init__(self, content, status: int = 200):
        super().__init__(b"", status=status)
        self._content = content

    def post(self, url, json=None, data=None, headers=None, timeout=None):
        self.requests.append({"url": url, "json": json, "data": data, "headers": headers, "timeout": timeout})
        return _FakeStreamingResponse(self._content, status=self._status)


@pytest.mark.asyncio
@pytest.mark.parametrize("clarification", [None, "repeat_product"])
async def test_openai_stt_adapter_transcribes(clarification):
    app_config = _build_app_config()
    provider_config = OpenAIProviderConfig(**app_config.providers["openai"])
    payload = {"text": "سلام چطوری رضا جان خوبی"}
    if clarification:
        payload["clarification"] = clarification
    body = json.dumps(payload).encode("utf-8")
    fake_session = _FakeSession(body)
    adapter = OpenAISTTAdapter(
        "openai_stt",
        app_config,
        provider_config,
        {},
        session_factory=lambda: fake_session,
    )

    await adapter.start()
    await adapter.open_call("call-1", {})

    audio_buffer = b"\x00\x10" * 160  # 10 ms @ 16 kHz
    transcript = await adapter.transcribe("call-1", audio_buffer, 16000, {})
    assert transcript == payload["text"]
    assert isinstance(transcript, ProductClarification) == bool(clarification)
    request = fake_session.requests[0]
    assert request["url"].endswith("/audio/transcriptions")
    assert request["headers"]["Authorization"] == "Bearer test-key"
    assert request["data"] is not None


@pytest.mark.asyncio
async def test_openai_llm_adapter_chat_completion(monkeypatch):
    app_config = _build_app_config()
    provider_config = OpenAIProviderConfig(**app_config.providers["openai"])
    body = json.dumps({"choices": [{"message": {"content": "hi there"}}]}).encode("utf-8")
    fake_session = _FakeSession(body)

    adapter = OpenAILLMAdapter(
        "openai_llm",
        app_config,
        provider_config,
        {"use_realtime": False},
        session_factory=lambda: fake_session,
    )

    await adapter.start()
    summary_prompt = "Summarize the call. Do not use the agent persona."
    response = await adapter.generate(
        "call-1",
        "hello",
        {"system_prompt": summary_prompt},
        {"system_prompt": summary_prompt, "instructions": summary_prompt},
    )
    assert response.text == "hi there"

    request = fake_session.requests[0]
    assert request["json"]["model"] == "gpt-4o-mini"
    assert request["json"]["messages"][0] == {"role": "system", "content": summary_prompt}
    assert request["json"]["messages"][-1] == {"role": "user", "content": "hello"}


@pytest.mark.asyncio
async def test_openai_llm_uses_captured_registry_for_tool_schemas(monkeypatch):
    app_config = _build_app_config()
    provider_config = OpenAIProviderConfig(**app_config.providers["openai"])
    body = json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode("utf-8")
    fake_session = _FakeSession(body)
    adapter = OpenAILLMAdapter(
        "openai_llm",
        app_config,
        provider_config,
        {"use_realtime": False},
        session_factory=lambda: fake_session,
    )
    definition = MagicMock()
    definition.phase = ToolPhase.IN_CALL
    definition.to_openai_schema.return_value = {
        "type": "function",
        "function": {
            "name": "captured_tool",
            "description": "Captured generation tool",
            "parameters": {"type": "object", "properties": {}},
        },
    }
    captured_tool = MagicMock(definition=definition)
    captured_registry = MagicMock()
    captured_registry.get.return_value = captured_tool
    live_registry = MagicMock()
    live_registry.get.return_value = None
    adapter.bind_tool_registry(captured_registry)
    monkeypatch.setattr("src.pipelines.openai.tool_registry", live_registry)

    await adapter.start()
    await adapter.generate(
        "call-1", "hello", {}, {"tools": ["captured_tool"]}
    )

    assert fake_session.requests[0]["json"]["tools"] == [
        definition.to_openai_schema.return_value
    ]
    captured_registry.get.assert_called_once_with("captured_tool")
    live_registry.get.assert_not_called()


def _tool_with_phase(name, phase):
    definition = MagicMock()
    definition.phase = phase
    definition.to_openai_schema.return_value = {
        "type": "function",
        "function": {"name": name, "description": name, "parameters": {"type": "object", "properties": {}}},
    }
    return MagicMock(definition=definition)


@pytest.mark.asyncio
async def test_openai_llm_stream_leaves_non_in_call_tools_out_of_the_request():
    app_config = _build_app_config()
    provider_config = OpenAIProviderConfig(**app_config.providers["openai"])
    fake_session = _FakeStreamingSession(_SSEStream([{"choices": [{"delta": {"content": "ok"}}]}]))
    adapter = OpenAILLMAdapter(
        "openai_llm",
        app_config,
        provider_config,
        {"use_realtime": False},
        session_factory=lambda: fake_session,
    )
    in_call = _tool_with_phase("in_call_tool", ToolPhase.IN_CALL)
    post_call = _tool_with_phase("post_call_tool", ToolPhase.POST_CALL)
    registry = MagicMock()
    registry.get.side_effect = {"in_call_tool": in_call, "post_call_tool": post_call}.get
    adapter.bind_tool_registry(registry)

    await adapter.start()
    _ = [
        chunk
        async for chunk in adapter.generate_stream(
            "call-1", "hello", {"system_prompt": "You are helpful."}, {"tools": ["in_call_tool", "post_call_tool"]}
        )
    ]

    assert fake_session.requests[0]["json"]["tools"] == [in_call.definition.to_openai_schema.return_value]


@pytest.mark.asyncio
async def test_openai_llm_stream_timeout_returns_empty_for_serial_fallback():
    app_config = _build_app_config()
    provider_config = OpenAIProviderConfig(**app_config.providers["openai"])
    fake_session = _FakeStreamingSession(_TimeoutStream())
    adapter = OpenAILLMAdapter(
        "openai_llm",
        app_config,
        provider_config,
        {"use_realtime": False, "timeout_sec": 1.5},
        session_factory=lambda: fake_session,
    )

    await adapter.start()
    chunks = [chunk async for chunk in adapter.generate_stream("call-1", "hello", {"system_prompt": "You are helpful."}, {})]

    assert chunks == []
    assert fake_session.requests[0]["json"]["stream"] is True
    assert fake_session.requests[0]["timeout"] == 1.5
    assert adapter._pending_tool_calls_by_call["call-1"] == []


class _SSEStream:
    def __init__(self, events):
        self._lines = [("data: " + json.dumps(e) + "\n").encode("utf-8") for e in events] + [b"data: [DONE]\n"]

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._lines:
            raise StopAsyncIteration
        return self._lines.pop(0)


async def _stream_tool_calls(tool_call_deltas):
    app_config = _build_app_config()
    provider_config = OpenAIProviderConfig(**app_config.providers["openai"])
    events = [{"choices": [{"delta": {"tool_calls": deltas}}]} for deltas in tool_call_deltas]
    adapter = OpenAILLMAdapter(
        "openai_llm",
        app_config,
        provider_config,
        {"use_realtime": False},
        session_factory=lambda: _FakeStreamingSession(_SSEStream(events)),
    )
    await adapter.start()
    _ = [chunk async for chunk in adapter.generate_stream("call-1", "hello", {"system_prompt": "You are helpful."}, {})]
    return adapter._pending_tool_calls_by_call["call-1"]


@pytest.mark.asyncio
async def test_openai_llm_stream_keeps_two_tool_calls_without_index_apart():
    calls = await _stream_tool_calls([
        [{"id": "call_a", "type": "function", "function": {"name": "hangup_call", "arguments": ""}}],
        [{"function": {"arguments": "{\"reason\":"}}],
        [{"function": {"arguments": "\"done\"}"}}],
        [{"id": "call_b", "type": "function", "function": {"name": "transfer", "arguments": "{\"to\":\"100\"}"}}],
    ])

    assert [(c["id"], c["name"], c["parameters"]) for c in calls] == [
        ("call_a", "hangup_call", {"reason": "done"}),
        ("call_b", "transfer", {"to": "100"}),
    ]


@pytest.mark.asyncio
async def test_openai_llm_stream_joins_fragments_that_repeat_id_without_index():
    calls = await _stream_tool_calls([
        [{"id": "call_a", "function": {"name": "hangup_call", "arguments": "{\"reason\":"}}],
        [{"id": "call_a", "function": {"name": "hangup_call", "arguments": "\"done\"}"}}],
    ])

    assert [(c["id"], c["name"], c["parameters"]) for c in calls] == [("call_a", "hangup_call", {"reason": "done"})]


@pytest.mark.asyncio
async def test_openai_llm_stream_still_merges_indexed_tool_calls():
    calls = await _stream_tool_calls([
        [{"index": 0, "id": "call_a", "function": {"name": "hangup_call", "arguments": ""}},
         {"index": 1, "id": "call_b", "function": {"name": "transfer", "arguments": ""}}],
        [{"index": 1, "function": {"arguments": "{\"to\":\"100\"}"}}],
        [{"index": 0, "function": {"arguments": "{}"}}],
    ])

    assert [(c["id"], c["name"], c["parameters"]) for c in calls] == [
        ("call_a", "hangup_call", {}),
        ("call_b", "transfer", {"to": "100"}),
    ]


@pytest.mark.asyncio
async def test_openai_llm_adapter_realtime(monkeypatch):
    app_config = _build_app_config()
    provider_config = OpenAIProviderConfig(**app_config.providers["openai"])
    adapter = OpenAILLMAdapter("openai_llm", app_config, provider_config, {"use_realtime": True})

    mock_ws = _MockWebSocket()

    async def fake_connect(*args, **kwargs):
        return mock_ws

    monkeypatch.setattr("src.pipelines.openai.websockets.connect", fake_connect)

    await adapter.start()
    task = asyncio.create_task(
        adapter.generate(
            "call-1",
            "hello listener",
            {"system_prompt": "You are concise."},
            {"use_realtime": True},
        )
    )

    await asyncio.sleep(0)
    mock_ws.push(json.dumps({"type": "response.output_text.delta", "delta": "response"}))
    mock_ws.push(json.dumps({"type": "response.output_text.done"}))

    result = await task
    assert result == "response"

    session_event = json.loads(mock_ws.sent[0])
    assert session_event["type"] == "session.create"
    response_event = json.loads(mock_ws.sent[1])
    assert response_event["type"] == "response.create"


@pytest.mark.asyncio
async def test_openai_tts_adapter_synthesizes_chunks():
    app_config = _build_app_config()
    provider_config = OpenAIProviderConfig(**app_config.providers["openai"])

    pcm_audio = b"\x00\x10" * 160  # 20 ms @ 8 kHz
    buf = BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(8000)
        wf.writeframes(pcm_audio)
    wav_bytes = buf.getvalue()
    fake_session = _FakeSession(wav_bytes)

    adapter = OpenAITTSAdapter(
        "openai_tts",
        app_config,
        provider_config,
        {"response_format": "wav", "format": {"encoding": "mulaw", "sample_rate": 8000}},
        session_factory=lambda: fake_session,
    )

    await adapter.start()
    await adapter.open_call("call-1", {})

    chunks = [chunk async for chunk in adapter.synthesize("call-1", "Hello caller", {})]
    synthesized = b"".join(chunks)
    expected = convert_pcm16le_to_target_format(pcm_audio, "mulaw")

    assert synthesized == expected
    request = fake_session.requests[0]
    assert request["json"]["model"] == "gpt-4o-mini-tts"
    assert request["json"]["voice"] == "alloy"
    assert request["json"]["response_format"] == "wav"


@pytest.mark.asyncio
async def test_pipeline_orchestrator_registers_openai_adapters():
    app_config = _build_app_config()
    orchestrator = PipelineOrchestrator(app_config)
    await orchestrator.start()

    resolution = orchestrator.get_pipeline("call-1")
    assert isinstance(resolution.stt_adapter, OpenAISTTAdapter)
    assert isinstance(resolution.llm_adapter, OpenAILLMAdapter)
    assert isinstance(resolution.tts_adapter, OpenAITTSAdapter)
    assert resolution.tts_options["format"]["encoding"] == "mulaw"


@pytest.mark.asyncio
async def test_openai_llm_stream_keeps_distinct_ids_apart_when_they_share_index_zero():
    calls = await _stream_tool_calls([
        [{"index": 0, "id": "call_a", "type": "function", "function": {"name": "hangup_call", "arguments": "{\"reason\":\"done\"}"}}],
        [{"index": 0, "id": "call_b", "type": "function", "function": {"name": "transfer", "arguments": "{\"to\":\"100\"}"}}],
    ])

    assert [(c["id"], c["name"], c["parameters"]) for c in calls] == [
        ("call_a", "hangup_call", {"reason": "done"}),
        ("call_b", "transfer", {"to": "100"}),
    ]


@pytest.mark.asyncio
async def test_openai_llm_stream_continues_the_latest_call_that_shares_an_index():
    calls = await _stream_tool_calls([
        [{"index": 0, "id": "call_a", "function": {"name": "hangup_call", "arguments": "{}"}}],
        [{"index": 0, "id": "call_b", "function": {"name": "transfer", "arguments": "{\"to\":"}}],
        [{"index": 0, "function": {"arguments": "\"100\"}"}}],
    ])

    assert [(c["id"], c["name"], c["parameters"]) for c in calls] == [
        ("call_a", "hangup_call", {}),
        ("call_b", "transfer", {"to": "100"}),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("final_index", [0, None])
@pytest.mark.parametrize("repeat_final_id", [False, True])
async def test_openai_llm_stream_rejoins_interleaved_calls_sharing_an_index(final_index, repeat_final_id):
    """Repeated IDs and anonymous fragments must continue the same call once."""
    final_delta = {"function": {"arguments": '00"}'}}
    if final_index is not None:
        final_delta["index"] = final_index
    if repeat_final_id:
        final_delta["id"] = "call_a"
    calls = await _stream_tool_calls([
        [{"index": 0, "id": "call_a", "function": {"name": "transfer", "arguments": '{"target":'}}],
        [{"index": 0, "id": "call_b", "function": {"name": "check_extension_status", "arguments": '{"extension":"200"}'}}],
        [{"index": 0, "id": "call_a", "function": {"name": "transfer", "arguments": '"1'}}],
        [final_delta],
    ])

    assert [(c["id"], c["name"], c["parameters"]) for c in calls] == [
        ("call_a", "transfer", {"target": "100"}),
        ("call_b", "check_extension_status", {"extension": "200"}),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("interleave_other_call", [False, True])
async def test_openai_llm_stream_remembers_an_index_first_seen_on_a_known_id(interleave_other_call):
    """A late index must route anonymous fragments back to the original call."""
    deltas = [[{"id": "call_a", "function": {"name": "transfer", "arguments": '{"target":'}}]]
    if interleave_other_call:
        deltas.append([{"index": 0, "id": "call_b", "function": {"name": "hangup_call", "arguments": '{}'}}])
    deltas.extend([
        [{"index": 0, "id": "call_a", "function": {"arguments": '"1'}}],
        [{"index": 0, "function": {"arguments": '00"}'}}],
    ])
    calls = await _stream_tool_calls(deltas)

    expected = [("call_a", "transfer", {"target": "100"})]
    if interleave_other_call:
        expected.append(("call_b", "hangup_call", {}))
    assert [(c["id"], c["name"], c["parameters"]) for c in calls] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("encoded", [False, True])
async def test_qwen_markup_is_removed_before_streaming_words(encoded):
    opening, closing = ("&lt;tool_call&gt;", "&lt;/tool_call&gt;") if encoded else ("<tool_call>", "</tool_call>")
    raw = f'بله، {opening}search({{"query":"آزمایشی"}}){closing} در خدمتم.'
    events = [{"choices": [{"delta": {"content": char}}]} for char in raw]
    cfg = _build_app_config()
    fake = _FakeStreamingSession(_SSEStream(events))
    adapter = OpenAILLMAdapter(
        "openai_llm", cfg, OpenAIProviderConfig(**cfg.providers["openai"]),
        {"strip_tool_call_markup": True}, session_factory=lambda: fake,
    )
    chunks = [chunk async for chunk in adapter.generate_stream("test", "سلام", {}, {})]
    assert "".join(chunks) == "بله،  در خدمتم."
    assert adapter._pending_tool_calls_by_call["test"] == []
    assert "structured tool_calls field" in fake.requests[0]["json"]["messages"][0]["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("transcript, expected", [
    ("ممنون، خداحافظ.", "خداحافظ، روز خوبی داشته باشید."),
    ("قیمت دستگاه جوش چقدره؟", ""),
])
async def test_qwen_textual_hangup_only_returns_safe_farewell(streaming, transcript, expected):
    raw = '<tool_call>hangup_call({"farewell_message":"خداحافظ، روز خوبی داشته باشید."})</tool_call>'
    cfg = _build_app_config()
    if streaming:
        content = _SSEStream([{"choices": [{"delta": {"content": char}}]} for char in raw])
        fake = _FakeStreamingSession(content)
    else:
        fake = _FakeSession(json.dumps({"choices": [{"message": {"content": raw}}]}).encode("utf-8"))
    adapter = OpenAILLMAdapter(
        "openai_llm", cfg, OpenAIProviderConfig(**cfg.providers["openai"]),
        {"strip_tool_call_markup": True}, session_factory=lambda: fake,
    )
    if streaming:
        assert "".join([chunk async for chunk in adapter.generate_stream("test", transcript, {}, {})]) == expected
        assert adapter._pending_tool_calls_by_call["test"] == []
    else:
        response = await adapter.generate("test", transcript, {}, {})
        assert response.text == expected
        assert not response.tool_calls


@pytest.mark.asyncio
async def test_qwen_unclosed_markup_keeps_native_streaming_tool():
    events = [
        {"choices": [{"delta": {"content": "<tool_call>hangup_call("}}]},
        {"choices": [{"delta": {"tool_calls": [{
            "index": 0, "id": "native",
            "function": {"name": "hangup_call", "arguments": '{"farewell_message":"خداحافظ."}'},
        }]}}]},
    ]
    cfg = _build_app_config()
    adapter = OpenAILLMAdapter(
        "openai_llm", cfg, OpenAIProviderConfig(**cfg.providers["openai"]),
        {"strip_tool_call_markup": True}, session_factory=lambda: _FakeStreamingSession(_SSEStream(events)),
    )
    chunks = [chunk async for chunk in adapter.generate_stream("test", "خداحافظ", {}, {})]
    assert not chunks
    assert adapter._pending_tool_calls_by_call["test"][0]["id"] == "native"


@pytest.mark.asyncio
@pytest.mark.parametrize("winner", ["jev", "luna", "ambiguous", "search"])
async def test_jev_quick_faq_races_normal_response_and_keeps_fallback(winner):
    cfg = _build_app_config()
    adapter = OpenAILLMAdapter(
        "openai_llm", cfg, OpenAIProviderConfig(**cfg.providers["openai"]),
        {"jev_fast_faq": {"replies": {"company_name": {"text": "اسم مجموعه‌مون جویشگره."}}}},
    )
    regular_cancelled = asyncio.Event()
    decision_cancelled = asyncio.Event()
    decision_started = asyncio.Event()

    async def regular(*_args):
        try:
            if winner in ("jev", "ambiguous"):
                await asyncio.sleep(.03)
            yield "روند "
            yield "عادی"
        except asyncio.CancelledError:
            regular_cancelled.set()
            raise

    async def decide(*_args):
        decision_started.set()
        try:
            if winner == "luna":
                await asyncio.sleep(.2)
            return "" if winner == "ambiguous" else "اسم مجموعه‌مون جویشگره."
        except asyncio.CancelledError:
            decision_cancelled.set()
            raise

    adapter._generate_regular_stream = regular
    adapter._choose_jev_faq = decide
    question = "شماره فروشندهٔ جویشگر چنده؟" if winner == "search" else "اسم شرکتتون چیه؟"
    spoken = "".join([chunk async for chunk in adapter.generate_stream("test", question, {}, {})])
    if winner == "jev":
        assert spoken == "اسم مجموعه‌مون جویشگره." and regular_cancelled.is_set()
        assert adapter._pending_tool_calls_by_call["test"] == []
    else:
        assert spoken == "روند عادی"
    if winner == "luna":
        assert decision_cancelled.is_set()
    if winner == "search":
        assert not decision_started.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("text", ["قیمت <", "سلام &", "بخش < ۱۰۰"])
async def test_chat_tool_markup_filter_flush_preserves_trailing_prefix(streaming, text):
    cfg = _build_app_config()
    if streaming:
        content = _SSEStream([{"choices": [{"delta": {"content": ch}}]} for ch in text])
        fake = _FakeStreamingSession(content)
    else:
        fake = _FakeSession(json.dumps({"choices": [{"message": {"content": text}}]}).encode("utf-8"))
    adapter = OpenAILLMAdapter(
        "openai_llm",
        cfg,
        OpenAIProviderConfig(**cfg.providers["openai"]),
        {"strip_tool_call_markup": True},
        session_factory=lambda: fake,
    )
    if streaming:
        out = "".join([chunk async for chunk in adapter.generate_stream("test", "سلام", {}, {})])
    else:
        res = await adapter.generate("test", "سلام", {}, {})
        out = res.text
    assert out == text


@pytest.mark.asyncio
async def test_openai_stt_logs_empty_at_debug_and_text_at_info(monkeypatch):
    from unittest.mock import Mock
    import src.pipelines.openai as openai_mod

    app_config = _build_app_config()
    provider_config = OpenAIProviderConfig(**app_config.providers["openai"])
    log = Mock()
    monkeypatch.setattr(openai_mod, "logger", log)

    empty_session = _FakeSession(json.dumps({"text": ""}).encode("utf-8"))
    adapter = OpenAISTTAdapter(
        "openai_stt",
        app_config,
        provider_config,
        {},
        session_factory=lambda: empty_session,
    )
    await adapter.start()
    assert await adapter.transcribe("c1", b"\x00\x10" * 160, 16000, {}) == ""
    assert any(c.args and c.args[0] == "OpenAI STT transcript received" for c in log.debug.call_args_list)
    assert not any(c.args and c.args[0] == "OpenAI STT transcript received" for c in log.info.call_args_list)

    log.reset_mock()
    adapter._session = _FakeSession(json.dumps({"text": "سلام"}).encode("utf-8"))
    assert await adapter.transcribe("c1", b"\x00\x10" * 160, 16000, {}) == "سلام"
    assert any(c.args and c.args[0] == "OpenAI STT transcript received" for c in log.info.call_args_list)


@pytest.mark.asyncio
@pytest.mark.parametrize("already_sent", [False, True])
async def test_openai_tts_fallback_never_repeats_a_partially_played_reply(monkeypatch, already_sent):
    config = _build_app_config()
    adapter = OpenAITTSAdapter("openai_tts", config, OpenAIProviderConfig(**config.providers["openai"]), {})
    calls = []

    async def synthesize_once(call_id, text, options):
        calls.append(options["tts_base_url"])
        if options["tts_base_url"] == "local":
            if already_sent:
                yield b"some audio"
            raise RuntimeError("local voice unavailable")
        yield b"fallback audio"

    monkeypatch.setattr(adapter, "_synthesize_once", synthesize_once)
    options = {"tts_base_url": "local", "fallback": {"tts_base_url": "cloud"}}
    chunks = []
    if already_sent:
        with pytest.raises(RuntimeError, match="local voice unavailable"):
            async for chunk in adapter.synthesize("call", "سلام", options):
                chunks.append(chunk)
        assert chunks == [b"some audio"]
        assert calls == ["local"]
    else:
        assert [chunk async for chunk in adapter.synthesize("call", "سلام", options)] == [b"fallback audio"]
        assert calls == ["local", "cloud"]


@pytest.mark.asyncio
async def test_openai_tts_compose_options_and_fallback_support_model_and_tts_model(monkeypatch):
    config = _build_app_config()
    provider = OpenAIProviderConfig(**config.providers["openai"])
    adapter = OpenAITTSAdapter("openai_tts", config, provider, {"tts_model": "tts-1"})
    assert adapter._compose_options({})["tts_model"] == "tts-1"

    seen_models = []

    async def synthesize_once(call_id, text, options):
        merged = adapter._compose_options(options)
        seen_models.append((merged["tts_base_url"], merged["tts_model"]))
        if merged["tts_base_url"] == "local":
            raise RuntimeError("local down")
        yield b"ok"

    monkeypatch.setattr(adapter, "_synthesize_once", synthesize_once)
    options = {
        "tts_base_url": "local",
        "tts_model": "tts-1",
        "fallback": {"tts_base_url": "cloud", "model": "google/gemini-3.8-flash-lite-tts"},
    }
    assert [c async for c in adapter.synthesize("call", "سلام", options)] == [b"ok"]
    assert seen_models == [("local", "tts-1"), ("cloud", "google/gemini-3.8-flash-lite-tts")]
