from pathlib import Path
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from src.core import streaming_playback_manager as spm_mod
from src.core.models import CallSession
from src.core.session_store import SessionStore
from src.core.streaming_playback_manager import StreamingPlaybackManager


@pytest.mark.asyncio
async def test_stream_audio_loop_yields_cleanup_on_stop_requested_and_logs_mulaw_at_debug(monkeypatch):
    assert Path(spm_mod.__file__).resolve().is_relative_to(Path(__file__).resolve().parents[1])

    store = SessionStore()
    await store.upsert_call(CallSession(call_id="race-call", caller_channel_id="race-call"))
    ari = SimpleNamespace(engine=SimpleNamespace())
    mgr = StreamingPlaybackManager(store, ari, audio_transport="audiosocket")
    mgr.sample_rate = 8000

    audio_chunks = asyncio.Queue()
    jitter_buffer = asyncio.Queue(maxsize=1)
    # Fill jitter_buffer so producer must detect stop_requested cleanly or yield on exit.
    await jitter_buffer.put(b"\x00" * 160)
    await audio_chunks.put(b"\xff" * 160)

    stream_info = {
        "stream_id": "seg-1",
        "stop_requested": True,
        "producer_closed": False,
        "jitter_buffer": jitter_buffer,
    }
    mgr.active_streams["race-call"] = stream_info

    with pytest.raises(asyncio.CancelledError):
        await mgr._stream_audio_loop("race-call", "seg-1", audio_chunks, jitter_buffer)

    # Producer must have yielded cleanup without writing _JITTER_SENTINEL to jitter_buffer.
    assert stream_info["producer_closed"] is True
    assert jitter_buffer.qsize() == 1

    # Also verify μ-law -> PCM16 fast-path logs at debug, not info.
    fake_log = Mock()
    monkeypatch.setattr(spm_mod, "logger", fake_log)
    mgr.audiosocket_format = "slin16"
    mgr.active_streams["race-call"]["source_encoding"] = "mulaw"
    mgr.active_streams["race-call"]["source_sample_rate"] = 8000
    mgr.active_streams["race-call"]["target_format"] = "slin16"
    mgr.active_streams["race-call"]["target_sample_rate"] = 8000
    await mgr._process_audio_chunk("race-call", b"\xff" * 160)
    info_msgs = [c.args[0] for c in fake_log.info.call_args_list if c.args]
    debug_msgs = [c.args[0] for c in fake_log.debug.call_args_list if c.args]
    assert not any("FAST PATH" in m for m in info_msgs)
    assert any("FAST PATH" in m for m in debug_msgs)
