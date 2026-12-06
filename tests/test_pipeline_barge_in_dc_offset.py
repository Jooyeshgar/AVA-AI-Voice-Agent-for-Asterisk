from pathlib import Path
import struct
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src import engine as engine_module
from src.audio.audiosocket_protocol import AudioSocketAudioFrame
from tests.test_google_long_audio_playback import ingress_engine


def _dc_frame(amplitude: int, dc: int = 1500) -> AudioSocketAudioFrame:
    pcm = struct.pack("<hh", dc + amplitude, dc - amplitude) * 80
    return AudioSocketAudioFrame(pcm, 0x10, "slin", 8000)


@pytest.mark.asyncio
async def test_pipeline_barge_in_ignores_dc_offset_and_triggers_on_ac_speech():
    assert Path(engine_module.__file__).resolve().is_relative_to(Path(__file__).resolve().parents[1])
    e, s, _ = ingress_engine(rate=8000)
    s.provider_name = "gated"
    s.pipeline_name = "p1"
    e._pipeline_forced[s.call_id] = True
    s.audio_capture_enabled = False
    s.tts_started_ts = 1.0
    e.provider_kinds["gated"] = "openai"
    e._call_providers[s.call_id] = SimpleNamespace(
        send_audio=AsyncMock(),
        get_capabilities=lambda: SimpleNamespace(requires_continuous_audio=False),
        config=SimpleNamespace(continuous_input=False),
    )
    e.config.active_pipeline = "p1"
    e.config.barge_in = SimpleNamespace(
        enabled=True,
        pipeline_energy_threshold=1000,
        pipeline_min_ms=40,
        min_ms=40,
        initial_protection_ms=0,
        greeting_protection_ms=0,
        cooldown_ms=0,
        post_tts_end_protection_ms=0,
        pipeline_talk_detect_enabled=False,
    )
    e._apply_barge_in_action = AsyncMock()
    await e.session_store.upsert_call(s)

    # Quiet DC-biased frames (dc=1500, ac=200 => raw RMS > 1500, AC RMS = 200 < 1000) must NOT barge in.
    for _ in range(4):
        await e._audiosocket_handle_audio("ingress", _dc_frame(amplitude=200, dc=1500))
    assert e._apply_barge_in_action.await_count == 0
    assert s.barge_in_candidate_ms == 0

    # Real AC speech riding on DC bias (ac=1500 >= 1000) MUST trigger after 40ms (2 frames).
    for _ in range(2):
        await e._audiosocket_handle_audio("ingress", _dc_frame(amplitude=1500, dc=1500))
    e._apply_barge_in_action.assert_awaited_once_with(
        s.call_id, source="local_vad", reason="pipeline_tts_overlap",
    )
