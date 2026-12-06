"""AudioSocket ingress must use the module-level audioop throughout.

A function-local ``import audioop`` makes the name local to the whole of
``Engine._audiosocket_handle_audio``. Every use above the import then raises
UnboundLocalError, which the surrounding ``except Exception`` blocks swallow,
so the first-frame probe, the RMS readings and energy barge-in fail silently.
With those paths live again, the probe must not byte-swap AudioSocket audio,
and the per-frame DC removal stays off (INBOUND_DC_REMOVAL_ENABLED).
"""
import audioop
import math
import random
import struct
import symtable
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from src import engine as engine_module
from src.audio.audiosocket_protocol import AudioSocketAudioFrame
from tests.test_google_long_audio_playback import ingress_engine

DC = 1500
AMPLITUDE = 6000


def biased_frame(amplitude=AMPLITUDE, dc=DC):
    """20 ms of 8 kHz slin: a square wave riding on a DC offset."""
    pcm = struct.pack("<hh", dc + amplitude, dc - amplitude) * 80
    return AudioSocketAudioFrame(pcm, 0x10, "slin", 8000)


BIASED_RMS = audioop.rms(biased_frame().payload, 2)


def non_continuous_engine(monkeypatch):
    """A provider that takes gated audio, like the pipeline-style providers."""
    e, s, _ = ingress_engine(rate=8000)
    p = SimpleNamespace(
        send_audio=AsyncMock(),
        get_capabilities=lambda: SimpleNamespace(requires_continuous_audio=False),
        config=SimpleNamespace(continuous_input=False),
    )
    s.provider_name = "gated"
    e.provider_kinds["gated"] = "gated"
    e._call_providers[s.call_id] = p
    e._apply_barge_in_action = AsyncMock()
    log = Mock()
    monkeypatch.setattr(engine_module, "logger", log)
    return e, s, p, log


def info_calls(log, event):
    return [c.kwargs for c in log.info.call_args_list if c.args and c.args[0] == event]


def test_audioop_is_not_a_local_name_in_any_engine_function():
    table = symtable.symtable(
        Path(engine_module.__file__).read_text(), engine_module.__file__, "exec"
    )
    shadowed = []

    def walk(scope):
        for child in scope.get_children():
            if child.get_type() == "function":
                try:
                    if child.lookup("audioop").is_local():
                        shadowed.append(f"{child.get_name()}:{child.get_lineno()}")
                except KeyError:
                    pass
            walk(child)

    walk(table)
    assert shadowed == []


@pytest.mark.asyncio
async def test_gated_provider_gets_unaltered_audio_and_real_guard_rms(monkeypatch):
    e, s, p, log = non_continuous_engine(monkeypatch)
    await e.session_store.upsert_call(s)
    await e._audiosocket_handle_audio("ingress", biased_frame())
    assert p.send_audio.await_args.args[0] == biased_frame().payload
    assert info_calls(log, "Inbound PCM guard RMS") == [{
        "call_id": s.call_id,
        "pre_guard_pcm_rms": BIASED_RMS,
        "post_guard_pcm_rms": BIASED_RMS,
    }]


@pytest.mark.asyncio
async def test_first_frame_probe_logs_once(monkeypatch):
    e, s, _, log = non_continuous_engine(monkeypatch)
    s.vad_state.pop("format_probe_done")
    await e.session_store.upsert_call(s)
    for _ in range(2):
        await e._audiosocket_handle_audio("ingress", biased_frame())
    probes = info_calls(log, "AudioSocket frame probe")
    assert len(probes) == 1
    assert probes[0]["rms_native"] > 0
    assert s.vad_state["format_probe_done"] is True
    assert s.vad_state["pcm16_inbound_swap"] is False


@pytest.mark.asyncio
async def test_gated_provider_energy_fallback_barges_in_during_tts(monkeypatch):
    e, s, _, _ = non_continuous_engine(monkeypatch)
    s.audio_capture_enabled = False
    await e.session_store.upsert_call(s)
    for _ in range(13):  # min_ms 250 at 20 ms per frame
        await e._audiosocket_handle_audio("ingress", biased_frame())
    e._apply_barge_in_action.assert_awaited_once_with(
        s.call_id, source="local_vad", reason="tts_overlap",
    )


@pytest.mark.asyncio
async def test_pipeline_local_energy_barges_in_without_talk_detect(monkeypatch):
    e, s, _, _ = non_continuous_engine(monkeypatch)
    e._pipeline_forced[s.call_id] = True
    s.audio_capture_enabled = False
    await e.session_store.upsert_call(s)
    for _ in range(6):  # pipeline_min_ms 120 at 20 ms per frame
        await e._audiosocket_handle_audio("ingress", biased_frame())
    e._apply_barge_in_action.assert_awaited_once_with(
        s.call_id, source="local_vad", reason="pipeline_tts_overlap",
    )


@pytest.mark.asyncio
async def test_google_live_gets_unaltered_audio():
    e, s, p = ingress_engine(rate=8000)
    e._maybe_provider_barge_in_fallback = AsyncMock()
    await e.session_store.upsert_call(s)
    await e._audiosocket_handle_audio("ingress", biased_frame())
    assert p.send_audio.await_args.args[0] == biased_frame().payload
    assert e._maybe_provider_barge_in_fallback.await_args.kwargs["pcm16"] == biased_frame().payload


@pytest.mark.asyncio
async def test_dc_removal_code_still_works_when_enabled(monkeypatch):
    monkeypatch.setattr(engine_module, "INBOUND_DC_REMOVAL_ENABLED", True)
    e, s, p = ingress_engine(rate=8000)
    e._maybe_provider_barge_in_fallback = AsyncMock()
    await e.session_store.upsert_call(s)
    await e._audiosocket_handle_audio("ingress", biased_frame())
    sent = p.send_audio.await_args.args[0]
    assert audioop.avg(sent, 2) == 0
    assert audioop.rms(sent, 2) == AMPLITUDE


@pytest.mark.asyncio
@pytest.mark.parametrize("protection", ["below_threshold", "initial_window"])
async def test_pipeline_local_energy_respects_its_gates(monkeypatch, protection):
    e, s, _, _ = non_continuous_engine(monkeypatch)
    e._pipeline_forced[s.call_id] = True
    s.audio_capture_enabled = False
    frame = biased_frame()
    if protection == "below_threshold":
        frame = biased_frame(200, dc=0)  # pipeline_energy_threshold is 300
    else:
        s.tts_started_ts = time.time()  # inside initial_protection_ms
    await e.session_store.upsert_call(s)
    for _ in range(25):
        await e._audiosocket_handle_audio("ingress", frame)
    e._apply_barge_in_action.assert_not_awaited()
    assert s.barge_in_candidate_ms == 0


def slin_frame(samples, rate):
    pcm = struct.pack(f"<{len(samples)}h", *samples)
    if rate == 16000:
        return AudioSocketAudioFrame(pcm, 0x12, "slin16", rate)
    return AudioSocketAudioFrame(pcm, 0x10, "slin", rate)


@pytest.mark.asyncio
@pytest.mark.parametrize("rate", [8000, 16000])
async def test_quiet_first_frame_does_not_byte_swap_the_call(rate):
    """Line noise on the first frame looks loud when byte-swapped; it must not stick."""
    e, s, p = ingress_engine(rate=rate)
    e._maybe_provider_barge_in_fallback = AsyncMock()
    s.vad_state.pop("format_probe_done")
    await e.session_store.upsert_call(s)
    n = rate // 50
    rng = random.Random(7)
    noise = [int(rng.gauss(0, 20)) for _ in range(n)]
    speech = [int(3000 * math.sin(2 * math.pi * 300 * i / rate)) for i in range(n)]
    await e._audiosocket_handle_audio("ingress", slin_frame(noise, rate))
    await e._audiosocket_handle_audio("ingress", slin_frame(speech, rate))
    first, second = (c.args[0] for c in p.send_audio.await_args_list)
    assert audioop.rms(first, 2) < 100
    assert second == struct.pack(f"<{n}h", *speech)
    assert s.vad_state["format_probe_done"] is True
    assert s.vad_state["pcm16_inbound_swap"] is False


def live_pipeline_playback(monkeypatch, *, greeting=False):
    import asyncio

    e, s, _, _ = non_continuous_engine(monkeypatch)
    e.config.default_provider = "pipeline"
    e.config.barge_in.pipeline_energy_threshold = 1200
    e.config.barge_in.greeting_protection_ms = 1000
    e._call_providers.pop(s.call_id)
    e._pipeline_forced[s.call_id] = True
    e._pipeline_queues[s.call_id] = asyncio.Queue()
    s.provider_name = "pipeline"
    s.conversation_state = "greeting" if greeting else "active"
    s.audio_capture_enabled = False
    s.vad_state["pipeline_live_turns"] = True
    return e, s, e._pipeline_queues[s.call_id]


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["greeting", "reply", "search-cue", "typing", "live-farewell"])
async def test_live_pipeline_interrupts_playback_and_forwards_preroll_once(monkeypatch, phase):
    from src.engine import Engine

    e, s, queue = live_pipeline_playback(monkeypatch, greeting=phase == "greeting")
    monkeypatch.setattr(engine_module, "PIPELINE_STT_SAMPLE_RATE_HZ", 8000)
    # This test controls VAD decisions to exercise ingress and actual playback cancellation.
    monkeypatch.setattr(e, "_is_pipeline_barge_speech", lambda *_: True)
    e._apply_barge_in_action = Engine._apply_barge_in_action.__get__(e)
    playback_type = {
        "greeting": "pipeline-greeting",
        "live-farewell": "pipeline-tts-farewell",
    }.get(phase, "pipeline-tts")
    stream_id = f"{playback_type}-{phase}"
    playback = {"stream_id": stream_id, "playback_type": playback_type}
    e.streaming_playback_manager.active_streams[s.call_id] = playback
    await e.session_store.upsert_call(s)
    await e.session_store.set_gating_token(s.call_id, stream_id)
    frame = biased_frame(1200, 0)
    for _ in range(15):
        await e._audiosocket_handle_audio("ingress", frame)
    e.streaming_playback_manager.stop_streaming_playback.assert_not_awaited()
    assert queue.empty()

    await e._audiosocket_handle_audio("ingress", frame)
    e.streaming_playback_manager.stop_streaming_playback.assert_awaited_once_with(s.call_id)
    assert playback["end_reason"] == "barge-in"
    assert s.vad_state["pipeline_barge_epoch"] == 1
    assert not s.tts_tokens
    assert s.audio_capture_enabled
    assert queue.get_nowait() == frame.payload * 16
    await e._audiosocket_handle_audio("ingress", frame)
    assert queue.get_nowait() == frame.payload
    assert queue.empty()


@pytest.mark.asyncio
@pytest.mark.parametrize("gate", ["disabled", "talk_detect", "early_greeting", "early_reply",
                                  "cooldown", "bridge_check_in", "bridge_farewell", "transfer"])
async def test_live_pipeline_barge_in_respects_protected_playback(monkeypatch, gate):
    e, s, queue = live_pipeline_playback(monkeypatch, greeting=gate == "early_greeting")
    fixed_now = time.time()
    if gate in ("early_greeting", "early_reply", "cooldown"):
        monkeypatch.setattr(engine_module.time, "time", lambda: fixed_now)
    if gate == "disabled":
        e.config.barge_in.enabled = False
    elif gate == "talk_detect":
        s.vad_state["pipeline_talk_detect"] = {"enabled": True}
    elif gate == "early_greeting":
        s.tts_started_ts = fixed_now - 0.8
    elif gate == "early_reply":
        s.tts_started_ts = fixed_now - 0.05
    elif gate == "cooldown":
        s.last_barge_in_ts = fixed_now - 0.1
    elif gate == "bridge_check_in":
        s.tts_tokens.add("no-input-check-in")
    elif gate == "bridge_farewell":
        s.tts_tokens.add("pipeline-farewell:bridge")
    elif gate == "transfer":
        e._session_has_pending_attended_transfer = lambda _: True
    monkeypatch.setattr(e, "_is_pipeline_barge_speech", lambda *_: True)
    await e.session_store.upsert_call(s)
    for _ in range(35):
        await e._audiosocket_handle_audio("ingress", biased_frame(1800, 0))
    e._apply_barge_in_action.assert_not_awaited()
    assert queue.empty()


@pytest.mark.asyncio
async def test_new_playback_cannot_barge_in_using_the_previous_playbacks_speech(monkeypatch):
    e, s, queue = live_pipeline_playback(monkeypatch)
    monkeypatch.setattr(e, "_is_pipeline_barge_speech", lambda *_: True)
    await e.session_store.upsert_call(s)
    for _ in range(15):
        await e._audiosocket_handle_audio("ingress", biased_frame(1500, 0))
    s.tts_started_ts += 1
    await e._audiosocket_handle_audio("ingress", biased_frame(1500, 0))
    e._apply_barge_in_action.assert_not_awaited()
    assert queue.empty()
    assert s.barge_in_candidate_ms == 20


@pytest.mark.asyncio
@pytest.mark.parametrize("packet_ms", [20, 40])
@pytest.mark.parametrize("kind", ["dc", "fan", "line"])
async def test_live_pipeline_rejects_loud_background_noise_on_real_vad(monkeypatch, kind, packet_ms):
    e, s, queue = live_pipeline_playback(monkeypatch, greeting=True)
    await e.session_store.upsert_call(s)
    rng = random.Random(301)
    frame_samples = 8 * packet_ms
    for start in range(0, 8000, frame_samples):
        if kind == "dc":
            samples = [2800] * frame_samples
        elif kind == "fan":
            samples = [int(530 * math.sin(2 * math.pi * 140 * i / 8000)) + rng.randint(-600, 600)
                       for i in range(start, start + frame_samples)]
        else:
            samples = [rng.randint(-1800, 1800) for _ in range(frame_samples)]
        await e._audiosocket_handle_audio("ingress", slin_frame(samples, 8000))
    e._apply_barge_in_action.assert_not_awaited()
    assert queue.empty()


@pytest.mark.asyncio
async def test_live_pipeline_does_not_replace_missing_vad_with_an_energy_interrupt(monkeypatch):
    e, s, queue = live_pipeline_playback(monkeypatch)
    monkeypatch.setattr(engine_module, "WEBRTC_VAD_AVAILABLE", False)
    await e.session_store.upsert_call(s)
    for _ in range(30):
        await e._audiosocket_handle_audio("ingress", biased_frame(6000, 0))
    e._apply_barge_in_action.assert_not_awaited()
    assert queue.empty()


@pytest.mark.asyncio
async def test_live_greeting_ignores_a_short_quiet_backchannel(monkeypatch):
    e, s, queue = live_pipeline_playback(monkeypatch, greeting=True)
    monkeypatch.setattr(e, "_is_pipeline_barge_speech", lambda *_: True)
    await e.session_store.upsert_call(s)
    for _ in range(19):
        await e._audiosocket_handle_audio("ingress", biased_frame(650, 0))
    for _ in range(7):
        await e._audiosocket_handle_audio("ingress", biased_frame(0, 0))
    e._apply_barge_in_action.assert_not_awaited()
    assert queue.empty()
    assert s.barge_in_candidate_ms == 0
    assert "pipeline_barge_preroll" not in s.vad_state


@pytest.mark.asyncio
async def test_live_pipeline_accepts_a_fresh_interruption_after_cooldown(monkeypatch):
    e, s, queue = live_pipeline_playback(monkeypatch)
    now = time.time()
    s.last_barge_in_ts = now
    clock = [now]
    monkeypatch.setattr(engine_module.time, "time", lambda: clock[0])
    monkeypatch.setattr(e, "_is_pipeline_barge_speech", lambda *_: True)
    await e.session_store.upsert_call(s)

    for _ in range(16):
        await e._audiosocket_handle_audio("ingress", biased_frame(1200, 0))
    e._apply_barge_in_action.assert_not_awaited()
    for _ in range(9):
        await e._audiosocket_handle_audio("ingress", biased_frame(0, 0))
    clock[0] += .51
    for _ in range(16):
        await e._audiosocket_handle_audio("ingress", biased_frame(1200, 0))
    e._apply_barge_in_action.assert_awaited_once()
    assert not queue.empty()


@pytest.mark.asyncio
async def test_live_pipeline_subtracts_dc_offset_and_respects_live_threshold(monkeypatch):
    from src.engine import Engine

    e, s, queue = live_pipeline_playback(monkeypatch)
    e.config.barge_in.pipeline_live_energy_threshold = 650
    monkeypatch.setattr(e, "_is_pipeline_barge_speech", lambda *_: True)
    e._apply_barge_in_action = Engine._apply_barge_in_action.__get__(e)
    e.streaming_playback_manager.active_streams[s.call_id] = {
        "stream_id": "s1",
        "playback_type": "pipeline-tts",
    }
    await e.session_store.upsert_call(s)

    # Heavy DC offset (-859) with sub-threshold AC amplitude (400) has raw RMS ~947,
    # but AC RMS 400 < 650, so it must NOT trigger barge-in or accumulate candidate ms.
    for _ in range(30):
        await e._audiosocket_handle_audio("ingress", biased_frame(400, -859))
    e.streaming_playback_manager.stop_streaming_playback.assert_not_awaited()
    assert s.barge_in_candidate_ms == 0
    assert queue.empty()


@pytest.mark.asyncio
async def test_live_pipeline_live_threshold_650_rejects_600_and_accepts_700(monkeypatch):
    from src.engine import Engine

    e, s, queue = live_pipeline_playback(monkeypatch)
    e.config.barge_in.pipeline_live_energy_threshold = 650
    monkeypatch.setattr(engine_module, "PIPELINE_STT_SAMPLE_RATE_HZ", 8000)
    monkeypatch.setattr(e, "_is_pipeline_barge_speech", lambda *_: True)
    e._apply_barge_in_action = Engine._apply_barge_in_action.__get__(e)
    e.streaming_playback_manager.active_streams[s.call_id] = {
        "stream_id": "s1",
        "playback_type": "pipeline-tts",
    }
    await e.session_store.upsert_call(s)

    for _ in range(30):
        await e._audiosocket_handle_audio("ingress", biased_frame(600, 0))
    e.streaming_playback_manager.stop_streaming_playback.assert_not_awaited()
    assert queue.empty()

    for _ in range(26):  # 520ms sustained speech at 700 RMS >= 650 threshold
        await e._audiosocket_handle_audio("ingress", biased_frame(700, 0))
    e.streaming_playback_manager.stop_streaming_playback.assert_awaited_once_with(s.call_id)
    assert not queue.empty()


def test_is_pipeline_barge_speech_passes_dc_centered_audio_to_vad(monkeypatch):
    from src.engine import Engine

    seen = []

    class FakeVad:
        def __init__(self, mode):
            self.mode = mode

        def is_speech(self, pcm, sample_rate):
            seen.append(pcm)
            return True

    monkeypatch.setattr(engine_module, "WEBRTC_VAD_AVAILABLE", True)
    monkeypatch.setattr(engine_module, "webrtcvad", SimpleNamespace(Vad=FakeVad))
    s = SimpleNamespace(vad_state={"pipeline_live_turns": True})
    pcm = struct.pack("<160h", *[int(-859 + 2000 * math.sin(2 * math.pi * 300 * i / 8000)) for i in range(160)])
    raw_rms = audioop.rms(pcm, 2)
    assert Engine._is_pipeline_barge_speech(s, pcm, 8000, raw_rms, 450) is True
    assert len(seen) == 1
    assert abs(audioop.avg(seen[0], 2)) <= 1


@pytest.mark.asyncio
async def test_adaptive_noise_floor_suppresses_steady_background_noise(monkeypatch):
    e, s, queue = live_pipeline_playback(monkeypatch)
    e.config.barge_in.pipeline_live_energy_threshold = 450
    e.config.barge_in.pipeline_adaptive_noise_floor_enabled = True
    e.config.barge_in.pipeline_adaptive_noise_floor_multiplier = 2.2
    e.config.barge_in.pipeline_adaptive_noise_floor_max_threshold = 1800
    monkeypatch.setattr(e, "_is_pipeline_barge_speech", lambda *_: True)
    e.streaming_playback_manager.active_streams[s.call_id] = {
        "stream_id": "s1",
        "playback_type": "pipeline-tts",
    }
    await e.session_store.upsert_call(s)

    # The detector identifies the calibration sound as background.
    monkeypatch.setattr(e, "_is_pipeline_barge_speech", lambda *_: False)
    # Warm up noise floor during initial protection window at AC RMS 350 -> floor*2.2 = 770.
    s.tts_started_ts = time.time()
    for _ in range(12):
        await e._audiosocket_handle_audio("ingress", biased_frame(350, 0))
    assert s.vad_state["pipeline_noise_floor"].threshold(450) == 770
    # Even if the detector now calls the same background speech, the energy gate holds.
    monkeypatch.setattr(e, "_is_pipeline_barge_speech", lambda *_: True)
    # Exit protection window; steady 500 AC RMS noise is >= 450 base but < 770 adaptive threshold.
    s.tts_started_ts = time.time() - 5.0
    for _ in range(30):
        await e._audiosocket_handle_audio("ingress", biased_frame(500, 0))
    e._apply_barge_in_action.assert_not_awaited()
    assert queue.empty()


@pytest.mark.asyncio
async def test_farewell_barge_in_disabled_ignores_speech_during_farewell(monkeypatch):
    e, s, queue = live_pipeline_playback(monkeypatch)
    e.config.barge_in.pipeline_farewell_barge_in_enabled = False
    monkeypatch.setattr(e, "_is_pipeline_barge_speech", lambda *_: True)
    e.streaming_playback_manager.active_streams[s.call_id] = {
        "stream_id": "farewell-1",
        "playback_type": "pipeline-tts-farewell",
    }
    await e.session_store.upsert_call(s)

    for _ in range(30):
        await e._audiosocket_handle_audio("ingress", biased_frame(1400, 0))
    e._apply_barge_in_action.assert_not_awaited()
    assert s.barge_in_candidate_ms == 0
    assert queue.empty()


@pytest.mark.asyncio
async def test_soft_finish_sentence_on_barge_forwards_preroll(monkeypatch):
    import asyncio
    from src.pipelines.live_turn import SpokenPart, SpokenPlayback

    e, s, queue = live_pipeline_playback(monkeypatch)
    e.config.barge_in.pipeline_live_energy_threshold = 650
    e.config.barge_in.pipeline_live_finish_sentence_on_barge = True
    monkeypatch.setattr(e, "_is_pipeline_barge_speech", lambda *_: True)
    monkeypatch.setattr(engine_module, "PIPELINE_STT_SAMPLE_RATE_HZ", 8000)
    part = SpokenPart(
        "جمله", source_bytes=320, converted_source_bytes=320, output_end=320,
        complete=True, playback=SpokenPlayback(sent_bytes=160),
    )
    s.vad_state["pipeline_active_sentence"] = ("s1", part)
    e.streaming_playback_manager.is_stream_active = lambda call, stream: stream == "s1"
    barge_ev = asyncio.Event()
    s.vad_state["pipeline_barge_event"] = barge_ev
    e.streaming_playback_manager.active_streams[s.call_id] = {
        "stream_id": "s1",
        "playback_type": "pipeline-tts",
    }
    await e.session_store.upsert_call(s)

    for _ in range(20):
        await e._audiosocket_handle_audio("ingress", biased_frame(1200, 0))
    assert barge_ev.is_set()
    assert s.vad_state.get("pipeline_barge_soft_draining") is True
    assert "pipeline_barge_preroll" not in s.vad_state
    e._apply_barge_in_action.assert_not_awaited()
    assert b"".join(queue.get_nowait() for _ in range(queue.qsize())) == biased_frame(1200, 0).payload * 20


@pytest.mark.asyncio
async def test_soft_barge_keeps_forwarding_during_playback_token_release(monkeypatch):
    e, s, queue = live_pipeline_playback(monkeypatch)
    await e.session_store.upsert_call(s)
    monkeypatch.setattr(engine_module, "PIPELINE_STT_SAMPLE_RATE_HZ", 8000)
    frame = biased_frame(1200, 0)
    s.vad_state.update({
        "pipeline_barge_started": s.tts_started_ts,
        "pipeline_barge_soft_draining": True,
    })
    for _ in range(10):
        await e._audiosocket_handle_audio("ingress", frame)
    s.audio_capture_enabled = True  # Simulate playback ungating before the dialog's handoff.
    for _ in range(10):
        await e._audiosocket_handle_audio("ingress", frame)
    e._apply_barge_in_action.assert_not_awaited()
    assert b"".join(queue.get_nowait() for _ in range(queue.qsize())) == frame.payload * 20
    assert s.vad_state["pipeline_barge_soft_draining"]
    assert "pipeline_barge_preroll" not in s.vad_state


@pytest.mark.asyncio
async def test_typing_interrupts_immediately_with_finish_sentence_enabled(monkeypatch):
    e, s, queue = live_pipeline_playback(monkeypatch)
    e.config.barge_in.pipeline_live_energy_threshold = 650
    e.config.barge_in.pipeline_live_finish_sentence_on_barge = True
    monkeypatch.setattr(engine_module, "PIPELINE_STT_SAMPLE_RATE_HZ", 8000)
    monkeypatch.setattr(e, "_is_pipeline_barge_speech", lambda *_: True)
    e.streaming_playback_manager.active_streams[s.call_id] = {
        "stream_id": "typing", "playback_type": "pipeline-tts",
    }
    await e.session_store.upsert_call(s)

    frame = biased_frame(1200, 0)
    for _ in range(20):
        await e._audiosocket_handle_audio("ingress", frame)

    e._apply_barge_in_action.assert_awaited_once()
    assert "pipeline_barge_soft_draining" not in s.vad_state
    assert b"".join(queue.get_nowait() for _ in range(queue.qsize())) == frame.payload * 20


@pytest.mark.asyncio
async def test_noise_calibration_does_not_train_on_early_caller_speech(monkeypatch):
    e, s, _ = live_pipeline_playback(monkeypatch)
    e.config.barge_in.pipeline_live_energy_threshold = 450
    e.config.barge_in.pipeline_adaptive_noise_floor_enabled = True
    monkeypatch.setattr(e, "_is_pipeline_barge_speech", lambda *_: True)
    await e.session_store.upsert_call(s)

    s.tts_started_ts = time.time()
    for rms in (400, 700):
        for _ in range(12):
            await e._audiosocket_handle_audio("ingress", biased_frame(rms, 0))
    floor = s.vad_state["pipeline_noise_floor"]
    assert floor.threshold(450) == 450

    s.tts_started_ts = time.time() - 3
    for _ in range(30):
        await e._audiosocket_handle_audio("ingress", biased_frame(700, 0))
    e._apply_barge_in_action.assert_awaited_once()
    assert floor.threshold(450) == 450


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True])
async def test_talkdetect_respects_farewell_barge_setting(monkeypatch, enabled):
    e, s, _ = live_pipeline_playback(monkeypatch)
    e.config.barge_in.pipeline_farewell_barge_in_enabled = enabled
    s.tts_started_ts = time.time() - 4.0
    e.streaming_playback_manager.active_streams[s.call_id] = {
        "stream_id": "farewell", "playback_type": "pipeline-tts-farewell",
    }
    e._no_input_note_activity = AsyncMock()
    await e.session_store.upsert_call(s)

    await e._handle_channel_talking_started({"channel": {"id": s.caller_channel_id}})

    assert e._apply_barge_in_action.await_count == int(enabled)


@pytest.mark.asyncio
async def test_stt_wait_cue_keeps_silence_clock_and_forwards_a_resumed_onset(monkeypatch):
    import asyncio

    e, s, queue = live_pipeline_playback(monkeypatch)
    monkeypatch.setattr(engine_module, "PIPELINE_STT_SAMPLE_RATE_HZ", 8000)
    monkeypatch.setattr(e, "_is_pipeline_barge_speech", lambda *_: True)
    cue = {"speech": b"", "cancelled": asyncio.Event()}
    s.vad_state["pipeline_stt_cue"] = cue
    e.streaming_playback_manager.active_streams[s.call_id] = {
        "stream_id": "cue", "playback_type": "pipeline-stt-ack",
    }
    await e.session_store.upsert_call(s)

    noise = biased_frame(120, 0)
    await e._audiosocket_handle_audio("ingress", noise)
    assert queue.get_nowait() == bytes(len(noise.payload))
    e._apply_barge_in_action.assert_not_awaited()

    speech = biased_frame(1000, 0)
    for _ in range(2):
        await e._audiosocket_handle_audio("ingress", speech)
        assert queue.get_nowait() == bytes(len(speech.payload))
    await e._audiosocket_handle_audio("ingress", speech)

    e._apply_barge_in_action.assert_awaited_once()
    assert cue["cancelled"].is_set()
    assert queue.get_nowait() == speech.payload * 3


@pytest.mark.asyncio
async def test_live_barge_checks_each_frame_once_and_does_not_veto_by_speaker_by_default(monkeypatch):
    from src.config import BargeInConfig

    e, s, _ = live_pipeline_playback(monkeypatch)
    assert BargeInConfig().pipeline_live_pvad_enabled is False
    s.vad_state["pipeline_voice_profile"] = SimpleNamespace(
        enrolled=True, is_third_party=Mock(return_value=True),
    )
    e.config.barge_in.pipeline_adaptive_noise_floor_enabled = False
    e.config.barge_in.pipeline_live_energy_threshold = 650
    confirm = Mock(return_value=True)
    monkeypatch.setattr(e, "_is_pipeline_barge_speech", confirm)
    await e.session_store.upsert_call(s)

    for _ in range(16):
        await e._audiosocket_handle_audio("ingress", biased_frame(1200, 0))

    assert confirm.call_count == 16
    s.vad_state["pipeline_voice_profile"].is_third_party.assert_not_called()
    e._apply_barge_in_action.assert_awaited_once()
