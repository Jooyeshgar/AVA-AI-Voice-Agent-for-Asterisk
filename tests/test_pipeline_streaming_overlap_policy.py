from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from src.config import AppConfig
from src.engine import _resolve_pipeline_streaming_overlap


def _app_config_with_overlap(value):
    return AppConfig(
        default_provider="local",
        providers={"local": {"enabled": True}},
        pipelines={
            "canary": {
                "stt": "local_stt",
                "llm": "local_llm",
                "tts": "local_tts",
                "options": {"tts": {"streaming_overlap": value}},
            }
        },
        asterisk={"host": "127.0.0.1", "username": "u", "password": "p"},
        llm={"initial_greeting": "", "prompt": "prompt", "model": "model"},
    )


@pytest.mark.parametrize("value", [True, False])
def test_app_config_accepts_boolean_pipeline_streaming_overlap(value):
    config = _app_config_with_overlap(value)
    assert config.pipelines["canary"].options["tts"]["streaming_overlap"] is value


@pytest.mark.parametrize("value", ["false", 0, 1, None])
def test_app_config_rejects_non_boolean_pipeline_streaming_overlap(value):
    with pytest.raises(
        ValidationError,
        match=r"pipelines\.canary\.options\.tts\.streaming_overlap",
    ):
        _app_config_with_overlap(value)


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("segment_energy_threshold", True),
        ("segment_energy_threshold", 32768),
        ("segment_silence_ms", "1200"),
        ("segment_silence_ms", 99),
    ],
)
def test_app_config_rejects_invalid_local_stt_segmenter_policy(option, value):
    config = _app_config_with_overlap(False)
    data = config.model_dump()
    data["pipelines"]["canary"]["options"]["stt"] = {option: value}
    with pytest.raises(
        ValidationError,
        match=rf"pipelines\.canary\.options\.stt\.{option}",
    ):
        AppConfig(**data)


@pytest.mark.parametrize(
    ("global_value", "tts_options", "expected"),
    [
        (True, {}, (True, "global")),
        (False, {}, (False, "global")),
        (True, {"streaming_overlap": False}, (False, "pipeline")),
        (False, {"streaming_overlap": True}, (True, "pipeline")),
        (True, {"streaming_overlap": "false"}, (True, "global")),
    ],
)
def test_resolve_pipeline_streaming_overlap(
    global_value,
    tts_options,
    expected,
):
    streaming_config = SimpleNamespace(pipeline_streaming_overlap=global_value)
    assert _resolve_pipeline_streaming_overlap(streaming_config, tts_options) == expected


@pytest.mark.parametrize("delay_ms", [40, 450])
def test_early_ack_yields_to_fast_answer(delay_ms):
    import asyncio

    from src.engine import Engine

    async def check():
        engine = Engine.__new__(Engine)
        engine._load_local_audio_frames = lambda *_: [b"ack"] * 32
        engine.streaming_playback_manager = SimpleNamespace(is_stream_active=lambda *_: True)
        queue = asyncio.Queue()
        task = asyncio.create_task(engine._play_pipeline_early_ack(
            "call", "stream", queue, wav_paths=("unused",), encoding="mulaw",
            sample_rate=8000, delay_ms=delay_ms,
        ))
        await asyncio.sleep(delay_ms / 10000)
        task.cancel()
        assert await task is False
        assert queue.empty()

    asyncio.run(check())


def test_early_ack_starts_after_delay_and_drops_pending_audio():
    import asyncio

    from src.engine import Engine

    async def check():
        engine = Engine.__new__(Engine)
        engine._load_local_audio_frames = lambda *_: [b"ack"] * 32
        engine.streaming_playback_manager = SimpleNamespace(is_stream_active=lambda *_: True)
        queue = asyncio.Queue()
        now = asyncio.get_running_loop().time
        start = now()
        task = asyncio.create_task(engine._play_pipeline_early_ack(
            "call", "stream", queue, wav_paths=("unused",), encoding="mulaw",
            sample_rate=8000, delay_ms=450,
        ))
        assert await asyncio.wait_for(queue.get(), 0.8) == b"ack"
        assert 0.445 <= now() - start <= 0.75
        for _ in range(14):
            assert await asyncio.wait_for(queue.get(), 0.2) == b"ack"

        await asyncio.sleep(0.08)  # Backpressure on the output stream.
        assert queue.qsize() == 1
        stopped_at = now()
        task.cancel()
        assert await asyncio.wait_for(task, 0.05) is True
        assert now() - stopped_at < 0.05
        assert queue.empty()

    asyncio.run(check())


def test_early_ack_stays_silent_after_playback_ownership_changes():
    import asyncio

    from src.engine import Engine

    async def check():
        engine = Engine.__new__(Engine)
        engine._load_local_audio_frames = lambda *_: [b"ack"] * 32
        engine.streaming_playback_manager = SimpleNamespace(is_stream_active=lambda *_: False)
        queue = asyncio.Queue()
        played = await engine._play_pipeline_early_ack(
            "call", "old-stream", queue, wav_paths=("unused",), encoding="mulaw",
            sample_rate=8000, delay_ms=100,
        )
        assert played is False
        assert queue.empty()

    asyncio.run(check())


def test_wait_cues_shuffle_without_repeating_across_cycles():
    from src.engine import Engine

    engine = Engine.__new__(Engine)
    engine._early_ack_wav_orders = {}
    paths = ("one", "two", "three", "four")
    results = [engine._next_early_ack_wav(paths) for _ in range(32)]
    for start in range(0, len(results), 4):
        assert set(results[start:start + 4]) == set(paths)
    assert all(left != right for left, right in zip(results, results[1:]))


def test_tool_selection_lets_wait_cue_finish_and_answer_can_take_over():
    import asyncio

    from src.engine import Engine

    async def check():
        engine = Engine.__new__(Engine)
        engine.streaming_playback_manager = SimpleNamespace(is_stream_active=lambda *_: True)

        pending = asyncio.Event()
        queue = asyncio.Queue()
        play_task = asyncio.create_task(pending.wait())
        close_task = asyncio.create_task(engine._close_pipeline_ack_after_tool_selection(
            "call", "stream", queue, play_task,
        ))
        await asyncio.sleep(0)
        assert queue.empty()
        pending.set()
        assert await close_task is True
        assert queue.get_nowait() is None

        pending.clear()
        play_task = asyncio.create_task(pending.wait())
        close_task = asyncio.create_task(engine._close_pipeline_ack_after_tool_selection(
            "call", "stream", queue, play_task,
        ))
        await asyncio.sleep(0)
        close_task.cancel()
        assert await close_task is False
        assert play_task.done() and queue.empty()

    asyncio.run(check())


def test_wait_keyboard_follows_the_cue_and_stops_without_delaying_answer():
    import asyncio

    from src.engine import Engine

    async def check():
        engine = Engine.__new__(Engine)
        engine.streaming_playback_manager = SimpleNamespace(is_stream_active=lambda *_: True)
        engine._load_local_audio_frames = lambda path, *_: [b"type"] * 8 if path == "keys" else [b"cue"] * 3
        queue = asyncio.Queue()
        clock = asyncio.get_running_loop().time
        start = clock()
        task = asyncio.create_task(engine._play_pipeline_early_ack(
            "call", "stream", queue, wav_paths=("cue",), encoding="mulaw",
            sample_rate=8000, delay_ms=100, typing_path="keys", typing_delay_ms=350,
        ))
        for _ in range(3):
            assert await asyncio.wait_for(queue.get(), 0.3) == b"cue"
        assert clock() - start < 0.35
        assert await asyncio.wait_for(queue.get(), 0.5) == b"type"
        assert clock() - start >= 0.34
        await asyncio.sleep(0.06)
        assert queue.qsize() == 1
        task.cancel()
        await asyncio.wait_for(task, 0.05)
        assert queue.empty()

    asyncio.run(check())


def test_answer_during_the_cue_skips_wait_keyboard():
    import asyncio

    from src.engine import Engine

    async def check():
        engine = Engine.__new__(Engine)
        engine.streaming_playback_manager = SimpleNamespace(is_stream_active=lambda *_: True)
        requested_files = []
        def load(path, *_):
            requested_files.append(path)
            return [b"cue"] * 32
        engine._load_local_audio_frames = load
        queue = asyncio.Queue()
        task = asyncio.create_task(engine._play_pipeline_early_ack(
            "call", "stream", queue, wav_paths=("cue",), encoding="mulaw",
            sample_rate=8000, delay_ms=100, typing_path="keys", typing_delay_ms=350,
        ))
        assert await asyncio.wait_for(queue.get(), 0.3) == b"cue"
        task.cancel()
        await asyncio.wait_for(task, 0.05)
        assert queue.empty() and requested_files == ["cue"]

    asyncio.run(check())
