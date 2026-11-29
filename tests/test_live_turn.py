from src.pipelines.jev_routes import SUPPLIERS, search_candidate
from src.pipelines.live_turn import SpokenChunk, SpokenPart, SpokenPlayback, is_passive_backchannel, speech_text, spoken_command


def test_only_fully_synthesized_and_sent_parts_enter_the_history():
    playback = SpokenPlayback(sent_bytes=380)
    sentence = SpokenPart("قیمت صد هزار تومنه.")
    chunk = SpokenChunk(b"a" * 40, sentence)
    assert bytes(chunk) == b"a" * 40
    sentence.playback = playback
    sentence.output_end = 400
    sentence.converted_source_bytes = 40
    assert not sentence.heard()
    sentence.complete = True
    assert not sentence.heard()
    playback.sent_bytes = 420
    assert sentence.heard()
    second = SpokenPart("ارسالش هم فرداست.", playback=playback, output_end=401)
    SpokenChunk(b"a" * 40, second)
    second.complete = True
    assert not second.heard()


def test_exact_catalog_aliases_and_ambiguous_terms():
    assert search_candidate("کسیم کد رایت دارین؟", catalog_aliases=True) == (SUPPLIERS, "کلسیم کلراید")
    assert search_candidate("کلرید کلسیم دارید؟", catalog_aliases=True) == (SUPPLIERS, "کلسیم کلراید")
    assert search_candidate("کلرید دارید؟", catalog_aliases=True) == ("clarify_product", "کلرید")
    assert search_candidate("کلرید سدیم دارید؟", catalog_aliases=True) == (SUPPLIERS, "کلرید سدیم")
    assert search_candidate("کسیم کد رایت دارین و چنده؟", catalog_aliases=True) is None


def test_short_commands_and_number_speech_preserve_question_and_price():
    assert spoken_command("آها") == "ack"
    assert spoken_command("ادامه بدید.") == "resume"
    assert spoken_command("یه لحظه صبر کنید") == "pause"
    assert spoken_command("قیمت رو دوباره بگو") == "repeat"
    assert spoken_command("آره ولی وزنش چنده؟") is None
    assert speech_text("شماره ۰۹۱۲-۳۴۵-۶۷۸۹ و قیمت ۱۲۵٬۰۰۰ تومان.") == (
        "شماره صفر، نه، یک، دو، سه، چهار، پنج، شش، هفت، هشت، نه و قیمت ۱۲۵٬۰۰۰ تومان."
    )


def test_gemini_stt_recovery_waits_for_final_without_waiting_on_every_short_packet():
    from src.pipelines.live_turn import recovery_due

    assert not recovery_due(13, last_voice=10, last_barge=9, stt_started=None)
    assert not recovery_due(14.5, last_voice=10, last_barge=9, stt_started=11.1)
    assert recovery_due(14.5, last_voice=10, last_barge=9, stt_started=None)
    assert recovery_due(14.5, last_voice=10, last_barge=9, stt_started=14.4)
    assert recovery_due(22, last_voice=10, last_barge=9, stt_started=11.1)


def test_colloquial_commands_and_price_repetition():
    from src.pipelines.live_turn import repeat_price

    for line in ("وایستا لطفا", "یه لحظه وایسید", "یه دقیقه"):
        assert spoken_command(line) == "pause"
    for line in ("آهان", "باشه", "درسته"):
        assert spoken_command(line) == "ack"
    for line in ("ادامه بده لطفا", "بقیه‌ش رو بگو"):
        assert spoken_command(line) == "resume"
    for line in ("چی گفتید؟", "نشنیدم"):
        assert spoken_command(line) == "repeat"
    assert spoken_command("وایسا، وزن بسته چنده؟") is None
    assert repeat_price("بسته ۲۵ کیلویی است. صد هزار تومنه. ارسال هم داریم.") == "صد هزار تومنه."


def test_passive_backchannels_do_not_replace_genuine_confirmations():
    assert spoken_command("اوهوم") == "ack"
    assert spoken_command("آیا") == "ack"
    for noise in ("اوهوم", "آها", "خب", "آیا", "اوهوم باشه"):
        assert is_passive_backchannel(noise) is True
    for real_reply in ("بله", "آره", "باشه", "درسته"):
        assert is_passive_backchannel(real_reply) is False


def test_early_ack_finishes_started_spoken_cue_cleanly_on_graceful_stop():
    import asyncio
    from unittest.mock import MagicMock
    from src.engine import Engine

    engine = Engine.__new__(Engine)
    engine._local_audio_frame_cache = {}
    engine.streaming_playback_manager = MagicMock()
    engine.streaming_playback_manager.is_stream_active.return_value = True

    async def fake_put(_cid, _sid, queue, chunk):
        await queue.put(chunk)

    engine._put_pipeline_stream_chunk = fake_put
    cue_frames = [f"cue-{i}".encode() for i in range(20)]
    typing_frames = [b"typ-0", b"typ-1"]
    engine._load_local_audio_frames = lambda path, enc, rate: (
        typing_frames if "typing" in path else cue_frames
    )

    async def run():
        # Case 1: stop_ev set BEFORE delay_ms -> 0 frames queued, returns False
        q1 = asyncio.Queue()
        stop1 = asyncio.Event()
        t1 = asyncio.create_task(engine._play_pipeline_early_ack(
            "c1", "s1", q1, wav_paths=("/tmp/cue.wav",), encoding="mulaw", sample_rate=8000,
            delay_ms=120, stop_ev=stop1,
        ))
        await asyncio.sleep(0.01)
        stop1.set()
        res1 = await t1
        assert res1 is False
        assert q1.empty()

        # Case 2: stop_ev set MID-CUE -> flushes all remaining cue frames + 5 silent frames, skips typing
        q2 = asyncio.Queue()
        started2 = asyncio.Event()
        stop2 = asyncio.Event()
        items = []
        done2 = False

        async def drain():
            while not (done2 and q2.empty()):
                try:
                    items.append(await asyncio.wait_for(q2.get(), timeout=0.015))
                except asyncio.TimeoutError:
                    pass

        drainer = asyncio.create_task(drain())
        t2 = asyncio.create_task(engine._play_pipeline_early_ack(
            "c2", "s2", q2, wav_paths=("/tmp/cue.wav",), encoding="mulaw", sample_rate=8000,
            delay_ms=0, started=started2, typing_path="/tmp/typing.wav", typing_delay_ms=0, stop_ev=stop2,
        ))
        await started2.wait()
        await asyncio.sleep(0.03)
        stop2.set()
        res2 = await t2
        done2 = True
        await drainer
        assert res2 is True
        assert items[:20] == cue_frames
        assert len(items) == 25  # 20 cue frames + 5 silent frames (100ms breath gap)
        assert all(x not in typing_frames for x in items)

    asyncio.run(run())
