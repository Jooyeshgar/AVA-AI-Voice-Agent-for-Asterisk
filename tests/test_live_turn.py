import pytest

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


def test_conservative_barge_in_requires_sustained_speech_and_rejects_scattered_bursts():
    from src.pipelines.live_turn import AcousticBargeClassifier

    classifier = AcousticBargeClassifier(soft_min_ms=1000, sustained_barge_ms=1000)
    for _ in range(18):
        for _ in range(4):
            assert classifier.feed(True, 3753, 20) != "barge_in"
        for _ in range(4):
            assert classifier.feed(False, 100, 20) != "barge_in"

    # Leave enough silence to start a fresh turn, then tolerate one short pause.
    for _ in range(7):
        classifier.feed(False, 100, 20)
    for _ in range(36):
        assert classifier.feed(True, 3753, 20) == "none"
    for _ in range(4):
        assert classifier.feed(False, 100, 20) == "none"
    for _ in range(13):
        assert classifier.feed(True, 1500, 20) == "none"
    assert classifier.feed(True, 1500, 20) == "barge_in"


def test_acoustic_barge_classifier_backchannel_vs_barge_in():
    from src.pipelines.live_turn import AcousticBargeClassifier

    cls = AcousticBargeClassifier()
    # Soft short backchannel: 380ms at 650 RMS, then >120ms silence -> ignored!
    for _ in range(19):  # 380ms
        assert cls.feed(True, 650, 20) == "none"
    for _ in range(6):   # 120ms (within hangover)
        assert cls.feed(False, 100, 20) == "none"
    assert cls.feed(False, 100, 20) == "backchannel_ignored"

    # Assertive barge-in: 320ms at 1200 RMS -> immediate barge_in!
    cls.reset()
    decisions = [cls.feed(True, 1200, 20) for _ in range(16)]
    assert decisions[-1] == "barge_in"

    # Sustained quiet speech: >=520ms at 600 RMS -> barge_in!
    cls.reset()
    for _ in range(25):  # 500ms
        assert cls.feed(True, 600, 20) == "none"
    assert cls.feed(True, 600, 20) == "barge_in"

    # Syllable gap hangover <=120ms preserves voiced accumulation cleanly
    cls.reset()
    for _ in range(13):  # 260ms assertive
        assert cls.feed(True, 1100, 20) == "none"
    for _ in range(5):   # 100ms silent consonant gap
        assert cls.feed(False, 120, 20) == "none"
    for _ in range(2):   # +40ms (300ms total voiced)
        assert cls.feed(True, 1100, 20) == "none"
    assert cls.feed(True, 1100, 20) == "barge_in"


def test_should_split_first_clause_persian_boundaries():
    from src.pipelines.live_turn import should_split_first_clause

    text_long = "برای پیدا کردن تأمین‌کننده کلسیم کلراید، می‌تونید با کارشناسان ما تماس بگیرید."
    split_idx = should_split_first_clause(text_long)
    assert split_idx is not None
    assert text_long[:split_idx].strip() == "برای پیدا کردن تأمین‌کننده کلسیم کلراید،"

    # Short opening comma skipped; second long comma used if present
    short_comma = "بله حتماً، شرکت ما آماده همکاری است."
    assert should_split_first_clause(short_comma) is None

    # Never split mid-phone-number or mid-price
    phone_pause = "شماره تماس کارشناسان جویشگر صفر سی و یک، سی و دو، دوازده است."
    assert should_split_first_clause(phone_pause) is None
    price_pause = "قیمت درج شده برای این محصول بیست میلیون، پانصد هزار تومنه."
    assert should_split_first_clause(price_pause) is None


def test_should_split_first_clause_skips_short_zwnj_opener():
    from src.pipelines.live_turn import should_split_first_clause

    # ZWNJ inside 'ال‌ای‌دی' must not inflate word count to split short openers.
    assert should_split_first_clause("برای پروژکتور ال‌ای‌دی، صنایع روشنایی شهاب لایت در تهران فعاله.") is None
    assert should_split_first_clause("بله حتماً، شرکت توسعه تجارت شیمی آرسس در اصفهان فعاله.") is None


async def test_streaming_playback_stop_does_not_hang_on_prefilled_queue_cancel():
    import asyncio
    import random
    import time
    from src.core.models import CallSession
    from src.core.session_store import SessionStore
    from src.core.streaming_playback_manager import StreamingPlaybackManager

    class FakeAudioSocket:
        async def send_audio(self, conn_id, payload, **kw):
            await asyncio.sleep(0)
            return True

    rng = random.Random(20261130)
    for i in range(60):
        call_id = f"race-{i}"
        store = SessionStore()
        session = CallSession(call_id=call_id, caller_channel_id=call_id)
        session.audiosocket_conn_id = "conn1"
        await store.upsert_call(session)
        spm = StreamingPlaybackManager(
            session_store=store,
            ari_client=None,
            audiosocket_server=FakeAudioSocket(),
            audio_transport="audiosocket",
            streaming_config={
                "sample_rate": 8000,
                "jitter_buffer_ms": 950,
                "min_start_ms": 60,
                "low_watermark_ms": 80,
                "continuous_stream": True,
                "chunk_size_ms": 20,
                "provider_grace_ms": 0,
            },
        )
        q = asyncio.Queue(maxsize=256)
        sid = await spm.start_streaming_playback(
            call_id,
            q,
            playback_type="pipeline-tts-farewell",
            source_encoding="mulaw",
            source_sample_rate=8000,
        )
        assert sid
        for _ in range(224):
            await q.put(b"\xff" * 160)
        await q.put(None)

        drain_task = asyncio.create_task(spm.stop_streaming_playback(call_id, drain=True))
        await asyncio.sleep(rng.uniform(0.001, 0.06))

        stream_info = spm.active_streams.get(call_id)
        streaming_task = stream_info.get("streaming_task") if stream_info else None

        t0 = time.monotonic()
        await spm.stop_streaming_playback(call_id)
        stop_elapsed = time.monotonic() - t0
        assert stop_elapsed < 0.5, f"iter {i}: stop_streaming_playback took {stop_elapsed:.3f}s"
        if streaming_task is not None:
            assert streaming_task.done(), f"iter {i}: streaming_task still pending after stop"

        drain_outcome = None
        try:
            await asyncio.wait_for(drain_task, timeout=0.5)
            raise AssertionError(f"iter {i}: drain_task returned normally instead of CancelledError")
        except asyncio.CancelledError:
            drain_outcome = "cancelled"
        except asyncio.TimeoutError as exc:
            raise AssertionError(f"iter {i}: drain_task hung after stop") from exc
        assert drain_outcome == "cancelled"


@pytest.mark.parametrize("packet_ms", [20, 40])
def test_real_pipeline_barge_vad_rejects_line_noise_and_admits_speech(packet_ms):
    import audioop
    import math
    from pathlib import Path
    import random
    import struct
    from types import SimpleNamespace

    from src.engine import Engine, WEBRTC_VAD_AVAILABLE
    from src.pipelines.live_turn import AcousticBargeClassifier

    assert WEBRTC_VAD_AVAILABLE
    sample_rate = 8000
    frame_bytes = sample_rate * packet_ms * 2 // 1000
    threshold = 450
    rng = random.Random(301)
    noise = struct.pack("<16000h", *(
        int(530 * math.sin(2 * math.pi * 140 * index / sample_rate)) + rng.randint(-600, 600)
        for index in range(16000)
    ))
    speech = (Path(__file__).parent / "fixtures/webrtcvad/test-audio.raw").read_bytes()[4800:]
    size = min(len(speech), len(noise))
    mixed = audioop.add(speech[:size], noise[:size], 2)

    def barge_time(pcm):
        session = SimpleNamespace(vad_state={"pipeline_live_turns": True})
        classifier = AcousticBargeClassifier()
        for start in range(0, len(pcm) - frame_bytes + 1, frame_bytes):
            frame = pcm[start:start + frame_bytes]
            rms = audioop.rms(frame, 2)
            is_speech = rms >= threshold and Engine._is_pipeline_barge_speech(
                session, frame, sample_rate, rms, threshold,
            )
            if classifier.feed(is_speech, rms, packet_ms) == "barge_in":
                return packet_ms * (start // frame_bytes + 1)
        return None

    assert barge_time(noise) is None
    speech_ms = barge_time(mixed)
    assert speech_ms is not None
    assert 320 <= speech_ms <= 520


def test_repeat_targets_the_latest_price_or_phone():
    from src.pipelines.live_turn import repeat_reply

    assert spoken_command("شماره تماس رو دوباره بگید") == "repeat"
    assert spoken_command("شماره را دوباره بگید") == "repeat"
    assert repeat_reply("شماره رو دوباره بگید", "شماره شرکت ۰۹۱۲-۳۴۵-۶۷۸۹ است. ارسال هم داریم.", "") == (
        "شماره اینه: ۰۹۱۲-۳۴۵-۶۷۸۹."
    )
    assert repeat_reply("چی گفتید؟", "ارسال داریم. قیمتش صد هزار تومنه.", "") == "قیمتش صد هزار تومنه."
    assert repeat_reply("چی گفتید؟", "قیمتش صد هزار تومنه. ارسال هم داریم.", "") == (
        "قیمتش صد هزار تومنه. ارسال هم داریم."
    )
    assert repeat_reply("شماره رو دوباره بگید", "شماره صفر سی و یک یا به سایت سر بزنید.", "") == (
        "شماره صفر سی و یک."
    )


def test_keyboard_bursts_are_quieter_and_have_calm_gaps():
    import audioop

    from src.pipelines.live_turn import keyboard_wait_pcm

    frame = b"\xe8\x03" * 160
    audio = keyboard_wait_pcm(frame * 70, 8000)
    levels = [audioop.rms(audio[i:i + 320], 2) for i in range(0, len(audio), 320)]
    assert levels[:22] == [220] + [550] * 20 + [220]
    assert levels[22:52] == [0] * 30
    assert levels[52:81] == [220] + [550] * 27 + [220]
    assert levels[81:119] == [0] * 38


def test_search_cue_rotation_exhausts_the_pool_and_avoids_back_to_back_repeats(monkeypatch):
    from src.engine import Engine

    engine = Engine.__new__(Engine)
    engine._early_ack_wav_orders = {}
    paths = ("one.wav", "two.wav", "three.wav", "four.wav", "five.wav", "six.wav")
    orders = iter((paths, paths[::-1], paths))

    def use_next_order(remaining):
        remaining[:] = next(orders)

    monkeypatch.setattr("src.engine.random.shuffle", use_next_order)
    picks = [engine._next_early_ack_wav(paths) for _ in range(18)]
    assert all(set(picks[i:i + 6]) == set(paths) for i in range(0, 18, 6))
    assert all(previous != current for previous, current in zip(picks, picks[1:]))


def test_search_cue_keeps_every_frame_when_the_playback_queue_stalls():
    import asyncio
    from types import SimpleNamespace
    from src.engine import Engine

    async def run():
        engine = Engine.__new__(Engine)
        engine._early_ack_wav_orders = {}
        engine.streaming_playback_manager = SimpleNamespace(is_stream_active=lambda *_: True)
        frames = [bytes([index]) for index in range(16)]
        engine._load_local_audio_frames = lambda *_: frames
        queue = asyncio.Queue()
        started = asyncio.Event()
        task = asyncio.create_task(engine._play_pipeline_early_ack(
            "call", "stream", queue, wav_paths=("cue.wav",), encoding="mulaw",
            sample_rate=8000, delay_ms=0, started=started, stop_ev=asyncio.Event(),
        ))
        try:
            async with asyncio.timeout(2):
                await started.wait()
                await asyncio.sleep(.065)
                played = [await queue.get() for _ in frames]
                await task
            assert played == frames
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(run())


def test_click_cannot_promote_a_quiet_backchannel_to_a_barge_in():
    from src.pipelines.live_turn import AcousticBargeClassifier

    classifier = AcousticBargeClassifier()
    for rms in [600] * 8 + [12000] + [600] * 10:
        assert classifier.feed(True, rms, 20) == "none"
    for _ in range(6):
        assert classifier.feed(False, 100, 20) == "none"
    assert classifier.feed(False, 100, 20) == "backchannel_ignored"


def test_resume_command_handles_interruption_question_without_capturing_full_inquiry():
    assert spoken_command("خب ادامه بده چی شد") == "resume"
    assert spoken_command("ادامه بدید چی شد") == "resume"
    assert spoken_command("چی شد؟ چرا قطع شدی؟") is None


def test_ac_rms_handles_dc_ac_and_degenerate_inputs():
    import struct
    from src.pipelines.live_turn import ac_rms

    assert ac_rms(b"") == (0, 0, 0)
    assert ac_rms(b"\x01") == (0, 0, 0)
    pure_dc = struct.pack("<160h", *([-859] * 160))
    assert ac_rms(pure_dc) == (859, -859, 0)
    dc_plus_ac = struct.pack("<hh", -859 + 400, -859 - 400) * 80
    raw, dc, ac = ac_rms(dc_plus_ac)
    assert dc == -859
    assert raw > 900
    assert abs(ac - 400) <= 3
    assert ac_rms(dc_plus_ac + b"\x7f") == (raw, dc, ac)


def test_adaptive_noise_floor_warms_up_tracks_and_caps():
    from src.pipelines.live_turn import AdaptiveNoiseFloor

    tracker = AdaptiveNoiseFloor(multiplier=2.2, max_boost_rms=1200, min_samples=4)
    assert tracker.floor_rms == 0
    for _ in range(3):
        tracker.observe_background(400)
    assert tracker.threshold(650) == 650  # below min_samples warmup
    tracker.observe_background(400)
    assert tracker.floor_rms == 400
    assert tracker.threshold(650) == 880  # 400 * 2.2 = 880 > 650

    quiet = AdaptiveNoiseFloor(multiplier=2.2, max_boost_rms=1800, min_samples=4)
    for _ in range(8):
        quiet.observe_background(150)
    assert quiet.threshold(650) == 650

    capped = AdaptiveNoiseFloor(multiplier=2.2, max_boost_rms=1200, min_samples=4, ceiling_rms=1500)
    for _ in range(200):
        capped.observe_background(1500)
    assert capped.threshold(650) == 1200


def test_spoken_command_pending_reply_prompts_and_faster_recovery():
    from src.pipelines.live_turn import recovery_due

    for prompt in (
        "بفرمایید",
        "خب بفرمایید لطفا",
        "بگو",
        "بگید",
        "بگویید",
        "چی شد",
        "قطع شد",
        "قطع شدی",
        "صدات قطع شد",
        "صداتون قطع شد",
        "صدات رفت",
        "صداتون رفت",
        "الو",
        "بله بفرمایید",
    ):
        assert spoken_command(prompt, has_pending_reply=False) is None
        assert spoken_command(prompt, has_pending_reply=True) == "resume"

    assert spoken_command("چی شد؟ چرا قطع شدی؟", has_pending_reply=True) is None
    for prompt in ("هستی؟", "یک دو سه هستی", "الو هنوز هستید؟", "صدامو دارین؟", "صدای من رو می‌شنوید؟"):
        assert spoken_command(prompt) == "presence"
        assert spoken_command(prompt, has_pending_reply=True) == "presence"
    assert spoken_command("اسیلوسکوپ دارین؟") is None
    assert recovery_due(12.5, last_voice=10.0, last_barge=9.0, stt_started=None, has_pending_reply=False) is False
    assert recovery_due(12.5, last_voice=10.0, last_barge=9.0, stt_started=None, has_pending_reply=True) is True
    assert recovery_due(12.5, last_voice=10.0, last_barge=9.0, stt_started=10.2, has_pending_reply=True) is False
    assert recovery_due(11.5, last_voice=10.0, last_barge=9.0, stt_started=None, has_pending_reply=True) is False
    assert recovery_due(19.0, last_voice=10.0, last_barge=9.0, stt_started=12.0, has_pending_reply=True) is True


def test_recovery_waits_for_a_polled_stt_final_up_to_the_existing_deadline():
    from src.pipelines.live_turn import recovery_due

    assert not recovery_due(15, last_voice=10, last_barge=10, stt_started=None, stt_pending=True)
    assert not recovery_due(15, last_voice=10, last_barge=10, stt_started=14.99,
                            stt_pending=True, has_pending_reply=True)
    assert recovery_due(18, last_voice=10, last_barge=10, stt_started=None,
                        stt_pending=True, has_pending_reply=True)

def test_duplex_state_machine_transitions_and_summary():
    from src.pipelines.live_turn import DuplexStateMachine

    fsm = DuplexStateMachine()
    assert fsm.state == "IDLE"
    assert fsm.transition("LISTEN", trigger="T1,I1", reason="onset") is True
    assert fsm.transition("LISTEN", trigger="T1,I1") is False
    fsm.transition("WAIT", trigger="T5,I6", action="R3")
    fsm.hesitation_waits += 1
    fsm.transition("THINK_TOOL", trigger="T1,I1", action="R6")
    fsm.active_turn.tool_name = "mcp_jooyeshgar_search_suppliers"
    fsm.active_turn.query = "کلسیم کلراید"
    fsm.transition("SPEAK", trigger="T1,I1", action="R6")
    fsm.transition("DUAL", trigger="T3", action="R_duck")
    assert fsm.dual_started_at is not None
    fsm.backchannel_continues += 1
    fsm.transition("SPEAK", trigger="T3,I2", action="R1")
    assert fsm.dual_started_at is None
    fsm.record_stop_latency(140.0)
    fsm.record_stop_latency(180.0)
    fsm.barge_ins += 1
    fsm.transition("LISTEN", trigger="T3,I4", action="R2")
    summary = fsm.summary()
    assert summary["final_state"] == "LISTEN"
    assert summary["transitions"] == 7
    assert summary["barge_ins"] == 1
    assert summary["backchannel_continues"] == 1
    assert summary["hesitation_waits"] == 1
    assert summary["stop_latency_max_ms"] == 180.0


def test_acoustic_barge_classifier_dual_duck_and_restore():
    from src.pipelines.live_turn import AcousticBargeClassifier

    cls = AcousticBargeClassifier(duck_min_ms=140, soft_min_ms=320)
    for _ in range(6):  # 120ms < 140ms
        assert cls.feed(True, 650, 20) == "none"
        assert cls.should_duck() is False
    # At 140ms, soft-ducking engages without triggering hard barge-in yet.
    assert cls.feed(True, 650, 20) == "none"
    assert cls.should_duck() is True
    # Quiet listener backchannel stops and restores cleanly.
    for _ in range(3):
        cls.feed(True, 650, 20)
    decision = "none"
    for _ in range(7):
        decision = cls.feed(False, 50, 20)
        if decision == "backchannel_ignored":
            break
    assert decision == "backchannel_ignored"
    assert cls.should_duck() is False

    # Sustained assertive interruption crosses barge_in threshold.
    cls.reset()
    results = [cls.feed(True, 1300, 20) for _ in range(16)]
    assert results[-1] == "barge_in"


def test_echo_leakage_guard_rejects_delayed_tts_and_allows_human_speech():
    import numpy as np
    from src.pipelines.live_turn import EchoLeakageGuard

    rng = np.random.default_rng(42)
    t = np.arange(1600) / 8000.0
    tts_sig = (3500.0 * np.sin(2 * np.pi * 210.0 * t) + 1200.0 * rng.normal(0, 1, t.size)).astype(np.int16)
    guard = EchoLeakageGuard()
    guard.record_outbound(tts_sig.tobytes())

    # Delayed attenuated echo taken from 80ms ago inside the TTS buffer.
    echo_slice = (tts_sig[-800:-640].astype(np.float32) * 0.45).astype(np.int16).tobytes()
    assert guard.is_self_echo(echo_slice) is True

    # Independent human voice frame (different pitch/phase) should not be rejected.
    t_in = np.arange(160) / 8000.0
    human = (3200.0 * np.sin(2 * np.pi * 430.0 * t_in + 0.7)).astype(np.int16).tobytes()
    assert guard.is_self_echo(human) is False


def test_echo_guard_uses_the_matching_wire_segment_at_short_and_long_delays():
    import numpy as np
    from src.pipelines.live_turn import EchoLeakageGuard

    rng = np.random.default_rng(16)
    segment = rng.integers(-4500, 4500, size=160, dtype=np.int16)
    echo = (segment.astype(np.float64) * 0.8 + 350).astype(np.int16)
    for lag in (5, 2163):
        guard = EchoLeakageGuard()
        reference = np.concatenate((np.zeros(520, dtype=np.int16), segment, np.zeros(lag, dtype=np.int16)))
        guard.record_outbound(reference.tobytes())
        assert guard.is_self_echo(echo.tobytes())
        louder_caller = (segment.astype(np.float64) * 1.7).astype(np.int16)
        assert not guard.is_self_echo(louder_caller.tobytes())
        double_talk = segment + rng.integers(-8500, 8500, size=160, dtype=np.int16)
        assert not guard.is_self_echo(double_talk.tobytes())


def test_caller_voice_profile_pvad_same_vs_third_party():
    import numpy as np
    from src.pipelines.live_turn import CallerVoiceProfile

    t_long = np.arange(8000) / 8000.0  # 1.0s @ 8kHz
    def _synth_voice(f0: float, formants: list[float], t_arr: np.ndarray) -> bytes:
        sig = np.zeros_like(t_arr)
        for k, f in enumerate(formants):
            sig += (1.0 / (k + 1)) * np.sin(2 * np.pi * f * t_arr)
        envelope = 0.65 + 0.35 * np.sin(2 * np.pi * f0 * t_arr)
        pcm = np.clip(sig * envelope * 4500.0, -32768, 32767).astype(np.int16)
        return pcm.tobytes()

    vp = CallerVoiceProfile(enroll_target_ms=800)
    caller_1s = _synth_voice(125.0, [450.0, 900.0, 1450.0], t_long)
    for off in range(0, len(caller_1s), 1600):
        vp.enroll(caller_1s[off : off + 1600])
    assert vp.enrolled is True

    t_seg = np.arange(2400) / 8000.0  # 300ms
    same_spk = _synth_voice(128.0, [460.0, 910.0, 1460.0], t_seg)
    third_spk = _synth_voice(275.0, [2100.0, 2750.0, 3200.0], t_seg)
    assert vp.is_third_party(same_spk, min_similarity=0.45) is False
    assert vp.is_third_party(third_spk, min_similarity=0.45) is True


async def test_streaming_playback_soft_ducking_attenuates_pcm_without_changing_bytes():
    import asyncio
    import numpy as np
    from src.core.models import CallSession
    from src.core.session_store import SessionStore
    from src.core.streaming_playback_manager import StreamingPlaybackManager

    captured = []

    class FakeAudioSocket:
        async def send_audio(self, conn_id, payload, **kw):
            captured.append(payload)
            return True

    store = SessionStore()
    s = CallSession(call_id="duck-1", caller_channel_id="duck-1")
    s.audiosocket_conn_id = "c1"
    await store.upsert_call(s)
    spm = StreamingPlaybackManager(
        session_store=store,
        ari_client=None,
        audiosocket_server=FakeAudioSocket(),
        audio_transport="audiosocket",
        streaming_config={"sample_rate": 8000, "chunk_size_ms": 20},
    )
    pcm = (np.ones(160, dtype=np.int16) * 10000).tobytes()
    spm.active_streams["duck-1"] = {
        "stream_id": "s1",
        "target_format": "slin",
        "target_sample_rate": 8000,
        "playback_type": "pipeline-tts",
        "duck_target_gain": 1.0,
        "duck_current_gain": 1.0,
        "echo_ref_pcm": bytearray(),
    }
    assert await spm._send_audio_chunk("duck-1", "s1", pcm, target_fmt="slin", target_rate=8000) is True
    assert len(spm.get_recent_outbound_pcm("duck-1")) == 320
    spm.set_ducking("duck-1", 0.20)
    assert await spm._send_audio_chunk("duck-1", "s1", pcm, target_fmt="slin", target_rate=8000) is True
    assert len(captured) == 2
    assert len(captured[1]) == len(pcm)
    attenuated_tail = int(np.frombuffer(captured[1], dtype=np.int16)[-1])
    assert 1500 <= attenuated_tail <= 2500


async def test_openai_llm_adapter_jev_overlap_and_speculative_prefetch():
    import asyncio
    from types import SimpleNamespace
    from src.config import OpenAIProviderConfig
    from src.pipelines.openai import OpenAILLMAdapter

    calls = []

    class FakeResp:
        def __init__(self, payload):
            self.status = 200
            self._payload = payload

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def json(self):
            return self._payload

    class FakeSession:
        closed = False

        def post(self, url, json=None, headers=None, **kw):
            calls.append((url, json))
            qs = json.get("questions") or {}
            if "overlap" in qs:
                return FakeResp({"answers": {"overlap": {"choice": "third_party", "probabilities": {"third_party": 0.91}}}})
            return FakeResp({"answers": {"route": {"choice": "company_name", "probabilities": {"company_name": 0.96}}}})

    app_cfg = SimpleNamespace(llm=SimpleNamespace(prompt='test', model='gpt-4o-mini'), tools={})
    prov_cfg = OpenAIProviderConfig(api_key="sk-or-test")
    adapter = OpenAILLMAdapter("openai_llm", app_cfg, prov_cfg)
    adapter._session = FakeSession()

    choice, prob = await adapter.classify_jev_overlap(
        "جویشگر یه بازار آنلاینه",
        "مهدی اون فاکتور رو بده",
        "sk-or-test",
        decisions_url="http://127.0.0.1:8880/openrouter/alpha/decisions",
    )
    assert choice == "third_party" and prob >= 0.90

    calls.clear()
    opts = {
        "api_key": "sk-or-test",
        "jev_fast_faq": {
            "decisions_url": "http://127.0.0.1:8880/openrouter/alpha/decisions",
            "search": True,
            "replies": {"company_name": {"text": "اسم مجموعه‌مون جویشگره."}},
        },
    }
    assert adapter.prefetch_jev_decision("c-pref", "اسم مجموعه چیه", opts) is True
    await asyncio.sleep(0.02)
    task = adapter._pop_matching_jev_prefetch("c-pref", "اسم مجموعه چیه", None)
    assert task is not None
    assert (await task) == "اسم مجموعه‌مون جویشگره."
    assert len(calls) == 1


def test_phone_codec_echo_with_background_noise_preserves_caller_speech():
    import audioop
    import numpy as np
    from src.pipelines.live_turn import EchoLeakageGuard

    rng = np.random.default_rng(814)
    timeline = np.arange(2860) / 8000
    outbound = (
        1750 * np.sin(2 * np.pi * 185 * timeline)
        + 900 * np.sin(2 * np.pi * 740 * timeline)
        + rng.normal(0, 1300, len(timeline))
    ).astype("<i2")
    frame = outbound[-2163:-2003].astype(np.float32)
    noisy_echo = (frame * 0.6 + rng.normal(0, 220, len(frame))).astype("<i2")
    near_end = rng.normal(0, 2200, len(frame))
    mixed = (noisy_echo + near_end).astype("<i2")

    def telephone(audio):
        return audioop.ulaw2lin(audioop.lin2ulaw(audio.tobytes(), 2), 2)

    guard = EchoLeakageGuard()
    guard.record_outbound(outbound.tobytes())
    assert guard.is_self_echo(telephone(noisy_echo))
    assert not guard.is_self_echo(telephone(mixed))
