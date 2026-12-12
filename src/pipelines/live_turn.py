"""Playback accounting and short spoken commands for a live pipeline call."""

import audioop
from collections import deque
from dataclasses import dataclass, field
import math
import re
import time

from .jev_routes import normalize


def ac_rms(pcm: bytes) -> tuple[int, int, int]:
    """Return ``(raw_rms, dc_offset, ac_rms)`` for 16-bit signed mono PCM."""
    if not pcm or len(pcm) < 2:
        return 0, 0, 0
    usable = pcm[: len(pcm) - (len(pcm) & 1)]
    try:
        raw = audioop.rms(usable, 2)
        dc = audioop.avg(usable, 2)
    except Exception:
        return 0, 0, 0
    ac = math.isqrt(max(0, raw * raw - dc * dc))
    return raw, dc, ac


@dataclass
class SpokenPlayback:
    sent_bytes: int = 0
    first_reply_byte: int | None = None
    caller_voice_ended_at: float | None = None


@dataclass
class SpokenPart:
    text: str
    caller_voice_ended_at: float | None = None
    source_bytes: int = 0
    converted_source_bytes: int = 0
    output_end: int = 0
    complete: bool = False
    playback: SpokenPlayback | None = None
    output_start: int = 0

    def started(self) -> bool:
        return self.playback is not None and self.playback.sent_bytes > self.output_start

    def heard(self) -> bool:
        return bool(
            self.complete and self.source_bytes
            and self.converted_source_bytes == self.source_bytes
            and self.playback is not None
            and self.playback.sent_bytes >= self.output_end
        )


class SpokenChunk(bytes):
    """Carries an in-memory reference through the normal playback queue."""

    def __new__(cls, audio: bytes, part: SpokenPart):
        chunk = super().__new__(cls, audio)
        chunk.spoken_part = part
        part.source_bytes += len(audio)
        return chunk


def spoken_command(text: str, *, has_pending_reply: bool = False) -> str | None:
    text = normalize(text)
    # Polite fillers never change the intent of a short command.
    text = re.sub(r"(?:^| )(?:لطفا|لطفاً|جان)(?= |$)", " ", text)
    text = " ".join(text.split())
    if re.fullmatch(
        r"(?:اوهوم|اهوم|اوم|اوهو|هوم|هومم|امم|آمم|آها|اها|آهان|اهان|ها|آیا|"
        r"(?:اوهوم|اهوم|آها|اها)\s+(?:باشه|درسته|خب)|"
        r"باشه(?:\s+باشه)?|اوکی(?:\s+باشه)?|خیلی\s+خب|خب|درسته|فهمیدم|متوجه شدم|"
        r"بله(?:\s+بله)?|آره|اره)(?: ممنون| مرسی)?",
        text,
    ):
        return "ack"
    if re.fullmatch(
        r"(?:خب )?(?:ادامه(?: بده| بدید| بدهید| بدین)?|ادامه (?:ش|اش) رو (?:بگو|بگید)|"
        r"بقیه(?: ش| اش)? رو (?:بگو|بگید)|بقیه(?: ش| اش)?|بفرمایید ادامه بدید)(?: چی شد)?",
        text,
    ):
        return "resume"
    if re.fullmatch(
        r"(?:الو )?(?:(?:یک دو سه|۱ ۲ ۳|1 2 3) )?(?:(?:هنوز )?هستی(?:د|ن)?|"
        r"صدای من(?: رو| را)? (?:داری(?:د|ن)?|می شنوی(?:د|ن)?)|"
        r"صدام(?:و| رو)? (?:داری(?:د|ن)?|می شنوی(?:د|ن)?))",
        text,
    ):
        return "presence"
    if has_pending_reply and re.fullmatch(
        r"(?:خب )?(?:بفرمایید|بگو|بگید|بگویید|چی شد|"
        r"(?:صدات(?:ون)? )?قطع شد(?:ی|ید|ین)?|صدات(?:ون)? رفت|الو|بله بفرمایید)",
        text,
    ):
        return "resume"
    if re.fullmatch(
        r"(?:صبر کن(?:ید|ین)?|وایسا|وایستا|وایسید|وایستید|وایسین|یه لحظه|یک لحظه|یه دقیقه|یک دقیقه|دقیقه|"
        r"(?:یه|یک) لحظه (?:صبر کن(?:ید|ین)?|وایسا|وایسید|وایستا)|فعلا (?:صبر کن(?:ید|ین)?|وایسا))",
        text,
    ):
        return "pause"
    if re.fullmatch(
        r"(?:تکرار کن(?:ید)?|دوباره(?: بگو| بگید)?|(?:یه|یک) بار دیگه(?: بگو| بگید)?|چی گفتی|چی گفتید|چی فرمودید|"
        r"نشنیدم|متوجه نشدم|قیمت(?:ش)? (?:رو|را) (?:دوباره بگو(?:یید)?|یه بار دیگه(?: بگو| بگید)?)|"
        r"(?:شماره(?:ش)?|شماره (?:تماس|تلفن)|تلفن) (?:(?:رو|را) )?"
        r"(?:دوباره|یه بار دیگه|یک بار دیگه) (?:بگو|بگید|بگویید))",
        text,
    ):
        return "repeat"
    return None


def is_passive_backchannel(text: str) -> bool:
    """True for short listening noises/fillers that should never trigger a brand-new LLM turn on their own."""
    cleaned = normalize(text)
    cleaned = re.sub(r"(?:^| )(?:لطفا|لطفاً|جان)(?= |$)", " ", cleaned)
    cleaned = " ".join(cleaned.split())
    return bool(re.fullmatch(
        r"(?:اوهوم|اهوم|اوم|اوهو|هوم|هومم|امم|آمم|آها|اها|آهان|اهان|ها|آیا|خب|"
        r"(?:اوهوم|اهوم|آها|اها)\s+(?:باشه|درسته|خب))",
        cleaned,
    ))


def repeat_price(text: str) -> str:
    parts = re.split(r"(?<=[.!?؟])\s+", text)
    return " ".join(part for part in parts if re.search(r"قیمت|تومن|تومان|ریال", part))


_PHONE_NUMBER_RE = re.compile(r"(?<![\w+])[0۰٠](?:[0-9۰-۹٠-٩]-?){9}[0-9۰-۹٠-٩](?![\w-])")


def repeat_phone(text: str) -> str:
    clauses = re.split(r"(?<=[.!?؟؛])\s+", text.strip())
    for clause in reversed(clauses):
        number = _PHONE_NUMBER_RE.search(clause)
        if number:
            return f"شماره اینه: {number[0]}."
        if re.search(r"شماره|تلفن", clause) and re.search(r"\bصفر(?:[،,]\s*|\s+)", clause):
            return re.split(r"\s+یا\s+(?=به|از|سایت)", clause, maxsplit=1)[0].rstrip(".") + "."
    return ""


def repeat_reply(request: str, heard: str, pending: str) -> str:
    normalized = normalize(request)
    if normalized.startswith("قیمت"):
        return repeat_price(heard) or repeat_price(pending)
    if normalized.startswith(("شماره", "تلفن")):
        return repeat_phone(heard) or repeat_phone(pending)
    if heard:
        last = re.split(r"(?<=[.!?؟؛])\s+", heard.strip())[-1]
        phone = repeat_phone(last)
        if phone:
            return phone
        if re.search(r"\b(?:تومن|تومان|ریال)(?:ه|یه)?\b", last):
            return last
    return heard or pending


def keyboard_wait_pcm(pcm: bytes, sample_rate: int) -> bytes:
    """Shape the source keyboard recording into quiet bursts with gaps."""
    frame_bytes = max(1, sample_rate // 50) * 2
    cadence = ((22, 30), (29, 38), (19, 34))
    output = bytearray()
    position = 0
    burst_index = 0
    quiet = audioop.mul(pcm, 2, 0.55)
    while position < len(quiet):
        length, gap = cadence[burst_index % len(cadence)]
        burst = quiet[position:position + length * frame_bytes]
        if len(burst) >= 2 * frame_bytes:
            burst = (audioop.mul(burst[:frame_bytes], 2, 0.4) + burst[frame_bytes:-frame_bytes]
                     + audioop.mul(burst[-frame_bytes:], 2, 0.4))
        output.extend(burst)
        output.extend(bytes(gap * frame_bytes))
        position += length * frame_bytes
        burst_index += 1
    return bytes(output)


def recovery_due(
    now: float,
    *,
    last_voice: float,
    last_barge: float,
    stt_started: float | None,
    has_pending_reply: bool = False,
    stt_pending: bool = False,
) -> bool:
    # The utterance endpoint and final cloud transcription consume this
    # interval together. A running utterance request owns the decision.
    idle = now - max(last_voice, last_barge)
    min_idle = 2.0 if has_pending_reply else 4.0
    max_idle = 8.0 if has_pending_reply else 12.0
    if idle < min_idle:
        return False
    if idle >= max_idle:
        return True
    return not stt_pending and (stt_started is None or now - stt_started < 0.12)


def speech_text(text: str) -> str:
    """Put explicit pauses between digits for a telephone number."""
    digits = "۰۱۲۳۴۵۶۷۸۹"
    to_latin = str.maketrans(digits + "٠١٢٣٤٥٦٧٨٩", "0123456789" * 2)
    spoken = ("صفر", "یک", "دو", "سه", "چهار", "پنج", "شش", "هفت", "هشت", "نه")

    def say_phone(match: re.Match) -> str:
        return "، ".join(spoken[int(c)] for c in match[0].translate(to_latin).replace("-", ""))

    # Iranian 11-digit numbers, including 09 mobiles, with optional separators.
    return _PHONE_NUMBER_RE.sub(say_phone, text)


_PERSIAN_NUMBER_TAIL_RE = re.compile(
    r"(?:^|\s)(?:"
    r"صفر|یک|یه|دو|سه|چهار|پنج|شش|شیش|هفت|هشت|نه|ده|"
    r"یازده|دوازده|سیزده|چهارده|پانزده|پونزده|شانزده|شونزده|هفده|هجده|نوزده|"
    r"بیست|سی|چهل|پنجاه|شصت|هفتاد|هشتاد|نود|"
    r"صد|دویست|سیصد|چهارصد|پانصد|پونصد|ششصد|هفتصد|هشتصد|نهصد|"
    r"هزار|میلیون|میلیارد|تومان|تومن|ریال"
    r")$"
)


class AdaptiveNoiseFloor:
    """Tracks background AC RMS noise and raises barge thresholds adaptively."""

    def __init__(
        self,
        *,
        multiplier: float = 2.2,
        max_boost_rms: int = 1800,
        min_samples: int = 8,
        alpha_up: float = 0.06,
        alpha_down: float = 0.15,
        ceiling_rms: int = 1200,
    ) -> None:
        self.multiplier = float(multiplier)
        self.max_boost_rms = int(max_boost_rms)
        self.min_samples = int(min_samples)
        self.alpha_up = float(alpha_up)
        self.alpha_down = float(alpha_down)
        self.ceiling_rms = int(ceiling_rms)
        self._floor: float = 0.0
        self._samples: int = 0

    @property
    def floor_rms(self) -> int:
        return int(round(self._floor)) if self._samples > 0 else 0

    def observe_background(self, rms: int) -> None:
        sample = min(max(0, int(rms)), self.ceiling_rms)
        if self._samples == 0:
            self._floor = float(sample)
        else:
            alpha = self.alpha_up if sample > self._floor else self.alpha_down
            self._floor = self._floor + alpha * (sample - self._floor)
        self._samples += 1

    def threshold(self, base_threshold: int) -> int:
        base = int(base_threshold)
        if self._samples < self.min_samples:
            return base
        adaptive = min(
            int(round(self._floor * self.multiplier)),
            max(base, self.max_boost_rms),
        )
        return max(base, adaptive)


class AcousticBargeClassifier:
    """Distinguishes short, low-energy listener backchannels from true barge-ins."""

    def __init__(
        self,
        *,
        soft_min_ms: int = 320,
        duck_min_ms: int = 140,
        assertive_rms: int = 950,
        assertive_peak_rms: int = 1500,
        backchannel_max_ms: int = 480,
        sustained_barge_ms: int = 520,
        hangover_ms: int = 120,
    ) -> None:
        self.soft_min_ms = soft_min_ms
        self.duck_min_ms = int(duck_min_ms)
        self.assertive_rms = assertive_rms
        self.assertive_peak_rms = assertive_peak_rms
        self.backchannel_max_ms = backchannel_max_ms
        self.sustained_barge_ms = sustained_barge_ms
        self.hangover_ms = hangover_ms
        self.reset()

    def should_duck(self) -> bool:
        return self.voiced_ms >= self.duck_min_ms

    def reset(self) -> None:
        self.voiced_ms = 0
        self.rms_time_sum = 0
        self.loud_voiced_ms = 0
        self.gap_ms = 0
        self.total_gap_ms = 0

    def _is_assertive(self) -> bool:
        return (
            self.loud_voiced_ms >= 40
            or self.rms_time_sum >= self.assertive_rms * self.voiced_ms
        )

    def feed(self, is_speech: bool, rms: int, frame_ms: int) -> str:
        """Return 'barge_in', 'backchannel_ignored', or 'none'."""
        if is_speech:
            self.gap_ms = 0
            self.voiced_ms += frame_ms
            # A single click must not make an otherwise quiet backchannel assertive.
            self.rms_time_sum += min(max(0, rms), self.assertive_peak_rms * 1.5) * frame_ms
            if rms >= self.assertive_peak_rms:
                self.loud_voiced_ms += frame_ms
            # Keep short natural gaps, but don't add scattered bursts into one interruption.
            dense_speech = self.total_gap_ms * 3 <= self.voiced_ms
            sustained = self.voiced_ms >= self.sustained_barge_ms
            if dense_speech and (sustained or (self.voiced_ms >= self.soft_min_ms and self._is_assertive())):
                return "barge_in"
            if sustained:
                self.reset()
            return "none"

        if self.voiced_ms > 0:
            self.gap_ms += frame_ms
            self.total_gap_ms += frame_ms
            if self.gap_ms > self.hangover_ms:
                is_backchannel = (
                    160 <= self.voiced_ms <= self.backchannel_max_ms
                    and not self._is_assertive()
                )
                self.reset()
                return "backchannel_ignored" if is_backchannel else "none"
        return "none"


def should_split_first_clause(buf: str) -> int | None:
    """Split a long first Persian clause at a comma/semicolon for lower TTS TTFA."""
    if not buf:
        return None
    for match in re.finditer(r"[،؛]\s+", buf):
        raw_left = buf[: match.start()].strip()
        if len(raw_left) < 32 or len(raw_left.split()) < 5:
            continue
        if _PERSIAN_NUMBER_TAIL_RE.search(normalize(raw_left)):
            continue
        return match.end()
    return None



@dataclass
class ActiveTurnContext:
    """Preserves what the assistant was saying/doing across T3 overlap transitions."""

    query: str = ""
    tool_name: str = ""
    assistant_speaking_preview: str = ""
    spoken_so_far: str = ""
    unspoken_tail: str = ""


class DuplexStateMachine:
    """Explicit 6-state full-duplex interaction tracker (arXiv:2606.19453v1 + THINK_TOOL)."""

    STATES = ("IDLE", "LISTEN", "WAIT", "THINK_TOOL", "SPEAK", "DUAL")

    def __init__(self) -> None:
        self.state: str = "IDLE"
        self.entered_at: float = time.monotonic()
        self.dual_started_at: float | None = None
        self.history: deque[tuple[str, str, str, str]] = deque(maxlen=64)
        self.barge_ins: int = 0
        self.backchannel_continues: int = 0
        self.echo_rejects: int = 0
        self.third_party_rejects: int = 0
        self.hesitation_waits: int = 0
        self.tool_repairs: int = 0
        self.jev_overlap_ignores: int = 0
        self.jev_overlap_continues: int = 0
        self.stop_latencies_ms: list[float] = []
        self.active_turn: ActiveTurnContext = ActiveTurnContext()

    def transition(
        self,
        to_state: str,
        *,
        trigger: str = "",
        action: str = "",
        reason: str = "",
    ) -> bool:
        if to_state not in self.STATES:
            raise ValueError(f"Unsupported duplex state: {to_state!r}")
        if to_state == self.state:
            return False
        now = time.monotonic()
        prev = self.state
        self.state = to_state
        self.entered_at = now
        if to_state == "DUAL":
            self.dual_started_at = now
        elif prev == "DUAL":
            self.dual_started_at = None
        self.history.append((prev, to_state, trigger or reason, action))
        return True

    def record_stop_latency(self, ms: float) -> None:
        self.stop_latencies_ms.append(max(0.0, float(ms)))

    def summary(self) -> dict:
        ordered = sorted(self.stop_latencies_ms)
        p50 = ordered[len(ordered) // 2] if ordered else 0.0
        max_lat = ordered[-1] if ordered else 0.0
        return {
            "final_state": self.state,
            "transitions": len(self.history),
            "barge_ins": self.barge_ins,
            "backchannel_continues": self.backchannel_continues,
            "echo_rejects": self.echo_rejects,
            "third_party_rejects": self.third_party_rejects,
            "hesitation_waits": self.hesitation_waits,
            "tool_repairs": self.tool_repairs,
            "jev_overlap_ignores": self.jev_overlap_ignores,
            "jev_overlap_continues": self.jev_overlap_continues,
            "stop_latency_p50_ms": round(p50, 1),
            "stop_latency_max_ms": round(max_lat, 1),
        }


class EchoLeakageGuard:
    """Detects speakerphone self-echo of the assistant's own 8kHz TTS audio."""

    MAX_LAG_SAMPLES = 2560  # 320ms at 8kHz
    MAX_RING_BYTES = (MAX_LAG_SAMPLES + 480) * 2

    def __init__(self) -> None:
        self._ring = bytearray()

    def reset(self) -> None:
        self._ring.clear()

    def record_outbound(self, pcm_8k: bytes) -> None:
        if not pcm_8k:
            return
        self._ring.extend(pcm_8k)
        if len(self._ring) > self.MAX_RING_BYTES:
            del self._ring[: len(self._ring) - self.MAX_RING_BYTES]

    def is_self_echo(self, in_pcm_8k: bytes, *, corr_threshold: float = 0.78) -> bool:
        return self.is_self_echo_against(
            in_pcm_8k, bytes(self._ring), corr_threshold=corr_threshold
        )

    @staticmethod
    def is_self_echo_against(
        in_pcm_8k: bytes,
        out_pcm_8k: bytes,
        *,
        corr_threshold: float = 0.78,
    ) -> bool:
        if len(in_pcm_8k) < 160 or len(out_pcm_8k) < len(in_pcm_8k):
            return False
        import numpy as np

        x = np.frombuffer(in_pcm_8k[:len(in_pcm_8k) & ~1], dtype="<i2").astype(np.float64)
        y = np.frombuffer(out_pcm_8k[:len(out_pcm_8k) & ~1], dtype="<i2").astype(np.float64)
        n = x.size
        x -= float(x.mean())
        input_power = float(np.dot(x, x))
        if input_power < n * 150.0**2:
            return False

        y = y[-(EchoLeakageGuard.MAX_LAG_SAMPLES + n):]
        # Compare against each aligned segment. Silence elsewhere in the reference
        # and a handset's gain or DC bias must not mask a matching echo.
        sums = np.concatenate(([0.0], np.cumsum(y)))
        squares = np.concatenate(([0.0], np.cumsum(y * y)))
        window_sums = sums[n:] - sums[:-n]
        window_power = squares[n:] - squares[:-n] - window_sums**2 / n
        candidates = (window_power >= n * 250.0**2) & (input_power <= window_power * 1.25**2)
        if not np.any(candidates):
            return False
        cross = np.correlate(y, x, mode="valid")
        return bool(np.any(cross[candidates]**2 >= corr_threshold**2 * input_power * window_power[candidates]))



class CallerVoiceProfile:
    """Lightweight local pVAD speaker-profile filter on 8kHz slin16 (T3*I7*R5)."""

    MIN_WINDOW_BYTES = 3840  # 240ms at 8kHz slin16
    MAX_WINDOW_BYTES = 9600  # 600ms

    def __init__(self, *, alpha: float = 0.25, enroll_target_ms: int = 1000) -> None:
        self.alpha = float(alpha)
        self.enroll_target_ms = int(enroll_target_ms)
        self._enroll_buf = bytearray()
        self._voiceprint = None
        self.enrolled_ms: int = 0
        self.enrolled: bool = False

    def reset(self) -> None:
        self._enroll_buf.clear()
        self._voiceprint = None
        self.enrolled_ms = 0
        self.enrolled = False

    @staticmethod
    def _extract_embedding(pcm_8k: bytes):
        if not pcm_8k or len(pcm_8k) < CallerVoiceProfile.MIN_WINDOW_BYTES:
            return None
        import numpy as np

        tail = pcm_8k[-CallerVoiceProfile.MAX_WINDOW_BYTES :]
        tail = tail[: len(tail) - (len(tail) & 1)]
        samples = np.frombuffer(tail, dtype=np.int16).astype(np.float32)
        if samples.size < 1920:
            return None
        samples -= float(np.mean(samples))
        global_rms = float(np.sqrt(np.mean(samples * samples)))
        if global_rms < 150.0:
            return None

        # First-order pre-emphasis restores telephone upper-formant clarity.
        emph = np.empty_like(samples)
        emph[0] = samples[0]
        emph[1:] = samples[1:] - 0.95 * samples[:-1]

        frame_len = 200  # 25ms @ 8kHz
        hop = 100        # 12.5ms
        win = np.hanning(frame_len).astype(np.float32)
        freqs = np.fft.rfftfreq(256, d=1.0 / 8000.0)
        band_edges = np.geomspace(300.0, 3500.0, 17)
        band_masks = [
            (freqs >= band_edges[b]) & (freqs < band_edges[b + 1]) for b in range(16)
        ]

        specs = []
        centroids = []
        zcrs = []
        f0s = []
        ratios = []

        for start in range(0, samples.size - frame_len + 1, hop):
            raw_f = samples[start : start + frame_len]
            frm_rms = float(np.sqrt(np.mean(raw_f * raw_f)))
            if frm_rms < max(120.0, 0.35 * global_rms):
                continue

            ef = emph[start : start + frame_len] * win
            spec = np.abs(np.fft.rfft(ef, n=256)) ** 2
            bands = np.array(
                [float(np.mean(spec[m])) if np.any(m) else 0.0 for m in band_masks],
                dtype=np.float32,
            )
            log_b = np.log1p(bands * 1e-4)
            log_b -= float(np.mean(log_b))
            specs.append(log_b)

            in_band = (freqs >= 300.0) & (freqs <= 3500.0)
            s_sub = spec[in_band]
            f_sub = freqs[in_band]
            s_sum = float(np.sum(s_sub)) + 1e-9
            centroids.append(float(np.sum(f_sub * s_sub) / s_sum - 300.0) / 3200.0)

            low_e = float(np.sum(spec[(freqs >= 300.0) & (freqs < 1000.0)]))
            high_e = float(np.sum(spec[(freqs >= 1000.0) & (freqs <= 3500.0)])) + 1e-9
            ratios.append(math.tanh(math.log1p(low_e / high_e)))

            zc = float(np.mean(np.abs(np.diff(np.signbit(raw_f)))))
            zcrs.append(min(1.0, zc * 2.0))

            # Pitch F0 autocorrelation over lags 23..106 (~75..347 Hz @ 8kHz).
            centered_f = raw_f - float(np.mean(raw_f))
            energy_f = float(np.dot(centered_f, centered_f))
            if energy_f > 1e-6:
                ac = np.correlate(centered_f, centered_f, mode="full")[frame_len - 1 :]
                sub_ac = ac[23:107] / energy_f
                peak_idx = int(np.argmax(sub_ac))
                if float(sub_ac[peak_idx]) >= 0.30:
                    f0_hz = 8000.0 / float(23 + peak_idx)
                    f0s.append(max(0.0, min(1.0, (f0_hz - 75.0) / 275.0)))

        if len(specs) < 4:
            return None

        spec_mean = np.mean(np.stack(specs, axis=0), axis=0)
        f0_feat = (sum(f0s) / len(f0s)) if f0s else 0.45
        desc = np.array(
            [
                float(np.mean(centroids)) * 1.4,
                float(np.mean(ratios)) * 1.2,
                float(np.mean(zcrs)) * 1.0,
                f0_feat * 1.6,
            ],
            dtype=np.float32,
        )
        vec = np.concatenate([spec_mean, desc]).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        if norm < 1e-6:
            return None
        return vec / norm

    def enroll(self, pcm_8k: bytes) -> bool:
        if not pcm_8k:
            return False
        self._enroll_buf.extend(pcm_8k)
        if len(self._enroll_buf) < self.MIN_WINDOW_BYTES:
            return False
        chunk = bytes(self._enroll_buf)
        self._enroll_buf.clear()
        emb = self._extract_embedding(chunk)
        if emb is None:
            return False
        import numpy as np

        if self._voiceprint is None:
            self._voiceprint = emb
        else:
            blended = (1.0 - self.alpha) * self._voiceprint + self.alpha * emb
            norm = float(np.linalg.norm(blended))
            if norm > 1e-6:
                self._voiceprint = blended / norm
        self.enrolled_ms += int(len(chunk) // 16)
        if self.enrolled_ms >= self.enroll_target_ms:
            self.enrolled = True
        return True

    def similarity(self, pcm_8k: bytes) -> float | None:
        if not self.enrolled or self._voiceprint is None:
            return None
        emb = self._extract_embedding(pcm_8k)
        if emb is None:
            return None
        import numpy as np

        return float(np.dot(self._voiceprint, emb))

    def is_third_party(self, pcm_8k: bytes, *, min_similarity: float = 0.45) -> bool:
        if not self.enrolled:
            return False
        sim = self.similarity(pcm_8k)
        if sim is None:
            return False
        return sim < float(min_similarity)
