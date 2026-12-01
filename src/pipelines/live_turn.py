"""Playback accounting and short spoken commands for a live pipeline call."""

import audioop
from dataclasses import dataclass
import math
import re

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
        assertive_rms: int = 950,
        assertive_peak_rms: int = 1500,
        backchannel_max_ms: int = 480,
        sustained_barge_ms: int = 520,
        hangover_ms: int = 120,
    ) -> None:
        self.soft_min_ms = soft_min_ms
        self.assertive_rms = assertive_rms
        self.assertive_peak_rms = assertive_peak_rms
        self.backchannel_max_ms = backchannel_max_ms
        self.sustained_barge_ms = sustained_barge_ms
        self.hangover_ms = hangover_ms
        self.reset()

    def reset(self) -> None:
        self.voiced_ms = 0
        self.rms_time_sum = 0
        self.loud_voiced_ms = 0
        self.gap_ms = 0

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
            if self.voiced_ms >= self.soft_min_ms and self._is_assertive():
                return "barge_in"
            if self.voiced_ms >= self.sustained_barge_ms:
                return "barge_in"
            return "none"

        if self.voiced_ms > 0:
            self.gap_ms += frame_ms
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
