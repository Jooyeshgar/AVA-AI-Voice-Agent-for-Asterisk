"""Playback accounting and short spoken commands for a live pipeline call."""

from dataclasses import dataclass
import re

from .jev_routes import normalize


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


def spoken_command(text: str) -> str | None:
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
        r"بقیه(?: ش| اش)? رو (?:بگو|بگید)|بقیه(?: ش| اش)?|بفرمایید ادامه بدید)",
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
        r"نشنیدم|متوجه نشدم|قیمت(?:ش)? رو (?:دوباره بگو(?:یید)?|یه بار دیگه(?: بگو| بگید)?))",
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


def recovery_due(
    now: float, *, last_voice: float, last_barge: float, stt_started: float | None,
) -> bool:
    # The utterance endpoint and final cloud transcription consume this
    # interval together. A running utterance request owns the decision.
    idle = now - max(last_voice, last_barge)
    if idle < 4.0:
        return False
    return stt_started is None or now - stt_started < 0.12 or idle >= 12.0


def speech_text(text: str) -> str:
    """Put explicit pauses between digits for a telephone number."""
    digits = "۰۱۲۳۴۵۶۷۸۹"
    to_latin = str.maketrans(digits + "٠١٢٣٤٥٦٧٨٩", "0123456789" * 2)
    spoken = ("صفر", "یک", "دو", "سه", "چهار", "پنج", "شش", "هفت", "هشت", "نه")

    def say_phone(match: re.Match) -> str:
        return "، ".join(spoken[int(c)] for c in match[0].translate(to_latin).replace("-", ""))

    # Iranian 11-digit numbers, including 09 mobiles, with optional separators.
    return re.sub(r"(?<![\w+])(?:[0۰٠](?:[\d]-?){9}\d)(?![\w-])", say_phone, text)
