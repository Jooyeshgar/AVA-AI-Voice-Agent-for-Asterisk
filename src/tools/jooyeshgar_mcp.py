"""Call-scoped behavior for Jooyeshgar customer-facing MCP tools."""

import asyncio
from dataclasses import replace
import json
import re
import time

from src.pipelines.jev_routes import SUPPLIERS, normalize, search_candidate
from src.tools.base import ToolPhase
from src.tools.mcp_tool import MCPTool

CALLER_LOOKUP = "mcp_jooyeshgar_get_caller"
BUY_OFFER = "mcp_jooyeshgar_create_buy_offer"
CALLER_KNOWN = "jooyeshgar_caller_known"
FIRST_NAME = "jooyeshgar_first_name"
REGISTERED_NAME = "jooyeshgar_registered_name"
INTERNAL_EXTENSION = "jooyeshgar_internal_extension"
INTERNAL_LABEL = "jooyeshgar_internal_label"
BUY_OFFER_SUGGESTION = "توی نتایج جست‌وجو فروشنده‌ای پیدا نکردم. می‌خواید درخواست خرید ثبت کنیم؟"
BUY_ON_WEBSITE_REPLY = "برای خرید، وارد سایت جویشگر دات کام بشید، اسم محصول رو جست‌وجو کنید و از صفحهٔ آگهی با فروشنده تماس بگیرید."
_CONFIRM = frozenset(normalize(s) for s in (
    "بله", "آره", "اره", "باشه", "موافقم", "حتما", "حتماً", "بله لطفا", "بله لطفاً",
    "ثبت کن", "ثبت کنید", "بله ثبت کن", "بله ثبت کنید", "آره ثبت کن", "آره ثبت کنید",
    "لطفا ثبت کنید", "باشه ثبت کنید", "بله ثبتش کنید", "ثبتش کنید", "ثبتش کن", "بله ثبتش کن",
    "آره ثبتش کن", "آره ثبتش کنید", "بله لطفا ثبتش کن", "بله لطفاً ثبتش کنید",
    "بله لطفا ثبت کنید", "بله لطفا ثبت کن", "باشه ثبت کن",
    "درسته", "درسته ثبت کن", "درسته ثبت کنید", "درسته ثبتش کن", "درسته ثبتش کنید",
    "بله درسته", "بله درسته ثبت کن", "بله درسته ثبت کنید", "آره درسته", "اره درسته",
    "آره درسته ثبت کن", "آره درسته ثبت کنید", "تایید میکنم", "تایید می‌کنم",
    "تأیید میکنم", "تأیید می‌کنم", "بله تایید میکنم", "بله تایید می‌کنم",
    "بله تأیید میکنم", "بله تأیید می‌کنم", "تاییده", "تأییده",
    "بله همین درسته", "آره همین درسته", "بله همه چی درسته", "بله همش درسته",
    "تایید", "تأیید", "بله تایید", "بله تأیید", "اوکی",
    "بله بفرست", "بله بفرستید", "بله انجام بده", "بله انجام بدید",
))
_EXPLICIT_REGISTER = re.compile(
    r"(?:(?:بله|آره|اره|باشه|درسته|لطفا|حتما) )*"
    r"(?:(?:این |همین )?(?:درخواست(?: خرید)?|سفارش)(?: رو| را)? )?"
    r"ثبت(?: *ش)? (?:کن(?:ید|ین|یم)?|بکن(?:ید|ین|یم)?|بزن(?:ید|ین)?)(?: لطفا)?"
)
_RECONFIRM = frozenset({"بله سلام", "آره سلام", "اره سلام", "بله فقط", "آره فقط", "اره فقط", "نه نکرد"})
_BUY_NAME_CHECK = re.compile(
    r"(?:(?:خب|ببخشید) )?(?:(?:با|به) (?:چه|کدوم) (?:اسم|نام)(?: (?:و )?(?:فامیلی?|نام خانوادگی))?"
    r"|(?:با|به) (?:اسم|نام) (?:کی|چه کسی))(?: (?:ثبت میشه|ثبت می شه|ثبت میکنید|ثبت می کنید))?"
)
_BUY_CITY_REPLY = re.compile(r"(?:شهر(?:م| من)?|از شهر) (?P<city>[آ-ی‌ ]{2,40}?)(?: هستم| هست| است)?")
_BUY_SHORT_CONFIRM = "همین درخواست با اطلاعاتی که خوندم ثبت بشه، بله یا نه؟"
_BUY_CONTACT_QUESTION = "برای ثبت درخواست از این داخلی، شمارهٔ موبایل یا ثابت‌تون رو بفرمایید."
_BUY_START_REQUEST = re.compile(
    r"(?:(?:سلام|درود|ببخشید|آها|آهان|اهان|خیلی خب|خیلی خوب|خب|باشه|لطفا|آره|اره|بله) )*(?:من )?"
    r"(?:(?:می ?خوام|می ?خواهم|می ?خواستم|خواستم|می ?تونم) )?"
    r"(?:سفارشی?|درخواست(?: خرید)?) ثبت (?:کن(?:م|یم)|بکن(?:م|یم))"
)
_BUY_REFERENT = r"(?:اینو|همینو|(?:این|همین)(?: محصول)? (?:رو|را))"
_BUY_HELP_MODAL = r"(?:می ?تونم|می ?توانم|باید)"
_BUY_SITE_HELP = re.compile(
    r"(?:(?:خب|خوب|خیلی خب|خیلی خوب|اوکی|آها|آهان|باشه|ممنون) )*"
    r"(?:(?:اگه|اگر) )?(?:(?:من )?(?:بخوام|می ?خوام|می ?خواهم) "
    rf"(?:{_BUY_REFERENT} )?بخرمش? (?:باید )?"
    r"(?:چی ?کار|چه کار) کنم|"
    r"(?:چه شکلی|چه جوری|چجوری|چطور|چگونه|از کجا) "
    rf"(?:(?:{_BUY_HELP_MODAL} )?(?:{_BUY_REFERENT} )?|{_BUY_REFERENT} {_BUY_HELP_MODAL} )"
    r"(?:بخرمش?|خرید کنم|سفارش(?:شون|ش|ش رو|ش را)? بدم)|"
    r"برای خرید(?: (?:این|همین) محصول)? (?:باید )?(?:چی ?کار|چه کار) کنم)"
)

_WAIT_BEFORE_REGISTER = re.compile(
    r"(?:(?:بله|آره|اره|باشه|درسته|نه|خیر) )?صبر(?: *ش)? کن(?:ید|ین)?"
)


def _confirms_registration(intent):
    return intent in _CONFIRM or bool(
        _EXPLICIT_REGISTER.fullmatch(intent)
        or re.fullmatch(r"(بله|آره|اره) \1", intent)
    )


_OPTIONAL_YES = frozenset(normalize(s) for s in (
    "بله", "آره", "اره", "باشه", "موافقم", "حتما", "حتماً", "بله لطفا", "بله لطفاً", "اوکی",
))
_OPTIONAL_PROCEED = _CONFIRM - _OPTIONAL_YES
_DECLINE = frozenset(normalize(s) for s in (
    "نه", "خیر", "نه ممنون", "خیر ممنون", "ثبت نکن", "ثبت نکنید", "نه ثبت نکنید", "نه ثبت نکن",
))
_HARD_CANCEL = frozenset(normalize(s) for s in (
    "ثبت نکن", "ثبت نکنید", "نه ثبت نکن", "نه ثبت نکنید",
    "منصرف شدم", "لغو کن", "لغو کنید", "کنسل کن", "کنسل کنید",
    "نمیخوام ثبت کنم", "نمی‌خوام ثبت کنم",
))
_OPTIONAL_SKIP = frozenset(normalize(s) for s in (
    "نه", "خیر", "نه ممنون", "خیر ممنون", "نه مرسی", "لازم نیست", "نه لازم نیست",
    "نمیخوام", "نمی‌خوام", "نه نمیخوام", "نه نمی‌خوام", "همین کافیه", "کافیه",
    "نه کافیه", "نه همین کافیه", "توضیحی ندارم", "توضیح ندارم", "نه توضیحی ندارم",
    "نه توضیح ندارم", "چیزی ندارم", "نه چیزی ندارم", "چیز دیگه‌ای ندارم",
    "چیز دیگه ای ندارم", "چیز دیگه‌ای نیست", "چیز دیگه ای نیست", "ندارم",
    "نه ندارم", "خیر ندارم", "موردی نیست", "نه موردی نیست", "هیچی", "نه هیچی",
    "همینا کافیه", "همین ها کافیه",
))
_BUY_OFFER_INIT_RE = re.compile(
    r"درخواست خرید|آگهی خرید|پیشنهاد خرید|سفارش خرید|ثبت درخواست خرید|ثبت خرید|ثبت سفارش|"
    r"سفارش(?:ی)? (?:می *خوا[هم]د?|بدم|بذارم|ثبت کن(?:م|ید|ین)?)"
)
_DIRECT_BUY_REQUEST_RE = re.compile(
    r"(?:(?:سلام|خب|لطفا[ً]?)\s+)*ثبت\s+درخواست\s+خرید\s+(?P<title>[^؟?؛،.,!]+)[.!]?",
    re.IGNORECASE,
)
_BUY_TITLE_TRAILER = re.compile(r"\b(?:می[ ‌]?خوام|می[ ‌]?خواهم|رو\s+ثبت\s+کن(?:ید|ین)?|دارم)(?:\s*\Z)", re.IGNORECASE)
_BUY_EXTRA_FIELDS = re.compile(
    r"\b(?:و|ولی|اما|کانال|این|اون|همون|لطفا|توضیح|تعداد|عدد|شهر|استان|قیمت|سرچ|جستجو|ثبت|نکن|می|کنید|اطلاعات|نه|خیر|باشه)\b"
)


def direct_buy_request_title(text):
    """Extract only a simple, explicit request; the tool still requires a final yes."""
    text = " ".join((text or "").split())
    match = _DIRECT_BUY_REQUEST_RE.fullmatch(text)
    if not match:
        return None
    title = _BUY_TITLE_TRAILER.sub("", match["title"]).strip()
    if not 1 <= len(title.split()) <= 7 or len(title) > 65 or _BUY_EXTRA_FIELDS.search(normalize(title)):
        return None
    if not all(char.isalnum() or char in " ‌-/" for char in title):
        return None
    return title


_DIGIT_TRANS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "0123456789" * 2)
_ONES = ("صفر", "یک", "دو", "سه", "چهار", "پنج", "شش", "هفت", "هشت", "نه")
_TEENS = ("ده", "یازده", "دوازده", "سیزده", "چهارده", "پانزده", "شانزده", "هفده", "هجده", "نوزده")
_TENS = ("", "", "بیست", "سی", "چهل", "پنجاه", "شصت", "هفتاد", "هشتاد", "نود")
_HUNDREDS = ("", "صد", "دویست", "سیصد", "چهارصد", "پانصد", "ششصد", "هفتصد", "هشتصد", "نهصد")
_ASCII_LETTERS = {
    "a": "ای", "b": "بی", "c": "سی", "d": "دی", "e": "ای", "f": "اف",
    "g": "جی", "h": "اچ", "i": "آی", "j": "جی", "k": "کی", "l": "ال",
    "m": "ام", "n": "ان", "o": "او", "p": "پی", "q": "کیو", "r": "آر",
    "s": "اس", "t": "تی", "u": "یو", "v": "وی", "w": "دبلیو", "x": "ایکس",
    "y": "وای", "z": "زد",
}


def _under_1000(n: int) -> str:
    parts = []
    h, rem = divmod(n, 100)
    if h:
        parts.append(_HUNDREDS[h])
    if 10 <= rem < 20:
        parts.append(_TEENS[rem - 10])
    else:
        t, o = divmod(rem, 10)
        if t:
            parts.append(_TENS[t])
        if o:
            parts.append(_ONES[o])
    return " و ".join(parts)


def _int_to_persian(n: int) -> str:
    if n == 0:
        return _ONES[0]
    if n < 0 or n > 999999:
        return " ".join(_ONES[int(ch)] for ch in str(abs(n)))
    thousands, rem = divmod(n, 1000)
    parts = []
    if thousands:
        parts.append("هزار" if thousands == 1 else f"{_under_1000(thousands)} هزار")
    if rem:
        parts.append(_under_1000(rem))
    return " و ".join(parts)


def _digits_to_persian(token: str) -> str:
    if len(token) > 6 or (len(token) > 1 and token.startswith("0")):
        return " ".join(_ONES[int(ch)] for ch in token)
    return _int_to_persian(int(token))


def _spoken_fragment(text: str) -> str:
    def _replace(match: re.Match) -> str:
        raw = match.group(0)
        ascii_tok = raw.translate(_DIGIT_TRANS)
        if ascii_tok.isdigit():
            return _digits_to_persian(ascii_tok)
        if any(ch.isdigit() for ch in ascii_tok):
            parts = []
            for part in re.findall(r"[0-9]+|[A-Za-z]", ascii_tok):
                if part.isdigit():
                    parts.append(_digits_to_persian(part))
                else:
                    parts.append(_ASCII_LETTERS.get(part.lower(), part))
            return " ".join(parts)
        if 1 <= len(ascii_tok) <= 4:
            return " ".join(_ASCII_LETTERS.get(ch.lower(), ch) for ch in ascii_tok)
        return raw

    return re.sub(r"[A-Za-z0-9۰-۹٠-٩]+", _replace, str(text or ""))


def _caller_number(value):
    clean = re.sub(r"[()\s-]", "", str(value or ""))
    return clean if re.fullmatch(r"\+?[0-9]{7,15}", clean) else None


def _payload(result):
    structured = result.get("structuredContent")
    if isinstance(structured, dict):
        return structured
    for block in result.get("content") or []:
        if isinstance(block, dict) and block.get("type") == "text":
            try:
                data = json.loads(block.get("text") or "")
            except (TypeError, ValueError):
                continue
            if isinstance(data, dict):
                return data
    return {}


def _field(value, limit):
    if not isinstance(value, str):
        return ""
    text = " ".join(value.split())
    return text if len(text) <= limit else ""


def _name(value):
    text = _field(value, 60)
    return text if text and all(c.isalpha() or c in "‌ -" for c in text) else ""


def _clean_province(value):
    text = _field(value, 50)
    if text.startswith("استان "):
        text = text[len("استان "):].strip()
    return text


_CALLER_IDENTITY_PREFIX = r"(?:(?:سلام|ببخشید|خب|لطفا) )*"
_DIRECT_CALLER_IDENTITY_QUESTION = re.compile(
    _CALLER_IDENTITY_PREFIX
    + r"(?:(?:شماره|داخلی)(?: منو| من رو| من را| من)? "
    r"(?:می شناسی(?:د|ن)?|میشناسی(?:د|ن)?|می دونی(?:د|ن)?|میدونی(?:د|ن)?|"
    r"می بینی(?:د|ن)?|میبینی(?:د|ن)?|چنده|چیه)|منو می شناسی(?:د|ن)?|من کی هستم)"
)
_ACCOUNT_NAME_QUESTION = re.compile(
    _CALLER_IDENTITY_PREFIX
    + r"(?:(?:می ?شه|می ?تونی(?:د|ن)?) )?"
    r"(?:اسمم|نامم|فامیلم|اسم و فامیلم|نام و نام خانوادگیم"
    r"|(?:اسم|نام)(?: (?:و )?(?:فامیلی?|نام خانوادگی))? (?:من|منو|من رو|من را))"
    r"(?: رو| را)? "
    r"(?:(?:می ?دونی(?:د|ن)?|می ?شناسی(?:د|ن)?|می ?بینی(?:د|ن)?)(?: چیه)?"
    r"|چیه|چی هست|بگی(?:د|ن)?|بگو(?:یید)?)"
)
_ACCOUNT_MATCH_QUESTION = re.compile(
    _CALLER_IDENTITY_PREFIX
    + r"(?:یعنی(?: که)? )?(?:این شماره|شماره من|شماره ام|شماره م|شماره تماس من) "
    r"(?:(?:توی|تو|در) (?:سایت(?:تون)?|سامانه|جویشگر) )?ثبت (?:شده|نشده|هست|نیست)"
    r"(?: (?:هست|هستش|است|نیست))?(?: (?:توی|تو|در) (?:سایت(?:تون)?|سامانه|جویشگر))?"
    r"(?: یا نه)?"
)
_ACCOUNT_OWNERSHIP_QUESTION = re.compile(
    _CALLER_IDENTITY_PREFIX
    + r"(?:(?:آیا|یعنی) )?(?:من )?"
    r"(?:(?:حساب(?: کاربری)?|اکانت(?:ی)?|کانسی) (?:(?:توی|تو|در) جویشگر )?"
    r"|(?:توی|تو|در) جویشگر (?:حساب(?: کاربری)?|اکانت(?:ی)?) )دارم(?: یا نه)?"
)
_CALLER_OWN_NUMBER_QUESTION = re.compile(
    _CALLER_IDENTITY_PREFIX
    + r"(?:شمارم|شماره م|شمارمو|شماره مو|شماره (?:تماس )?(?:من(?:و| رو| را)?|ام))"
    r"(?: چی (?:شمارمو|شماره مو))?(?: ن?می ?دونی(?:د|ن)?)? (?:چنده|چیه|بگو|بگید)"
)


_CALL_NAME_FIELD = (
    r"(?:اسمم|نامم|اسم کامل من|اسم و فامیلم|نام و نام خانوادگیم"
    r"|(?:اسم|نام)(?: کامل| (?:و )?(?:فامیلی?|نام خانوادگی))? (?:من|منو|من رو|من را))"
)
_ALTERNATE_CONTACT_FIELD = r"شماره (?:تماس |موبایل )?(?:جایگزین|دوم|جدید|جدیدم|جدید من)"
_CALL_CONTACT_FIELD = rf"(?:{_ALTERNATE_CONTACT_FIELD}|شماره تماس (?:من|ام|م))"
_CALLER_CORRECTION_PREFIX = r"(?:(?:نه|ببخشید|لطفا|در واقع|درستش اینه که) )*"
_CALLER_CORRECTION_SUFFIX = r"(?:هست|هستش|است|ثبت کن|بذار|بگذار|اصلاح کن|تغییر بده)"
_CALLER_NAME_EDIT = re.compile(
    _CALLER_CORRECTION_PREFIX + _CALL_NAME_FIELD
    + rf"(?: (?:رو|را))?(?: (?:به|اینه))? (?P<value>.+?)(?: {_CALLER_CORRECTION_SUFFIX})?"
)
_CALLER_PHONE_EDIT = re.compile(
    _CALLER_CORRECTION_PREFIX + _CALL_CONTACT_FIELD
    + rf"(?: (?:رو|را))?(?: (?:به|اینه))? (?P<value>.+?)(?: {_CALLER_CORRECTION_SUFFIX})?"
)
_CALLER_CONTACT_QUESTION = re.compile(
    _CALLER_IDENTITY_PREFIX + _ALTERNATE_CONTACT_FIELD + r" (?:چنده|چیه|بگو|بگید)"
)
_PROFILE_EDIT_REQUEST = re.compile(
    r"(?=.*\b(?:حسابم|پروفایلم|حساب(?: کاربری)? من|پروفایل من)\b)(?=.*\b(?:اصلاح|تغییر|ویرایش)\b)"
)


def caller_detail_correction(text):
    """Recognize an explicit name or alternate contact number for this call."""
    normalized = normalize(text or "")
    if _PROFILE_EDIT_REQUEST.search(normalized):
        return "profile", ""
    if not text or "؟" in text or "?" in text:
        return None

    if match := _CALLER_NAME_EDIT.fullmatch(normalized):
        value = _name(match["value"])
        words = value.split()
        if 1 <= len(words) <= 5 and not set(words).intersection({
            "چیه", "چی", "چه", "کی", "چنده", "بگو", "بگید", "میدونی", "میدونید", "می", "نیست",
            "اشتباه", "ولی", "اما",
            "عوض", "اصلاح", "تغییر", "ویرایش", "به", "رو", "را", "حساب", "پروفایل", "شماره", "است", "هست",
        }):
            return "name", value
    if match := _CALLER_PHONE_EDIT.fullmatch(normalized):
        tokens = match["value"].translate(_DIGIT_TRANS).split()
        spoken_digits = {**{word: str(i) for i, word in enumerate(_ONES)}, "شیش": "6"}
        if tokens and all(token.isascii() and token.isdigit() or token in spoken_digits for token in tokens):
            digits = "".join(spoken_digits.get(token, token) for token in tokens)
            value = _caller_number(("+" if "+" in text else "") + digits)
            if value:
                return "contact_number", value
            return "invalid_number", ""
    if re.fullmatch(_CALLER_CORRECTION_PREFIX + r"(?:فامیلم|نام خانوادگیم) .+", normalized):
        if not _ACCOUNT_NAME_QUESTION.fullmatch(normalized):
            return "full_name_needed", ""
    return None


def _speak_caller_number(number):
    digits = "، ".join(_ONES[int(digit)] for digit in number.lstrip("+"))
    return ("مثبت، " if number.startswith("+") else "") + digits


def _asks_account_status(text):
    return bool(
        _ACCOUNT_MATCH_QUESTION.fullmatch(text)
        or _ACCOUNT_OWNERSHIP_QUESTION.fullmatch(text)
        or _CALLER_OWN_NUMBER_QUESTION.fullmatch(text)
        or _CALLER_CONTACT_QUESTION.fullmatch(text)
    )


def is_caller_identity_question(text):
    text = normalize(text or "")
    return bool(
        _DIRECT_CALLER_IDENTITY_QUESTION.fullmatch(text)
        or _ACCOUNT_NAME_QUESTION.fullmatch(text)
        or _asks_account_status(text)
    )


def caller_lookup_guidance(results, caller_number="", *, call_name="", contact_number=""):
    known = results.get(CALLER_KNOWN)
    facts = {}
    if known == "yes":
        status = "شمارهٔ ورودی با یک حساب در جویشگر تطبیق دارد. برای ثبت درخواست خرید، نام و نام خانوادگی را دوباره نپرس."
        facts["account_matched"] = True
        if name := _name(results.get(FIRST_NAME)):
            facts["first_name"] = name
        if name := registered_caller_name(results):
            facts["registered_name"] = name
    elif known == "no":
        status = "برای شمارهٔ ورودی حسابی پیدا نشد. برای ثبت درخواست خرید، طبق سؤال‌های ابزار پیش برو."
        facts["account_matched"] = False
    else:
        status = "نتیجهٔ جست‌وجوی حساب در دسترس نیست. دربارهٔ ثبت بودن شماره یا نام صاحب حساب حدس نزن."

    if number := _caller_number(caller_number):
        facts["caller_number"] = number
    if call_name := _name(call_name):
        facts["name_for_this_call"] = call_name
    if contact_number := _caller_number(contact_number):
        facts["alternate_contact_number_for_this_call"] = contact_number
    extension = results.get(INTERNAL_EXTENSION) or ""
    if re.fullmatch(r"[0-9]{2,6}", extension):
        facts["internal_extension"] = extension
        if label := _name(results.get(INTERNAL_LABEL)):
            facts["internal_label"] = label

    return (
        f"{status} اطلاعات Caller ID همین تماس برای خطاب کردن تماس‌گیرنده و پاسخ به سؤال او دربارهٔ "
        "نام ثبت‌شده، شمارهٔ ورودی، داخلی یا وضعیت حساب در دسترس است. از فیلدهای حاضر استفاده کن، "
        "برای گفتن همین فیلدها تأیید جداگانه نخواه و مقدار غایب را نساز. "
        "برای خطاب کردن از نام اصلاح‌شدهٔ همین مکالمه استفاده کن. نام ثبت‌شده و نام اعلام‌شده در تماس جدا هستند. "
        "شمارهٔ جایگزین برای تماس است. شمارهٔ ورودی مبنای تطبیق حساب است. "
        f"دادهٔ همین تماس: {json.dumps(facts, ensure_ascii=False)}"
    )

def registered_caller_name(results):
    if results.get(CALLER_KNOWN) != "yes":
        return ""
    return _name(results.get(REGISTERED_NAME)) or _name(results.get(FIRST_NAME))


def caller_identity_reply(text, results, caller_number="", *, call_name="", contact_number=""):
    text = normalize(text or "")
    if _CALLER_CONTACT_QUESTION.fullmatch(text):
        if number := _caller_number(contact_number):
            return f"شمارهٔ تماس جایگزین این مکالمه اینه: {_speak_caller_number(number)}."
        return "هنوز شمارهٔ تماس جایگزینی برای این مکالمه ندارم."
    if _CALLER_OWN_NUMBER_QUESTION.fullmatch(text) and (number := _caller_number(caller_number)):
        return f"شماره‌ای که باهاش تماس گرفتید اینه: {_speak_caller_number(number)}."
    asks_name = bool(_ACCOUNT_NAME_QUESTION.fullmatch(text))
    if asks_name and (name := _name(call_name)):
        return f"برای همین تماس، اسم شما رو {name} دارم."
    if asks_name or _asks_account_status(text):
        if results.get(CALLER_KNOWN) == "yes":
            reply = "شماره‌ای که باهاش تماس گرفتید به یک حساب در جویشگر وصله."
            if asks_name:
                name = registered_caller_name(results)
                if name:
                    return f"نام ثبت‌شده برای شمارهٔ این تماس {name} است."
                reply += " نام ثبت‌شده در نتیجهٔ استعلام در دسترس نیست."
            return reply
        if results.get(CALLER_KNOWN) == "no":
            return "با شماره‌ای که تماس گرفتید، حسابی در جویشگر پیدا نکردم."
        return "فعلاً نتیجهٔ استعلام این شماره رو ندارم."
    if not _DIRECT_CALLER_IDENTITY_QUESTION.fullmatch(text):
        return None
    extension = results.get(INTERNAL_EXTENSION)
    label = results.get(INTERNAL_LABEL)
    if extension and label:
        digits = extension.translate(str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹"))
        return f"تماس‌تون از داخلی {digits} اومده که به نام {label} ثبت شده."
    if name := _name(call_name):
        return f"برای همین تماس، اسم شما رو {name} دارم."
    if name := registered_caller_name(results):
        return f"نام ثبت‌شده برای شمارهٔ این تماس {name} است."
    return None


class JooyeshgarCallerLookup(MCPTool):
    @property
    def definition(self):
        return replace(
            super().definition, phase=ToolPhase.PRE_CALL,
            timeout_ms=min(self._behavior.timeout_ms or 4000, 4000),
            output_variables=[CALLER_KNOWN, FIRST_NAME, REGISTERED_NAME, INTERNAL_EXTENSION, INTERNAL_LABEL],
        )

    async def execute(self, context):
        if context.call_direction != "inbound":
            return {}
        extension = str(context.caller_number or "").strip()
        channel = str(getattr(context, "caller_channel_name", "") or "")
        if channel.startswith("PJSIP/company-pbx-") and re.fullmatch(r"[0-9]{2,6}", extension):
            entry = (self._behavior.internal_extensions or {}).get(extension) or {}
            caller_name = str(getattr(context, "caller_name", "") or "").strip()
            expected = entry.get("caller_name") or ""
            label = _name(entry.get("label"))
            if expected and caller_name.casefold() == expected.casefold() and label:
                result = {INTERNAL_EXTENSION: extension, INTERNAL_LABEL: label}
                if greeting_name := _name(entry.get("greeting_name")):
                    result[FIRST_NAME] = greeting_name
                return result
        number = _caller_number(context.caller_number)
        if not number:
            return {}
        response = await super().execute({"caller_number": number}, context)
        if response["status"] != "success":
            return {}
        data = _payload(response["result"])
        known = data.get("known")
        if type(known) is not bool:
            return {}
        result = {CALLER_KNOWN: "yes" if known else "no"}
        if known:
            first = _name(data.get("first_name"))
            last = _name(data.get("last_name"))
            full = _name(data.get("full_name"))
            if first:
                result[FIRST_NAME] = first
                if not full and last and not (" " + normalize(first)).endswith(" " + normalize(last)):
                    full = _name(f"{first} {last}")
            if full and full != first:
                result[REGISTERED_NAME] = full
        return result


class JooyeshgarBuyOffer(MCPTool):
    @staticmethod
    def can_accept_caller(caller_number, is_outbound=False, *, internal_extension=None):
        return bool(not is_outbound and (
            _caller_number(caller_number)
            or (internal_extension and str(caller_number).strip() == internal_extension)
        ))

    @staticmethod
    def is_explicit_start(text):
        return bool(_BUY_START_REQUEST.fullmatch(normalize(text or "")))

    @staticmethod
    def purchase_after_search(text, *, found, offered, explicit_title=False):
        intent = normalize(text or "")
        if not found and offered:
            if intent in _DECLINE or intent in _HARD_CANCEL:
                return "decline"
            if _confirms_registration(intent) or intent in _OPTIONAL_YES or intent in ("آره لطفا", "اره لطفا"):
                return "draft"
        wants_purchase = explicit_title or JooyeshgarBuyOffer.is_explicit_start(text) or _BUY_SITE_HELP.fullmatch(intent) or re.fullmatch(
            r"(?:(?:خب|خیلی خب|آها|آهان|باشه|ممنون) )*(?:من )?"
            r"(?:می ?خوام|می ?خواهم) (?:(?:اینو|این رو|این را|همینو|همین رو|همین را|این محصول رو) )?(?:بخرمش?|خرید کنم)",
            intent,
        )
        if wants_purchase:
            if found:
                return "website"
            return "draft" if offered and (explicit_title or JooyeshgarBuyOffer.is_explicit_start(text)) else "offer"
        return None

    @staticmethod
    def previous_product_for_purchase(history):
        if len(history) >= 2 and history[-1].get("role") == "assistant" and history[-2].get("role") == "user":
            candidate = search_candidate(history[-2].get("content") or "", catalog_aliases=True)
            if candidate and candidate[0] == SUPPLIERS:
                return candidate[1]
        return None

    @staticmethod
    def is_buy_offer_turn(session, text):
        intent = normalize(text or "")
        if not intent or session is None:
            return False
        draft = getattr(session, "jooyeshgar_buy_offer_draft", None)
        if isinstance(draft, dict) and time.monotonic() <= draft.get("expires", 0):
            stage = draft.get("stage", "confirm")
            if intent in _HARD_CANCEL or (stage == "confirm" and intent in _DECLINE):
                return False
            return True
        if _BUY_OFFER_INIT_RE.search(intent) or JooyeshgarBuyOffer.is_explicit_start(text):
            return True
        history = getattr(session, "conversation_history", None) or []
        return bool(
            _confirms_registration(intent)
            and history
            and history[-1].get("role") == "assistant"
            and normalize(history[-1].get("content") or "") == normalize(BUY_OFFER_SUGGESTION)
        )

    @staticmethod
    def matches_pending_confirmation(session, text):
        intent = normalize(text or "")
        draft = session.jooyeshgar_buy_offer_draft
        history = session.conversation_history
        if not (
            isinstance(draft, dict)
            and time.monotonic() <= draft.get("expires", 0)
            and history
            and history[-1].get("role") == "assistant"
            and normalize(history[-1].get("content") or "") == normalize(draft.get("question") or "")
        ):
            return False
        stage = draft.get("stage", "confirm")
        if stage == "collect_contact":
            return bool(intent or re.search(r"\d", text or ""))
        if stage == "confirm":
            return (
                _confirms_registration(intent) or intent in _DECLINE or intent in _HARD_CANCEL
                or intent in _RECONFIRM or bool(_WAIT_BEFORE_REGISTER.fullmatch(intent))
                or bool(_BUY_NAME_CHECK.fullmatch(intent) or _BUY_CITY_REPLY.fullmatch(intent))
            )
        if stage == "optional":
            return (
                intent in _OPTIONAL_SKIP or _confirms_registration(intent) or intent in _HARD_CANCEL
                or bool(_BUY_CITY_REPLY.fullmatch(intent))
            )
        return False

    @staticmethod
    def _readback_name(args, session):
        return args.get("first_name") or session.jooyeshgar_call_name or registered_caller_name(session.pre_call_results)

    @classmethod
    def _readback_question(cls, args, session):
        parts = [f"«{_spoken_fragment(args['title'])}»"]
        if name := cls._readback_name(args, session):
            parts.append(f"به نام «{name}»")
        if args.get("city"):
            parts.append(f"برای شهر {args['city']}")
        if args.get("province"):
            parts.append(f"{'در' if args.get('city') else 'از'} استان {args['province']}")
        if args.get("details"):
            parts.append(f"با توضیح «{_spoken_fragment(args['details'])}»")
        if session.pre_call_results.get(INTERNAL_EXTENSION) and args.get("caller_number"):
            parts.append(f"با شمارهٔ تماس {_speak_caller_number(args['caller_number'])}")
        summary = "، ".join(parts)
        return f"درخواست خرید {summary} رو برای بررسی ثبت کنم، بله یا نه؟"

    @staticmethod
    def _continue_confirmation(draft, question):
        draft["question"] = question
        draft["expires"] = time.monotonic() + 60
        return JooyeshgarBuyOffer._reply(question)

    @staticmethod
    def _optional_question(args, is_unregistered):
        need_province = is_unregistered and "province" not in args and "city" not in args
        need_details = "details" not in args
        if need_province and need_details:
            return "می‌خواید شهر، استان یا توضیحی مثل مدل و تعداد هم به درخواست اضافه کنید؟"
        if need_province:
            return "می‌خواید شهر یا استانتون رو هم به درخواست اضافه کنید؟"
        if not is_unregistered and not (args.get("city") or args.get("province")) and need_details:
            return "می‌خواید شهر یا توضیحی مثل مدل و تعداد هم به درخواست اضافه کنید؟"
        if need_details:
            return "می‌خواید توضیحی مثل مدل یا تعداد هم به درخواست اضافه کنید؟"
        return None

    @staticmethod
    def _optional_followup_prompt(args, is_unregistered):
        need_province = is_unregistered and "province" not in args and "city" not in args
        need_details = "details" not in args
        if need_province and need_details:
            return "بفرمایید شهر یا استان و توضیح مورد نظرتون چیه؟"
        if need_province:
            return "بفرمایید از کدوم شهر یا استان هستید؟"
        if not is_unregistered and not (args.get("city") or args.get("province")):
            return "بفرمایید شهر یا توضیحی که می‌خواید اضافه کنم چیه؟"
        return "بفرمایید چه توضیحی مثل مدل یا تعداد اضافه کنم؟"

    @property
    def definition(self):
        definition = super().definition
        schema = dict(definition.input_schema or {})
        props = {}
        for key, value in (schema.get("properties") or {}).items():
            if key == "caller_number":
                continue
            prop = dict(value) if isinstance(value, dict) else value
            if key == "first_name" and isinstance(prop, dict):
                prop["description"] = (
                    "Caller full name (first and last name together, اسم و فامیل); "
                    "required only when the caller is not registered."
                )
            elif key == "details" and isinstance(prop, dict):
                prop["description"] = (
                    "Optional short description such as model, quantity, or specifications "
                    "if the caller wants to include any."
                )
            elif key == "province" and isinstance(prop, dict):
                prop["description"] = (
                    "Optional province of the caller if mentioned (for unregistered callers)."
                )
            props[key] = prop
        props["city"] = {"type": "string", "description": "Optional city explicitly named by the caller."}
        schema["properties"] = props
        schema.update(required=["title"], additionalProperties=False)
        return replace(definition, input_schema=schema, description=(
            "Prepare a buy request after an unsuccessful product search or when the caller asks to register one. "
            "Supply the exact product title including its model if given, optional details (quantity and specs), city or province if given, "
            "and for unregistered callers their full name (first and last name together) in first_name. "
            "Step 1: if unregistered and full name is missing, the tool asks for full name. "
            "Step 2: the tool asks once about optional fields (province/details); call again with any provided values, "
            "or call again with the existing fields if the caller declines optional fields. "
            "Step 3: the tool reads back all captured fields and asks for final confirmation; call again once after "
            "the caller clearly confirms, or call again with updated fields if the caller corrects any field. "
            "The current call supplies its number automatically."
        ))

    @staticmethod
    def _reply(message, status="success"):
        return {"status": status, "message": message, "spoken_reply": message}

    async def execute(self, parameters, context):
        session = await context.get_session() if hasattr(context, "get_session") else None
        if session is None or session.cleanup_in_progress or session.cleanup_completed:
            return self._reply("ثبت درخواست انجام نشد.", "failed")
        if getattr(session, "is_outbound", False):
            return self._reply("ثبت درخواست خرید برای این تماس در دسترس نیست.", "failed")

        current = normalize(context.user_input or "")
        draft = session.jooyeshgar_buy_offer_draft
        history = session.conversation_history
        is_unregistered = session.pre_call_results.get(CALLER_KNOWN) != "yes"
        active_draft = isinstance(draft, dict) and time.monotonic() <= draft.get("expires", 0)
        draft_stage = draft.get("stage", "confirm") if active_draft else None
        active_prev = dict(draft.get("arguments") or {}) if active_draft else {}
        ext = session.pre_call_results.get(INTERNAL_EXTENSION)
        number = _caller_number(context.caller_number)
        if not number and not self.can_accept_caller(context.caller_number, internal_extension=ext):
            return self._reply("شمارهٔ تماس شما برای سامانه ارسال نشده و بدون شمارهٔ تلفن نمی‌تونم درخواست خرید ثبت کنم.", "failed")
        city_reply = _BUY_CITY_REPLY.fullmatch(current)
        city = _name(parameters.get("city")) or (_name(city_reply["city"]) if city_reply else "")

        if current in _HARD_CANCEL:
            session.jooyeshgar_buy_offer_draft = None
            return self._reply("باشه، درخواست خرید ثبت نمی‌کنم.")

        if not number:
            if draft_stage == "collect_contact":
                if current in _DECLINE:
                    session.jooyeshgar_buy_offer_draft = None
                    return self._reply("باشه، درخواست خرید ثبت نمی‌کنم.")
                raw = context.user_input or ""
                correction = caller_detail_correction(raw) or caller_detail_correction(f"شماره تماس جایگزین {raw}")
                if correction and correction[0] == "contact_number":
                    session.jooyeshgar_call_contact_number = correction[1]
                elif not (correction and correction[0] in ("invalid_number", "profile")):
                    spoken_digits = {**{word: str(i) for i, word in enumerate(_ONES)}, "شیش": "6"}
                    tokens = normalize(raw).translate(_DIGIT_TRANS).split()
                    num_tokens = [t for t in tokens if (t.isascii() and t.isdigit()) or t in spoken_digits]
                    if num_tokens:
                        digits = "".join(spoken_digits.get(t, t) for t in num_tokens)
                        parsed_num = _caller_number(("+" if "+" in raw else "") + digits)
                        if parsed_num:
                            session.jooyeshgar_call_contact_number = parsed_num
                parameters = active_prev
            number = _caller_number(session.jooyeshgar_call_contact_number)
            if not number:
                session.jooyeshgar_buy_offer_draft = {
                    "stage": "collect_contact",
                    "arguments": {k: parameters[k] for k in ("title", "details", "city", "province", "first_name") if k in parameters},
                    "question": _BUY_CONTACT_QUESTION,
                    "expires": time.monotonic() + 60,
                }
                return self._reply(_BUY_CONTACT_QUESTION)
            if draft_stage == "collect_contact":
                session.jooyeshgar_buy_offer_draft = None
                active_draft, draft_stage, active_prev = False, None, {}

        if active_draft and draft_stage == "optional":
            new_details = _field(parameters.get("details"), 240)
            new_province = _clean_province(parameters.get("province"))
            new_title = _field(parameters.get("title"), 160)
            new_first_name = _name(parameters.get("first_name"))
            has_updates = bool(
                (new_details and new_details != active_prev.get("details"))
                or (new_province and new_province != active_prev.get("province"))
                or (city and city != active_prev.get("city"))
                or (new_title and new_title != active_prev.get("title"))
                or (new_first_name and new_first_name != active_prev.get("first_name"))
            )
            if not has_updates:
                if current in _OPTIONAL_SKIP or current in _OPTIONAL_PROCEED or _EXPLICIT_REGISTER.fullmatch(current):
                    question = self._readback_question(active_prev, session)
                    session.jooyeshgar_buy_offer_draft = {
                        "stage": "confirm",
                        "arguments": active_prev,
                        "question": question,
                        "expires": time.monotonic() + 60,
                    }
                    return self._reply(question)
                if current in _OPTIONAL_YES:
                    question = self._optional_followup_prompt(active_prev, is_unregistered)
                    session.jooyeshgar_buy_offer_draft = {
                        "stage": "optional",
                        "arguments": active_prev,
                        "question": question,
                        "expires": time.monotonic() + 60,
                    }
                    return self._reply(question)

        if current in _DECLINE:
            session.jooyeshgar_buy_offer_draft = None
            return self._reply("باشه، درخواست خرید ثبت نمی‌کنم.")

        user_input_recorded = getattr(context, "user_input_recorded", False)
        confirmed = _confirms_registration(current)
        reply_to_assistant = (
            user_input_recorded and len(history) >= 2
            and history[-1].get("role") == "user"
            and normalize(history[-1].get("content") or "") == current
            and history[-2].get("role") == "assistant"
        )
        reply_to_draft = (
            active_draft and draft_stage == "confirm" and reply_to_assistant
            and normalize(history[-2].get("content") or "") == normalize(draft.get("question") or "")
        )
        if reply_to_draft and _BUY_NAME_CHECK.fullmatch(current):
            name = self._readback_name(active_prev, session)
            name_reply = f"به نام «{name}»." if name else "اسم ثبت‌شده برای این شماره در دسترسم نیست."
            return self._continue_confirmation(draft, f"{name_reply} {_BUY_SHORT_CONFIRM}")
        waiting = bool(_WAIT_BEFORE_REGISTER.fullmatch(current))
        if waiting or current in _RECONFIRM:
            if not reply_to_draft:
                return self._reply("باشه، هر وقت آماده بودید بفرمایید.")
            question = (
                "باشه، هر وقت آماده بودید بگید «ثبت کن»."
                if waiting else "درست نشنیدم. برای ثبت همین درخواست بگید «بله، لطفاً ثبتش بکنید»."
            )
            return self._continue_confirmation(draft, question)

        prev_bot_msg = normalize(history[-2].get("content") or "") if len(history) >= 2 else ""
        accepted_suggestion = (
            confirmed and not active_draft and reply_to_assistant
            and (prev_bot_msg == normalize(BUY_OFFER_SUGGESTION) or "درخواست خرید" in prev_bot_msg)
        )
        if confirmed and not accepted_suggestion:
            if not reply_to_draft:
                return self._reply("برای ثبت درخواست، اول بفرمایید چه کالایی می‌خواید.", "failed")
            # Consume consent before the network call. Never retry a write with an unknown outcome.
            session.jooyeshgar_buy_offer_draft = None
            try:
                arguments = dict(draft["arguments"])
                if city := arguments.pop("city", ""):
                    detail = arguments.get("details", "")
                    arguments["details"] = f"{detail}، شهر: {city}" if detail else f"شهر: {city}"
                response = await super().execute(arguments, context)
            except asyncio.CancelledError:
                raise
            except Exception:
                return self._reply("نتونستم نتیجهٔ ثبت درخواست رو تأیید کنم.", "error")
            if response["status"] != "success":
                return self._reply("نتونستم ثبت درخواست خرید رو تأیید کنم.", "error")
            payload = _payload(response["result"])
            if (payload.get("success") is False or payload.get("ok") is False
                    or payload.get("status") in ("error", "failed", "rejected")):
                message = _field(payload.get("message"), 500)
                return self._reply(message or "درخواست خرید ثبت نشد.", "failed")
            message = _field(payload.get("message"), 500)
            if not message:
                observed = response.get("message")
                if isinstance(observed, str) and not observed.lstrip().startswith(("{", "[")):
                    message = _field(observed, 500)
            if not message or message == "I have the result.":
                return self._reply("نتیجهٔ ثبت درخواست از سامانه به من نرسید.", "error")
            return self._reply(message)

        title = _field(parameters.get("title"), 160) or (_field(active_prev.get("title"), 160) if active_draft else "")
        if not title:
            return self._reply("اسم کالایی که می‌خواید رو بفرمایید.", "failed")
        same_product = (title == active_prev.get("title"))
        details = _field(parameters.get("details"), 240)
        if not details and same_product:
            details = _field(active_prev.get("details"), 240)

        args = {"caller_number": number, "title": title}
        if details:
            args["details"] = details
        city = city or (_name(active_prev.get("city")) if same_product else "")
        if city:
            args["city"] = city
        province = _clean_province(parameters.get("province")) or (
            _clean_province(active_prev.get("province")) if same_product else ""
        )
        if province:
            args["province"] = province
        if is_unregistered:
            first_name = (
                _name(parameters.get("first_name"))
                or _name(active_prev.get("first_name"))
                or _name(session.jooyeshgar_call_name)
            )
            if not first_name:
                question = "برای ثبت درخواست خرید، اسم و فامیلتون چیه؟"
                session.jooyeshgar_buy_offer_draft = {
                    "stage": "collect_name",
                    "arguments": args,
                    "question": question,
                    "expires": time.monotonic() + 60,
                }
                return self._reply(question)
            args["first_name"] = first_name

        already_asked_optional = bool(active_draft and same_product and draft_stage in ("optional", "confirm"))
        if not already_asked_optional:
            opt_q = self._optional_question(args, is_unregistered)
            if opt_q:
                session.jooyeshgar_buy_offer_draft = {
                    "stage": "optional",
                    "arguments": args,
                    "question": opt_q,
                    "expires": time.monotonic() + 60,
                }
                return self._reply(opt_q)

        if reply_to_draft and args == active_prev:
            return self._continue_confirmation(draft, _BUY_SHORT_CONFIRM)

        question = self._readback_question(args, session)
        session.jooyeshgar_buy_offer_draft = {
            "stage": "confirm",
            "arguments": args,
            "question": question,
            "expires": time.monotonic() + 60,
        }
        return self._reply(question)
