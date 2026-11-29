"""Scoped Jev routes for Jooyeshgar's read-only phone searches."""
import re
from typing import Any

SUPPLIERS = "mcp_jooyeshgar_search_suppliers"
FAQS = "mcp_jooyeshgar_search_faqs"
ASK = "jooyeshgar_ask"
_MARKS = str.maketrans("يكى", "یکی")
_PRODUCT_END = r"(?:دارید|دارین|دارینش|داری|موجوده|موجود هست|پیدا میشه|پیدا می شه|می خوام|میخوام|می خواهم|میخواهم)"
_SUPPLIER = r"(?:ت[اأ]مین کننده|فروشنده)(?:\s+(?:برای|ی|ای))?"
_BROAD_PRODUCTS = {"محصول", "کالا", "کلسیم", "دستگاه", "قطعه", "مواد صنعتی", "مواد شیمیایی"}
_RESULT_WORDS = {"اولی": 0, "دومی": 1, "سومی": 2, "اول": 0, "دوم": 1, "سوم": 2, "یک": 0, "دو": 1, "سه": 2,
                 "۱": 0, "۲": 1, "۳": 2}
_CLEANUP = re.compile(r"[\u064b-\u065f\u0670]")
_UNSAFE = re.compile(r"(?i)(?:https?://|www\.|[@<>\[\]{}])")

# Exact aliases established for the catalog and observed telephone recognition.
_PRODUCT_ALIASES = {
    "کلرید کلسیم": "کلسیم کلراید",
    "کلراید کلسیم": "کلسیم کلراید",
    "کلسیم کلرید": "کلسیم کلراید",
    "کسیم کد رایت": "کلسیم کلراید",
    "کلسیم کد رایت": "کلسیم کلراید",
    "کاترا که": "کتراک",
    "کاتراک": "کتراک",
}
_AMBIGUOUS_PRODUCTS = {"کلراید", "کلرید", "نیترات", "سولفات"}


def canonical_product(text: str) -> str:
    text = normalize(text)
    if text in _PRODUCT_ALIASES:
        return _PRODUCT_ALIASES[text]
    for alias, canonical in _PRODUCT_ALIASES.items():
        text = re.sub(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", canonical, text)
    return " ".join(text.split())



def normalize(text: str) -> str:
    text = _CLEANUP.sub("", text.translate(_MARKS).replace("\u200c", " ")).lower()
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


def search_candidate(
    transcript: str, *, catalog_aliases: bool = False,
) -> tuple[str, str] | None:
    if not transcript or len(transcript) > 135 or "\n" in transcript or _UNSAFE.search(transcript):
        return None
    text = normalize(transcript)
    if len(text.split()) > 18 or any(c.isdigit() for c in text):
        return None
    if re.search(r"\b(?:و|یا|اما|ولی|قیمت|شماره|ایمیل|موبایل|خداحافظ|تماس|چند|کدوم|کدام)\b", text):
        return None
    text = re.sub(r"^(?:سلام\s+|ببخشید\s+|لطفا\s+|آیا\s+)+|\s+لطفا$", "", text)
    if re.search(r"^(?:چطور|چجوری|چگونه|چه طوری|روش)\b", text) and re.search(
        r"ثبت نام|نام نویسی|ثبت محصول|عضویت|پیگیری سفارش|ثبت سفارش|ایجاد حساب|درج محصول", text
    ):
        return FAQS, transcript.strip()
    text = re.sub(r"^(?:شما|توی جویشگر|در جویشگر)\s+", "", text)
    patterns = (
        rf"^{_SUPPLIER}\s+(?P<product>.+?)(?:\s+رو)?\s+(?:{_PRODUCT_END}|پیدا کن(?:ید)?|معرفی کن(?:ید)?|بهم بگو(?:یید)?)$",
        rf"^(?:به\s+)?دنبال\s+(?:{_SUPPLIER}\s+)?(?P<product>.+?)\s+هستم$",
        rf"^(?P<product>.+?)(?:\s+(?:رو|چی|چیا|چه\s+مدلی|چه\s+نوعی))?\s+{_PRODUCT_END}$",
    )
    for pattern in patterns:
        match = re.fullmatch(pattern, text)
        if not match:
            continue
        product = match["product"].strip()
        if not 1 <= len(product.split()) <= 7 or re.search(
            r"^(?:این|اون|آن|همون|همین|چی|چیزی|یه|یک)(?:\s|$)|\b(?:را|رو|من|دنبال)\b", product
        ):
            return None
        if catalog_aliases:
            product = canonical_product(product)
        if product in _BROAD_PRODUCTS or (catalog_aliases and product in _AMBIGUOUS_PRODUCTS):
            return "clarify_product", product
        return SUPPLIERS, product
    return None



def ask_candidate(transcript: str) -> str | None:
    if not transcript or len(transcript) > 140 or "\n" in transcript or _UNSAFE.search(transcript):
        return None
    text = normalize(transcript)
    if not text or len(text.split()) > 18 or any(c.isdigit() for c in text):
        return None
    if re.search(r"\b(?:خداحافظ|خدانگهدار|شماره|موبایل|ایمیل|تلفن)\b", text):
        return None
    if re.search(
        r"درخواست خرید|آگهی خرید|پیشنهاد خرید|عضویت|ثبت نام|نام نویسی|ثبت محصول|درج محصول|حساب کاربری|تایید هویت|احراز هویت|هزینه اشتراک|تعرفه|فروش در جویشگر|فروش توی جویشگر",
        text,
    ):
        return transcript.strip()
    return None

def result_answer(
    tool: str, query: str, result: dict[str, Any], *, direct_sellers: bool = False
) -> tuple[str, tuple[str, ...]] | None:
    if result.get("status") != "success":
        return None
    payload = result.get("result")
    body = payload.get("structuredContent") if isinstance(payload, dict) and not payload.get("isError") else None
    if not isinstance(body, dict):
        return None
    if tool == FAQS:
        faqs = body.get("faqs")
        for item in faqs if isinstance(faqs, list) else ():
            if not isinstance(item, dict):
                continue
            question, answer = item.get("question"), item.get("answer")
            if (
                isinstance(question, str) and normalize(question) == normalize(query)
                and isinstance(answer, str) and 8 <= len(answer.strip()) <= 200
                and not _UNSAFE.search(answer)
            ):
                return " ".join(answer.split()), ()
        return None
    if tool != SUPPLIERS or normalize(str(body.get("query", ""))) != normalize(query):
        return None
    results = body.get("results")
    if not isinstance(results, list):
        return None
    if not results:
        return "توی نتایج جست‌وجو فروشنده‌ای پیدا نکردم. اگه اسم دیگه‌ای برای محصول هست، بفرمایید.", ()

    def product_tokens(text: str) -> set[str]:
        text = normalize(text)
        for alias, canonical in _PRODUCT_ALIASES.items():
            text = re.sub(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", canonical, text)
        return set(text.split())

    query_terms = product_tokens(query)
    sellers: list[str] = []
    for item in results:
        if not isinstance(item, dict):
            continue
        title, seller = item.get("title"), item.get("seller")
        if not isinstance(title, str) or not isinstance(seller, str):
            continue
        seller = " ".join(seller.split())
        if 2 <= len(seller) <= 65 and not _UNSAFE.search(seller) and query_terms <= product_tokens(title):
            if seller not in sellers:
                sellers.append(seller)
    if not sellers:
        return None
    if direct_sellers:
        if len(sellers) == 1:
            return f"بله، الان اسم دقیقشو بهتون می‌گم.\n{sellers[0]}.", tuple(sellers)
        if len(sellers) <= 3:
            return f"بله، الان اسمای دقیقشونو بهتون می‌گم.\n{' و '.join(sellers)}.", tuple(sellers)
        rest = len(sellers) - 3
        return (
            f"بله، الان اسمای دقیقشونو بهتون می‌گم.\n{'، '.join(sellers[:3])}. {rest} فروشنده دیگه هم هست، بقیه‌شون رو هم بگم؟",
            tuple(sellers),
        )
    if len(sellers) == 1:
        return "برای این محصول یه فروشنده پیدا کردم. می‌خواید اسمش رو بگم؟", tuple(sellers)
    numbers = {2: "دو", 3: "سه", 4: "چهار", 5: "پنج"}
    count = numbers.get(len(sellers), "چند")
    return f"برای این محصول {count} فروشنده پیدا کردم. می‌خواید اسمشون رو بگم؟", tuple(sellers)


def followup_reply(transcript: str, sellers: tuple[str, ...], last_answer: str) -> str:
    text = normalize(transcript)
    if re.fullmatch(r"(?:لطفا )?(?:دوباره بگو|تکرار کن|دوباره بگید|یه بار دیگه بگید|تکرار کنید)", text):
        return last_answer
    if len(sellers) > 3 and (
        re.fullmatch(r"(?:لطفا )?(?:بقیه|بقیه شون|ادامه|ادامه شو)(?: رو)?(?: بگو| بگید| بفرمایید)?", text)
        or (
            "بقیه شون رو هم بگم" in normalize(last_answer)
            and re.fullmatch(r"(?:بله|آره|اره|آری|بفرمایید|بگو|بگید)(?: لطفا)?", text)
        )
    ):
        return f"بقیه فروشنده‌ها اینا هستن: {' و '.join(sellers[3:])}."
    if sellers and "می خواید اسمش" in normalize(last_answer) and re.fullmatch(
        r"(?:بله|آره|اره|آری|بفرمایید|بگو|بگید|اسمشون رو بگو)(?: لطفا)?", text
    ):
        return f"اسم فروشنده{'‌ها' if len(sellers) > 1 else ''} اینه: {' و '.join(sellers)}."
    match = re.fullmatch(r"(?:لطفا )?(?:گزینه |فروشنده )?([^ ]+)(?: رو)?(?: بگو| بگید| بفرمایید)?", text)
    index = _RESULT_WORDS.get(match[1]) if match else None
    if index is not None and index < len(sellers):
        return f"اسم این فروشنده {sellers[index]} هست."
    return ""
