"""Scoped Jev routes for Jooyeshgar's phone calls."""
import re
from typing import Any

SUPPLIERS = "mcp_jooyeshgar_search_suppliers"
FAQS = "mcp_jooyeshgar_search_faqs"
ASK = "jooyeshgar_ask"
_MARKS = str.maketrans("يكى", "یکی")
_PRODUCT_END = r"(?:موجود\s+(?:دارید|دارین|داری|هست|هستش|دارینش)|داریدش|دارید|دارین|دارینش|داری|موجوده|موجود هست|هستش|پیدا میشه|پیدا می شه|می خوام|میخوام|می خواهم|میخواهم|می خواستم|میخواستم|لازم دارم|نیاز دارم|احتیاج دارم)"
_SUPPLIER = r"(?:ت[اأ]مین کننده|فروشنده)(?:\s+(?:برای|ی|ای))?"
_BROAD_PRODUCTS = {"محصول", "کالا", "کلسیم", "دستگاه", "قطعه", "مواد صنعتی", "مواد شیمیایی"}
_NON_PRODUCT_NOUNS = frozenset({
    "اطلاعات", "اطلاعاتی", "خبر", "خبری", "سوال", "سوالی",
    "پیشنهاد", "پیشنهادی", "توضیح", "توضیحی", "توضیحات",
    "آدرس", "آدرسی", "کمک", "کمکی", "وقت", "وقتی", "تخفیف", "تخفیفی",
})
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
    "کاترا ک": "کتراک",
    "کاتراک": "کتراک",
    "کات راک": "کتراک",
    "کت راک": "کتراک",
    "قفلشو": "قفل شو",
    "اوسیلوسکوپ": "اسیلوسکوپ",
    "اسیلسکوپ": "اسیلوسکوپ",
}
_BILINGUAL_TECH_ALIASES = {
    "ال ای دی": "led",
    "الیدی": "led",
    "پی وی سی": "pvc",
    "اس ام دی": "smd",
    "یو پی اس": "ups",
    "سی ان سی": "cnc",
    "اچ دی پی ای": "hdpe",
    "پی ال سی": "plc",
    "یو وی": "uv",
    "دی سی": "dc",
    "ای سی": "ac",
    "فنیرسی": "fnirsi",
    "فینیرسی": "fnirsi",
    "اسیلوسکوپ": "oscilloscope",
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


_TRANSFER_LEAD = r"(?:(?:سلام|درود|خب|خیلی خب|ببخشید|لطفا|لطفاً|میشه|می شه|می تونید|میتونید|امکانش هست) )*"
_TRANSFER_OBJECT = r"(?:(?:منو|من رو|من را|ما رو|ما را|تماسمو|تماس رو|تماس را) )?"
_TRANSFER_VERB = r"(?:وصلم|وصلمون|وصل) (?:کن|کنید|کنین|بکنید|بکنین)"
_TRANSFER_TITLE = r"(?:(?:آقای|اقای|آقا|اقا|خانم|جناب) )?"
_TRANSFER_REQUESTS = tuple(re.compile(pattern) for pattern in (
    rf"{_TRANSFER_LEAD}{_TRANSFER_OBJECT}{_TRANSFER_VERB} (?:به |با )?{_TRANSFER_TITLE}(?P<destination>.+?)(?: لطفا)?",
    rf"{_TRANSFER_LEAD}{_TRANSFER_OBJECT}(?:به|با) {_TRANSFER_TITLE}(?P<destination>.+?) {_TRANSFER_OBJECT}{_TRANSFER_VERB}(?: لطفا)?",
))
_TRANSFER_CONVERSATION_REQUEST = re.compile(
    rf"{_TRANSFER_LEAD}(?:(?:می تونم|میتونم) )?با {_TRANSFER_TITLE}(?P<destination>.+?) "
    r"(?:صحبت|حرف) (?:کنم|بزنم)(?: لطفا)?"
)


def transfer_candidate(
    transcript: str, aliases: dict, destinations: dict, *, allow_conversation_request: bool = False,
) -> str | None:
    """Match an explicit transfer to exactly one authorized destination."""
    if not transcript or len(transcript) > 140 or "\n" in transcript or _UNSAFE.search(transcript):
        return None
    text = normalize(transcript)
    choices = set()
    requests = _TRANSFER_REQUESTS
    if allow_conversation_request:
        requests += (_TRANSFER_CONVERSATION_REQUEST,)
    for request in requests:
        match = request.fullmatch(text)
        if not match:
            continue
        target = match["destination"]
        for key, names in aliases.items():
            entry = destinations.get(key)
            if not isinstance(entry, dict) or entry.get("require_opt_in") or entry.get("require_caller_opt_in"):
                continue
            if isinstance(names, list) and any(isinstance(name, str) and normalize(name) == target for name in names):
                choices.add(key)
    return choices.pop() if len(choices) == 1 else None


def search_candidate(
    transcript: str, *, catalog_aliases: bool = False,
) -> tuple[str, str] | None:
    if not transcript or len(transcript) > 135 or "\n" in transcript or _UNSAFE.search(transcript):
        return None
    text = normalize(transcript)
    text = re.sub(r"(?:\s+(?:آیا|یا\s+نه))+$", "", text)
    if len(text.split()) > 18 or re.search(r"[0-9۰-۹٠-٩]{3,}", text):
        return None
    if re.search(r"\b(?:و|یا|اما|ولی|قیمت(?:ش)?|شماره|ایمیل|موبایل|خداحافظ|تماس|چند|کدوم|کدام)\b", text):
        return None
    text = re.sub(
        r"^(?:(?:سلام|ببخشید|لطفا|آیا|آهان|اها|خیلی\s+هم\s+عالی|عالی|ممنون|مرسی|منم\s+خوبم|من\s+هم\s+خوبم|من\s+خوبم|باشه|خب|خیلی\s+(?:خب|خوب)|ببینم|می\s+خواستم\s+ببینم|می\s+خواستم\s+بپرسم|نه\s+ببین|ببینید|ببین|عرضم\s+به\s+حضورتون|حقیقتش|راستش|من)\s+)+|\s+لطفا$",
        "",
        text,
    )
    text = re.sub(
        r"^(?:(?:محصولات|کالاهای|اجناس)\s+(?:مرتبط\s+با|در\s+مورد|راجع\s+به)|(?:مرتبط\s+با|در\s+مورد|راجع\s+به))\s+",
        "",
        text,
    )
    text = re.sub(r"^(?:اسم(?:ش)?\s+)?(?:محصول|کالا|جنس)\s+", "", text)
    if re.search(r"^(?:چطور|چجوری|چگونه|چه طوری|روش)\b", text) and re.search(
        r"ثبت نام|نام نویسی|ثبت محصول|محصول ثبت کنم|عضویت|پیگیری سفارش|ثبت سفارش|ایجاد حساب|حساب کاربری بسازم|درج محصول|خرید کنم|سفارش بدم|آگهی بذارم|آگهی بزارم", text
    ):
        return FAQS, transcript.strip()
    text = re.sub(r"^(?:شما|توی جویشگر|در جویشگر|تو جویشگر|توی سایت|تو سایت|اینجا)\s+", "", text)
    if "در جویشگر" not in text and "توی جویشگر" not in text:
        text = re.sub(r"^(?:فروش|تولید|واردات|پخش)\s+", "", text)
    patterns = (
        rf"^{_SUPPLIER}\s+(?P<product>.+?)(?:\s+رو)?\s+(?:{_PRODUCT_END}|پیدا کن(?:ید)?|معرفی کن(?:ید)?|بهم بگو(?:یید)?|کیه|کیست|کی هست)$",
        rf"^(?:به\s+)?دنبال\s+(?:{_SUPPLIER}\s+)?(?P<product>.+?)\s+(?:هستم|می\s*گردم|میگردم)$",
        rf"^(?P<product>.+?)(?:\s+(?:رو|چی|چیا|چه\s+مدلی|چه\s+نوعی|هم))?\s+{_PRODUCT_END}(?:\s+(?:شما|الان))?$",
        r"^(?P<product>.+?)\s+(?:چی|چطور)$",
        r"^(?P<product>.+?)(?:\s+رو)?\s+کی\s+(?:می\s*فروشه|داره)$",
        r"^کی\s+(?P<product>.+?)(?:\s+رو)?\s+(?:می\s*فروشه|داره)$",
        r"^(?:نه\s+)*(?:ببخشید\s+)?منظورم\s+(?P<product>.+?)(?:\s+(?:بود|هست|است))?$",
    )
    for idx_pat, pattern in enumerate(patterns):
        match = re.fullmatch(pattern, text)
        if not match:
            continue
        product = match["product"].strip()
        min_words = 2 if idx_pat == 3 else 1
        if not min_words <= len(product.split()) <= 7 or re.search(
            r"^(?:این|اون|آن|همون|همین|چی|چیزی|یه|یک|نبود|نیست|شما|ممنون|نه)(?:\s|$)|\b(?:را|رو|من|دنبال)\b", product
        ):
            return None
        if catalog_aliases:
            product = canonical_product(product)
        if product in _NON_PRODUCT_NOUNS:
            return None
        if product in _BROAD_PRODUCTS or (catalog_aliases and product in _AMBIGUOUS_PRODUCTS):
            return "clarify_product", product
        return SUPPLIERS, product
    return None



def can_acknowledge_slow_question(transcript: str) -> bool:
    """Reserve generic waiting audio for substantive questions."""
    text = normalize(transcript)
    if len(text.split()) < 2 or re.search(
        r"\b(?:وصل|وصلم|وصلمون|منتقل|انتقال|خداحافظ|خدافظ|خدانگهدار|بدرود|ثبت)\b", text,
    ):
        return False
    if re.fullmatch(r"(?:(?:سلام|خب|ببخشید) )?(?:چطوری(?:د|ن)?|خوبی(?:د|ن)?|هستی(?:د|ن)?|الو)", text):
        return False
    return transcript.rstrip().endswith(("؟", "?")) or bool(re.search(
        r"\b(?:چی|چیه|چنده|چند|کدوم|کدام|چطور|چجوری|چگونه|کجا|کیه|می تونی(?:د|ن)?)\b", text,
    ))


def can_acknowledge_search(transcript: str, tools: set[str], *, catalog_aliases: bool) -> bool:
    """Preview a search cue only when the caller can use the matching lookup."""
    candidate = search_candidate(transcript, catalog_aliases=catalog_aliases)
    return bool(candidate and candidate[0] in (SUPPLIERS, FAQS) and candidate[0] in tools)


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

def _product_tokens(text: str) -> set[str]:
    text = normalize(text)
    for alias, canonical in _PRODUCT_ALIASES.items():
        text = re.sub(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", canonical, text)
    for alias, canonical in _BILINGUAL_TECH_ALIASES.items():
        text = re.sub(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", canonical, text)
    return set(text.split())


def _clean_optional_text(value: Any, *, max_len: int = 80) -> str:
    if value is None or isinstance(value, bool):
        return ""
    text = " ".join(str(value).split())
    if not text or len(text) > max_len or _UNSAFE.search(text):
        return ""
    return text


def extract_supplier_records(query: str, result: dict[str, Any]) -> tuple[dict[str, Any], ...]:
    if not isinstance(result, dict) or result.get("status") != "success":
        return ()
    payload = result.get("result")
    body = payload.get("structuredContent") if isinstance(payload, dict) and not payload.get("isError") else None
    if not isinstance(body, dict) or normalize(str(body.get("query", ""))) != normalize(query):
        return ()
    results = body.get("results")
    if not isinstance(results, list):
        return ()

    query_terms = _product_tokens(query)
    if not query_terms:
        return ()
    records: list[dict[str, Any]] = []
    seen_sellers: set[str] = set()
    for item in results:
        if not isinstance(item, dict):
            continue
        title, seller = item.get("title"), item.get("seller")
        if not isinstance(title, str) or not isinstance(seller, str):
            continue
        seller = " ".join(seller.split())
        if not (2 <= len(seller) <= 65) or _UNSAFE.search(seller) or not (query_terms <= _product_tokens(title)):
            continue
        if seller in seen_sellers:
            continue
        seen_sellers.add(seller)
        rec: dict[str, Any] = {
            "seller": seller,
            "title": " ".join(title.split()),
        }
        for target_key, source_keys in (
            ("price", ("price", "price_text", "unit_price")),
            ("city", ("city", "province", "location")),
            ("phone", ("phone", "phone_number", "tel", "mobile")),
            ("min_order", ("min_order", "moq")),
        ):
            for source_key in source_keys:
                cleaned = _clean_optional_text(item.get(source_key))
                if cleaned:
                    rec[target_key] = cleaned
                    break
        if "ready_to_ship" in item:
            rec["ready_to_ship"] = bool(item["ready_to_ship"])
        records.append(rec)
    return tuple(records)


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
    records = extract_supplier_records(query, result)
    sellers = [rec["seller"] for rec in records]
    if not sellers:
        return "توی نتایج جست‌وجو فروشنده‌ای پیدا نکردم. اگه اسم دیگه‌ای برای محصول هست، بفرمایید.", ()
    if direct_sellers:
        if len(sellers) == 1:
            return f"{sellers[0]} این محصول رو آگهی کرده.", tuple(sellers)
        first_names = " و ".join(sellers[:3])
        listing = f"{first_names} این محصول رو آگهی کردن."
        if len(sellers) > 3:
            listing += f"\n{len(sellers) - 3} فروشنده دیگه هم هست، بقیه‌شون رو هم بگم؟"
        return listing, tuple(sellers)
    if len(sellers) == 1:
        return "برای این محصول یه فروشنده پیدا کردم. می‌خواید اسمش رو بگم؟", tuple(sellers)
    numbers = {2: "دو", 3: "سه", 4: "چهار", 5: "پنج"}
    count = numbers.get(len(sellers), "چند")
    return f"برای این محصول {count} فروشنده پیدا کردم. می‌خواید اسمشون رو بگم؟", tuple(sellers)


def followup_reply(
    transcript: str,
    sellers: tuple[str, ...],
    last_answer: str,
    *,
    records: tuple[dict[str, Any], ...] = (),
) -> str:
    text = normalize(transcript)
    effective_sellers = sellers or tuple(
        r["seller"] for r in records if isinstance(r, dict) and isinstance(r.get("seller"), str)
    )
    if re.fullmatch(r"(?:لطفا )?(?:دوباره بگو|تکرار کن|دوباره بگید|یه بار دیگه بگید|تکرار کنید)", text):
        return last_answer
    confirms_offer = "?" not in transcript and "؟" not in transcript and bool(re.fullmatch(
        r"(?:(?:بله|آره|اره|آری)(?: بفرمایید| بگو| بگید)?|بفرمایید|بگو|بگید)(?: لطفا)?",
        text,
    ))
    if len(effective_sellers) > 3 and (
        re.fullmatch(r"(?:لطفا )?(?:بقیه|بقیه شون|ادامه|ادامه شو)(?: رو)?(?: بگو| بگید| بفرمایید)?", text)
        or (
            "بقیه شون رو هم بگم" in normalize(last_answer)
            and confirms_offer
        )
    ):
        return f"بقیه فروشنده‌ها اینا هستن: {' و '.join(effective_sellers[3:])}."
    if effective_sellers and "می خواید اسمش" in normalize(last_answer) and (
        confirms_offer or re.fullmatch(r"اسمشون رو بگو(?: لطفا)?", text)
    ):
        return f"اسم فروشنده{'‌ها' if len(effective_sellers) > 1 else ''} اینه: {' و '.join(effective_sellers)}."
    match = re.fullmatch(r"(?:لطفا )?(?:گزینه |فروشنده )?([^ ]+)(?: رو)?(?: بگو| بگید| بفرمایید)?", text)
    index = _RESULT_WORDS.get(match[1]) if match else None
    if index is not None and index < len(effective_sellers):
        return f"اسم این فروشنده {effective_sellers[index]} هست."

    if records:
        ordinal = r"(?:گزینه |فروشنده )?(?:اولی|دومی|سومی|اول|دوم|سوم|یک|دو|سه|۱|۲|۳)"
        field = r"(?:شماره(?: تماس| تلفن)?|شمارش|شمارشه|تلفن(?:ش|ه)?|قیمت(?:ش|ه)?|کدوم شهر(?:ه)?|کدام شهر(?:ه)?|شهر(?:ش|ه)?|کجا(?:ست)?)"
        request = r"(?: رو| را)?(?: چنده| چقدره| چیه| هست| است| بگو| بگید| بفرمایید)?"
        polite = r"(?:لطفا )?"
        end = r"(?: لطفا)?"
        match = re.fullmatch(rf"{polite}(?P<field>{field})(?: (?P<which>{ordinal}))?{request}{end}", text)
        if match is None:
            match = re.fullmatch(rf"{polite}(?P<which>{ordinal}) (?P<field>{field}){request}{end}", text)
        if match:
            which = match["which"]
            index = _RESULT_WORDS.get(which.split()[-1]) if which else (0 if len(records) == 1 else None)
            if index is not None and index < len(records):
                rec = records[index]
                detail = match["field"]
                if detail.startswith(("شم", "تلفن")) and rec.get("phone"):
                    return f"شماره تماس {rec['seller']} اینه: {rec['phone']}."
                if detail.startswith("قیمت") and rec.get("price"):
                    return f"قیمت ثبت‌شده برای {rec['seller']} {rec['price']} هست."
                if rec.get("city") and not detail.startswith(("شم", "تلفن", "قیمت")):
                    return f"{rec['seller']} در {rec['city']} هست."
    return ""
