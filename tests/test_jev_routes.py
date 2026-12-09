import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest
from src.pipelines.jev_routes import ASK, FAQS, SUPPLIERS, ask_candidate, can_acknowledge_slow_question, followup_reply, result_answer, search_candidate
from src.config import AppConfig, OpenAIProviderConfig
from src.pipelines.openai import OpenAILLMAdapter


@pytest.fixture
def app_config():
    return AppConfig(
        default_provider="openai",
        providers={"openai": {"api_key": "test-key"}},
        asterisk={"host": "127.0.0.1", "username": "ari", "password": "test"},
        llm={"initial_greeting": "سلام", "prompt": "به فارسی جواب بده."},
        audio_transport="audiosocket",
        downstream_mode="stream",
    )


def test_product_phrase_and_faq_are_extracted_conservatively():
    assert search_candidate("کلسیم کلراید دارید؟") == (SUPPLIERS, "کلسیم کلراید")
    assert search_candidate("فروشندهٔ دستگاه جوش می‌خوام") == (SUPPLIERS, "دستگاه جوش")
    assert search_candidate("ببخشید فیلتر هوا رو می‌خوام.") == (SUPPLIERS, "فیلتر هوا")
    assert search_candidate("چراغ دکل سولار داری؟") == (SUPPLIERS, "چراغ دکل سولار")
    assert search_candidate("پمپ آب پیدا میشه؟") == (SUPPLIERS, "پمپ آب")
    assert search_candidate("ساعت کاریتون چطور هست؟") is None
    assert search_candidate("ال ای دی چی دارید", catalog_aliases=True) == (SUPPLIERS, "ال ای دی")
    assert search_candidate("آیا کاترا که ماده تخریب دارین", catalog_aliases=True) == (SUPPLIERS, "کتراک ماده تخریب")
    assert OpenAILLMAdapter._is_jev_faq_candidate("سلام") is True
    assert search_candidate("کلسیم دارید؟") == ("clarify_product", "کلسیم")
    assert search_candidate("چطور در جویشگر ثبت‌نام کنم؟")[0] == FAQS
    assert search_candidate("کلسیم کلراید دارید و ارسالش چقدره؟") is None
    assert search_candidate("شماره فروشندهٔ 09123456789 رو بگو") is None
    assert search_candidate("همون رو دارید؟") is None


def test_matching_sellers_only_and_followup_use_actual_ranked_results():
    query = "کلسیم کلراید"
    body = {"query":query, "results": [
        {"title":"کلرید کلسیم ۹۶ درصد","seller":"فروشنده الف","ready_to_ship":True},
        {"title":"فسفات کلسیم","seller":"بی ربط"},
        {"title":"کلسیم کلراید گرانول","seller":"فروشنده ب"},
    ]}
    result={"status":"success","result":{"structuredContent":body,"isError":False}}
    text,sellers=result_answer(SUPPLIERS,query,result)
    assert sellers == ("فروشنده الف","فروشنده ب")
    assert "دو فروشنده" in text and "موجود" not in text
    assert "فروشنده ب" in followup_reply("دومی رو بگو",sellers,text)
    assert all(s in followup_reply("بله",sellers,text) for s in sellers)
    assert followup_reply("دوباره بگید",sellers,text)==text
    assert followup_reply("سومی رو بگو",sellers,text)==""
    assert result_answer(SUPPLIERS,"متفاوت",result) is None
    body["results"]=[{"title":"فسفات کلسیم","seller":"فروشنده الف"}]
    unmatched_text, unmatched_sellers = result_answer(SUPPLIERS, query, result)
    assert "پیدا نکردم" in unmatched_text
    assert "فروشنده الف" not in unmatched_text
    assert unmatched_sellers == ()
    body["results"]=[]
    assert "پیدا نکردم" in result_answer(SUPPLIERS,query,result)[0]
    result["result"]["isError"]=True
    assert result_answer(SUPPLIERS,query,result) is None


def test_faq_template_needs_an_exact_question_and_plain_answer():
    query="چطور ثبت نام کنم؟"
    data={"status":"success","result":{"structuredContent":{"faqs":[
        {"question":"چطور سفارش ثبت کنم؟","answer":"این پاسخ برای سؤال دیگری است."}
    ]}}}
    assert result_answer(FAQS,query,data) is None
    data["result"]["structuredContent"]["faqs"].append({
        "question":"چطور ثبت‌نام کنم؟","answer":"از گزینه ثبت‌نام در صفحه اصلی استفاده کنید.",
    })
    assert result_answer(FAQS,query,data) == ("از گزینه ثبت‌نام در صفحه اصلی استفاده کنید.",())


def test_jev_search_carries_one_authorized_native_tool_call(app_config):
    async def check():
        adapter=OpenAILLMAdapter("openai_llm", app_config, OpenAIProviderConfig(api_key="test-key"),
            {"jev_fast_faq":{"search":True,"replies":{}}})
        async def normal(*_):
            await asyncio.sleep(.030)
            yield "مسیر عادی"
        async def jev(transcript,key,replies,candidate):
            assert candidate==(SUPPLIERS,"کلسیم کلراید")
            return {"id":"call_test","name":SUPPLIERS,"parameters":{"query":candidate[1]},"origin":"jev_quick_search"}
        adapter._generate_regular_stream=normal
        adapter._choose_jev_faq=jev
        adapter._in_call_tool_schemas=lambda *_: [{"function": {"name":SUPPLIERS,"parameters":{
            "properties":{"query":{"type":"string"}},"required":["query"]}}}]
        assert [token async for token in adapter.generate_stream("test","کلسیم کلراید دارید؟",{}, {})] == []
        assert [tool["name"] for tool in adapter._pending_tool_calls_by_call["test"]] == [SUPPLIERS]
        adapter._in_call_tool_schemas=lambda *_: []
        assert [token async for token in adapter.generate_stream("denied","کلسیم کلراید دارید؟",{}, {})] == ["مسیر عادی"]
        assert "denied" not in adapter._pending_tool_calls_by_call
        assert [token async for token in adapter.generate_stream("broad","کلسیم دارید؟",{}, {})] == [
            "اسم کامل یا نوع محصول رو می‌فرمایید؟",
        ]
        assert adapter._pending_tool_calls_by_call["broad"] == []
    asyncio.run(check())


def test_ask_candidate_and_jev_farewell_and_contact_routes(app_config):
    assert ask_candidate("شرایط عضویت در جویشگر چیه؟") == "شرایط عضویت در جویشگر چیه؟"
    assert ask_candidate("خداحافظ") is None
    assert OpenAILLMAdapter._is_jev_faq_candidate("شماره تماس جویشگر چنده؟") is True
    assert OpenAILLMAdapter._is_jev_faq_candidate("شماره فروشنده رو بده") is False
    assert OpenAILLMAdapter._is_jev_farewell_candidate("دستتون درد نکنه، مزاحم نمیشم") is True
    assert OpenAILLMAdapter._is_jev_farewell_candidate("خداحافظ؟") is False

    async def check():
        adapter = OpenAILLMAdapter(
            "openai_llm",
            app_config,
            OpenAIProviderConfig(api_key="test-key"),
            {"jev_fast_faq": {"search": True, "ask": True, "farewell": True, "replies": {
                "contact_info": {"text": "شماره تماس 03132121091"}
            }}},
        )

        async def normal(*_):
            await asyncio.sleep(0.030)
            yield "مسیر عادی"

        async def jev(transcript, key, replies, candidate):
            if candidate == (ASK, "شرایط عضویت در جویشگر چیه؟"):
                return {"id": "call_ask", "name": ASK, "parameters": {"question": candidate[1]}, "origin": "jev_quick_search"}
            if candidate == ("farewell", ""):
                return {"id": "call_bye", "name": "hangup_call", "parameters": {}, "origin": "jev_quick_farewell"}
            if candidate is None and "شماره تماس" in transcript:
                return replies["contact_info"]["text"]
            return ""

        adapter._generate_regular_stream = normal
        adapter._choose_jev_faq = jev
        adapter._in_call_tool_schemas = lambda *_: [
            {"function": {"name": ASK, "parameters": {"properties": {"question": {"type": "string"}}, "required": ["question"]}}},
            {"function": {"name": "hangup_call", "parameters": {"properties": {}, "required": []}}},
        ]

        assert [t async for t in adapter.generate_stream("ask1", "شرایط عضویت در جویشگر چیه؟", {}, {})] == []
        assert [t["name"] for t in adapter._pending_tool_calls_by_call["ask1"]] == [ASK]

        assert [t async for t in adapter.generate_stream("bye1", "دستتون درد نکنه، مزاحم نمیشم", {}, {})] == []
        assert [t["name"] for t in adapter._pending_tool_calls_by_call["bye1"]] == ["hangup_call"]
        assert adapter._pending_tool_calls_by_call["bye1"][0]["origin"] == "jev_quick_farewell"

        assert [t async for t in adapter.generate_stream("faq1", "شماره تماس جویشگر چنده؟", {}, {})] == ["شماره تماس 03132121091"]

    asyncio.run(check())


def test_direct_sellers_name_listings_and_offer_remaining_results():
    query = "کلسیم کلراید"
    body = {
        "query": query,
        "results": [
            {"title": "کلسیم کلراید 1", "seller": "فروشنده یک"},
            {"title": "کلسیم کلراید 2", "seller": "فروشنده دو"},
            {"title": "کلسیم کلراید 3", "seller": "فروشنده سه"},
            {"title": "کلسیم کلراید 4", "seller": "فروشنده چهار"},
        ],
    }
    res = {"status": "success", "result": {"structuredContent": body, "isError": False}}
    text, sellers = result_answer(SUPPLIERS, query, res, direct_sellers=True)
    lines = text.splitlines()
    assert lines[0] == "فروشنده یک و فروشنده دو و فروشنده سه این محصول رو آگهی کردن."
    assert "فروشنده چهار" not in lines[0]
    assert "بقیه‌شون رو هم بگم؟" in lines[1]
    assert sellers == ("فروشنده یک", "فروشنده دو", "فروشنده سه", "فروشنده چهار")
    assert "فروشنده چهار" in followup_reply("بقیه رو بگو", sellers, text.replace("\n", " "))

    body_one = {"query": query, "results": [{"title": "کلسیم کلراید 1", "seller": "فروشنده تک"}]}
    text_one, sellers_one = result_answer(
        SUPPLIERS, query, {"status": "success", "result": {"structuredContent": body_one, "isError": False}}, direct_sellers=True
    )
    assert text_one == "فروشنده تک این محصول رو آگهی کرده."
    assert sellers_one == ("فروشنده تک",)


def test_sota_bilingual_and_colloquial_product_routes():
    assert search_candidate("سلام اسمش محصول کلسیم کلراید دارین", catalog_aliases=True) == (
        SUPPLIERS,
        "کلسیم کلراید",
    )
    assert search_candidate("آهان خیلی هم عالی چاپ لیوان تبلیغاتی چی", catalog_aliases=True) == (
        SUPPLIERS,
        "چاپ لیوان تبلیغاتی",
    )
    assert search_candidate("قیمت چی", catalog_aliases=True) is None
    assert OpenAILLMAdapter._is_jev_faq_candidate("سلام سلام") is True

    body = {
        "query": "منبع نور سرد ال ای دی",
        "results": [
            {"title": "منبع نور سرد LED برای جراحی لاپاروسکوپی", "seller": "مبین صنعت توحید"},
            {"title": "پروژکتور ال ای دی led", "seller": "صنایع روشنایی شهاب لایت"},
        ],
    }
    res = {"status": "success", "result": {"structuredContent": body, "isError": False}}
    ans, sellers = result_answer(SUPPLIERS, "منبع نور سرد ال ای دی", res, direct_sellers=True)
    assert sellers == ("مبین صنعت توحید",)
    assert "مبین صنعت توحید" in ans


def test_mcp_cache_dedup_and_prefetch_allowlist():
    import asyncio
    from src.config import MCPConfig
    from src.mcp.manager import MCPClientManager

    calls = []

    class FakeClient:
        server_id = "jooyeshgar"

        async def call_tool(self, *, name: str, arguments: dict, timeout_ms=None):
            calls.append((name, dict(arguments)))
            await asyncio.sleep(0.03)
            return {"content": [{"type": "text", "text": name}], "isError": False}

    async def run():
        mgr = MCPClientManager(MCPConfig(enabled=True))
        mgr._clients["jooyeshgar"] = FakeClient()

        # Non-allowlisted tool refused for speculative prefetch
        assert mgr.prefetch_tool(server_id="jooyeshgar", tool_name="hangup_call", arguments={}) is False

        # Concurrent prefetch + call_tool share a single inflight RPC
        assert mgr.prefetch_tool(
            server_id="jooyeshgar", tool_name="search-suppliers", arguments={"query": "کلسیم کلراید"}, timeout_ms=5000
        ) is True
        res1 = await mgr.call_tool(
            server_id="jooyeshgar", tool_name="search-suppliers", arguments={"query": "کلسیم کلراید؟"}, timeout_ms=5000
        )
        # Immediate cache hit on repeat
        res2 = await mgr.call_tool(
            server_id="jooyeshgar", tool_name="search-suppliers", arguments={"query": "کلسیم کلراید"}, timeout_ms=5000
        )
        assert res1 == res2
        assert len(calls) == 1
        await mgr.stop()

    asyncio.run(run())


def test_openai_stt_adapter_partial_pop_and_clear(app_config):
    import asyncio
    import json
    from src.pipelines.openai import OpenAISTTAdapter

    class FakeResp:
        def __init__(self, payload: dict):
            self.status = 200
            self._body = json.dumps(payload).encode("utf-8")

        async def read(self):
            return self._body

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    class FakeSession:
        closed = False

        def __init__(self):
            self.responses = [
                FakeResp({"text": "", "partial": "کلسیم کلراید دارین", "stt_pending": True}),
                FakeResp({"text": "کلسیم کلراید دارین"}),
            ]

        def post(self, *args, **kwargs):
            return self.responses.pop(0)

    async def run():
        adapter = OpenAISTTAdapter(
            "openai_stt",
            app_config,
            OpenAIProviderConfig(api_key="test-key"),
            {"api_key": "test-key", "stt_base_url": "http://127.0.0.1:8880/gemini-stt/v1/audio/transcriptions"},
            session_factory=FakeSession,
        )
        pcm = b"\x00\x01" * 1600
        t1 = await adapter.transcribe("c1", pcm, 16000, {})
        assert t1 == ""
        assert adapter.has_pending_final("c1")
        assert not adapter.has_pending_final("c2")
        assert adapter.pop_partial("c1") == "کلسیم کلراید دارین"
        assert adapter.pop_partial("c1") == ""

        t2 = await adapter.transcribe("c1", pcm, 16000, {})
        assert t2 == "کلسیم کلراید دارین"
        assert not adapter.has_pending_final("c1")
        assert adapter.pop_partial("c1") == ""
        await adapter.close_call("c1")

    asyncio.run(run())


def test_colloquial_aya_ya_na_and_related_products_routes():
    assert search_candidate("خیلی خب کانکتور قفل‌شو ۵ خار دارید آیا؟", catalog_aliases=True) == (
        SUPPLIERS,
        "کانکتور قفل شو ۵ خار",
    )
    assert search_candidate("منبع نور سرد ال ای دی چی دارین یا نه", catalog_aliases=True) == (
        SUPPLIERS,
        "منبع نور سرد ال ای دی",
    )
    assert search_candidate("سلام محصولات مرتبط با ال ای دی چی دارین؟", catalog_aliases=True) == (
        SUPPLIERS,
        "ال ای دی",
    )
    # 3+ digit numbers (phones/model codes/prices) still stay on LLM path
    assert search_candidate("کانکتور مدل 3112 دارید؟", catalog_aliases=True) is None


def test_colloquial_product_phrasings_aliases_and_dual_agreement(app_config):
    assert search_candidate("کتراک دارید؟", catalog_aliases=True) == (SUPPLIERS, "کتراک")
    assert search_candidate("فروش کات راک دارید؟", catalog_aliases=True) == (SUPPLIERS, "کتراک")
    assert search_candidate("نه منظورم کت راک بود", catalog_aliases=True) == (SUPPLIERS, "کتراک")
    assert search_candidate("نه ببین نه ببین کانکتور قفلشو میخوام", catalog_aliases=True) == (
        SUPPLIERS,
        "کانکتور قفل شو",
    )
    assert search_candidate("کلسیم کلراید هم دارید الان؟", catalog_aliases=True) == (SUPPLIERS, "کلسیم کلراید")
    assert search_candidate("من دنبال کلسیم کلراید می‌گردم", catalog_aliases=True) == (SUPPLIERS, "کلسیم کلراید")
    assert search_candidate("کتراک کی می‌فروشه؟", catalog_aliases=True) == (SUPPLIERS, "کتراک")
    assert OpenAILLMAdapter._is_jev_farewell_candidate("خدا نگهدار") is True
    assert OpenAILLMAdapter._is_jev_faq_candidate("شماره تلفنتون چنده؟") is True

    # Dual agreement (local search_candidate + Jev choice=='supplier' at prob 0.54)
    # must route via JEV quick search instead of dropping to slow LLM.
    async def check_dual():
        adapter = OpenAILLMAdapter(
            "openai_llm",
            app_config,
            OpenAIProviderConfig(api_key="test-key"),
            {"jev_fast_faq": {"decisions_url": "http://127.0.0.1:8880/openrouter/alpha/decisions", "search": True, "replies": {}}},
        )

        class FakeResp:
            status = 200

            async def json(self):
                return {
                    "answers": {
                        "route": {
                            "choice": "supplier",
                            "probabilities": {"supplier": 0.54, "other": 0.46},
                        }
                    }
                }

            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

        class FakeSession:
            closed = False

            def post(self, *args, **kwargs):
                return FakeResp()

        adapter._session = FakeSession()
        res = await adapter._choose_jev_faq("کتراک دارید؟", "not-needed", {}, (SUPPLIERS, "کتراک"))
        assert isinstance(res, dict) and res["name"] == SUPPLIERS and res["parameters"] == {"query": "کتراک"}

    asyncio.run(check_dual())


@pytest.mark.parametrize("phrase", [
    "خداحافظ",
    "خدافظ",
    "  بدرود  ",
    "ممنون، بدرود!",
    "خدا‌ نگه‌دار.",
    "به امید دیدار",
    "فعلاً!",
    "دستتون درد نکنه، مزاحم نمی‌شم.",
])
def test_jev_accepts_persian_farewell_variants(phrase):
    assert OpenAILLMAdapter._is_jev_farewell_candidate(phrase)


@pytest.mark.parametrize("phrase", [
    "آیا فعلاً پمپ آب دارین",
    "فعلا می‌تونید صبر کنید",
    "فعلاً قیمت رو بگید، لطفاً",
    "بدرود؟",
    "خدافظ یا نه",
    "خداحافظی نکنید",
    "سلام و بدرود چطور نوشته می‌شود؟",
    "بله لطفاً",
    "نه، ممنون",
])
def test_jev_does_not_treat_questions_and_continuations_as_farewells(phrase):
    assert not OpenAILLMAdapter._is_jev_farewell_candidate(phrase)


@pytest.mark.parametrize("phrase", [
    "آیا کلرید کلسیم دارین؟",
    "کلرید کلسیم موجود هست یا نه",
    "کلرید کلسیم رو داری؟",
    "کلرید کلسیم دارید آیا؟",
])
def test_jev_yes_no_availability_questions_use_a_grounded_search(phrase):
    assert search_candidate(phrase, catalog_aliases=True) == (SUPPLIERS, "کلسیم کلراید")


@pytest.mark.parametrize(("reply", "wants_names"), [
    ("بله، لطفاً", True),
    ("آره بگید", True),
    ("بفرمایید", True),
    ("نه، ممنون", False),
    ("نه لازم نیست", False),
    ("بله، ولی قیمتش چنده؟", False),
    ("بله؟", False),
])
def test_jev_confirms_seller_names_only_for_a_clear_yes(reply, wants_names):
    sellers = ("فروشنده الف", "فروشنده ب")
    offer = "دو فروشنده پیدا کردم. می‌خواید اسمشون رو بگم؟"
    actual = followup_reply(reply, sellers, offer)
    assert actual == ("اسم فروشنده‌ها اینه: فروشنده الف و فروشنده ب." if wants_names else "")
    assert followup_reply(reply, sellers, "قیمت در دسترس نبود.") == ""


@pytest.mark.asyncio
@pytest.mark.parametrize(("phrase", "choice", "confidence", "permitted", "expected"), [
    ("خدافظ", "farewell", 0.88, True, "hangup_call"),
    ("بدرود", "farewell", 0.95, True, "hangup_call"),
    ("خدافظ", "farewell", 0.87, True, None),
    ("بدرود", "other", 0.99, True, None),
    ("بدرود", "farewell", 0.99, False, None),
    ("بدرود؟", "farewell", 0.99, True, None),
    ("آیا کلرید کلسیم دارین؟", "supplier", 0.50, True, SUPPLIERS),
])
async def test_jev_stream_requires_local_intent_provider_agreement_and_permission(
    app_config, monkeypatch, phrase, choice, confidence, permitted, expected,
):
    adapter = OpenAILLMAdapter(
        "openai_llm",
        app_config,
        OpenAIProviderConfig(api_key="test-key"),
        {"jev_fast_faq": {
            "decisions_url": "http://127.0.0.1:8880/mock",
            "search": True, "farewell": True, "catalog_aliases": True,
        }},
    )
    response = MagicMock(status=200)
    response.json = AsyncMock(return_value={
        "answers": {"route": {"choice": choice, "probabilities": {choice: confidence}}},
    })
    adapter._session = MagicMock(closed=False)
    adapter._session.post.return_value.__aenter__.return_value = response
    schemas = [
        {"function": {"name": "hangup_call"}},
        {"function": {"name": SUPPLIERS, "parameters": {
            "properties": {"query": {"type": "string"}}, "required": ["query"],
        }}},
    ]
    monkeypatch.setattr(adapter, "_in_call_tool_schemas", lambda *_: schemas if permitted else [])
    slow_started = asyncio.Event()
    slow_cancelled = asyncio.Event()
    decision_finished = asyncio.Event()
    decisions = []
    real_decide = adapter._choose_jev_faq
    should_ask_jev = permitted and phrase != "بدرود؟"

    async def record_decision(*args):
        decision = await real_decide(*args)
        decisions.append(decision)
        decision_finished.set()
        return decision

    async def normal(*_):
        slow_started.set()
        try:
            if expected:
                await asyncio.Future()
            elif should_ask_jev:
                await decision_finished.wait()
            yield "مسیر عادی"
        finally:
            slow_cancelled.set()

    monkeypatch.setattr(adapter, "_generate_regular_stream", normal)
    monkeypatch.setattr(adapter, "_choose_jev_faq", record_decision)
    async with asyncio.timeout(2):
        output = [token async for token in adapter.generate_stream("test", phrase, {}, {})]
    assert slow_started.is_set() and slow_cancelled.is_set()
    if expected:
        assert output == []
        call, = adapter._pending_tool_calls_by_call["test"]
        assert call["name"] == expected
        assert call["parameters"] == ({"query": "کلسیم کلراید"} if expected == SUPPLIERS else {})
        assert adapter._session.post.call_args.kwargs["json"]["state"] == phrase
    else:
        assert output == ["مسیر عادی"]
        assert not adapter._pending_tool_calls_by_call.get("test")
        assert decisions == ([""] if should_ask_jev else [])
        if not should_ask_jev:
            adapter._session.post.assert_not_called()


def test_persian_product_correction_changes_the_search_query():
    assert search_candidate("نه نه، منظورم کلرید کلسیم بود", catalog_aliases=True) == (
        SUPPLIERS, "کلسیم کلراید",
    )
    assert search_candidate("نه، منظورم کلرید کلسیم بود، قیمتش چنده؟", catalog_aliases=True) is None


@pytest.mark.parametrize(("phrase", "tools", "acked"), [
    ("کتراک دارین؟", {SUPPLIERS}, True),
    ("نه، منظورم کلرید کلسیم بود", {SUPPLIERS}, True),
    ("چطور در جویشگر ثبت‌نام کنم؟", {FAQS}, True),
    ("کتراک دارین؟", {FAQS}, False),
    ("کلسیم دارید؟", {SUPPLIERS}, False),
    ("کتراک دارید و قیمتش چنده؟", {SUPPLIERS}, False),
    ("شماره تماس جویشگر چنده؟", {FAQS, SUPPLIERS}, False),
    ("بله", {FAQS, SUPPLIERS}, False),
    ("بدرود", {FAQS, SUPPLIERS}, False),
])
def test_pre_jev_cue_only_follows_an_authorized_search(phrase, tools, acked):
    from src.pipelines.jev_routes import can_acknowledge_search

    assert can_acknowledge_search(phrase, tools, catalog_aliases=True) is acked


def test_non_product_nouns_and_negations_are_rejected():
    assert search_candidate("اطلاعاتی داری؟", catalog_aliases=True) is None
    assert search_candidate("نه انکد رفت سایشی میخوام", catalog_aliases=True) is None
    assert search_candidate("آدرس دارید؟", catalog_aliases=True) is None
    assert search_candidate("پیشنهادی دارین؟", catalog_aliases=True) is None
    assert search_candidate("نه منظورم کلرید کلسیم بود", catalog_aliases=True) == (
        SUPPLIERS,
        "کلسیم کلراید",
    )


def test_jev_farewell_rejects_mid_call_gratitude():
    assert OpenAILLMAdapter._is_jev_farewell_candidate("لطف کردید") is False
    assert OpenAILLMAdapter._is_jev_farewell_candidate("زحمت کشیدید") is False


@pytest.mark.asyncio
async def test_jev_concurrent_calls_do_not_share_decisions_url(app_config):
    adapter = OpenAILLMAdapter(
        "openai_llm",
        app_config,
        OpenAIProviderConfig(api_key="test-key"),
        {"jev_fast_faq": {"replies": {"company_name": {"text": "اسم مجموعه‌مون جویشگره."}}}},
    )
    posted_urls = []
    both_started = asyncio.Event()

    class FakeResp:
        status = 200

        def __init__(self, url):
            self._url = url

        async def json(self):
            return {
                "answers": {
                    "route": {
                        "choice": "company_name",
                        "probabilities": {"company_name": 0.95},
                    }
                }
            }

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    class FakeSession:
        closed = False

        def post(self, url, **kwargs):
            posted_urls.append(url)
            if len(posted_urls) == 2:
                both_started.set()
            return FakeResp(url)

    adapter._session = FakeSession()

    async def slow_regular(*_args):
        await asyncio.sleep(0.1)
        yield "عادی"

    adapter._generate_regular_stream = slow_regular

    async def run_one(url):
        opts = {"jev_fast_faq": {"decisions_url": url, "replies": {"company_name": {"text": url}}}}
        return [tok async for tok in adapter.generate_stream(url, "اسم شرکت چیه", {}, opts)]

    res_a, res_b = await asyncio.gather(
        run_one("http://127.0.0.1:8880/a"),
        run_one("http://127.0.0.1:8880/b"),
    )
    assert set(posted_urls) == {"http://127.0.0.1:8880/a", "http://127.0.0.1:8880/b"}
    assert res_a == ["http://127.0.0.1:8880/a"]
    assert res_b == ["http://127.0.0.1:8880/b"]


@pytest.mark.asyncio
async def test_mcp_base_cache_slices_limit_and_handles_timeout_and_shield_cancel():
    import gc
    import json
    from src.config import MCPConfig
    from src.mcp.manager import MCPClientManager

    calls = []
    unretrieved_errors = []
    loop = asyncio.get_running_loop()
    prev_handler = loop.get_exception_handler()

    def _capture_exc(lp, context):
        if "Task exception was never retrieved" in str(context.get("message", "")):
            unretrieved_errors.append(context)
        if prev_handler:
            prev_handler(lp, context)

    loop.set_exception_handler(_capture_exc)

    class FakeClient:
        server_id = "jooyeshgar"

        def __init__(self):
            self.fail_next = False
            self.delay = 0.0

        async def stop(self):
            return None

        async def call_tool(self, *, name: str, arguments: dict, timeout_ms=None):
            calls.append((name, dict(arguments)))
            if self.delay:
                await asyncio.sleep(self.delay)
            if self.fail_next:
                raise RuntimeError("boom")
            items = [{"title": f"محصول {i}", "seller": f"فروشنده {i}"} for i in range(1, 4)]
            if arguments.get("limit") == 5:
                items.extend({"title": f"محصول {i}", "seller": f"فروشنده {i}"} for i in range(4, 6))
            sc = {"query": arguments["query"], "results": items}
            return {
                "structuredContent": sc,
                "content": [{"type": "text", "text": json.dumps(sc, ensure_ascii=False)}],
                "isError": False,
            }

    try:
        client = FakeClient()
        mgr = MCPClientManager(MCPConfig(enabled=True))
        mgr._clients["jooyeshgar"] = client

        base_res = await mgr.call_tool(
            server_id="jooyeshgar",
            tool_name="search-suppliers",
            arguments={"query": "کلسیم کلراید"},
            timeout_ms=5000,
        )
        assert len(base_res["structuredContent"]["results"]) == 3
        assert len(calls) == 1

        # Base-query cache serves limit=2 without another RPC and slices both representations.
        sliced = await mgr.call_tool(
            server_id="jooyeshgar",
            tool_name="search-suppliers",
            arguments={"query": "کلسیم کلراید", "limit": 2},
            timeout_ms=5000,
        )
        assert len(calls) == 1
        assert len(sliced["structuredContent"]["results"]) == 2
        assert len(json.loads(sliced["content"][0]["text"])["results"]) == 2

        # Larger limit=5 than cached 3 items misses cache and fetches from server.
        larger = await mgr.call_tool(
            server_id="jooyeshgar",
            tool_name="search-suppliers",
            arguments={"query": "کلسیم کلراید", "limit": 5},
            timeout_ms=5000,
        )
        assert len(calls) == 2
        assert len(larger["structuredContent"]["results"]) == 5

        # Cancelled caller on shielded failing task must not leak unretrieved exceptions.
        client.delay = 0.05
        client.fail_next = True
        t_fail = asyncio.create_task(
            mgr.call_tool(
                server_id="jooyeshgar",
                tool_name="search-suppliers",
                arguments={"query": "قطعه شکست"},
                timeout_ms=5000,
            )
        )
        await asyncio.sleep(0.01)
        t_fail.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t_fail
        await asyncio.sleep(0.08)
        gc.collect()
        assert unretrieved_errors == []

        # Stricter timeout on inflight slow task raises TimeoutError cleanly.
        client.fail_next = False
        client.delay = 0.2
        slow_task = asyncio.create_task(
            mgr.call_tool(
                server_id="jooyeshgar",
                tool_name="search-suppliers",
                arguments={"query": "کند"},
                timeout_ms=5000,
            )
        )
        await asyncio.sleep(0.01)
        with pytest.raises(TimeoutError):
            await mgr.call_tool(
                server_id="jooyeshgar",
                tool_name="search-suppliers",
                arguments={"query": "کند"},
                timeout_ms=30,
            )
        await slow_task
        await mgr.stop()
    finally:
        loop.set_exception_handler(prev_handler)


def test_extract_supplier_records_filters_dedups_and_answers_detail_followups():
    from src.pipelines.jev_routes import extract_supplier_records, followup_reply

    payload = {
        "status": "success",
        "result": {
            "structuredContent": {
                "query": "کلسیم کلراید",
                "results": [
                    {
                        "title": "کلسیم کلراید گرانول",
                        "seller": "فروشنده الف",
                        "price": "۴۵ هزار تومان",
                        "city": "اصفهان",
                        "phone": "03132121091",
                        "ready_to_ship": True,
                    },
                    {
                        "title": "کلسیم کلراید صنعتی",
                        "seller": "فروشنده الف",
                        "price": "تکراری",
                    },
                    {
                        "title": "فسفات کلسیم نامرتبط",
                        "seller": "فروشنده بی‌ربط",
                    },
                    {
                        "title": "کلسیم کلراید ۹۶ درصد",
                        "seller": "فروشنده ب",
                        "city": "تهران",
                    },
                ],
            },
            "isError": False,
        },
    }
    records = extract_supplier_records("کلسیم کلراید", payload)
    assert len(records) == 2
    assert records[0]["seller"] == "فروشنده الف"
    assert records[0]["phone"] == "03132121091"
    assert records[0]["city"] == "اصفهان"
    assert records[0]["price"] == "۴۵ هزار تومان"
    assert records[0]["ready_to_ship"] is True
    assert records[1]["seller"] == "فروشنده ب"

    sellers = tuple(r["seller"] for r in records)
    assert followup_reply("شماره اولی رو بگو", sellers, "", records=records) == (
        "شماره تماس فروشنده الف اینه: 03132121091."
    )
    assert followup_reply("قیمت اولی چنده؟", sellers, "", records=records) == (
        "قیمت ثبت‌شده برای فروشنده الف ۴۵ هزار تومان هست."
    )
    assert followup_reply("دومی کدوم شهره؟", sellers, "", records=records) == (
        "فروشنده ب در تهران هست."
    )
    # Missing requested field falls through cleanly to LLM
    assert followup_reply("شماره دومی چنده؟", sellers, "", records=records) == ""
    assert followup_reply("قیمت دومی چنده؟", sellers, "", records=records) == ""


def test_supplier_detail_fast_path_requires_an_unambiguous_affirmative_request():
    from src.pipelines.jev_routes import followup_reply

    sellers = ("فروشنده الف", "فروشنده ب")
    records = (
        {"seller": sellers[0], "price": "۱۰ هزار تومان"},
        {"seller": sellers[1], "phone": "02112345678", "price": "۲۰ هزار تومان", "city": "شیراز"},
    )
    for phrase in (
        "شماره دومی رو نگو",
        "قیمت ارسال دومی چنده؟",
        "قیمت دومی و هزینه ارسال رو بگید",
        "تلفن دومی رو لازم ندارم",
        "قیمت دومی چنده؟ شهرش رو هم بگید",
    ):
        assert followup_reply(phrase, sellers, "", records=records) == "", phrase
    assert "02112345678" in followup_reply("لطفاً شماره تماس گزینه دومی رو بگید", sellers, "", records=records)
    assert "شیراز" in followup_reply("دومی کدوم شهره؟", sellers, "", records=records)
    assert followup_reply("قیمت دومی چنده؟", (), "") == ""


def test_oscilloscope_lookup_ignores_small_talk_and_verifies_bilingual_listing_titles():
    query = "اسیلوسکوپ"
    for phrase in ("اوسیلوسکوپ دارین؟", "ممنون، منم خوبم اوسیلوسکوپ دارین", "مرسی من هم خوبم اسیلوسکوپ دارین"):
        assert search_candidate(phrase, catalog_aliases=True) == (SUPPLIERS, query)
    assert search_candidate("منم خوبم", catalog_aliases=True) is None
    result = {"status": "success", "result": {"structuredContent": {"query": query, "results": [
        {"title": "کتاب داستانک‌های شاهنامه", "seller": "کتاب‌فروش"},
        {"title": "Digital Oscilloscope DHO 804", "seller": "فروشنده ابزار"},
    ]}}}
    text, sellers = result_answer(SUPPLIERS, query, result, direct_sellers=True)
    assert sellers == ("فروشنده ابزار",)
    assert text == "فروشنده ابزار این محصول رو آگهی کرده."


@pytest.mark.parametrize(("phrase", "tool", "arg", "value"), [
    ("لطفا فروشنده پمپ آب پیدا کنید", SUPPLIERS, "query", "پمپ آب"),
    ("چطور در جویشگر ثبت‌نام کنم؟", FAQS, "query", "چطور در جویشگر ثبت‌نام کنم؟"),
])
async def test_explicit_lookups_skip_jev_and_luna(app_config, phrase, tool, arg, value):
    adapter = OpenAILLMAdapter("openai_llm", app_config, OpenAIProviderConfig(api_key="test-key"), {
        "jev_fast_faq": {"search": True, "tool_routes": True},
    })
    adapter._choose_jev_faq = AsyncMock()
    adapter._generate_regular_stream = MagicMock()
    adapter._in_call_tool_schemas = lambda *_: [{"function": {"name": tool, "parameters": {
        "properties": {arg: {"type": "string"}}, "required": [arg],
    }}}]

    assert not adapter.prefetch_jev_decision("call", phrase, {})
    assert [part async for part in adapter.generate_stream("call", phrase, {}, {})] == []
    assert adapter._pending_tool_calls_by_call["call"] == [{
        "name": tool, "parameters": {arg: value}, "origin": "jev_quick_search",
    }]
    adapter._choose_jev_faq.assert_not_called()
    adapter._generate_regular_stream.assert_not_called()


@pytest.mark.parametrize(("phrase", "candidate"), [
    ("میتونم با آقای مظلوم صحبت کنم؟", ("blind_transfer", "mazloom")),
    ("می‌تونم سفارش ثبت کنم؟", ("mcp_jooyeshgar_create_buy_offer", "")),
    ("با آقای مظلوم یا فروش صحبت کنم؟", None),
    ("با آقای مظلوم صحبت نکنم", None),
    ("چطور سفارش ثبت کنم؟", None),
])
async def test_extended_jev_routes_race_only_with_grounded_arguments(app_config, phrase, candidate):
    adapter = OpenAILLMAdapter("openai_llm", app_config, OpenAIProviderConfig(api_key="test-key"), {
        "jev_fast_faq": {"search": True, "tool_routes": True, "transfer_aliases": {"mazloom": ["مظلوم"]},
                         "decisions_url": "http://127.0.0.1:8880/mock"},
    })
    opts = {"jev_transfer_destinations": {"mazloom": {}}}
    adapter._in_call_tool_schemas = lambda *_: [
        {"function": {"name": "blind_transfer", "parameters": {
            "properties": {"destination": {"type": "string"}}, "required": ["destination"],
        }}},
        {"function": {"name": "mcp_jooyeshgar_create_buy_offer"}},
    ]
    luna_started = asyncio.Event()

    async def normal(*_):
        luna_started.set()
        if candidate:
            await asyncio.Future()
        yield "مسیر عادی"

    async def decision_json():
        await luna_started.wait()
        choice = "transfer" if candidate[0] == "blind_transfer" else "buy_offer"
        return {"answers": {"route": {"choice": choice, "probabilities": {choice: 0.96}}}}

    adapter._generate_regular_stream = normal
    response = MagicMock(status=200, json=AsyncMock(side_effect=decision_json))
    adapter._session = MagicMock(closed=False)
    adapter._session.post.return_value.__aenter__.return_value = response
    if candidate and candidate[0] == "blind_transfer":
        assert adapter._resolve_jev_candidate(phrase, {})[2] is None
    async with asyncio.timeout(1):
        output = [part async for part in adapter.generate_stream("call", phrase, {}, opts)]
    if candidate:
        assert output == []
        call, = adapter._pending_tool_calls_by_call["call"]
        assert call["name"] == candidate[0]
        assert call["parameters"] == ({"destination": candidate[1]} if candidate[1] else {})
        adapter._session.post.assert_called_once()
    else:
        assert output == ["مسیر عادی"]
        adapter._session.post.assert_not_called()


@pytest.mark.parametrize(("phrase", "expected"), [
    ("سلام، می‌تونید من رو با آقای مظلوم وصل کنید؟", "mazloom"),
    ("میشه وصل کنید آقای علیاری؟", "aliyari"),
    ("به خانم رضایی ما رو وصل کن", "rezaei"),
    ("وصلم کن به واحد فروش لطفاً", "sales"),
    ("به امور فروش وصلم کنید", "sales"),
    ("شمارهٔ واحد فروش چنده؟", None),
    ("منو به فروش وصل نکن", None),
    ("منو وصل کن به فروش یا پشتیبانی", None),
    ("بله، وصل کنید", None),
    ("آقای مظلوم هست؟", None),
    ("منو وصل کن به فروش، اگه نه به پشتیبانی", None),
    ("منو وصل کنید به مقصد غیرمجاز", None),
    ("من رو وصل کنید به صف نیازمند رضایت", None),
    ("منو وصل کنید به دفتر", None),
])
def test_explicit_transfer_only_matches_unique_authorized_destinations(phrase, expected):
    from src.pipelines.jev_routes import transfer_candidate

    aliases = {
        "mazloom": ["مظلوم"], "aliyari": ["علیاری"], "rezaei": ["رضایی"],
        "sales": ["فروش", "واحد فروش", "امور فروش"], "support": ["پشتیبانی"],
        "hidden": ["مقصد غیرمجاز"], "survey": ["صف نیازمند رضایت"],
        "desk1": ["دفتر"], "desk2": ["دفتر"],
    }
    destinations = {key: {} for key in aliases if key != "hidden"}
    destinations["survey"]["require_opt_in"] = True
    assert transfer_candidate(phrase, aliases, destinations) == expected


@pytest.mark.parametrize(("transcript", "expected"), [
    ("اوکی داخلی‌شون شماره‌شون چنده؟ می‌تونی به من بگی؟", True),
    ("شماره همکارتون چنده", True),
    ("میتونید آدرس رو بگید؟", True),
    ("سلام چطوری؟", False),
    ("نه مرسی", False),
    ("خیلی خوب مرسی خدافظ", False),
    ("  بدرود  ", False),
    ("میشه وصلم کنید به آقای مظلوم؟", False),
    ("میشه سفارش ثبت کنید؟", False),
])
def test_generic_waiting_cue_is_reserved_for_questions(transcript, expected):
    assert can_acknowledge_slow_question(transcript) is expected
