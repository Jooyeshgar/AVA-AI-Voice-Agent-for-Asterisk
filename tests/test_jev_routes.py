import asyncio
from src.pipelines.jev_routes import ASK, FAQS, SUPPLIERS, ask_candidate, followup_reply, result_answer, search_candidate
from src.config import OpenAIProviderConfig, load_config
from src.pipelines.openai import OpenAILLMAdapter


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
    assert result_answer(SUPPLIERS,query,result) is None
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


def test_jev_search_carries_one_authorized_native_tool_call():
    async def check():
        cfg=load_config("/app/config/ai-agent.yaml")
        adapter=OpenAILLMAdapter("openai_llm",cfg,OpenAIProviderConfig(**cfg.providers["openai_llm"]),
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


def test_ask_candidate_and_jev_farewell_and_contact_routes():
    assert ask_candidate("شرایط عضویت در جویشگر چیه؟") == "شرایط عضویت در جویشگر چیه؟"
    assert ask_candidate("خداحافظ") is None
    assert OpenAILLMAdapter._is_jev_faq_candidate("شماره تماس جویشگر چنده؟") is True
    assert OpenAILLMAdapter._is_jev_faq_candidate("شماره فروشنده رو بده") is False
    assert OpenAILLMAdapter._is_jev_farewell_candidate("دستتون درد نکنه، مزاحم نمیشم") is True
    assert OpenAILLMAdapter._is_jev_farewell_candidate("خداحافظ؟") is False

    async def check():
        cfg = load_config("/app/config/ai-agent.yaml")
        adapter = OpenAILLMAdapter(
            "openai_llm",
            cfg,
            OpenAIProviderConfig(**cfg.providers["openai_llm"]),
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


def test_direct_sellers_filler_and_remaining_followup():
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
    assert lines[0] == "بله، الان اسمای دقیقشونو بهتون می‌گم."
    assert "فروشنده یک" in lines[1] and "فروشنده سه" in lines[1]
    assert "بقیه‌شون رو هم بگم؟" in lines[1]
    assert sellers == ("فروشنده یک", "فروشنده دو", "فروشنده سه", "فروشنده چهار")
    assert "فروشنده چهار" in followup_reply("بقیه رو بگو", sellers, text.replace("\n", " "))

    body_one = {"query": query, "results": [{"title": "کلسیم کلراید 1", "seller": "فروشنده تک"}]}
    text_one, sellers_one = result_answer(
        SUPPLIERS, query, {"status": "success", "result": {"structuredContent": body_one, "isError": False}}, direct_sellers=True
    )
    assert text_one == "بله، الان اسم دقیقشو بهتون می‌گم.\nفروشنده تک."
    assert sellers_one == ("فروشنده تک",)
