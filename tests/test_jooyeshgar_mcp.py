import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src.core.models import CallSession
from src.tools.base import ToolPhase
from src.tools.jooyeshgar_mcp import (
    BUY_OFFER, BUY_OFFER_SUGGESTION, CALLER_KNOWN, FIRST_NAME, REGISTERED_NAME,
    JooyeshgarBuyOffer, JooyeshgarCallerLookup,
)
from src.tools.mcp_tool import MCPToolBehavior


def make_tool(cls, name, found):
    canonical = "get-caller" if cls is JooyeshgarCallerLookup else "create-buy-offer"
    manager = SimpleNamespace(call_tool=AsyncMock(return_value=found))
    tool = cls(
        exposed_name=name, server_id="jooyeshgar", mcp_tool_name=canonical, description="test",
        input_schema={"type": "object", "properties": {"caller_number": {}, "title": {}, "details": {}, "first_name": {}, "province": {}}},
        manager=manager, behavior=MCPToolBehavior(timeout_ms=1000),
    )
    return tool, manager.call_tool


@pytest.mark.asyncio
@pytest.mark.parametrize(("wire", "expected"), [
    ({"structuredContent": {"known": True, "first_name": "رضا", "last_name": "احمدی", "email": "ignore"}},
     {CALLER_KNOWN: "yes", FIRST_NAME: "رضا", REGISTERED_NAME: "رضا احمدی"}),
    ({"structuredContent": {"known": True, "first_name": "رضا احمدی", "last_name": "احمدی"}},
     {CALLER_KNOWN: "yes", FIRST_NAME: "رضا احمدی"}),
    ({"structuredContent": {"known": True, "full_name": "رضا احمدی"}},
     {CALLER_KNOWN: "yes", REGISTERED_NAME: "رضا احمدی"}),
    ({"structuredContent": {"known": True, "first_name": "رضا", "last_name": "احمدی!", "full_name": "<script>"}},
     {CALLER_KNOWN: "yes", FIRST_NAME: "رضا"}),
    ({"content": [{"type": "text", "text": '{"known":false}'}]}, {CALLER_KNOWN: "no"}),
    ({"structuredContent": {"known": True, "first_name": "<script>"}}, {CALLER_KNOWN: "yes"}),
    ({"isError": True}, {}),
])
async def test_lookup_restricts_results_and_uses_call_number(wire, expected):
    tool, call = make_tool(JooyeshgarCallerLookup, "mcp_jooyeshgar_get_caller", wire)
    assert tool.definition.phase is ToolPhase.PRE_CALL
    assert tool.definition.timeout_ms == 1000
    assert await tool.execute(SimpleNamespace(caller_number="+98 912-1234567", call_direction="inbound")) == expected
    assert call.await_args.kwargs["arguments"] == {"caller_number": "+989121234567"}
    assert await tool.execute(SimpleNamespace(caller_number="13", call_direction="inbound")) == {}
    assert await tool.execute(SimpleNamespace(caller_number="+989121234567", call_direction="outbound")) == {}
    assert call.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("known", [True, False])
async def test_buy_offer_requires_played_confirmation_and_uses_bound_draft_once(known):
    tool, call = make_tool(JooyeshgarBuyOffer, BUY_OFFER, {
        "content": [{"type": "text", "text": json.dumps({"message": "برای بررسی ثبت شد."}, ensure_ascii=False)}],
    })
    assert "caller_number" not in tool.definition.input_schema["properties"]
    session = CallSession(call_id="call", caller_channel_id="call")
    session.pre_call_results[CALLER_KNOWN] = "yes" if known else "no"
    context = SimpleNamespace(
        call_id="call", caller_number="09121234567", user_input_recorded=True,
        user_input="میخوام درخواست خرید ثبت کنم", get_session=AsyncMock(return_value=session),
    )
    params = {"title": "اسیلوسکوپ", "details": "۲ عدد", "caller_number": "09999999999"}
    if not known:
        result = await tool.execute(params, context)
        assert "اسم و فامیلتون چیه" in result["message"]
        assert "اسم کوچیکتون" not in result["message"]
        params.update(first_name="رضا احمدی", province="تهران")
    draft = await tool.execute(params, context)
    assert "اسیلوسکوپ" in draft["message"]
    assert "دو عدد" in draft["message"]
    assert "ثبت کنم" in draft["message"]
    if not known:
        assert "رضا احمدی" in draft["message"]
        assert "تهران" in draft["message"]
    call.assert_not_awaited()
    session.conversation_history = [{"role": "assistant", "content": "به فروش وصلتون کنم؟"}]
    assert not tool.matches_pending_confirmation(session, "بله لطفاً")
    session.conversation_history = [{"role": "assistant", "content": draft["message"]}]
    assert tool.matches_pending_confirmation(session, "بله لطفاً")

    context.user_input = "بله لطفاً"
    session.conversation_history = [{"role": "user", "content": context.user_input}]
    assert (await tool.execute({}, context))["status"] == "failed"
    call.assert_not_awaited()

    session.conversation_history = [
        {"role": "assistant", "content": draft["message"]},
        {"role": "user", "content": context.user_input},
    ]
    assert (await tool.execute({"title": "تغییر پس از تأیید"}, context))["message"] == "برای بررسی ثبت شد."
    expected = {"caller_number": "09121234567", "title": "اسیلوسکوپ", "details": "۲ عدد"}
    if not known:
        expected.update(first_name="رضا احمدی", province="تهران")
    assert call.await_args.kwargs["arguments"] == expected
    assert (await tool.execute({}, context))["status"] == "failed"
    assert call.await_count == 1


@pytest.mark.asyncio
async def test_buy_offer_decline_clears_draft():
    tool, call = make_tool(JooyeshgarBuyOffer, BUY_OFFER, {})
    session = CallSession(call_id="call", caller_channel_id="call", pre_call_results={CALLER_KNOWN: "yes"})
    context = SimpleNamespace(
        call_id="call", caller_number="09121234567", user_input="درخواست خرید", get_session=AsyncMock(return_value=session),
    )
    await tool.execute({"title": "فیلتر", "details": "۱ عدد"}, context)
    context.user_input = "نه ممنون"
    await tool.execute({}, context)
    assert session.jooyeshgar_buy_offer_draft is None
    call.assert_not_awaited()


@pytest.mark.asyncio
async def test_yes_after_search_suggestion_still_cannot_submit_without_reviewing_draft():
    tool, call = make_tool(JooyeshgarBuyOffer, BUY_OFFER, {})
    session = CallSession(call_id="call", caller_channel_id="call", pre_call_results={CALLER_KNOWN: "yes"})
    session.conversation_history = [
        {"role": "assistant", "content": BUY_OFFER_SUGGESTION},
        {"role": "user", "content": "بله"},
    ]
    context = SimpleNamespace(
        call_id="call", caller_number="09121234567", user_input_recorded=True,
        user_input="بله", get_session=AsyncMock(return_value=session),
    )
    opt = await tool.execute({"title": "اسیلوسکوپ"}, context)
    assert "توضیح" in opt["message"] and "اضافه کنید" in opt["message"]
    call.assert_not_awaited()

    session.conversation_history.append({"role": "assistant", "content": opt["message"]})
    context.user_input = "نه"
    assert tool.matches_pending_confirmation(session, "نه")
    session.conversation_history.append({"role": "user", "content": "نه"})
    readback = await tool.execute({}, context)
    assert "اسیلوسکوپ" in readback["message"] and "ثبت کنم" in readback["message"]
    assert session.jooyeshgar_buy_offer_draft["stage"] == "confirm"
    call.assert_not_awaited()


@pytest.mark.asyncio
async def test_unregistered_skip_optional_and_correct_misheard_name():
    tool, call = make_tool(JooyeshgarBuyOffer, BUY_OFFER, {
        "structuredContent": {"message": "درخواست خرید شما ثبت شد."},
    })
    session = CallSession(call_id="call", caller_channel_id="call", pre_call_results={CALLER_KNOWN: "no"})
    context = SimpleNamespace(
        call_id="call", caller_number="09134751376", user_input_recorded=True,
        user_input="درخواست خرید اسیلوسکوپ ثبت کن", get_session=AsyncMock(return_value=session),
    )
    r1 = await tool.execute({"title": "اسیلوسکوپ"}, context)
    assert "اسم و فامیلتون چیه" in r1["message"]
    session.conversation_history = [
        {"role": "user", "content": context.user_input},
        {"role": "assistant", "content": r1["message"]},
    ]

    context.user_input = "ادیتور هستم"
    session.conversation_history.append({"role": "user", "content": context.user_input})
    r2 = await tool.execute({"title": "اسیلوسکوپ", "first_name": "ادیتور"}, context)
    assert "استان یا توضیح" in r2["message"]
    assert session.jooyeshgar_buy_offer_draft["stage"] == "optional"
    session.conversation_history.append({"role": "assistant", "content": r2["message"]})

    context.user_input = "نه همین کافیه"
    assert tool.matches_pending_confirmation(session, context.user_input)
    session.conversation_history.append({"role": "user", "content": context.user_input})
    r3 = await tool.execute({}, context)
    assert "اسیلوسکوپ" in r3["message"]
    assert "ادیتور" in r3["message"]
    assert "ثبت کنم" in r3["message"]
    assert session.jooyeshgar_buy_offer_draft["stage"] == "confirm"
    call.assert_not_awaited()
    session.conversation_history.append({"role": "assistant", "content": r3["message"]})

    context.user_input = "نه اسمم ادیتور نیست، علیرضا رضایی هستم"
    assert not tool.matches_pending_confirmation(session, context.user_input)
    session.conversation_history.append({"role": "user", "content": context.user_input})
    r4 = await tool.execute({"title": "اسیلوسکوپ", "first_name": "علیرضا رضایی"}, context)
    assert "علیرضا رضایی" in r4["message"]
    assert "ادیتور" not in r4["message"]
    assert "ثبت کنم" in r4["message"]
    session.conversation_history.append({"role": "assistant", "content": r4["message"]})

    context.user_input = "بله درسته"
    assert tool.matches_pending_confirmation(session, context.user_input)
    session.conversation_history.append({"role": "user", "content": context.user_input})
    r5 = await tool.execute({}, context)
    assert r5["message"] == "درخواست خرید شما ثبت شد."
    assert call.await_args.kwargs["arguments"] == {
        "caller_number": "09134751376",
        "title": "اسیلوسکوپ",
        "first_name": "علیرضا رضایی",
    }
    assert call.await_count == 1


@pytest.mark.asyncio
async def test_optional_yes_followup_and_add_fields():
    tool, call = make_tool(JooyeshgarBuyOffer, BUY_OFFER, {})
    session = CallSession(call_id="call", caller_channel_id="call", pre_call_results={CALLER_KNOWN: "no"})
    context = SimpleNamespace(
        call_id="call", caller_number="09134751376", user_input_recorded=True,
        user_input="درخواست خرید", get_session=AsyncMock(return_value=session),
    )
    opt = await tool.execute({"title": "برد نود", "first_name": "علیرضا رضایی"}, context)
    assert session.jooyeshgar_buy_offer_draft["stage"] == "optional"
    session.conversation_history = [{"role": "assistant", "content": opt["message"]}]

    context.user_input = "بله"
    assert tool.matches_pending_confirmation(session, "بله")
    session.conversation_history.append({"role": "user", "content": "بله"})
    followup = await tool.execute({}, context)
    assert "بفرمایید" in followup["message"]
    assert session.jooyeshgar_buy_offer_draft["stage"] == "optional"
    call.assert_not_awaited()
    session.conversation_history.append({"role": "assistant", "content": followup["message"]})

    context.user_input = "استان اصفهان، دو عدد"
    session.conversation_history.append({"role": "user", "content": context.user_input})
    readback = await tool.execute(
        {"title": "برد نود", "first_name": "علیرضا رضایی", "province": "استان اصفهان", "details": "دو عدد"},
        context,
    )
    assert "از استان اصفهان" in readback["message"]
    assert "از استان استان" not in readback["message"]
    assert "دو عدد" in readback["message"]
    assert session.jooyeshgar_buy_offer_draft["stage"] == "confirm"
    call.assert_not_awaited()


@pytest.mark.asyncio
async def test_hard_cancel_during_optional_and_decline_during_confirm():
    tool, call = make_tool(JooyeshgarBuyOffer, BUY_OFFER, {})
    session = CallSession(call_id="call", caller_channel_id="call", pre_call_results={CALLER_KNOWN: "yes"})
    context = SimpleNamespace(
        call_id="call", caller_number="09121234567", user_input_recorded=True,
        user_input="درخواست خرید", get_session=AsyncMock(return_value=session),
    )
    opt = await tool.execute({"title": "فیلتر"}, context)
    assert session.jooyeshgar_buy_offer_draft["stage"] == "optional"
    session.conversation_history = [{"role": "assistant", "content": opt["message"]}]

    context.user_input = "منصرف شدم"
    assert tool.matches_pending_confirmation(session, "منصرف شدم")
    cancelled = await tool.execute({}, context)
    assert "ثبت نمی‌کنم" in cancelled["message"]
    assert session.jooyeshgar_buy_offer_draft is None

    context.user_input = "درخواست خرید فیلتر"
    readback = await tool.execute({"title": "فیلتر", "details": "۲ عدد"}, context)
    assert session.jooyeshgar_buy_offer_draft["stage"] == "confirm"
    session.conversation_history = [{"role": "assistant", "content": readback["message"]}]
    context.user_input = "نه ممنون"
    assert tool.matches_pending_confirmation(session, "نه ممنون")
    declined = await tool.execute({}, context)
    assert "ثبت نمی‌کنم" in declined["message"]
    assert session.jooyeshgar_buy_offer_draft is None
    call.assert_not_awaited()


@pytest.mark.asyncio
async def test_known_internal_extension_collects_contact_before_review_and_submission():
    assert not JooyeshgarBuyOffer.can_accept_caller("13")
    assert JooyeshgarBuyOffer.can_accept_caller("13", internal_extension="13")
    assert not JooyeshgarBuyOffer.can_accept_caller("13", internal_extension="14")
    assert not JooyeshgarBuyOffer.can_accept_caller("09134751376", is_outbound=True)
    assert JooyeshgarBuyOffer.can_accept_caller("09134751376")

    tool, call = make_tool(JooyeshgarBuyOffer, BUY_OFFER, {"structuredContent": {"message": "ثبت شد."}})
    session = CallSession(
        call_id="call", caller_channel_id="call", caller_number="13",
        pre_call_results={"jooyeshgar_internal_extension": "13"},
    )
    context = SimpleNamespace(
        call_id="call", caller_number="13", user_input_recorded=True,
        user_input="درخواست خرید", get_session=AsyncMock(return_value=session),
    )
    res = await tool.execute({"title": "فیلتر", "first_name": "رضا احمدی", "province": "تهران", "details": "دو عدد"}, context)
    assert "شماره" in res["message"]
    assert session.jooyeshgar_buy_offer_draft["stage"] == "collect_contact"
    session.conversation_history = [{"role": "assistant", "content": res["message"]}]
    assert tool.matches_pending_confirmation(session, "۰۹۱۲۳۴۵۶۷۸۹")
    context.user_input = "بله"
    assert (await tool.execute({}, context))["message"] == res["message"]
    call.assert_not_awaited()
    context.user_input = "صفر نه یک دو سه چهار پنج شیش هفت هشت نه"
    result = await tool.execute({}, context)
    assert session.jooyeshgar_buy_offer_draft["stage"] == "confirm"
    assert "فیلتر" in result["message"] and "شمارهٔ تماس" in result["message"]
    call.assert_not_awaited()
    context.user_input = "بله"
    session.conversation_history = [
        {"role": "assistant", "content": result["message"]},
        {"role": "user", "content": context.user_input},
    ]
    assert (await tool.execute({}, context))["message"] == "ثبت شد."
    assert call.await_args.kwargs["arguments"] == {
        "caller_number": "09123456789", "title": "فیلتر", "first_name": "رضا احمدی",
        "province": "تهران", "details": "دو عدد",
    }


def test_standalone_purchase_start_from_logged_call():
    assert JooyeshgarBuyOffer.is_explicit_start("سلام میخواستم درخواست ثبت کنم")
    assert JooyeshgarBuyOffer.is_explicit_start("سلام، خواستم درخواست ثبت کنم.")
    assert not JooyeshgarBuyOffer.is_explicit_start("سلام نمیخواستم درخواست ثبت کنم")
    assert not JooyeshgarBuyOffer.is_explicit_start("سلام میخواستم درخواست ثبت کنم ولی الان نه")


def test_purchase_followup_reuses_only_immediately_previous_product_question():
    assert JooyeshgarBuyOffer.is_explicit_start("آها خیلی خب من می‌تونم سفارش ثبت کنم.")
    assert not JooyeshgarBuyOffer.is_explicit_start("چطور می‌تونم سفارش ثبت کنم؟")
    assert not JooyeshgarBuyOffer.is_explicit_start("آها خیلی خب من می‌تونم سفارش ثبت کنم یا نه")
    history = [
        {"role": "user", "content": "سلام کلسیم کلرید دارین؟"},
        {"role": "assistant", "content": "دو فروشنده پیدا کردم."},
    ]
    assert JooyeshgarBuyOffer.previous_product_for_purchase(history) == "کلسیم کلراید"
    history += [{"role": "user", "content": "آدرس سایت چیه؟"}, {"role": "assistant", "content": "جویشگر دات کام."}]
    assert JooyeshgarBuyOffer.previous_product_for_purchase(history) is None


@pytest.mark.parametrize(("text", "found", "offered", "expected"), [
    ("می‌خوام این رو بخرم", True, False, "website"),
    ("اوکی بخوام بخرم باید چیکار کنم؟", True, False, "website"),
    ("خب بخوام بخرم باید چیکار کنم؟", True, False, "website"),
    ("خوب میخوام بخرم باید چیکار کنم", True, False, "website"),
    ("چه شکلی سفارششون بدم؟", True, False, "website"),
    ("چه شکلی سفارششون بدم؟", False, True, "offer"),
    ("چه شکلی سفارششون بدم و قیمتش چنده؟", True, False, None),
    ("چطور می‌تونم اینو بخرم؟", True, False, "website"),
    ("چطور اینو می‌تونم بخرم؟", True, False, "website"),
    ("از کجا می‌تونم همین محصول رو بخرم؟", True, False, "website"),
    ("از کجا می‌تونم همین محصول رو بخرم؟", False, False, "offer"),
    ("چطور اینو می‌تونم بخرم و قیمتش چنده؟", True, False, None),
    ("برای خرید این محصول باید چیکار کنم؟", True, False, "website"),
    ("چطور می‌تونم اینو بخرم؟", False, False, "offer"),
    ("چطور می‌تونم اینو بخرم و قیمتش چنده؟", True, False, None),
    ("آها خیلی خب من می‌تونم سفارش ثبت کنم.", True, False, "website"),
    ("می‌خوام بخرمش", False, False, "offer"),
    ("می‌خوام این رو بخرم", False, True, "offer"),
    ("آره لطفاً", False, True, "draft"),
    ("آره لطفاً", False, False, None),
    ("می‌خوام سفارش ثبت کنم", False, True, "draft"),
    ("نه ممنون", False, True, "decline"),
    ("قیمتش چنده؟", True, False, None),
])
def test_purchase_followup_distinguishes_listings_from_buy_offers(text, found, offered, expected):
    assert JooyeshgarBuyOffer.purchase_after_search(text, found=found, offered=offered) == expected


@pytest.mark.asyncio
async def test_internal_directory_requires_company_channel_and_confirmed_caller_name():
    from dataclasses import replace
    from src.tools.jooyeshgar_mcp import INTERNAL_EXTENSION, INTERNAL_LABEL, caller_identity_reply

    tool, call = make_tool(JooyeshgarCallerLookup, "mcp_jooyeshgar_get_caller", {})
    tool._behavior = replace(tool._behavior, internal_extensions={
        "13": {"caller_name": "AI", "label": "خط هوش مصنوعی"},
        "14": {"caller_name": "Mazloom", "label": "مظلوم", "greeting_name": "مظلوم"},
    })
    context = SimpleNamespace(
        caller_number="13", caller_name="AI", caller_channel_name="PJSIP/company-pbx-012",
        call_direction="inbound",
    )
    shared = await tool.execute(context)
    assert shared == {INTERNAL_EXTENSION: "13", INTERNAL_LABEL: "خط هوش مصنوعی"}
    assert "داخلی ۱۳" in caller_identity_reply("سلام شماره منو میشناسی؟", shared)
    assert caller_identity_reply("شماره فروش چنده؟", shared) is None
    context.caller_number, context.caller_name = "14", "Mazloom"
    assert (await tool.execute(context))[FIRST_NAME] == "مظلوم"
    context.caller_channel_name = "PJSIP/other-trunk-012"
    assert await tool.execute(context) == {}
    context.caller_channel_name, context.caller_name = "PJSIP/company-pbx-013", "someone"
    assert await tool.execute(context) == {}
    call.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("unclear", ["بله، سلام.", "بله فقط", "بله، صبر کن.", "صبر کن", "نه صبر کن"])
async def test_unclear_confirmation_keeps_the_draft_and_never_submits(unclear):
    tool, call = make_tool(JooyeshgarBuyOffer, BUY_OFFER, {
        "structuredContent": {"message": "درخواست خرید شما ثبت شد."},
    })
    session = CallSession(call_id="call", caller_channel_id="call", pre_call_results={CALLER_KNOWN: "no"})
    context = SimpleNamespace(
        call_id="call", caller_number="09134751376", user_input_recorded=True,
        user_input="بله استان اصفهان", get_session=AsyncMock(return_value=session),
    )
    readback = await tool.execute({
        "title": "ام نوت ام سی یو",
        "first_name": "علی‌رضا علی‌عسگری",
        "province": "اصفهان",
        "details": "بهترین کیفیت رو میخوام",
    }, context)
    assert session.jooyeshgar_buy_offer_draft["stage"] == "confirm"
    session.conversation_history = [{"role": "assistant", "content": readback["message"]}]

    assert tool.matches_pending_confirmation(session, unclear)
    context.user_input = unclear
    session.conversation_history.append({"role": "user", "content": context.user_input})
    clarified = await tool.execute({"title": "عنوان ساختگی"}, context)
    assert ("ثبت کن" if "صبر" in unclear else "بله، لطفاً ثبتش بکنید") in clarified["message"]
    assert session.jooyeshgar_buy_offer_draft["stage"] == "confirm"
    call.assert_not_awaited()

    context.user_input = "بله، لطفاً ثبتش بکنید"
    session.conversation_history = [
        {"role": "assistant", "content": clarified["message"]},
        {"role": "user", "content": context.user_input},
    ]
    assert tool.matches_pending_confirmation(
        SimpleNamespace(jooyeshgar_buy_offer_draft=session.jooyeshgar_buy_offer_draft,
                        conversation_history=session.conversation_history[:-1]),
        context.user_input,
    )
    assert (await tool.execute({}, context))["message"] == "درخواست خرید شما ثبت شد."
    assert call.await_args.kwargs["arguments"]["title"] == "ام نوت ام سی یو"
    assert (await tool.execute({}, context))["status"] == "failed"
    call.assert_awaited_once()


@pytest.mark.asyncio
async def test_optional_skip_with_repeated_existing_details_does_not_cancel():
    tool, call = make_tool(JooyeshgarBuyOffer, BUY_OFFER, {})
    session = CallSession(call_id="call", caller_channel_id="call", pre_call_results={CALLER_KNOWN: "no"})
    context = SimpleNamespace(
        call_id="call", caller_number="09134751376", user_input_recorded=True,
        user_input="رضا احمدی هستم", get_session=AsyncMock(return_value=session),
    )
    opt = await tool.execute({
        "title": "اسیلوسکوپ", "details": "۲ عدد", "first_name": "رضا احمدی",
    }, context)
    assert "استانتون" in opt["message"]
    assert session.jooyeshgar_buy_offer_draft["stage"] == "optional"

    context.user_input = "نه"
    res = await tool.execute({
        "title": "اسیلوسکوپ", "details": "۲ عدد", "first_name": "رضا احمدی",
    }, context)
    assert "ثبت نمی‌کنم" not in res["message"]
    assert "ثبت کنم" in res["message"]
    assert "دو عدد" in res["message"]
    assert session.jooyeshgar_buy_offer_draft["stage"] == "confirm"
    call.assert_not_awaited()


@pytest.mark.asyncio
async def test_optional_proceed_phrase_advances_to_readback():
    tool, call = make_tool(JooyeshgarBuyOffer, BUY_OFFER, {})
    session = CallSession(call_id="call", caller_channel_id="call", pre_call_results={CALLER_KNOWN: "no"})
    context = SimpleNamespace(
        call_id="call", caller_number="09134751376", user_input_recorded=True,
        user_input="علیرضا رضایی هستم", get_session=AsyncMock(return_value=session),
    )
    opt = await tool.execute({"title": "اسیلوسکوپ", "first_name": "علیرضا رضایی"}, context)
    assert session.jooyeshgar_buy_offer_draft["stage"] == "optional"
    session.conversation_history = [{"role": "assistant", "content": opt["message"]}]

    context.user_input = "بله ثبت کنید"
    assert tool.matches_pending_confirmation(session, context.user_input)
    session.conversation_history.append({"role": "user", "content": context.user_input})
    res = await tool.execute({}, context)
    assert "بفرمایید استان" not in res["message"]
    assert "اسیلوسکوپ" in res["message"]
    assert "علیرضا رضایی" in res["message"]
    assert "ثبت کنم" in res["message"]
    assert session.jooyeshgar_buy_offer_draft["stage"] == "confirm"
    call.assert_not_awaited()


@pytest.mark.asyncio
async def test_readback_normalizes_digits_and_model_codes_while_preserving_raw_args():
    tool, call = make_tool(JooyeshgarBuyOffer, BUY_OFFER, {
        "structuredContent": {"message": "درخواست ثبت شد."},
    })
    session = CallSession(call_id="call", caller_channel_id="call", pre_call_results={CALLER_KNOWN: "yes"})
    context = SimpleNamespace(
        call_id="call", caller_number="09134751376", user_input_recorded=True,
        user_input="درخواست خرید 2D15P دو عدد", get_session=AsyncMock(return_value=session),
    )
    readback = await tool.execute({"title": "2D15P", "details": "۲ عدد کابل USB"}, context)
    assert "دو دی پانزده پی" in readback["message"]
    assert "دو عدد کابل یو اس بی" in readback["message"]
    assert "2D15P" not in readback["message"]
    assert "۲" not in readback["message"]

    session.conversation_history = [
        {"role": "assistant", "content": readback["message"]},
        {"role": "user", "content": "بله"},
    ]
    context.user_input = "بله"
    res = await tool.execute({}, context)
    assert res["message"] == "درخواست ثبت شد."
    assert call.await_args.kwargs["arguments"] == {
        "caller_number": "09134751376",
        "title": "2D15P",
        "details": "۲ عدد کابل USB",
    }


def test_is_buy_offer_turn_matches_active_draft_and_initiation():
    import time as _time
    from src.tools.jooyeshgar_mcp import BUY_OFFER_SUGGESTION

    session = CallSession(call_id="call", caller_channel_id="call")
    assert JooyeshgarBuyOffer.is_buy_offer_turn(session, "می‌خوام درخواست خرید ثبت کنم")
    assert not JooyeshgarBuyOffer.is_buy_offer_turn(session, "ساعت کاری شرکت چیه؟")

    session.conversation_history = [{"role": "assistant", "content": BUY_OFFER_SUGGESTION}]
    assert JooyeshgarBuyOffer.is_buy_offer_turn(session, "بله")

    session.jooyeshgar_buy_offer_draft = {
        "stage": "optional", "arguments": {"title": "فیلتر"},
        "question": "q", "expires": _time.monotonic() + 60,
    }
    assert JooyeshgarBuyOffer.is_buy_offer_turn(session, "از اصفهانم")
    assert JooyeshgarBuyOffer.is_buy_offer_turn(session, "نه")
    assert not JooyeshgarBuyOffer.is_buy_offer_turn(session, "منصرف شدم")

    session.jooyeshgar_buy_offer_draft["stage"] = "confirm"
    assert JooyeshgarBuyOffer.is_buy_offer_turn(session, "بله ثبت کنید")
    assert not JooyeshgarBuyOffer.is_buy_offer_turn(session, "نه ممنون")


@pytest.mark.parametrize(("results", "expected"), [
    ({CALLER_KNOWN: "yes", FIRST_NAME: "نام نمونه"}, "به یک حساب در جویشگر وصله"),
    ({CALLER_KNOWN: "no"}, "حسابی در جویشگر پیدا نکردم"),
    ({}, "نتیجهٔ استعلام این شماره رو ندارم"),
])
def test_direct_account_questions_follow_the_lookup_status(results, expected):
    from src.tools.jooyeshgar_mcp import caller_identity_reply, is_caller_identity_question

    for question in (
        "یعنی که این شماره ثبت نشده توی سایتتون",
        "شماره من توی سایتتون ثبت شده؟",
        "شمارم چی شمارمو نمیدونی چنده",
        "آیا من کانسی توی جویشگر دارم؟",
        "آیا من توی جویشگر حساب کاربری دارم؟",
    ):
        assert is_caller_identity_question(question)
        reply = caller_identity_reply(question, results)
        assert expected in reply
        assert "نام نمونه" not in reply
    for question in (
        "سلام اسم و فامیل منو میدونید چیه",
        "سلام اسم و فامیلی منو میدونی چیه",
        "میشه اسم و فامیلم رو بگید",
        "سلام، اسم فامیلی منو می‌دونید چیه؟",
    ):
        assert is_caller_identity_question(question)
        reply = caller_identity_reply(question, results)
        assert ("نام نمونه" if results.get(CALLER_KNOWN) == "yes" else expected) in reply
    assert not is_caller_identity_question("اسم و فامیل مدیر فروش چیه؟")
    assert caller_identity_reply("شماره فروش چنده؟", results) is None


def test_account_name_question_reads_the_full_name_returned_by_lookup():
    from src.tools.jooyeshgar_mcp import caller_identity_reply

    prompt = "اسم و فامیلم رو بگو"
    assert caller_identity_reply(prompt, {CALLER_KNOWN: "yes", FIRST_NAME: "رضا", REGISTERED_NAME: "رضا احمدی"}) == (
        "نام ثبت‌شده برای شمارهٔ این تماس رضا احمدی است."
    )
    assert "رضا احمدی" not in caller_identity_reply(prompt, {CALLER_KNOWN: "no", REGISTERED_NAME: "رضا احمدی"})


def test_model_guidance_contains_the_current_calls_supported_caller_id_fields():
    from src.tools.jooyeshgar_mcp import INTERNAL_EXTENSION, INTERNAL_LABEL, caller_lookup_guidance

    guidance = caller_lookup_guidance({
        CALLER_KNOWN: "yes", FIRST_NAME: "رضا", REGISTERED_NAME: "رضا احمدی",
        "other_account_details": "not part of caller ID",
    }, "+1 (202) 555-0147")
    assert json.loads(guidance.partition("دادهٔ همین تماس: ")[2]) == {
        "account_matched": True,
        "first_name": "رضا",
        "registered_name": "رضا احمدی",
        "caller_number": "+12025550147",
    }
    unresolved = caller_lookup_guidance({REGISTERED_NAME: "رضا احمدی"}, "anonymous")
    assert json.loads(unresolved.partition("دادهٔ همین تماس: ")[2]) == {}
    internal = caller_lookup_guidance({INTERNAL_EXTENSION: "13", INTERNAL_LABEL: "خط پذیرش"}, "13")
    assert json.loads(internal.partition("دادهٔ همین تماس: ")[2]) == {
        "internal_extension": "13",
        "internal_label": "خط پذیرش",
    }


def test_own_number_question_reads_only_this_calls_number():
    from src.tools.jooyeshgar_mcp import caller_identity_reply

    assert caller_identity_reply("شماره من چنده؟", {}, "+1 (202) 555-0147") == (
        "شماره‌ای که باهاش تماس گرفتید اینه: مثبت، یک، دو، صفر، دو، پنج، پنج، پنج، صفر، یک، چهار، هفت."
    )
    assert caller_identity_reply("شماره فروش چنده؟", {}, "+1 (202) 555-0147") is None


@pytest.mark.parametrize(("utterance", "expected"), [
    ("نه، اسم کامل من رضا احمدی است", ("name", "رضا احمدی")),
    ("اسم و فامیلم رو به مریم رضایی تغییر بده", ("name", "مریم رضایی")),
    ("فامیلم احمدی است", ("full_name_needed", "")),
    ("شماره تماس جایگزین ۰۹۱۲ ۳۴۵ ۶۷۸۹ هست", ("contact_number", "09123456789")),
    ("شماره تماس جایگزین صفر نه یک دو سه چهار پنج شیش هفت هشت نه", ("contact_number", "09123456789")),
    ("شماره تماس جایگزین ۰۹۱۲", ("invalid_number", "")),
    ("می‌خوام اطلاعات حسابم رو اصلاح کنم", ("profile", "")),
    ("اسم فامیلی منو می‌دونید چیه؟", None),
    ("اسم منو بگو", None),
    ("شماره تماس جایگزین چنده؟", None),
    ("اسم من رضا است ولی الان به فروش وصلم کن", None),
])
def test_caller_can_correct_details_for_the_current_call(utterance, expected):
    from src.tools.jooyeshgar_mcp import caller_detail_correction

    assert caller_detail_correction(utterance) == expected


@pytest.mark.asyncio
async def test_guest_buy_offer_can_use_name_already_corrected_in_this_call():
    tool, call = make_tool(JooyeshgarBuyOffer, BUY_OFFER, {})
    session = CallSession(call_id="call", caller_channel_id="call", jooyeshgar_call_name="مریم رضایی")
    context = SimpleNamespace(
        call_id="call", caller_number="09121234567", user_input_recorded=True,
        user_input="درخواست خرید دارم", get_session=AsyncMock(return_value=session),
    )
    reply = await tool.execute({"title": "اسیلوسکوپ", "details": "۱ عدد", "province": "تهران"}, context)
    assert "مریم رضایی" in reply["message"]
    assert session.jooyeshgar_buy_offer_draft["arguments"]["caller_number"] == context.caller_number
    call.assert_not_awaited()


def test_corrected_contact_number_and_caller_id_have_separate_voice_answers():
    from src.tools.jooyeshgar_mcp import caller_identity_reply

    caller_id = "+12025550147"
    assert caller_identity_reply("شماره تماس من چنده؟", {}, caller_id, contact_number="+12025550148").endswith("هفت.")
    assert caller_identity_reply("شماره تماس جایگزین چنده؟", {}, caller_id, contact_number="+12025550148").endswith("هشت.")
    assert "مریم رضایی" in caller_identity_reply("من کی هستم", {}, caller_id, call_name="مریم رضایی")


@pytest.mark.asyncio
async def test_registered_caller_readback_includes_name_city_model_and_details_then_confirms_once():
    tool, call = make_tool(JooyeshgarBuyOffer, BUY_OFFER, {"structuredContent": {"message": "درخواست ثبت شد."}})
    session = CallSession(call_id="call", caller_channel_id="call", pre_call_results={
        CALLER_KNOWN: "yes", FIRST_NAME: "علیرضا", REGISTERED_NAME: "علیرضا احمدی",
    })
    context = SimpleNamespace(
        call_id="call", caller_number="09121234567", user_input_recorded=True,
        user_input="درخواست خرید برد دارم", get_session=AsyncMock(return_value=session),
    )
    args = {"title": "برد مدل NodeMCU", "city": "شیراز", "details": "۲ عدد"}
    readback = await tool.execute(args, context)
    for field in ("علیرضا احمدی", "مدل", "شیراز", "دو عدد", "بله یا نه؟"):
        assert field in readback["message"]

    for utterance, changes, expected in (
        ("با چه اسم و فامیلی؟", {}, "به نام «علیرضا احمدی»"),
        ("نه، نکرد.", {}, "ثبتش بکنید"),
        ("همین خوبه به نظرم", args, "همین درخواست با اطلاعاتی که خوندم"),
    ):
        context.user_input = utterance
        session.conversation_history = [
            {"role": "assistant", "content": readback["message"]},
            {"role": "user", "content": utterance},
        ]
        readback = await tool.execute(changes, context)
        assert expected in readback["message"]
        call.assert_not_awaited()

    context.user_input = "بله بله"
    session.conversation_history = [
        {"role": "assistant", "content": readback["message"]},
        {"role": "user", "content": context.user_input},
    ]
    assert (await tool.execute({}, context))["message"] == "درخواست ثبت شد."
    assert call.await_args.kwargs["arguments"] == {
        "caller_number": "09121234567", "title": "برد مدل NodeMCU", "details": "۲ عدد، شهر: شیراز",
    }
    await tool.execute({}, context)
    call.assert_awaited_once()


@pytest.mark.parametrize(("text", "title"), [
    ("ثبت درخواست خرید برد مدل NodeMCU", "برد مدل NodeMCU"),
    ("لطفاً ثبت درخواست خرید اسیلوسکوپ رو ثبت کنید.", "اسیلوسکوپ"),
    ("ثبت درخواست خرید برد نود در شهر شیراز", None),
    ("ثبت درخواست خرید برد نود، دو عدد از شیراز", None),
    ("ثبت درخواست خرید همون رو ثبت کن", None),
    ("آیا ثبت درخواست خرید اسیلوسکوپ ممکنه؟", None),
    ("ثبت درخواست خرید", None),
])
def test_plain_buy_request_has_a_narrow_direct_parser(text, title):
    from src.tools.jooyeshgar_mcp import direct_buy_request_title

    assert direct_buy_request_title(text) == title


def test_split_order_registration_phrase_marks_buy_offer_turn():
    session = CallSession(call_id="call", caller_channel_id="call")
    for phrase in ("می‌تونم سفارش ثبت کنم؟", "سفارش ثبت کنید", "سفارشی بدم"):
        assert JooyeshgarBuyOffer.is_buy_offer_turn(session, phrase) is True
