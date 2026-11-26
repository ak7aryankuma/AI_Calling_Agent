"""
test_phase17_1_property_filtering.py — Phase 17.1 Property Search Filtering Regressions

Validates end-to-end authoritative property constraint enforcement across:
- Extraction (including hyphenated/spoken bedrooms, studio vs apartment, Villanova vs villa)
- Tool execution (property_search_tool)
- LangGraph state & multi-turn filter accumulation
- No unrelated fallback results when constraints match or yield 0 results
- Post-generation LLM verification & result-count consistency
- Voice transcript normalization & spoken summary count matching
"""

from __future__ import annotations

import re
import sqlite3
from unittest.mock import patch

import pytest
from langgraph.checkpoint.sqlite import SqliteSaver

from app.agents.graph import create_agent_graph, run_agent_turn
from app.agents.nodes import _validate_property_search_response
from app.agents.routing import (
    extract_search_parameters,
    preprocess_messy_speech,
)
from app.agents.tool_selector import select_tool_plan, update_search_filters
from app.agents.tools import property_search_tool
from app.services.llm_service import LLMError, LLMService
from app.services.voice_formatter import format_property_summary
from app.services.voice_orchestrator import normalize_speech_transcript


@pytest.fixture
def isolated_graph():
    """Isolated in-memory LangGraph checkpointer so tests never touch production DBs."""
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return create_agent_graph(checkpointer=saver)


def _mock_llm_text(content: str) -> dict:
    return {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1700000000,
        "model": "test-model",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 50, "completion_tokens": 50, "total_tokens": 100},
    }


# ---------------------------------------------------------------------------
# 1. Exact Type & Bedroom Extraction Regressions
# ---------------------------------------------------------------------------

class TestParameterExtractionPrecision:
    def test_2br_apartment_all_variants(self):
        variants = [
            "I am looking for 2 bedroom apartment",
            "I am looking for a 2 bedroom apartment",
            "Yes, I am looking for two-bedroom apartment.",
            "looking for 2-bedroom apartments",
            "show me two bedroom apartment",
            "2br apartment",
        ]
        for q in variants:
            params = extract_search_parameters(q)
            assert params.get("property_type") == "apartment", f"Failed type for: {q}"
            assert params.get("bedrooms") == 2, f"Failed bedrooms for: {q}"

    def test_3br_apartment_extraction(self):
        params = extract_search_parameters("I want a 3 bedroom apartment")
        assert params.get("property_type") == "apartment"
        assert params.get("bedrooms") == 3

    def test_studio_and_studio_apartment(self):
        for q in ("looking for a studio", "show me studio apartment", "24/7 accessible studio flat"):
            params = extract_search_parameters(q)
            assert params.get("property_type") == "studio", f"Expected studio for: {q}"
            assert params.get("bedrooms") == 0, f"Expected bedrooms=0 for: {q}"

    def test_villa_vs_apartment_and_villanova(self):
        villa_params = extract_search_parameters("Show me a 4 bedroom villa")
        assert villa_params.get("property_type") == "villa"
        assert villa_params.get("bedrooms") == 4

        apt_params = extract_search_parameters("Show me a 2 bedroom apartment")
        assert apt_params.get("property_type") == "apartment"
        assert apt_params.get("bedrooms") == 2

        villanova_params = extract_search_parameters("2 bedroom townhouse in Villanova")
        assert villanova_params.get("property_type") == "townhouse"
        assert villanova_params.get("location") == "Villanova"
        assert villanova_params.get("bedrooms") == 2

    def test_voice_stt_homophone_normalization(self):
        assert extract_search_parameters(
            normalize_speech_transcript("I am looking for two by two department.")
        ) == {"property_type": "apartment", "bedrooms": 2}
        assert extract_search_parameters(
            normalize_speech_transcript("I want to-bedroom apartment")
        ) == {"property_type": "apartment", "bedrooms": 2}
        assert "2 bedroom" in preprocess_messy_speech("two-bedroom apartment")


# ---------------------------------------------------------------------------
# 2. Authoritative Tool & End-to-End Agent Filtering
# ---------------------------------------------------------------------------

class TestPropertySearchFilteringE2E:
    def test_2br_apartment_excludes_villas_studios_townhouses_penthouses(self, isolated_graph):
        with patch.object(LLMService, "generate_chat_completion", side_effect=LLMError("offline")):
            res = run_agent_turn("p17_2br_apt", "I am looking for 2 bedroom apartment", graph=isolated_graph)

        props = res["retrieved_properties"]
        assert len(props) == 3
        assert {p["property_id"] for p in props} == {"EV-001", "EV-013", "EV-018"}
        assert all(p["property_type"] == "apartment" and p["bedrooms"] == 2 for p in props)
        text = res["response"].lower()
        for forbidden in ("villa", "studio", "townhouse", "penthouse", "4-bedroom", "3-bedroom", "1-bedroom"):
            assert forbidden not in text

    def test_3br_apartment_strict_filtering(self, isolated_graph):
        with patch.object(LLMService, "generate_chat_completion", side_effect=LLMError("offline")):
            res = run_agent_turn("p17_3br_apt", "Show me 3 bedroom apartments", graph=isolated_graph)

        props = res["retrieved_properties"]
        assert len(props) == 3
        assert {p["property_id"] for p in props} == {"EV-010", "EV-022", "EV-029"}
        assert all(p["property_type"] == "apartment" and p["bedrooms"] == 3 for p in props)

    def test_studio_strict_filtering(self, isolated_graph):
        with patch.object(LLMService, "generate_chat_completion", side_effect=LLMError("offline")):
            res = run_agent_turn("p17_studio", "I want a studio apartment", graph=isolated_graph)

        props = res["retrieved_properties"]
        assert len(props) == 5
        assert {p["property_id"] for p in props} == {"EV-003", "EV-008", "EV-015", "EV-027", "EV-031"}
        assert all(p["property_type"] == "studio" and p["bedrooms"] == 0 for p in props)
        assert "5" in res["response"] or "five" in res["response"].lower()

    def test_exact_bedroom_filtering_across_types(self, isolated_graph):
        with patch.object(LLMService, "generate_chat_completion", side_effect=LLMError("offline")):
            res = run_agent_turn("p17_4br_villa", "Find a 4 bedroom villa", graph=isolated_graph)

        props = res["retrieved_properties"]
        assert len(props) == 2
        assert {p["property_id"] for p in props} == {"EV-002", "EV-016"}
        assert all(p["property_type"] == "villa" and p["bedrooms"] == 4 for p in props)

    def test_combined_type_bedroom_location(self, isolated_graph):
        with patch.object(LLMService, "generate_chat_completion", side_effect=LLMError("offline")):
            res = run_agent_turn(
                "p17_type_bed_loc",
                "Find 2 bedroom apartment in Dubai Marina",
                graph=isolated_graph,
            )

        props = res["retrieved_properties"]
        assert len(props) == 1
        assert props[0]["property_id"] == "EV-001"
        assert props[0]["property_type"] == "apartment"
        assert props[0]["bedrooms"] == 2
        assert "Dubai Marina" in props[0]["location"]

    def test_combined_type_bedroom_price(self, isolated_graph):
        with patch.object(LLMService, "generate_chat_completion", side_effect=LLMError("offline")):
            res = run_agent_turn(
                "p17_type_bed_price",
                "2 bedroom apartment under 120,000 AED",
                graph=isolated_graph,
            )

        props = res["retrieved_properties"]
        assert len(props) == 2
        assert {p["property_id"] for p in props} == {"EV-001", "EV-013"}
        assert all(p["property_type"] == "apartment" and p["bedrooms"] == 2 and p["price"] <= 120000 for p in props)

    def test_no_match_constrained_search_returns_zero_without_unrelated_fallback(self, isolated_graph):
        res = run_agent_turn(
            "p17_nomatch",
            "I am looking for a 2 bedroom apartment in Dubai Marina under 40,000 AED",
            graph=isolated_graph,
        )
        assert res["retrieved_properties"] == []
        assert res.get("total_matches") == 0
        text = res["response"].lower()
        assert "0 matching" in text or "no matching" in text
        for unrelated in ("villa", "studio", "townhouse", "penthouse"):
            assert unrelated not in text

    def test_invalid_property_type_tool_returns_empty_instead_of_dropping_filter(self):
        res = property_search_tool({"property_type": "bungalow", "bedrooms": 2})
        assert res["total_matches"] == 0
        assert res["properties"] == []

    def test_empty_llm_tool_plan_cannot_dump_unfiltered_catalog(self):
        empty_llm_plan = _mock_llm_text(
            '{"requires_tools": true, "intent": "property_search", "tool_plan": [{"tool_name": "property_search", "parameters": {}, "reason": "empty"}]}'
        )
        with patch.object(LLMService, "generate_chat_completion", return_value=empty_llm_plan):
            plan = select_tool_plan("Looking for 2-bedroom apartment", {})
        assert plan.intent == "property_search"
        assert plan.tool_plan[0].parameters == {"property_type": "apartment", "bedrooms": 2}

        # When truly unparsed constraint tokens appear and LLM returns {}, clarify instead of dumping 32 props
        with patch("app.agents.tool_selector.plan_tools_deterministic", return_value=None), patch.object(
            LLMService, "generate_chat_completion", return_value=empty_llm_plan
        ):
            vague_plan = select_tool_plan("looking for a cozy chalet loft bungalow", {})
        assert vague_plan.requires_tools is False
        assert vague_plan.intent == "clarification_required"


# ---------------------------------------------------------------------------
# 3. Multi-Turn Cumulative Refinement
# ---------------------------------------------------------------------------

class TestMultiTurnPropertyRefinement:
    def test_multi_turn_narrowing_exact_sequence(self, isolated_graph):
        with patch.object(LLMService, "generate_chat_completion", side_effect=LLMError("offline")):
            t1 = run_agent_turn("p17_multi_1", "I want a 2 bedroom apartment", graph=isolated_graph)
            assert {p["property_id"] for p in t1["retrieved_properties"]} == {"EV-001", "EV-013", "EV-018"}
            assert t1["property_search_params"] == {"property_type": "apartment", "bedrooms": 2}

            t2 = run_agent_turn("p17_multi_1", "show me in Dubai Marina", graph=isolated_graph)
            assert [p["property_id"] for p in t2["retrieved_properties"]] == ["EV-001"]
            assert t2["property_search_params"]["property_type"] == "apartment"
            assert t2["property_search_params"]["bedrooms"] == 2
            assert t2["property_search_params"]["location"] == "Dubai Marina"

            t3 = run_agent_turn("p17_multi_1", "under 120,000", graph=isolated_graph)
            assert [p["property_id"] for p in t3["retrieved_properties"]] == ["EV-001"]
            assert t3["property_search_params"]["max_price"] == 120000.0

            # Tightening below cheapest match drops cleanly to 0 matches and clears stale active_property_id
            t4 = run_agent_turn("p17_multi_1", "under 40,000", graph=isolated_graph)
            assert t4["retrieved_properties"] == []
            assert t4["active_property_id"] is None


# ---------------------------------------------------------------------------
# 4. Result-Count Consistency & Anti-Hallucination Enforcement
# ---------------------------------------------------------------------------

class TestResultCountConsistency:
    def test_llm_wrong_count_or_broadened_type_is_replaced(self, isolated_graph):
        # Simulated bad 3B LLM response claiming "2 options" and hallucinating a 4BR villa
        bad_llm = _mock_llm_text(
            "I found 2 options for you:\n"
            "1. Two-bedroom apartment in Dubai Marina for AED 110,000.\n"
            "2. Four-bedroom villa in Palm Jumeirah for AED 18,500,000."
        )
        with patch.object(LLMService, "generate_chat_completion", return_value=bad_llm):
            res = run_agent_turn("p17_guard_llm", "I am looking for 2 bedroom apartment", graph=isolated_graph)

        props = res["retrieved_properties"]
        assert len(props) == 3
        text = res["response"]
        # Must report exact count 3 (never 2) and list all 3 presented locations & prices
        assert "3" in text
        assert "I found 2" not in text
        assert "villa" not in text.lower()
        assert "Dubai Marina" in text and "110,000" in text
        assert "Deira" in text and "55,000" in text
        assert "DIFC" in text and "230,000" in text

    def test_format_property_summary_count_equals_presented_items(self):
        props_5 = property_search_tool({"property_type": "apartment", "bedrooms": 1}, limit=5)["properties"]
        assert len(props_5) == 5

        summary = format_property_summary(props_5)
        assert "I found 5 matching options" in summary
        assert "Here are 3" not in summary
        for p in props_5:
            price_str = f"{int(p['price']):,}"
            assert p["location"] in summary
            assert price_str in summary

    def test_validator_rejects_invented_price_or_flipped_rent_sale(self):
        props = property_search_tool({"property_type": "apartment", "bedrooms": 2})["properties"]
        bad_buy = (
            "I found 3 options: Dubai Marina AED 110,000, Deira AED 55,000, "
            "and DIFC AED 230,000 available to buy."
        )
        ok, reason = _validate_property_search_response(bad_buy, props, {"property_type": "apartment", "bedrooms": 2})
        assert ok is False
        assert "rent" in reason.lower() or "sale" in reason.lower()

        bad_price = (
            "I found 3 options: Dubai Marina AED 110,000, Deira AED 55,000, "
            "DIFC AED 230,000, plus a penthouse for AED 999,000."
        )
        ok2, _ = _validate_property_search_response(bad_price, props, {"property_type": "apartment", "bedrooms": 2})
        assert ok2 is False
