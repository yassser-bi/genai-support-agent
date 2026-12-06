"""Vérifie la traduction du format neutre vers chaque API fournisseur (sans appel réseau)."""

import json
from types import SimpleNamespace

from agent.llm.anthropic_client import AnthropicClient, to_anthropic_messages
from agent.llm.base import Message, ToolCall, ToolSpec
from agent.llm.bedrock_client import BedrockClient, to_bedrock_messages
from agent.llm.openai_client import OpenAICompatibleClient, to_openai_messages

HISTORY = [
    Message("user", "Où est CMD-10001 ?"),
    Message("assistant", None, [ToolCall("t1", "get_order_status", {"order_id": "CMD-10001"}), ToolCall("t2", "x", {})]),
    Message("tool", '{"status": "expédiée"}', tool_call_id="t1", name="get_order_status"),
    Message("tool", "{}", tool_call_id="t2", name="x"),
]
TOOLS = [ToolSpec("get_order_status", "statut", {"type": "object", "properties": {}})]


def test_openai_format():
    msgs = to_openai_messages("sys", HISTORY)
    assert msgs[0] == {"role": "system", "content": "sys"}
    assert json.loads(msgs[2]["tool_calls"][0]["function"]["arguments"]) == {"order_id": "CMD-10001"}
    assert msgs[3]["role"] == "tool" and msgs[3]["tool_call_id"] == "t1"


def test_anthropic_groups_tool_results():
    msgs = to_anthropic_messages(HISTORY)
    assert len(msgs) == 3  # user, assistant, user(2 tool_result)
    assert [b["tool_use_id"] for b in msgs[2]["content"]] == ["t1", "t2"]
    assert msgs[1]["content"][0]["type"] == "tool_use"


def test_bedrock_format():
    msgs = to_bedrock_messages(HISTORY)
    assert len(msgs) == 3
    assert msgs[1]["content"][0]["toolUse"]["name"] == "get_order_status"
    assert msgs[2]["content"][1]["toolResult"]["toolUseId"] == "t2"


def test_openai_client_parses_tool_calls():
    fake_resp = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=None,
                    tool_calls=[
                        SimpleNamespace(
                            id="c1", function=SimpleNamespace(name="get_order_status", arguments='{"order_id": "CMD-1"}')
                        )
                    ],
                )
            )
        ],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
    )
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: fake_resp)))
    out = OpenAICompatibleClient(client, "gpt").chat("sys", HISTORY[:1], TOOLS)
    assert out.tool_calls[0].arguments == {"order_id": "CMD-1"} and out.usage.input_tokens == 10


def test_anthropic_client_parses_blocks():
    resp = SimpleNamespace(
        content=[
            SimpleNamespace(type="text", text="Je vérifie."),
            SimpleNamespace(type="tool_use", id="u1", name="get_order_status", input={"order_id": "CMD-1"}),
        ],
        usage=SimpleNamespace(input_tokens=12, output_tokens=7),
    )
    captured = {}
    client = SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: captured.update(kw) or resp))
    out = AnthropicClient(client, "claude").chat("sys", HISTORY[:1], TOOLS)
    assert out.text == "Je vérifie." and out.tool_calls[0].id == "u1"
    assert captured["tools"][0]["input_schema"] == TOOLS[0].parameters


def test_bedrock_client_parses_response():
    resp = {
        "output": {
            "message": {"content": [{"toolUse": {"toolUseId": "b1", "name": "get_order_status", "input": {"order_id": "CMD-1"}}}]}
        },
        "usage": {"inputTokens": 3, "outputTokens": 4},
    }
    captured = {}
    client = SimpleNamespace(converse=lambda **kw: captured.update(kw) or resp)
    out = BedrockClient(client, "anthropic.claude").chat("sys", HISTORY[:1], TOOLS)
    assert out.tool_calls[0].name == "get_order_status" and out.usage.output_tokens == 4
    assert captured["toolConfig"]["tools"][0]["toolSpec"]["name"] == "get_order_status"
