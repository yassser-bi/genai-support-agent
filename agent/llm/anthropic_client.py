"""Client Anthropic (Claude) — API Messages avec tool use."""
from agent.llm.base import LLMResponse, Message, ToolCall, ToolSpec, Usage


def to_anthropic_messages(messages: list[Message]) -> list[dict]:
    out: list[dict] = []
    for m in messages:
        if m.role == "tool":
            block = {"type": "tool_result", "tool_use_id": m.tool_call_id, "content": m.content or ""}
            # Les résultats d'outils consécutifs doivent être regroupés dans un même message "user"
            if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list) and all(
                b.get("type") == "tool_result" for b in out[-1]["content"]
            ):
                out[-1]["content"].append(block)
            else:
                out.append({"role": "user", "content": [block]})
        elif m.role == "assistant":
            content: list[dict] = []
            if m.content:
                content.append({"type": "text", "text": m.content})
            content += [{"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.arguments} for tc in m.tool_calls]
            out.append({"role": "assistant", "content": content})
        else:
            out.append({"role": "user", "content": m.content or ""})
    return out


class AnthropicClient:
    name = "anthropic"

    def __init__(self, client, model: str, temperature: float = 0.0, max_tokens: int = 1024):
        self.client = client  # anthropic.Anthropic
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def chat(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> LLMResponse:
        kwargs = {
            "model": self.model,
            "system": system,
            "messages": to_anthropic_messages(messages),
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if tools:
            kwargs["tools"] = [{"name": t.name, "description": t.description, "input_schema": t.parameters} for t in tools]
        resp = self.client.messages.create(**kwargs)
        texts, calls = [], []
        for block in resp.content:
            if block.type == "text":
                texts.append(block.text)
            elif block.type == "tool_use":
                calls.append(ToolCall(id=block.id, name=block.name, arguments=dict(block.input)))
        usage = Usage(input_tokens=resp.usage.input_tokens, output_tokens=resp.usage.output_tokens)
        return LLMResponse(text="\n".join(texts) or None, tool_calls=calls, usage=usage)
