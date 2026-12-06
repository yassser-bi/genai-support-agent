"""Client AWS Bedrock — API Converse (Claude, Mistral, LLaMA... hébergés sur AWS)."""
from agent.llm.base import LLMResponse, Message, ToolCall, ToolSpec, Usage


def to_bedrock_messages(messages: list[Message]) -> list[dict]:
    out: list[dict] = []
    for m in messages:
        if m.role == "tool":
            block = {"toolResult": {"toolUseId": m.tool_call_id, "content": [{"text": m.content or ""}]}}
            if out and out[-1]["role"] == "user" and all("toolResult" in b for b in out[-1]["content"]):
                out[-1]["content"].append(block)
            else:
                out.append({"role": "user", "content": [block]})
        elif m.role == "assistant":
            content: list[dict] = [{"text": m.content}] if m.content else []
            content += [{"toolUse": {"toolUseId": tc.id, "name": tc.name, "input": tc.arguments}} for tc in m.tool_calls]
            out.append({"role": "assistant", "content": content})
        else:
            out.append({"role": "user", "content": [{"text": m.content or ""}]})
    return out


class BedrockClient:
    name = "bedrock"

    def __init__(self, client, model: str, temperature: float = 0.0, max_tokens: int = 1024):
        self.client = client  # boto3.client("bedrock-runtime")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def chat(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> LLMResponse:
        kwargs = {
            "modelId": self.model,
            "system": [{"text": system}],
            "messages": to_bedrock_messages(messages),
            "inferenceConfig": {"temperature": self.temperature, "maxTokens": self.max_tokens},
        }
        if tools:
            kwargs["toolConfig"] = {
                "tools": [
                    {"toolSpec": {"name": t.name, "description": t.description, "inputSchema": {"json": t.parameters}}}
                    for t in tools
                ]
            }
        resp = self.client.converse(**kwargs)
        texts, calls = [], []
        for block in resp["output"]["message"]["content"]:
            if "text" in block:
                texts.append(block["text"])
            elif "toolUse" in block:
                tu = block["toolUse"]
                calls.append(ToolCall(id=tu["toolUseId"], name=tu["name"], arguments=tu.get("input", {})))
        u = resp.get("usage", {})
        return LLMResponse(
            text="\n".join(texts) or None,
            tool_calls=calls,
            usage=Usage(input_tokens=u.get("inputTokens", 0), output_tokens=u.get("outputTokens", 0)),
        )
