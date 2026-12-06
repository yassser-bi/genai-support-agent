"""LLM de démonstration à base de règles : permet de lancer l'agent, les tests et la CI
sans clé API. Il imite le comportement d'un vrai LLM qui appelle des outils."""
import json
import re
import uuid

from agent.llm.base import LLMResponse, Message, ToolCall, ToolSpec

ORDER_RE = re.compile(r"\bCMD-\d{5}\b", re.IGNORECASE)
TICKET_WORDS = ("réclamation", "plainte", "ticket", "cassé", "défectueux", "remboursement")
HUMAN_WORDS = ("conseiller", "humain", "agent humain", "parler à quelqu'un")


class DemoClient:
    name = "demo"

    def chat(self, system: str, messages: list[Message], tools: list[ToolSpec]) -> LLMResponse:
        last = messages[-1]
        if last.role == "tool":
            return LLMResponse(text=self._summarize(last))

        text = (last.content or "").lower()
        available = {t.name for t in tools}

        def call(name: str, **args) -> LLMResponse:
            return LLMResponse(text=None, tool_calls=[ToolCall(id=f"call_{uuid.uuid4().hex[:8]}", name=name, arguments=args)])

        if (m := ORDER_RE.search(last.content or "")) and "get_order_status" in available:
            return call("get_order_status", order_id=m.group(0).upper())
        if any(w in text for w in HUMAN_WORDS) and "escalate_to_human" in available:
            return call("escalate_to_human", reason=last.content[:200])
        if any(w in text for w in TICKET_WORDS) and "create_support_ticket" in available:
            return call("create_support_ticket", summary=last.content[:200], category="reclamation", priority="normale")
        if "search_knowledge_base" in available:
            return call("search_knowledge_base", query=last.content)
        return LLMResponse(text="Je suis l'assistant de démonstration. Comment puis-je vous aider ?")

    @staticmethod
    def _summarize(tool_msg: Message) -> str:
        try:
            data = json.loads(tool_msg.content or "{}")
        except json.JSONDecodeError:
            return tool_msg.content or ""
        if tool_msg.name == "search_knowledge_base":
            results = data.get("results", [])
            if not results:
                return "Je n'ai pas trouvé d'information à ce sujet dans notre base de connaissances."
            top = results[0]
            return f"{top['text'].strip()} (source : {top['source']})"
        if tool_msg.name == "get_order_status":
            if "error" in data:
                return data["error"]
            return f"Votre commande {data['order_id']} est « {data['status']} ». {data.get('details', '')}".strip()
        if tool_msg.name == "create_support_ticket":
            return f"J'ai créé le ticket {data['ticket_id']}. Notre équipe vous répondra sous {data['sla']}."
        if tool_msg.name == "escalate_to_human":
            return f"Je vous transfère à un conseiller (file : {data['queue']}, attente estimée : {data['wait']})."
        return json.dumps(data, ensure_ascii=False)
