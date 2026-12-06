"""Outils métier exposés à l'agent (backend simulé d'un service client e-commerce)."""
import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

from agent.knowledge import KnowledgeBase
from agent.tools.registry import ToolRegistry


class SupportBackend:
    """Simule les systèmes internes (commandes, ticketing). À remplacer par de vraies API."""

    def __init__(self, orders_path: str | Path):
        self.orders = json.loads(Path(orders_path).read_text(encoding="utf-8"))
        self.tickets: dict[str, dict] = {}


def build_registry(kb: KnowledgeBase, backend: SupportBackend) -> ToolRegistry:
    registry = ToolRegistry()

    def search_knowledge_base(query: Annotated[str, Field(description="Question reformulée en mots-clés")]) -> dict:
        """Recherche dans la FAQ et les conditions générales (livraison, retours, paiement, garantie).
        À utiliser pour toute question générale sur les politiques de l'entreprise."""
        return {"results": kb.search(query)}

    def get_order_status(
        order_id: Annotated[str, Field(pattern=r"^CMD-\d{5}$", description="Numéro de commande, format CMD-12345")],
    ) -> dict:
        """Donne le statut et le suivi d'une commande à partir de son numéro."""
        order = backend.orders.get(order_id)
        if not order:
            return {"error": f"Aucune commande trouvée avec le numéro {order_id}."}
        return {"order_id": order_id, **order}

    def create_support_ticket(
        summary: Annotated[str, Field(min_length=5, max_length=500, description="Résumé du problème")],
        category: Literal["livraison", "produit_defectueux", "paiement", "reclamation", "autre"],
        priority: Literal["basse", "normale", "haute"] = "normale",
    ) -> dict:
        """Crée un ticket de support quand le client signale un problème qui nécessite un suivi."""
        ticket_id = f"TCK-{uuid.uuid4().hex[:6].upper()}"
        backend.tickets[ticket_id] = {
            "summary": summary,
            "category": category,
            "priority": priority,
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
        sla = {"haute": "4 heures", "normale": "24 heures", "basse": "72 heures"}[priority]
        return {"ticket_id": ticket_id, "sla": sla}

    def escalate_to_human(reason: Annotated[str, Field(description="Raison du transfert")]) -> dict:
        """Transfère la conversation à un conseiller humain (demande explicite du client,
        situation sensible ou problème que l'assistant ne peut pas résoudre)."""
        return {"status": "transferred", "queue": "service-client-niveau-2", "wait": "environ 5 minutes"}

    for fn in (search_knowledge_base, get_order_status, create_support_ticket, escalate_to_human):
        registry.register(fn)
    return registry
