import json


def test_specs_have_json_schema(registry):
    specs = {s.name: s for s in registry.specs()}
    assert set(specs) == {"search_knowledge_base", "get_order_status", "create_support_ticket", "escalate_to_human"}
    ticket = specs["create_support_ticket"].parameters
    assert ticket["required"] == ["summary", "category"]
    assert "produit_defectueux" in ticket["properties"]["category"]["enum"]
    assert specs["get_order_status"].parameters["properties"]["order_id"]["pattern"]


def test_order_status(registry):
    out = json.loads(registry.get("get_order_status").run({"order_id": "CMD-10001"}))
    assert out["status"] == "expédiée"


def test_invalid_arguments_return_error_instead_of_crash(registry):
    out = json.loads(registry.get("get_order_status").run({"order_id": "12345"}))
    assert "Arguments invalides" in out["error"]
    out = json.loads(registry.get("create_support_ticket").run({"summary": "colis abîmé", "category": "inconnue"}))
    assert "error" in out


def test_ticket_creation(registry, backend):
    out = json.loads(
        registry.get("create_support_ticket").run(
            {"summary": "écran cassé", "category": "produit_defectueux", "priority": "haute"}
        )
    )
    assert out["ticket_id"].startswith("TCK-") and out["sla"] == "4 heures"
    assert out["ticket_id"] in backend.tickets


def test_knowledge_base_retrieval(kb):
    results = kb.search("délai pour retourner un article")
    assert results[0]["source"] == "retours.md"
    assert "14 jours" in results[0]["text"]
