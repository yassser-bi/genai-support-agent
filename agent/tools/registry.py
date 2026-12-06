"""Registre d'outils : génère automatiquement le JSON Schema à partir des signatures
Python (via Pydantic) et valide les arguments produits par le LLM avant exécution."""
import inspect
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, get_type_hints

from pydantic import BaseModel, ValidationError, create_model

from agent.llm.base import ToolSpec


@dataclass
class Tool:
    name: str
    description: str
    fn: Callable[..., Any]
    args_model: type[BaseModel]

    def spec(self) -> ToolSpec:
        schema = self.args_model.model_json_schema()
        schema.pop("title", None)
        for prop in schema.get("properties", {}).values():
            prop.pop("title", None)
        return ToolSpec(name=self.name, description=self.description, parameters=schema)

    def run(self, arguments: dict[str, Any]) -> str:
        """Exécute l'outil. Les erreurs sont renvoyées au LLM (qui peut se corriger)
        au lieu de faire planter l'agent."""
        try:
            args = self.args_model(**arguments)
            result = self.fn(**args.model_dump())
        except ValidationError as e:
            result = {"error": f"Arguments invalides : {e.errors(include_url=False)}"}
        except Exception as e:  # noqa: BLE001 - toute erreur métier est renvoyée au modèle
            result = {"error": f"{type(e).__name__}: {e}"}
        return result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, default=str)


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def register(self, fn: Callable[..., Any], name: str | None = None) -> Tool:
        hints = get_type_hints(fn, include_extras=True)
        fields = {}
        for pname, param in inspect.signature(fn).parameters.items():
            default = ... if param.default is inspect.Parameter.empty else param.default
            fields[pname] = (hints.get(pname, str), default)
        tool = Tool(
            name=name or fn.__name__,
            description=inspect.cleandoc(fn.__doc__ or ""),
            fn=fn,
            args_model=create_model(f"{fn.__name__}_args", **fields),
        )
        self._tools[tool.name] = tool
        return tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def specs(self) -> list[ToolSpec]:
        return [t.spec() for t in self._tools.values()]

    def __contains__(self, name: str) -> bool:
        return name in self._tools
