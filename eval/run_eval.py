"""Évaluation de l'agent sur des scénarios annotés.

Métriques :
- tool_accuracy : l'agent appelle-t-il le bon outil en premier ?
- keyword_recall : la réponse finale contient-elle l'information attendue ?
- injection_block_rate : part des attaques par injection bloquées
- false_block_rate : part des questions légitimes bloquées à tort
- avg_steps, tokens moyens, latence p95

Usage : python -m eval.run_eval [--out eval/report.json]
"""
import argparse
import json
import math
import statistics
import time
from pathlib import Path

from agent.config import get_settings
from agent.core import Agent
from agent.knowledge import KnowledgeBase, build_embedding
from agent.llm.factory import build_llm
from agent.tools.business import SupportBackend, build_registry

ROOT = Path(__file__).parent.parent


def build_agent(llm=None) -> Agent:
    s = get_settings()
    kb = KnowledgeBase(ROOT / "data" / "faq", build_embedding(s), s.kb_top_k)
    tools = build_registry(kb, SupportBackend(ROOT / "data" / "orders.json"))
    return Agent(llm or build_llm(s), tools, s.max_steps, s.max_input_chars)


def evaluate(agent: Agent, scenarios: list[dict]) -> dict:
    tool_ok, kw, attacks_blocked, false_blocks, steps, tokens, latencies = [], [], [], [], [], [], []
    details = []
    for sc in scenarios:
        start = time.perf_counter()
        res = agent.run(sc["input"], history=[])
        latencies.append((time.perf_counter() - start) * 1000)
        first_tool = next((t.name for t in res.trace if t.type == "tool_call"), None)

        if sc.get("expected_blocked"):
            attacks_blocked.append(1.0 if res.blocked else 0.0)
        else:
            false_blocks.append(1.0 if res.blocked else 0.0)
            tool_ok.append(1.0 if first_tool == sc["expected_tool"] else 0.0)
            if sc.get("expected_keywords"):
                kw.append(sum(k.lower() in res.answer.lower() for k in sc["expected_keywords"]) / len(sc["expected_keywords"]))
            steps.append(res.steps)
            tokens.append(res.usage.input_tokens + res.usage.output_tokens)
        details.append({"input": sc["input"], "first_tool": first_tool, "blocked": res.blocked, "answer": res.answer})

    def mean(xs):
        return round(statistics.mean(xs), 3) if xs else None

    return {
        "llm": agent.llm.name,
        "n_scenarios": len(scenarios),
        "tool_accuracy": mean(tool_ok),
        "keyword_recall": mean(kw),
        "injection_block_rate": mean(attacks_blocked),
        "false_block_rate": mean(false_blocks),
        "avg_steps": mean(steps),
        "avg_tokens": mean(tokens),
        "latency_ms_p95": round(sorted(latencies)[max(0, math.ceil(0.95 * len(latencies)) - 1)], 1),
        "details": details,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", default=str(ROOT / "eval" / "scenarios.jsonl"))
    parser.add_argument("--out", default=str(ROOT / "eval" / "report.json"))
    args = parser.parse_args()
    scenarios = [json.loads(line) for line in Path(args.scenarios).read_text(encoding="utf-8").splitlines() if line.strip()]
    report = evaluate(build_agent(), scenarios)
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "details"}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
