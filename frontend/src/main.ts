import { api, type ChatResponse, type TraceStep } from "./api";
import "./style.css";

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const messages = $<HTMLElement>("messages");
const form = $<HTMLFormElement>("form");
const input = $<HTMLInputElement>("input");
const status = $<HTMLSpanElement>("status");

let sessionId: string | undefined;

function addMessage(role: "user" | "assistant", text: string, extra?: HTMLElement): HTMLElement {
  const el = document.createElement("div");
  el.className = `msg ${role}`;
  const p = document.createElement("p");
  p.textContent = text; // textContent : pas d'injection HTML
  el.append(p);
  if (extra) el.append(extra);
  messages.append(el);
  messages.scrollTop = messages.scrollHeight;
  return el;
}

function renderTrace(res: ChatResponse): HTMLElement {
  const details = document.createElement("details");
  const summary = document.createElement("summary");
  const tokens = res.usage.input_tokens + res.usage.output_tokens;
  summary.textContent = `${res.trace.length} étape(s) · ${res.steps} appel(s) LLM · ${tokens} tokens`;
  details.append(summary);
  res.trace.forEach((t: TraceStep) => {
    const row = document.createElement("pre");
    row.className = t.type === "guardrail" ? "guard" : "tool";
    const args = Object.keys(t.arguments).length ? JSON.stringify(t.arguments) : "";
    row.textContent = `${t.type === "guardrail" ? "🛡️" : "🔧"} ${t.name}${args ? " " + args : ""}\n→ ${t.result}`;
    details.append(row);
  });
  return details;
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const text = input.value.trim();
  if (!text) return;
  input.value = "";
  addMessage("user", text);
  const pending = addMessage("assistant", "…");
  try {
    const res = await api.chat(text, sessionId);
    sessionId = res.session_id;
    pending.remove();
    const el = addMessage("assistant", res.answer, res.trace.length ? renderTrace(res) : undefined);
    if (res.blocked) el.classList.add("blocked");
  } catch (err) {
    pending.querySelector("p")!.textContent = `Erreur : ${(err as Error).message}`;
  }
});

$<HTMLButtonElement>("reset").addEventListener("click", async () => {
  if (sessionId) await api.reset(sessionId).catch(() => undefined);
  sessionId = undefined;
  messages.replaceChildren();
});

api
  .health()
  .then((h) => (status.textContent = `LLM : ${h.llm} · ${h.tools.length} outils`))
  .catch(() => (status.textContent = "API hors ligne"));
