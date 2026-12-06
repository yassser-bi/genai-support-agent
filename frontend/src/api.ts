// Client typé de l'API FastAPI

export interface TraceStep {
  type: "tool_call" | "guardrail";
  name: string;
  arguments: Record<string, unknown>;
  result: string;
  duration_ms: number;
}

export interface ChatResponse {
  session_id: string;
  answer: string;
  blocked: boolean;
  steps: number;
  trace: TraceStep[];
  usage: { input_tokens: number; output_tokens: number };
}

export interface Health {
  status: string;
  llm: string;
  tools: string[];
}

const BASE = import.meta.env.VITE_API_URL ?? "/api";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!res.ok) throw new Error(`${res.status} ${await res.text()}`);
  return res.json() as Promise<T>;
}

export const api = {
  health: () => request<Health>("/health"),
  chat: (message: string, sessionId?: string) =>
    request<ChatResponse>("/chat", {
      method: "POST",
      body: JSON.stringify({ message, session_id: sessionId }),
    }),
  reset: (sessionId: string) => request<{ status: string }>(`/sessions/${sessionId}`, { method: "DELETE" }),
};
