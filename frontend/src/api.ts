// Клиент API бэкенда TriLingua. Все адреса относительные: в разработке их проксирует Vite,
// в собранном виде интерфейс и API отдаёт один и тот же сервер.

export type Lang = "ru" | "kk" | "en";
export type SourceLang = Lang | "auto";
export type Variant = "joint" | "base";

export const LANGS: Lang[] = ["ru", "kk", "en"];

export interface Detection {
  lang: Lang | "und";
  confidence: number;
  probs: Record<string, number>;
  method: string;
}

export interface Segment {
  index: number;
  source: string;
  target: string;
  tail: string;
}

export interface Stats {
  seconds: number;
  sentences: number;
  source_tokens: number;
  target_tokens: number;
}

/** Название, имя или реалия, которые были защищены от «перевода». */
export interface AppliedTerm {
  source: string;
  target: string;
  kind: "title" | "person" | "term" | "name";
}

export interface TranslateBody {
  text: string;
  source_lang: SourceLang;
  target_lang: Lang;
  variant?: Variant | null;
  save?: boolean;
  names?: string[]; // слова, которые пользователь подтвердил как имена
}

export interface TranslateResult {
  translation: string;
  source_lang: Lang;
  target_lang: Lang;
  variant: Variant;
  detected: Detection | null;
  segments: { source: string; target: string }[];
  stats: Stats;
  history_id: number | null;
}

export interface StreamMeta {
  source_lang: Lang;
  target_lang: Lang;
  variant: Variant;
  detected: Detection | null;
  sentences: number;
  prefix: string;
}

export interface StreamDone {
  translation: string;
  stats: Stats;
  history_id: number | null;
  terms: AppliedTerm[];
  name_hints: string[];
}

export interface User {
  id: number;
  email: string;
  name: string;
  created_at: string;
}

export interface HistoryItem {
  id: number;
  source_lang: Lang;
  target_lang: Lang;
  source_text: string;
  translated_text: string;
  variant: Variant;
  auto_detected: boolean;
  favorite: boolean;
  seconds: number;
  created_at: string;
}

export interface ModelInfo {
  model: string;
  adapter: string | null;
  device: string;
  vocab_size: number;
  compact_vocab: boolean;
  base_parameters: number;
  adapter_parameters: number;
  variants: Variant[];
  default_variant: Variant;
  num_beams: number;
  languages: Lang[];
  load_seconds: number;
}

export type DirectionScores = Record<string, { chrf: number; bleu: number; n: number }>;

export interface Info {
  status: "ready" | "loading" | "error";
  error: string | null;
  model: ModelInfo | null;
  limits: { max_chars: number };
  quality: {
    beams: number;
    testsets: Record<string, { title: string; systems: Record<string, DirectionScores> }>;
  } | null;
  vocabulary: { full: number; compact: number; parameters_full: number; parameters_compact: number } | null;
  training: {
    steps: number;
    best_step: number;
    minutes: number;
    trainable_parameters: number;
    examples_seen: Record<string, number>;
    train_sizes: Record<string, number>;
    sampling: { strategy: string; temperature: number; temperature_end: number | null; loss_gamma: number };
  } | null;
}

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
}

const TOKEN_KEY = "trilingua.token";

export const tokenStore = {
  get: (): string | null => localStorage.getItem(TOKEN_KEY),
  set: (token: string) => localStorage.setItem(TOKEN_KEY, token),
  clear: () => localStorage.removeItem(TOKEN_KEY),
};

function errorText(payload: unknown, fallback: string): string {
  if (payload && typeof payload === "object" && "detail" in payload) {
    const detail = (payload as { detail: unknown }).detail;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) {
      // Ошибки проверки полей: берём сообщения без технического префикса pydantic.
      return detail
        .map((item) => (typeof item?.msg === "string" ? item.msg.replace(/^Value error, /, "") : ""))
        .filter(Boolean)
        .join("; ");
    }
  }
  return fallback;
}

function headers(json: boolean): HeadersInit {
  const out: Record<string, string> = {};
  if (json) out["Content-Type"] = "application/json";
  const token = tokenStore.get();
  if (token) out["Authorization"] = `Bearer ${token}`;
  return out;
}

async function request<T>(path: string, init: RequestInit & { json?: unknown } = {}): Promise<T> {
  const { json, ...rest } = init;
  const response = await fetch(path, {
    ...rest,
    headers: headers(json !== undefined),
    body: json !== undefined ? JSON.stringify(json) : rest.body,
  });
  if (response.status === 204) return undefined as T;
  const payload = await response.json().catch(() => null);
  if (!response.ok) throw new ApiError(response.status, errorText(payload, `HTTP ${response.status}`));
  return payload as T;
}

export const api = {
  health: () => request<{ status: string; model: Info["status"]; error: string | null }>("/api/health"),
  info: () => request<Info>("/api/info"),

  translate: (body: TranslateBody, signal?: AbortSignal) =>
    request<TranslateResult>("/api/translate", { method: "POST", json: body, signal }),

  register: (email: string, password: string, name: string) =>
    request<{ token: string; user: User }>("/api/auth/register", { method: "POST", json: { email, password, name } }),
  login: (email: string, password: string) =>
    request<{ token: string; user: User }>("/api/auth/login", { method: "POST", json: { email, password } }),
  me: () => request<User>("/api/auth/me"),

  history: (params: { limit: number; offset: number; q?: string; favorite?: boolean }) => {
    const query = new URLSearchParams({ limit: String(params.limit), offset: String(params.offset) });
    if (params.q) query.set("q", params.q);
    if (params.favorite) query.set("favorite", "true");
    return request<{ items: HistoryItem[]; total: number }>(`/api/history?${query}`);
  },
  saveHistory: (item: {
    source_lang: Lang;
    target_lang: Lang;
    source_text: string;
    translated_text: string;
    variant: Variant;
    auto_detected: boolean;
    seconds: number;
  }) => request<HistoryItem>("/api/history", { method: "POST", json: item }),
  setFavorite: (id: number, favorite: boolean) =>
    request<HistoryItem>(`/api/history/${id}`, { method: "PATCH", json: { favorite } }),
  deleteHistory: (id: number) => request<void>(`/api/history/${id}`, { method: "DELETE" }),
  clearHistory: (keepFavorites: boolean) =>
    request<void>(`/api/history?keep_favorites=${keepFavorites}`, { method: "DELETE" }),
};

/** Потоковый перевод: сервер отдаёт предложения по мере готовности (NDJSON). */
export async function translateStream(
  body: TranslateBody,
  handlers: {
    onMeta: (meta: StreamMeta) => void;
    onSegment: (segment: Segment) => void;
    onDone: (done: StreamDone) => void;
  },
  signal: AbortSignal,
): Promise<void> {
  const response = await fetch("/api/translate/stream", {
    method: "POST",
    headers: headers(true),
    body: JSON.stringify(body),
    signal,
  });
  if (!response.ok || !response.body) {
    const payload = await response.json().catch(() => null);
    throw new ApiError(response.status, errorText(payload, `HTTP ${response.status}`));
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  const dispatch = (line: string) => {
    if (!line.trim()) return;
    const event = JSON.parse(line);
    if (event.type === "meta") handlers.onMeta(event);
    else if (event.type === "segment") handlers.onSegment(event);
    else if (event.type === "done") handlers.onDone(event);
    else if (event.type === "error") throw new ApiError(500, event.detail);
  };
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let newline = buffer.indexOf("\n");
    while (newline >= 0) {
      dispatch(buffer.slice(0, newline));
      buffer = buffer.slice(newline + 1);
      newline = buffer.indexOf("\n");
    }
  }
  dispatch(buffer + decoder.decode());
}
