import { useCallback, useEffect, useState } from "react";
import type { Lang, SourceLang } from "./api";

// ---------------------------------------------------------------- настройки в localStorage

export interface Settings {
  ui: Lang;
  theme: "light" | "dark" | "system";
  auto: boolean;
  compare: boolean;
  source: SourceLang;
  target: Lang;
}

const SETTINGS_KEY = "trilingua.settings";

function defaultUi(): Lang {
  const browser = navigator.language.toLowerCase();
  if (browser.startsWith("kk")) return "kk";
  if (browser.startsWith("en")) return "en";
  return "ru";
}

function loadSettings(): Settings {
  const defaults: Settings = { ui: defaultUi(), theme: "system", auto: true, compare: false, source: "auto", target: "kk" };
  try {
    return { ...defaults, ...JSON.parse(localStorage.getItem(SETTINGS_KEY) ?? "{}") };
  } catch {
    return defaults;
  }
}

export function useSettings(): [Settings, (patch: Partial<Settings>) => void] {
  const [settings, setSettings] = useState<Settings>(loadSettings);
  const update = useCallback((patch: Partial<Settings>) => {
    setSettings((current) => {
      const next = { ...current, ...patch };
      localStorage.setItem(SETTINGS_KEY, JSON.stringify(next));
      return next;
    });
  }, []);
  return [settings, update];
}

export function useTheme(theme: Settings["theme"]): "light" | "dark" {
  const [system, setSystem] = useState(() => matchMedia("(prefers-color-scheme: dark)").matches);
  useEffect(() => {
    const query = matchMedia("(prefers-color-scheme: dark)");
    const listener = (event: MediaQueryListEvent) => setSystem(event.matches);
    query.addEventListener("change", listener);
    return () => query.removeEventListener("change", listener);
  }, []);
  const resolved = theme === "system" ? (system ? "dark" : "light") : theme;
  useEffect(() => {
    document.documentElement.dataset.theme = resolved;
  }, [resolved]);
  return resolved;
}

// ---------------------------------------------------------------- сравнение двух переводов

export interface DiffToken {
  text: string;
  changed: boolean;
}

/** Пословное сравнение: какие слова текста `candidate` отсутствуют в `reference`
 *  (наибольшая общая подпоследовательность слов). */
export function diffWords(reference: string, candidate: string): DiffToken[] {
  const a = reference.split(/(\s+)/).filter(Boolean);
  const b = candidate.split(/(\s+)/).filter(Boolean);
  const words = (tokens: string[]) => tokens.filter((token) => token.trim());
  const wa = words(a);
  const wb = words(b);
  if (wa.length * wb.length > 400_000) return b.map((text) => ({ text, changed: false }));

  const norm = (word: string) => word.toLowerCase().replace(/^[^\p{L}\p{N}]+|[^\p{L}\p{N}]+$/gu, "");
  const rows = wa.length + 1;
  const cols = wb.length + 1;
  const table = new Uint16Array(rows * cols);
  for (let i = wa.length - 1; i >= 0; i--) {
    for (let j = wb.length - 1; j >= 0; j--) {
      table[i * cols + j] =
        norm(wa[i]) === norm(wb[j])
          ? table[(i + 1) * cols + j + 1] + 1
          : Math.max(table[(i + 1) * cols + j], table[i * cols + j + 1]);
    }
  }
  const common = new Set<number>();
  let i = 0;
  let j = 0;
  while (i < wa.length && j < wb.length) {
    if (norm(wa[i]) === norm(wb[j])) {
      common.add(j);
      i++;
      j++;
    } else if (table[(i + 1) * cols + j] >= table[i * cols + j + 1]) i++;
    else j++;
  }
  let wordIndex = 0;
  return b.map((text) => {
    if (!text.trim()) return { text, changed: false };
    return { text, changed: !common.has(wordIndex++) };
  });
}

export function formatSeconds(seconds: number): string {
  return seconds < 10 ? seconds.toFixed(2) : seconds.toFixed(1);
}

export function classNames(...parts: (string | false | null | undefined)[]): string {
  return parts.filter(Boolean).join(" ");
}
