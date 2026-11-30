import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { AppliedTerm, Info, Lang, Segment, SourceLang, Stats, StreamMeta, User } from "../api";
import { ApiError, LANGS, api, translateStream } from "../api";
import { NATIVE, useI18n } from "../i18n";
import type { Settings } from "../lib";
import { classNames, diffWords, formatSeconds } from "../lib";
import { CheckIcon, CloseIcon, CopyIcon, SwapIcon } from "./Icons";
import { Triad } from "./Triad";

const EXAMPLES: Record<Lang, string> = {
  ru: "Сегодня в Алматы прошла международная конференция по искусственному интеллекту.",
  kk: "Қазақ тілі — түркі тілдері тобына жататын бай әрі көркем тіл.",
  en: "Machine translation helps people from different countries understand each other.",
};

// Куда переводить, если автоопределённый язык совпал с выбранным языком перевода.
const FALLBACK_TARGET: Record<Lang, Lang> = { ru: "kk", kk: "ru", en: "kk" };

export interface Preset {
  id: number; // меняется при каждом открытии записи из истории
  text: string;
  source: Lang;
  target: Lang;
}

interface Props {
  info: Info | null;
  user: User | null;
  settings: Settings;
  update: (patch: Partial<Settings>) => void;
  preset: Preset | null;
}

type Phase = "idle" | "loading" | "done" | "error";

const signature = (text: string, source: SourceLang, target: Lang) => `${source}>${target}:${text}`;

// Слова, которые пользователь подтвердил как имена («Азат» — не «свободный»), запоминаются в браузере.
const NAMES_KEY = "trilingua.names";
function loadNames(): string[] {
  try {
    const stored = JSON.parse(localStorage.getItem(NAMES_KEY) ?? "[]");
    return Array.isArray(stored) ? stored.filter((item) => typeof item === "string").slice(0, 50) : [];
  } catch {
    return [];
  }
}

export function Translator({ info, user, settings, update, preset }: Props) {
  const { t } = useI18n();
  const [source, setSource] = useState<SourceLang>(settings.source);
  const [target, setTarget] = useState<Lang>(settings.target);
  const [text, setText] = useState("");
  const [segments, setSegments] = useState<Segment[]>([]);
  const [stale, setStale] = useState<Segment[]>([]);
  const [prefix, setPrefix] = useState("");
  const [phase, setPhase] = useState<Phase>("idle");
  const [meta, setMeta] = useState<StreamMeta | null>(null);
  const [stats, setStats] = useState<Stats | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [sameLang, setSameLang] = useState(false);
  const [baseText, setBaseText] = useState<string | null>(null);
  const [baseBusy, setBaseBusy] = useState(false);
  const [copied, setCopied] = useState(false);
  const [saved, setSaved] = useState(false);
  const [hovered, setHovered] = useState<number | null>(null);
  const [terms, setTerms] = useState<AppliedTerm[]>([]);
  const [hints, setHints] = useState<string[]>([]);
  const [names, setNames] = useState<string[]>(loadNames);
  const namesRef = useRef(names);
  namesRef.current = names;

  const abortRef = useRef<AbortController | null>(null);
  const runRef = useRef(0);
  const lastRun = useRef(""); // что переводилось последним — чтобы автоперевод не повторял ту же работу
  const lastBody = useRef(""); // текст, которому соответствует перевод на экране
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  const maxChars = info?.limits.max_chars ?? 5000;
  const ready = info?.status === "ready";
  const hasAdapter = info?.model?.variants.includes("joint") ?? false;
  const tooLong = text.length > maxChars;
  const translation = useMemo(
    () => (prefix + segments.map((s) => s.target + s.tail).join("")).trim(),
    [prefix, segments],
  );

  useEffect(() => update({ source, target }), [source, target, update]);

  // Высота поля ввода подстраивается под текст.
  useEffect(() => {
    const area = textareaRef.current;
    if (!area) return;
    area.style.height = "auto";
    area.style.height = `${area.scrollHeight}px`;
  }, [text]);

  const reset = useCallback(() => {
    abortRef.current?.abort();
    runRef.current++;
    lastRun.current = "";
    lastBody.current = "";
    setSegments([]);
    setStale([]);
    setPrefix("");
    setMeta(null);
    setStats(null);
    setError(null);
    setSameLang(false);
    setBaseText(null);
    setSaved(false);
    setHovered(null);
    setTerms([]);
    setHints([]);
    setPhase("idle");
  }, []);

  const segmentsRef = useRef(segments);
  segmentsRef.current = segments;

  const run = useCallback(
    async (body: string, from: SourceLang, to: Lang, save: boolean): Promise<void> => {
      abortRef.current?.abort();
      if (!body.trim()) {
        reset();
        return;
      }
      if (body.length > maxChars) return;
      const controller = new AbortController();
      abortRef.current = controller;
      const id = ++runRef.current;
      const alive = () => id === runRef.current;
      lastRun.current = signature(body, from, to);

      setPhase("loading");
      setError(null);
      setSameLang(false);
      setBaseText(null);
      setSaved(false);
      setHovered(null);
      // Прежний перевод остаётся на экране и замещается по мере прихода новых предложений.
      if (segmentsRef.current.length) setStale(segmentsRef.current);
      let collected: Segment[] = [];
      let redirect: Lang | null = null;
      try {
        await translateStream(
          { text: body, source_lang: from, target_lang: to, save: save && !!user, names: namesRef.current },
          {
            onMeta: (event) => {
              if (!alive()) return;
              if (event.source_lang === event.target_lang && from === "auto") {
                // Текст уже на языке перевода: меняем направление и переводим заново.
                redirect = FALLBACK_TARGET[event.source_lang];
                controller.abort();
                return;
              }
              setMeta(event);
              setPrefix(event.prefix);
              setSegments([]);
              if (event.source_lang === event.target_lang) setSameLang(true);
            },
            onSegment: (segment) => {
              if (!alive()) return;
              collected = [...collected, segment];
              setSegments(collected);
            },
            onDone: (event) => {
              if (!alive()) return;
              lastBody.current = body;
              setStats(event.stats);
              setTerms(event.terms ?? []);
              setHints(event.name_hints ?? []);
              setStale([]);
              setSaved(event.history_id !== null);
              setPhase("done");
            },
          },
          controller.signal,
        );
      } catch (problem) {
        if (redirect && alive()) {
          setTarget(redirect);
          return run(body, from, redirect, save);
        }
        if (controller.signal.aborted || !alive()) return;
        setPhase("error");
        setStale([]);
        setError(problem instanceof ApiError || problem instanceof Error ? problem.message : String(problem));
      }
    },
    [maxChars, user, reset],
  );

  /** Явное действие пользователя: перевести сразу, не дожидаясь паузы автоперевода. */
  const go = (nextText: string, nextSource: SourceLang, nextTarget: Lang, save = false) => {
    setText(nextText);
    setSource(nextSource);
    setTarget(nextTarget);
    if (ready && nextText.trim()) void run(nextText, nextSource, nextTarget, save);
  };

  // Запись из истории: подставить текст и перевести.
  useEffect(() => {
    if (preset) go(preset.text, preset.source, preset.target);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [preset?.id]);

  // Автоперевод: через полсекунды после остановки ввода.
  useEffect(() => {
    if (!ready) return;
    if (!text.trim()) {
      reset();
      return;
    }
    if (!settings.auto || signature(text, source, target) === lastRun.current) return;
    const timer = setTimeout(() => void run(text, source, target, false), 550);
    return () => clearTimeout(timer);
  }, [text, source, target, settings.auto, ready, reset, run]);

  // После автоперевода запись попадает в историю, когда текст «устоялся».
  useEffect(() => {
    if (phase !== "done" || saved || !user || !meta || !translation || meta.source_lang === meta.target_lang) return;
    const timer = setTimeout(() => {
      api
        .saveHistory({
          source_lang: meta.source_lang,
          target_lang: meta.target_lang,
          source_text: lastBody.current.trim(),
          translated_text: translation,
          variant: meta.variant,
          auto_detected: source === "auto",
          seconds: stats?.seconds ?? 0,
        })
        .then(() => setSaved(true))
        .catch(() => undefined);
    }, 2500);
    return () => clearTimeout(timer);
  }, [phase, saved, user, meta, translation, source, stats]);

  // Сравнение с базовой моделью (те же веса без адаптера).
  useEffect(() => {
    if (!settings.compare || !hasAdapter || phase !== "done" || !meta || meta.source_lang === meta.target_lang) return;
    if (meta.variant !== "joint" || baseText !== null) return;
    const controller = new AbortController();
    setBaseBusy(true);
    api
      .translate(
        {
          text: lastBody.current,
          source_lang: meta.source_lang,
          target_lang: meta.target_lang,
          variant: "base",
          save: false,
          names: namesRef.current, // базовая модель сравнивается при той же защите имён
        },
        controller.signal,
      )
      .then((result) => setBaseText(result.translation.trim()))
      .catch(() => undefined)
      .finally(() => setBaseBusy(false));
    return () => controller.abort();
  }, [settings.compare, hasAdapter, phase, meta, baseText]);

  const pickSource = (next: SourceLang) => {
    if (next === source) return;
    const nextTarget = next !== "auto" && next === target ? (source !== "auto" ? source : FALLBACK_TARGET[next]) : target;
    go(text, next, nextTarget);
  };
  const pickTarget = (next: Lang) => {
    if (next === target) return;
    go(text, next === source ? target : source, next);
  };
  const swap = () => {
    const resolved = source === "auto" ? meta?.source_lang ?? FALLBACK_TARGET[target] : source;
    go(translation || text, target, resolved === target ? FALLBACK_TARGET[target] : resolved);
  };
  /** Пользователь подтвердил (или отменил), что слово — имя: запомнить и перевести заново. */
  const setName = (name: string, isName: boolean) => {
    const next = isName ? [...new Set([...names, name])].slice(-50) : names.filter((item) => item !== name);
    setNames(next);
    namesRef.current = next;
    localStorage.setItem(NAMES_KEY, JSON.stringify(next));
    if (ready && lastBody.current.trim()) void run(lastBody.current, source, target, false);
  };

  const copy = async () => {
    try {
      await navigator.clipboard.writeText(translation);
    } catch {
      // Буфер обмена доступен только на localhost и по HTTPS; запасной способ — через выделение.
      const area = document.createElement("textarea");
      area.value = translation;
      document.body.appendChild(area);
      area.select();
      document.execCommand("copy");
      area.remove();
    }
    setCopied(true);
    setTimeout(() => setCopied(false), 1600);
  };

  const shown = [...segments, ...stale.slice(segments.length)];
  const detected = source === "auto" && meta?.detected && meta.detected.lang !== "und" ? meta.detected : null;
  const diff = useMemo(
    () => (baseText !== null && translation ? diffWords(translation, baseText) : null),
    [baseText, translation],
  );
  const identical = baseText !== null && baseText === translation;
  const hoveredSource = hovered !== null ? shown[hovered]?.source : undefined;

  return (
    <section className="translator">
      <div className="intro reveal">
        <div>
          <h1>{t("tagline")}</h1>
          <p>{t("thesis")}</p>
        </div>
        <Triad
          source={source}
          resolved={meta?.source_lang ?? null}
          target={target}
          onPick={(from, to) => go(text, from, to)}
        />
      </div>

      <div className="sheet reveal" style={{ animationDelay: "90ms" }}>
        <div className="rails">
          <div className="rail" role="tablist" aria-label={t("tr.sourceLang")}>
            <button
              role="tab"
              aria-selected={source === "auto"}
              className={classNames("lang auto", source === "auto" && "on")}
              onClick={() => pickSource("auto")}
            >
              {t("lang.auto")}
              {detected && <em>{NATIVE[detected.lang as Lang]}</em>}
            </button>
            {LANGS.map((lang) => (
              <button
                key={lang}
                role="tab"
                aria-selected={source === lang}
                className={classNames("lang", source === lang && "on")}
                onClick={() => pickSource(lang)}
              >
                {NATIVE[lang]}
              </button>
            ))}
          </div>
          <button className="swap" onClick={swap} title={t("tr.swap")} aria-label={t("tr.swap")}>
            <SwapIcon />
          </button>
          <div className="rail" role="tablist" aria-label={t("tr.targetLang")}>
            {LANGS.map((lang) => (
              <button
                key={lang}
                role="tab"
                aria-selected={target === lang}
                className={classNames("lang", target === lang && "on")}
                onClick={() => pickTarget(lang)}
              >
                {NATIVE[lang]}
              </button>
            ))}
          </div>
        </div>

        <div className="panes">
          <div className="pane source">
            <textarea
              ref={textareaRef}
              value={text}
              onChange={(event) => setText(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
                  event.preventDefault();
                  if (ready && !tooLong) void run(text, source, target, true);
                }
              }}
              placeholder={t("tr.placeholder")}
              spellCheck={false}
              autoFocus={matchMedia("(pointer: fine)").matches /* на телефоне фокус поднял бы клавиатуру */}
              lang={source === "auto" ? undefined : source}
              aria-label={t("tr.placeholder")}
            />
            <div className="pane-foot">
              {text && (
                <button className="ghost" onClick={() => setText("")}>
                  <CloseIcon /> {t("tr.clear")}
                </button>
              )}
              <span className={classNames("count", tooLong && "over")}>
                {tooLong ? t("tr.tooLong", { n: maxChars }) : `${text.length} / ${maxChars}`}
              </span>
            </div>
          </div>

          <div className={classNames("pane target", phase === "loading" && "busy")} aria-live="polite">
            <div className="progress" />
            {shown.length === 0 ? (
              <p className={classNames("placeholder", error && "error")}>
                {error ?? (sameLang ? t("tr.sameLang") : t("tr.output"))}
              </p>
            ) : (
              <p className="output" lang={target}>
                {prefix}
                {shown.map((segment, index) => (
                  <span key={index}>
                    <span
                      className={classNames("seg", index >= segments.length && "stale", hovered === index && "hover")}
                      onMouseEnter={() => setHovered(index)}
                      onMouseLeave={() => setHovered((current) => (current === index ? null : current))}
                      onClick={() => setHovered((current) => (current === index ? null : index))}
                    >
                      {segment.target}
                    </span>
                    {segment.tail}
                  </span>
                ))}
              </p>
            )}
            {error && shown.length > 0 && <p className="error">{error}</p>}
            {sameLang && shown.length > 0 && <p className="note">{t("tr.sameLang")}</p>}
            {phase === "done" && (terms.length > 0 || hints.length > 0) && (
              <div className="notes">
                {terms.map((term) => (
                  <span key={`${term.kind}:${term.source}`} className="term">
                    <b>{t(term.kind === "name" ? "tr.nameKept" : "tr.glossary")}</b>
                    {term.source} → {term.target}
                    {term.kind === "name" && names.includes(term.source) && (
                      <button onClick={() => setName(term.source, false)} title={t("tr.nameForget")} aria-label={t("tr.nameForget")}>
                        <CloseIcon />
                      </button>
                    )}
                  </span>
                ))}
                {hints.map((name) => (
                  <button key={name} className="hint" onClick={() => setName(name, true)}>
                    {t("tr.nameHint", { name })} <b>{t("tr.nameYes")}</b>
                  </button>
                ))}
              </div>
            )}
            <div className={classNames("original", hoveredSource && "show")}>
              <b>{t("tr.original")}</b>
              <span>{hoveredSource}</span>
            </div>
            <div className="pane-foot">
              {saved && <span className="saved">{t("tr.saved")}</span>}
              {translation && (
                <button className="ghost" onClick={copy}>
                  {copied ? <CheckIcon /> : <CopyIcon />} {copied ? t("tr.copied") : t("tr.copy")}
                </button>
              )}
            </div>
          </div>
        </div>

        <div className="bar">
          <div className="facts">
            {detected && (
              <span className="fact accent">
                {t("tr.detected", { lang: t(`lang.${detected.lang as Lang}`) })} · {Math.round(detected.confidence * 100)} %
              </span>
            )}
            {stats && phase === "done" && !sameLang && (
              <>
                <span className="fact">{t("tr.seconds", { s: formatSeconds(stats.seconds) })}</span>
                <span className="fact">{t("tr.sentences", { n: stats.sentences })}</span>
                <span className="fact">{t("tr.tokens", { a: stats.source_tokens, b: stats.target_tokens })}</span>
              </>
            )}
            {meta && phase !== "idle" && !sameLang && (
              <span className="fact">{t(meta.variant === "joint" ? "variant.joint" : "variant.base")}</span>
            )}
          </div>
          <div className="controls">
            <label className="toggle">
              <input type="checkbox" checked={settings.auto} onChange={(event) => update({ auto: event.target.checked })} />
              <span />
              {t("tr.auto")}
            </label>
            <label
              className={classNames("toggle", !hasAdapter && "disabled")}
              title={hasAdapter ? undefined : t("compare.unavailable")}
            >
              <input
                type="checkbox"
                checked={settings.compare && hasAdapter}
                disabled={!hasAdapter}
                onChange={(event) => {
                  setBaseText(null);
                  update({ compare: event.target.checked });
                }}
              />
              <span />
              {t("tr.compare")}
            </label>
            <button
              className="primary"
              disabled={!ready || !text.trim() || tooLong}
              onClick={() => void run(text, source, target, true)}
            >
              {phase === "loading" ? t("tr.translating") : t("tr.translate")}
              <kbd>{t("tr.shortcut")}</kbd>
            </button>
          </div>
        </div>

        {settings.compare && hasAdapter && (baseBusy || baseText !== null) && (
          <div className="compare">
            <div className="compare-head">
              <b>{t("compare.title")}</b>
              <span>{identical ? t("compare.same") : t("compare.hint")}</span>
            </div>
            {baseText === null ? (
              <p className="placeholder">{t("tr.translating")}</p>
            ) : (
              <p className="output small" lang={target}>
                {diff?.map((token, index) => (token.changed ? <mark key={index}>{token.text}</mark> : token.text))}
              </p>
            )}
          </div>
        )}
      </div>

      {!text && (
        <div className="examples reveal" style={{ animationDelay: "180ms" }}>
          <span>{t("tr.examples")}</span>
          {LANGS.map((lang) => (
            <button
              key={lang}
              lang={lang}
              onClick={() => go(EXAMPLES[lang], "auto", target === lang ? FALLBACK_TARGET[lang] : target)}
            >
              {EXAMPLES[lang]}
            </button>
          ))}
        </div>
      )}
    </section>
  );
}
