import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { HistoryItem, Info, Lang, User } from "./api";
import { LANGS, api, tokenStore } from "./api";
import { AuthDialog } from "./components/AuthDialog";
import { History } from "./components/History";
import { MoonIcon, SignOutIcon, SunIcon } from "./components/Icons";
import { ModelView } from "./components/ModelView";
import type { Preset } from "./components/Translator";
import { Translator } from "./components/Translator";
import type { Key } from "./i18n";
import { I18nContext, UI_LABEL, makeTranslate } from "./i18n";
import { classNames, useSettings, useTheme } from "./lib";

type View = "translate" | "history" | "model";
const VIEWS: { id: View; label: Key }[] = [
  { id: "translate", label: "nav.translate" },
  { id: "history", label: "nav.history" },
  { id: "model", label: "nav.model" },
];

function Ornament() {
  // Орнаментальная кайма по мотивам «қошқар мүйіз» (бараний рог).
  return (
    <svg className="ornament" aria-hidden="true">
      <defs>
        <pattern id="horn" width="56" height="18" patternUnits="userSpaceOnUse">
          <path d="M28 1.5v15M22 16.5C22 6.5 6 6.5 6 12.5c0 4.6 6.6 4.6 6.6.4M34 16.5c0-10 16-10 16-4 0 4.6-6.6 4.6-6.6.4" />
          <path d="M0 16.5h2.5M53.5 16.5H56" />
        </pattern>
      </defs>
      <rect width="100%" height="100%" fill="url(#horn)" />
    </svg>
  );
}

export default function App() {
  const [settings, update] = useSettings();
  const theme = useTheme(settings.theme);
  const [view, setView] = useState<View>("translate");
  const [info, setInfo] = useState<Info | null>(null);
  const [offline, setOffline] = useState(false);
  const [user, setUser] = useState<User | null>(null);
  const [authOpen, setAuthOpen] = useState(false);
  const [preset, setPreset] = useState<Preset | null>(null);
  const presetId = useRef(0);

  const i18n = useMemo(() => ({ lang: settings.ui, t: makeTranslate(settings.ui) }), [settings.ui]);
  const { t } = i18n;

  useEffect(() => {
    document.documentElement.lang = settings.ui;
  }, [settings.ui]);

  // Состояние модели: пока веса загружаются, опрашиваем сервер раз в полторы секунды.
  useEffect(() => {
    let stop = false;
    let timer: ReturnType<typeof setTimeout>;
    const poll = async () => {
      try {
        const next = await api.info();
        if (stop) return;
        setInfo(next);
        setOffline(false);
        if (next.status === "loading") timer = setTimeout(poll, 1500);
      } catch {
        if (stop) return;
        setOffline(true);
        timer = setTimeout(poll, 3000);
      }
    };
    void poll();
    return () => {
      stop = true;
      clearTimeout(timer);
    };
  }, []);

  useEffect(() => {
    if (!tokenStore.get()) return;
    api
      .me()
      .then(setUser)
      .catch(() => tokenStore.clear());
  }, []);

  const signOut = () => {
    tokenStore.clear();
    setUser(null);
  };

  const openFromHistory = useCallback((item: HistoryItem) => {
    setPreset({ id: ++presetId.current, text: item.source_text, source: item.source_lang, target: item.target_lang });
    setView("translate");
  }, []);

  const status = offline ? "offline" : (info?.status ?? "loading");

  return (
    <I18nContext.Provider value={i18n}>
      <Ornament />
      <header className="top">
        <button className="brand" onClick={() => setView("translate")} aria-label="TriLingua">
          <svg viewBox="0 0 40 40" aria-hidden="true">
            <path d="M20 7 33 30H7z" />
            <circle cx="20" cy="7" r="4" />
            <circle cx="33" cy="30" r="4" />
            <circle cx="7" cy="30" r="4" />
          </svg>
          <span>
            Tri<b>Lingua</b>
          </span>
        </button>

        <nav aria-label="TriLingua">
          {VIEWS.map((item) => (
            <button key={item.id} className={classNames(view === item.id && "on")} onClick={() => setView(item.id)}>
              {t(item.label)}
            </button>
          ))}
        </nav>

        <div className="tools">
          <div className="ui-lang" role="group" aria-label={t("ui.language")}>
            {LANGS.map((code: Lang) => (
              <button key={code} className={classNames(settings.ui === code && "on")} onClick={() => update({ ui: code })}>
                {UI_LABEL[code]}
              </button>
            ))}
          </div>
          <button
            className="icon"
            onClick={() => update({ theme: theme === "dark" ? "light" : "dark" })}
            title={t(theme === "dark" ? "theme.light" : "theme.dark")}
            aria-label={t(theme === "dark" ? "theme.light" : "theme.dark")}
          >
            {theme === "dark" ? <SunIcon /> : <MoonIcon />}
          </button>
          {user ? (
            <div className="account">
              <span className="avatar" title={user.email}>
                {(user.name || user.email).slice(0, 1).toUpperCase()}
              </span>
              <button className="link" onClick={signOut}>
                {t("auth.signout")}
              </button>
              <button className="icon compact" onClick={signOut} title={t("auth.signout")} aria-label={t("auth.signout")}>
                <SignOutIcon />
              </button>
            </div>
          ) : (
            <button className="outline" onClick={() => setAuthOpen(true)}>
              {t("auth.signin")}
            </button>
          )}
        </div>
      </header>

      {status !== "ready" && (
        <div className={classNames("banner", status)} role="status">
          <span className="pulse" />
          <b>{t(status === "offline" ? "status.offline" : status === "error" ? "status.error" : "status.loading")}</b>
          <span>{status === "loading" ? t("status.loadingHint") : status === "error" ? info?.error : ""}</span>
        </div>
      )}

      <main>
        {/* Переводчик не размонтируется при переходе на другие вкладки: текст и перевод сохраняются. */}
        <div hidden={view !== "translate"}>
          <Translator info={info} user={user} settings={settings} update={update} preset={preset} />
        </div>
        {view === "history" && <History user={user} onOpen={openFromHistory} onSignIn={() => setAuthOpen(true)} />}
        {view === "model" && <ModelView info={info} />}
      </main>

      <footer className="bottom">
        <span className={classNames("dot", status)} />
        <span>{model(info)}</span>
        <span className="grow" />
        <span>NLLB-200 · LoRA · RU · KK · EN</span>
      </footer>

      {authOpen && <AuthDialog onClose={() => setAuthOpen(false)} onAuth={setUser} />}
    </I18nContext.Provider>
  );
}

function model(info: Info | null): string {
  if (!info?.model) return "TriLingua";
  const name = info.model.model.split("/").pop() ?? info.model.model;
  return `${name}${info.model.adapter ? " + LoRA" : ""} · ${info.model.device}`;
}
