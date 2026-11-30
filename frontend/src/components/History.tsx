import { useCallback, useEffect, useRef, useState } from "react";
import type { HistoryItem, User } from "../api";
import { api } from "../api";
import { LOCALE, SHORT, useI18n } from "../i18n";
import { classNames } from "../lib";
import { ArrowIcon, OpenIcon, SearchIcon, StarIcon, TrashIcon } from "./Icons";

const PAGE = 20;

interface Props {
  user: User | null;
  onOpen: (item: HistoryItem) => void;
  onSignIn: () => void;
}

export function History({ user, onOpen, onSignIn }: Props) {
  const { t, lang } = useI18n();
  const [items, setItems] = useState<HistoryItem[]>([]);
  const [total, setTotal] = useState(0);
  const [query, setQuery] = useState("");
  const [onlyFavorites, setOnlyFavorites] = useState(false);
  const [loading, setLoading] = useState(false);
  const request = useRef(0);

  const load = useCallback(
    async (offset: number) => {
      const id = ++request.current;
      setLoading(true);
      try {
        const page = await api.history({ limit: PAGE, offset, q: query.trim() || undefined, favorite: onlyFavorites });
        if (id !== request.current) return;
        setItems((current) => (offset === 0 ? page.items : [...current, ...page.items]));
        setTotal(page.total);
      } finally {
        if (id === request.current) setLoading(false);
      }
    },
    [query, onlyFavorites],
  );

  useEffect(() => {
    if (!user) return;
    const timer = setTimeout(() => void load(0), query ? 250 : 0);
    return () => clearTimeout(timer);
  }, [user, load, query]);

  if (!user) {
    return (
      <section className="page reveal">
        <h1>{t("history.title")}</h1>
        <div className="empty">
          <p>{t("history.signin")}</p>
          <button className="primary" onClick={onSignIn}>
            {t("auth.signin")}
          </button>
        </div>
      </section>
    );
  }

  const toggleFavorite = async (item: HistoryItem) => {
    const updated = await api.setFavorite(item.id, !item.favorite);
    setItems((current) =>
      onlyFavorites && !updated.favorite
        ? current.filter((row) => row.id !== item.id)
        : current.map((row) => (row.id === item.id ? updated : row)),
    );
    if (onlyFavorites && !updated.favorite) setTotal((count) => count - 1);
  };
  const remove = async (item: HistoryItem) => {
    await api.deleteHistory(item.id);
    setItems((current) => current.filter((row) => row.id !== item.id));
    setTotal((count) => count - 1);
  };
  const clear = async () => {
    if (!confirm(t("history.clearConfirm"))) return;
    await api.clearHistory(true);
    await load(0);
  };

  const formatter = new Intl.DateTimeFormat(LOCALE[lang], { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });

  return (
    <section className="page reveal">
      <div className="page-head">
        <h1>{t("history.title")}</h1>
        <span className="mono">{t("history.total", { n: total })}</span>
      </div>

      <div className="history-tools">
        <label className="search">
          <SearchIcon />
          <input value={query} onChange={(event) => setQuery(event.target.value)} placeholder={t("history.search")} />
        </label>
        <button className={classNames("chip", onlyFavorites && "on")} onClick={() => setOnlyFavorites((value) => !value)}>
          <StarIcon filled={onlyFavorites} /> {t("history.onlyFav")}
        </button>
        <button className="ghost danger" onClick={clear} disabled={total === 0}>
          <TrashIcon /> {t("history.clear")}
        </button>
      </div>

      {items.length === 0 && !loading ? (
        <div className="empty">
          <p>{query || onlyFavorites ? t("history.emptySearch") : t("history.empty")}</p>
        </div>
      ) : (
        <ol className="history">
          {items.map((item, index) => (
            <li key={item.id} className="record" style={{ animationDelay: `${Math.min(index, 8) * 30}ms` }}>
              <div className="record-meta">
                <span className="direction">
                  {SHORT[item.source_lang]} <ArrowIcon /> {SHORT[item.target_lang]}
                </span>
                <time dateTime={item.created_at}>{formatter.format(new Date(item.created_at))}</time>
              </div>
              <p className="record-source" lang={item.source_lang}>
                {item.source_text}
              </p>
              <p className="record-target" lang={item.target_lang}>
                {item.translated_text}
              </p>
              <div className="record-actions">
                <button className="ghost" onClick={() => onOpen(item)}>
                  <OpenIcon /> {t("history.open")}
                </button>
                <button
                  className={classNames("icon", item.favorite && "gold")}
                  onClick={() => void toggleFavorite(item)}
                  title={t("history.favorite")}
                  aria-label={t("history.favorite")}
                  aria-pressed={item.favorite}
                >
                  <StarIcon filled={item.favorite} />
                </button>
                <button className="icon" onClick={() => void remove(item)} title={t("history.delete")} aria-label={t("history.delete")}>
                  <TrashIcon />
                </button>
              </div>
            </li>
          ))}
        </ol>
      )}

      {items.length < total && (
        <button className="more" onClick={() => void load(items.length)} disabled={loading}>
          {t("history.more")}
        </button>
      )}
    </section>
  );
}
