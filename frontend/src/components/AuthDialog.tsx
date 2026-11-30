import { useEffect, useId, useRef, useState } from "react";
import type { User } from "../api";
import { ApiError, api, tokenStore } from "../api";
import { useI18n } from "../i18n";
import { CloseIcon } from "./Icons";

interface Props {
  onClose: () => void;
  onAuth: (user: User) => void;
}

export function AuthDialog({ onClose, onAuth }: Props) {
  const { t } = useI18n();
  const [mode, setMode] = useState<"signin" | "signup">("signin");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [name, setName] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const dialog = useRef<HTMLDialogElement>(null);
  const id = useId();

  useEffect(() => {
    dialog.current?.showModal();
  }, []);

  const submit = async (event: React.FormEvent) => {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const result = mode === "signin" ? await api.login(email, password) : await api.register(email, password, name);
      tokenStore.set(result.token);
      onAuth(result.user);
      onClose();
    } catch (problem) {
      setError(problem instanceof ApiError ? problem.message : String(problem));
    } finally {
      setBusy(false);
    }
  };

  return (
    <dialog
      ref={dialog}
      className="auth"
      onClose={onClose}
      onClick={(event) => {
        if (event.target === dialog.current) onClose();
      }}
    >
      <form onSubmit={submit}>
        <button type="button" className="icon close" onClick={onClose} aria-label={t("auth.close")}>
          <CloseIcon />
        </button>
        <h2>{t(mode === "signin" ? "auth.titleSignin" : "auth.titleSignup")}</h2>
        <p className="lead">{t("auth.subtitle")}</p>

        {mode === "signup" && (
          <label htmlFor={`${id}-name`}>
            <span>
              {t("auth.name")} <i>{t("auth.nameHint")}</i>
            </span>
            <input
              id={`${id}-name`}
              value={name}
              onChange={(event) => setName(event.target.value)}
              autoComplete="name"
              maxLength={80}
            />
          </label>
        )}
        <label htmlFor={`${id}-email`}>
          <span>{t("auth.email")}</span>
          <input
            id={`${id}-email`}
            type="email"
            value={email}
            onChange={(event) => setEmail(event.target.value)}
            autoComplete="email"
            required
            autoFocus
          />
        </label>
        <label htmlFor={`${id}-password`}>
          <span>
            {t("auth.password")} {mode === "signup" && <i>{t("auth.passwordHint")}</i>}
          </span>
          <input
            id={`${id}-password`}
            type="password"
            value={password}
            onChange={(event) => setPassword(event.target.value)}
            autoComplete={mode === "signin" ? "current-password" : "new-password"}
            minLength={mode === "signup" ? 8 : 1}
            maxLength={128}
            required
          />
        </label>

        {error && <p className="form-error">{error}</p>}

        <button className="primary wide" disabled={busy}>
          {t(mode === "signin" ? "auth.submitSignin" : "auth.submitSignup")}
        </button>
        <button
          type="button"
          className="link"
          onClick={() => {
            setMode(mode === "signin" ? "signup" : "signin");
            setError(null);
          }}
        >
          {t(mode === "signin" ? "auth.toSignup" : "auth.toSignin")}
        </button>
      </form>
    </dialog>
  );
}
