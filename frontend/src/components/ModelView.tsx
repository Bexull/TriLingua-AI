import type { DirectionScores, Info, Lang } from "../api";
import type { Key } from "../i18n";
import { LOCALE, SHORT, compactNumber, formatNumber, useI18n } from "../i18n";
import { ArrowIcon } from "./Icons";

const DIRECTIONS = ["ru-kk", "kk-ru", "en-kk", "kk-en", "ru-en", "en-ru"];

function Direction({ name }: { name: string }) {
  const [from, to] = name.split("-") as [Lang, Lang];
  return (
    <span className="direction">
      {SHORT[from]} <ArrowIcon /> {SHORT[to]}
    </span>
  );
}

function mean(scores: DirectionScores): number {
  const values = Object.values(scores).map((score) => score.chrf);
  return values.reduce((sum, value) => sum + value, 0) / Math.max(1, values.length);
}

function QualityTable({ title, systems }: { title: string; systems: Record<string, DirectionScores> }) {
  const { t, lang } = useI18n();
  const base = systems.base;
  const joint = systems.joint;
  if (!base) return null;
  const directions = DIRECTIONS.filter((direction) => direction in base);
  const fixed = (value: number) => value.toLocaleString(lang === "en" ? "en-GB" : "ru-RU", { minimumFractionDigits: 1, maximumFractionDigits: 1 });
  const delta = (value: number) => `${value > 0 ? "+" : value < 0 ? "−" : ""}${fixed(Math.abs(value))}`;
  const sample = base[directions[0]]?.n;
  return (
    <div className="quality">
      <h3>
        {title} {sample ? <span className="mono">n = {formatNumber(sample, lang)}</span> : null}
      </h3>
      <table>
        <thead>
          <tr>
            <th>{t("model.quality.direction")}</th>
            <th className="num">{t("model.quality.base")}</th>
            {joint && <th className="num">{t("model.quality.joint")}</th>}
            {joint && <th className="num">{t("model.quality.delta")}</th>}
            <th aria-hidden="true" />
          </tr>
        </thead>
        <tbody>
          {directions.map((direction) => {
            const before = base[direction].chrf;
            const after = joint?.[direction]?.chrf;
            const change = after !== undefined ? after - before : 0;
            return (
              <tr key={direction}>
                <td>
                  <Direction name={direction} />
                </td>
                <td className="num">{fixed(before)}</td>
                {joint && <td className="num strong">{after !== undefined ? fixed(after) : "—"}</td>}
                {joint && <td className={`num delta ${change > 0.05 ? "up" : change < -0.05 ? "down" : ""}`}>{delta(change)}</td>}
                <td className="bar-cell" aria-hidden="true">
                  <span className="bar-track">
                    <i style={{ width: `${before}%` }} />
                    {after !== undefined && <b style={{ width: `${after}%` }} />}
                  </span>
                </td>
              </tr>
            );
          })}
        </tbody>
        <tfoot>
          <tr>
            <td>{t("model.quality.mean")}</td>
            <td className="num">{fixed(mean(base))}</td>
            {joint && <td className="num strong">{fixed(mean(joint))}</td>}
            {joint && (
              <td className={`num delta ${mean(joint) - mean(base) > 0.05 ? "up" : mean(joint) - mean(base) < -0.05 ? "down" : ""}`}>
                {delta(mean(joint) - mean(base))}
              </td>
            )}
            <td />
          </tr>
        </tfoot>
      </table>
    </div>
  );
}

export function ModelView({ info }: { info: Info | null }) {
  const { t, lang } = useI18n();
  const model = info?.model;
  const vocabulary = info?.vocabulary;
  const training = info?.training;
  const quality = info?.quality;

  const principles: { title: Key; text: Key; vars?: Record<string, string> }[] = [
    { title: "model.one.title", text: "model.one.text" },
    { title: "model.joint.title", text: "model.joint.text" },
    vocabulary && model?.compact_vocab
      ? {
          title: "model.vocab.title",
          text: "model.vocab.text",
          vars: {
            times: (vocabulary.full / vocabulary.compact).toLocaleString(LOCALE[lang], { maximumFractionDigits: 1 }),
            percent: Math.round(100 * (1 - vocabulary.parameters_compact / vocabulary.parameters_full)).toString(),
          },
        }
      : { title: "model.vocab.title", text: "model.vocab.textPlain" },
  ];
  const largest = training ? Math.max(...Object.values(training.train_sizes), ...Object.values(training.examples_seen)) : 1;
  const share = model && model.adapter_parameters ? (100 * model.adapter_parameters) / model.base_parameters : 0;

  return (
    <section className="page reveal">
      <h1>{t("model.title")}</h1>
      <p className="lead">{t("model.lead")}</p>

      <div className="principles">
        {principles.map((item, index) => (
          <article key={item.title} style={{ animationDelay: `${80 + index * 70}ms` }}>
            <span className="numeral">{String(index + 1).padStart(2, "0")}</span>
            <h2>{t(item.title)}</h2>
            <p>{t(item.text, item.vars)}</p>
          </article>
        ))}
      </div>

      {model && (
        <div className="stats">
          <div>
            <b>{compactNumber(model.base_parameters, lang)}</b>
            <span>{t("model.stat.params")}</span>
            {vocabulary && vocabulary.parameters_full !== model.base_parameters && (
              <small>{t("model.stat.was", { n: compactNumber(vocabulary.parameters_full, lang) })}</small>
            )}
          </div>
          <div>
            <b>{formatNumber(model.vocab_size, lang)}</b>
            <span>{t("model.stat.vocab")}</span>
            {vocabulary && model.compact_vocab && <small>{t("model.stat.was", { n: formatNumber(vocabulary.full, lang) })}</small>}
          </div>
          {model.adapter_parameters > 0 && (
            <div>
              <b>{compactNumber(model.adapter_parameters, lang)}</b>
              <span>{t("model.stat.lora")}</span>
              <small>{t("model.stat.share", { p: share.toFixed(2) })}</small>
            </div>
          )}
          <div>
            <b className="upper">{model.device}</b>
            <span>{t("model.stat.device")}</span>
            <small>beam {model.num_beams}</small>
          </div>
        </div>
      )}

      <div className="block">
        <h2>{t("model.quality.title")}</h2>
        <p className="lead small">{t("model.quality.lead")}</p>
        {quality ? (
          <div className="quality-grid">
            {Object.entries(quality.testsets).map(([name, testset]) => (
              <QualityTable
                key={name}
                title={name === "flores" || name === "indomain" ? t(`model.testset.${name}` as Key) : testset.title}
                systems={testset.systems}
              />
            ))}
          </div>
        ) : (
          <p className="note mono">{t("model.quality.none")}</p>
        )}
      </div>

      <div className="block">
        <h2>{t("model.train.title")}</h2>
        {training ? (
          <>
            <p className="lead small">{t("model.train.lead")}</p>
            <div className="legend">
              <span className="key corpus">{t("model.train.corpus")}</span>
              <span className="key seen">{t("model.train.seen")}</span>
            </div>
            <div className="bars">
              {DIRECTIONS.filter((direction) => direction in training.train_sizes).map((direction) => {
                const size = training.train_sizes[direction];
                const seen = training.examples_seen[direction] ?? 0;
                return (
                  <div className="bars-row" key={direction}>
                    <Direction name={direction} />
                    <div className="bars-pair">
                      <i style={{ width: `${(100 * size) / largest}%` }} />
                      <b style={{ width: `${(100 * seen) / largest}%` }} />
                    </div>
                    <span className="mono">
                      {formatNumber(size, lang)} · {formatNumber(seen, lang)}
                    </span>
                  </div>
                );
              })}
            </div>
            <p className="note mono">
              {t("model.train.summary", {
                steps: formatNumber(training.steps, lang),
                minutes: Math.round(training.minutes),
                t0: training.sampling.temperature,
                t1: training.sampling.temperature_end ?? training.sampling.temperature,
              })}
            </p>
          </>
        ) : (
          <p className="note">{t("model.train.none")}</p>
        )}
      </div>
    </section>
  );
}
