import type { Lang, SourceLang } from "../api";
import { LANGS } from "../api";
import { NATIVE, SHORT } from "../i18n";

// Схема «три языка — шесть направлений». Активное направление подсвечено;
// щелчок по стрелке выбирает направление перевода.

const NODES: Record<Lang, { x: number; y: number }> = {
  kk: { x: 100, y: 26 },
  ru: { x: 26, y: 150 },
  en: { x: 174, y: 150 },
};
const RADIUS = 21;

function arrow(from: Lang, to: Lang) {
  const a = NODES[from];
  const b = NODES[to];
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const length = Math.hypot(dx, dy);
  const ux = dx / length;
  const uy = dy / length;
  // Две встречные стрелки между парой языков разнесены в стороны от общей оси.
  const shift = 6.5;
  const px = -uy * shift;
  const py = ux * shift;
  const gap = RADIUS + 7;
  const x1 = a.x + ux * gap + px;
  const y1 = a.y + uy * gap + py;
  const x2 = b.x - ux * (gap + 3) + px;
  const y2 = b.y - uy * (gap + 3) + py;
  const head = 6;
  const hx = x2 - ux * head;
  const hy = y2 - uy * head;
  const points = `${x2},${y2} ${hx - uy * head * 0.55},${hy + ux * head * 0.55} ${hx + uy * head * 0.55},${hy - ux * head * 0.55}`;
  return { x1, y1, x2: hx, y2: hy, points };
}

interface Props {
  source: SourceLang;
  resolved: Lang | null; // язык источника с учётом автоопределения
  target: Lang;
  onPick: (source: Lang, target: Lang) => void;
}

export function Triad({ source, resolved, target, onPick }: Props) {
  const active = source === "auto" ? resolved : source;
  return (
    <svg className="triad" viewBox="0 0 200 180" role="group" aria-label="RU · KK · EN">
      {LANGS.flatMap((from) =>
        LANGS.filter((to) => to !== from).map((to) => {
          const line = arrow(from, to);
          const on = active === from && target === to;
          return (
            <g
              key={`${from}-${to}`}
              className={on ? "triad-edge on" : "triad-edge"}
              onClick={() => onPick(from, to)}
              role="button"
              tabIndex={0}
              aria-label={`${NATIVE[from]} → ${NATIVE[to]}`}
              aria-pressed={on}
              onKeyDown={(event) => {
                if (event.key === "Enter" || event.key === " ") {
                  event.preventDefault();
                  onPick(from, to);
                }
              }}
            >
              <line className="triad-hit" x1={line.x1} y1={line.y1} x2={line.x2} y2={line.y2} />
              <line className="triad-line" x1={line.x1} y1={line.y1} x2={line.x2} y2={line.y2} />
              <polygon className="triad-head" points={line.points} />
            </g>
          );
        }),
      )}
      {LANGS.map((lang) => {
        const node = NODES[lang];
        const role = lang === active ? "from" : lang === target ? "to" : "";
        return (
          <g key={lang} className={`triad-node ${role}`}>
            <circle cx={node.x} cy={node.y} r={RADIUS} />
            <text x={node.x} y={node.y + 4.5} textAnchor="middle">
              {SHORT[lang]}
            </text>
          </g>
        );
      })}
    </svg>
  );
}
