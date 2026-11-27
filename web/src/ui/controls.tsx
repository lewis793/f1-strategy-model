import { ReactNode, useEffect, useMemo, useRef, useState } from "react";
import { createPortal } from "react-dom";

export function Field({ label, value, children }: { label: string; value?: ReactNode; children: ReactNode }) {
  return (
    <label className="field">
      <span>
        {label}
        {value !== undefined && <em>{value}</em>}
      </span>
      {children}
    </label>
  );
}

export function Select<T extends string | number>({ value, options, onChange, format, onHover }: {
  value: T; options: T[]; onChange: (v: T) => void; format?: (v: T) => string; onHover?: (v: T) => void;
}) {
  return (
    <select value={String(value)} onChange={(e) => {
      const v = options.find((o) => String(o) === e.target.value);
      if (v !== undefined) onChange(v);
    }}
      onFocus={() => onHover && options.forEach((o) => onHover(o))}>
      {options.map((o) => (
        <option key={String(o)} value={String(o)}>{format ? format(o) : String(o)}</option>
      ))}
    </select>
  );
}

export function Segmented<T extends string>({ value, options, onChange, format }: {
  value: T; options: T[]; onChange: (v: T) => void; format?: (v: T) => string;
}) {
  return (
    <div className="seg">
      {options.map((o) => (
        <button key={o} className={o === value ? "on" : ""} onClick={() => onChange(o)}>{format ? format(o) : o}</button>
      ))}
    </div>
  );
}

export function Toggle({ on, onChange, children, disabled }: { on: boolean; onChange: (v: boolean) => void; children: ReactNode; disabled?: boolean }) {
  return (
    <span className={"toggle" + (on ? " on" : "") + (disabled ? " off" : "")} onClick={() => !disabled && onChange(!on)} role="switch" aria-checked={on}>
      <i />
      {children}
    </span>
  );
}

export function Slider({ value, min, max, step, onChange }: { value: number; min: number; max: number; step: number; onChange: (v: number) => void }) {
  return <input type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))} />;
}

export function NumberInput({ value, min, max, step, onChange, disabled }: { value: number; min?: number; max?: number; step?: number; onChange: (v: number) => void; disabled?: boolean }) {
  const [txt, setTxt] = useState(String(value));
  useEffect(() => setTxt(String(value)), [value]);
  return (
    <input type="number" value={txt} min={min} max={max} step={step} disabled={disabled}
      onChange={(e) => {
        setTxt(e.target.value);
        const v = Number(e.target.value);
        if (e.target.value !== "" && Number.isFinite(v) && (min === undefined || v >= min) && (max === undefined || v <= max)) onChange(v);
      }} />
  );
}

/** Multi-select with chips + type-to-filter dropdown. */
export function MultiSelect({ value, options, onChange, placeholder, max }: {
  value: string[]; options: string[]; onChange: (v: string[]) => void; placeholder?: string; max?: number;
}) {
  const [open, setOpen] = useState(false);
  const [q, setQ] = useState("");
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const close = (e: MouseEvent) => box.current && !box.current.contains(e.target as Node) && setOpen(false);
    document.addEventListener("mousedown", close);
    return () => document.removeEventListener("mousedown", close);
  }, []);
  const left = options.filter((o) => !value.includes(o) && o.toLowerCase().includes(q.toLowerCase()));
  const add = (o: string) => {
    if (max && value.length >= max) return;
    onChange([...value, o]);
    setQ("");
  };
  return (
    <div className="mselect" ref={box}>
      <div className="mselect-box" onClick={() => setOpen(true)}>
        {value.map((v) => (
          <span className="chip" key={v}>{v}<b onClick={(e) => { e.stopPropagation(); onChange(value.filter((x) => x !== v)); }}>✕</b></span>
        ))}
        <input value={q} placeholder={value.length ? "" : placeholder ?? "any"} onChange={(e) => { setQ(e.target.value); setOpen(true); }}
          onKeyDown={(e) => {
            if (e.key === "Enter" && left[0]) add(left[0]);
            if (e.key === "Backspace" && !q && value.length) onChange(value.slice(0, -1));
            if (e.key === "Escape") setOpen(false);
          }} />
      </div>
      {open && left.length > 0 && (
        <div className="mselect-list">
          {left.map((o, i) => <div key={o} className={i === 0 && q ? "hi" : ""} onMouseDown={(e) => { e.preventDefault(); add(o); }}>{o}</div>)}
        </div>
      )}
    </div>
  );
}

/** "Options" popover for chart-specific settings. */
export function Options({ children, label = "Options" }: { children: ReactNode; label?: string }) {
  const [open, setOpen] = useState(false);
  const [side, setSide] = useState<"left" | "right">("right");
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const close = (e: MouseEvent) => ref.current && !ref.current.contains(e.target as Node) && setOpen(false);
    const esc = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false);
    document.addEventListener("mousedown", close);
    document.addEventListener("keydown", esc);
    return () => {
      document.removeEventListener("mousedown", close);
      document.removeEventListener("keydown", esc);
    };
  }, []);
  const toggle = () => {
    // open towards the side with room, so the panel never leaves the viewport
    const r = ref.current?.getBoundingClientRect();
    if (r) setSide(r.right - 340 >= 8 ? "right" : "left");
    setOpen((o) => !o);
  };
  return (
    <div className="pop" ref={ref}>
      <button className="btn small" onClick={toggle} aria-expanded={open}>
        <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><path d="M4 6h10M18 6h2M4 12h4M12 12h8M4 18h12M20 18h0" /><circle cx="16" cy="6" r="2" /><circle cx="10" cy="12" r="2" /><circle cx="18" cy="18" r="2" /></svg>
        {label}
      </button>
      {open && <div className={"pop-panel " + side}>{children}</div>}
    </div>
  );
}

export function Metric({ k, v, title }: { k: string; v: ReactNode; title?: string }) {
  return (
    <div className="metric" title={title}>
      <div className="k">{k}</div>
      <div className="v">{v}</div>
    </div>
  );
}

/** Render page-specific controls into the app sidebar (keeps one layout on every page). */
export function SideSlot({ children }: { children: ReactNode }) {
  const [el, setEl] = useState<HTMLElement | null>(null);
  useEffect(() => setEl(document.getElementById("side-slot")), []);
  return el ? createPortal(children, el) : null;
}

export type Col<R> = {
  key: string; label: string; num?: boolean; width?: number;
  get?: (r: R) => any; fmt?: (v: any, r: R) => ReactNode; bar?: [number, number];
};

/** Sortable table; optional multi-row selection via checkboxes. */
export function Table<R>({ rows, cols, rowKey, selected, onSelect, maxHeight, onRowClick, sortable = true }: {
  rows: R[]; cols: Col<R>[]; rowKey: (r: R, i: number) => string; selected?: string[]; onSelect?: (keys: string[]) => void;
  maxHeight?: number; onRowClick?: (r: R) => void; sortable?: boolean;
}) {
  const [sort, setSort] = useState<{ key: string; dir: 1 | -1 } | null>(null);
  const sorted = useMemo(() => {
    if (!sort) return rows;
    const c = cols.find((x) => x.key === sort.key)!;
    const get = c.get ?? ((r: any) => r[c.key]);
    return [...rows].sort((a, b) => {
      const va = get(a), vb = get(b);
      if (va === vb) return 0;
      if (va === null || va === undefined) return 1;
      if (vb === null || vb === undefined) return -1;
      return (va > vb ? 1 : -1) * sort.dir;
    });
  }, [rows, sort, cols]);
  const sel = new Set(selected ?? []);
  return (
    <div className="tbl-wrap" style={{ maxHeight }}>
      <table>
        <thead>
          <tr>
            {onSelect && <th style={{ width: 28 }} />}
            {cols.map((c) => (
              <th key={c.key} className={c.num ? "num" : ""} style={{ width: c.width }}
                onClick={() => sortable && setSort((s) => (s?.key === c.key ? (s.dir === 1 ? { key: c.key, dir: -1 } : null) : { key: c.key, dir: 1 }))}>
                {c.label}{sort?.key === c.key ? (sort.dir === 1 ? " ▲" : " ▼") : ""}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {sorted.map((r, i) => {
            const k = rowKey(r, i);
            return (
              <tr key={k} className={(sel.has(k) ? "sel " : "") + (onRowClick || onSelect ? "clickable" : "")}
                onClick={() => {
                  if (onRowClick) onRowClick(r);
                  else if (onSelect) onSelect(sel.has(k) ? [...sel].filter((x) => x !== k) : [...sel, k]);
                }}>
                {onSelect && <td><input type="checkbox" readOnly checked={sel.has(k)} /></td>}
                {cols.map((c) => {
                  const v = c.get ? c.get(r) : (r as any)[c.key];
                  if (c.bar) {
                    const f = Math.max(0, Math.min(1, ((v ?? 0) - c.bar[0]) / (c.bar[1] - c.bar[0])));
                    return <td key={c.key} className="num"><span className="barbg"><i style={{ width: `${f * 100}%` }} /></span>{c.fmt ? c.fmt(v, r) : v}</td>;
                  }
                  return <td key={c.key} className={c.num ? "num" : ""}>{c.fmt ? c.fmt(v, r) : v ?? "–"}</td>;
                })}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

export function Tabs<T extends string>({ value, options, onChange }: { value: T; options: T[]; onChange: (v: T) => void }) {
  return (
    <div className="tabs">
      {options.map((o) => <button key={o} className={o === value ? "on" : ""} onClick={() => onChange(o)}>{o}</button>)}
    </div>
  );
}

export function Card({ children, busy }: { children: ReactNode; busy?: boolean }) {
  return <div className="card">{children}{busy && <div className="busy-veil" />}</div>;
}
