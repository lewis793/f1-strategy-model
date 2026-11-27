// Tiny hash router: #/page?key=value. Instant, no reload, works on GitHub Pages.
import { useEffect, useState } from "react";

export type Route = { page: string; params: Record<string, string> };

export function parse(hash = window.location.hash): Route {
  const h = hash.replace(/^#\/?/, "");
  const [page, qs] = h.split("?");
  const params: Record<string, string> = {};
  new URLSearchParams(qs || "").forEach((v, k) => (params[k] = v));
  return { page: page || "planner", params };
}

export function href(page: string, params: Record<string, string | number | undefined> = {}): string {
  const q = Object.entries(params)
    .filter(([, v]) => v !== undefined && v !== "")
    .map(([k, v]) => `${encodeURIComponent(k)}=${encodeURIComponent(String(v))}`)
    .join("&");
  return `#/${page}${q ? "?" + q : ""}`;
}

export function navigate(page: string, params: Record<string, string | number | undefined> = {}, replace = false) {
  const h = href(page, params);
  if (replace) history.replaceState(null, "", h);
  else history.pushState(null, "", h);
  window.dispatchEvent(new HashChangeEvent("hashchange"));
}

/** Update query params of the current page without adding history entries. */
export function setParams(params: Record<string, string | number | undefined>) {
  const r = parse();
  navigate(r.page, { ...r.params, ...params }, true);
}

export function useRoute(): Route {
  const [r, setR] = useState(parse());
  useEffect(() => {
    const on = () => setR(parse());
    window.addEventListener("hashchange", on);
    window.addEventListener("popstate", on);
    return () => {
      window.removeEventListener("hashchange", on);
      window.removeEventListener("popstate", on);
    };
  }, []);
  return r;
}
