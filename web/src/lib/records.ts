/** {columns, rows} (exported DataFrame) → array of objects */
export function records<T = any>(t: { columns: string[]; rows: any[][] } | undefined): T[] {
  if (!t) return [];
  return t.rows.map((r) => Object.fromEntries(t.columns.map((c, i) => [c, r[i]])) as T);
}
