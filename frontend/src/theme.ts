function hexToRgbVar(hex: string): string {
  const h = hex.replace('#', '')
  const r = parseInt(h.slice(0, 2), 16)
  const g = parseInt(h.slice(2, 4), 16)
  const b = parseInt(h.slice(4, 6), 16)
  return `${r} ${g} ${b}`
}

export function applyThemeColors(colors: Record<string, string>) {
  const el = document.documentElement
  for (const [k, v] of Object.entries(colors)) {
    if (v.startsWith('#')) el.style.setProperty(`--color-${k}`, hexToRgbVar(v))
  }
}
