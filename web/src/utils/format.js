export function kb(bytes, digits = 1) {
  if (bytes == null) return '—'
  return (bytes / 1024).toFixed(digits)
}

export function ratio(value, digits = 2) {
  if (value == null) return '—'
  if (value >= 100) return value.toFixed(0)
  return value.toFixed(digits)
}

export function fixed(value, digits = 4) {
  if (value == null) return '—'
  return Number(value).toFixed(digits)
}

export function deg(value) {
  if (value == null) return '—'
  return `${Number(value).toFixed(2)}°`
}

export function ms(value) {
  if (value == null) return '—'
  return `${Number(value).toFixed(2)} ms`
}

export function pct(value, digits = 0) {
  if (value == null) return '—'
  return `${(value * 100).toFixed(digits)}%`
}

export function integer(value) {
  if (value == null) return '—'
  return new Intl.NumberFormat('en-US').format(value)
}

export function humanBytes(bytes) {
  if (bytes == null) return '—'
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${bytes} B`
}

export function flops(value) {
  if (value == null) return '—'
  if (value >= 1e9) return `${(value / 1e9).toFixed(2)} GFLOP`
  if (value >= 1e6) return `${Math.round(value / 1e6)} MFLOP`
  return `${Math.round(value / 1e3)} KFLOP`
}

export function approxMs(value, estimated = false) {
  if (value == null) return '—'
  return `${estimated ? '~' : ''}${Number(value).toFixed(2)} ms`
}

export function approxFlops(value, estimated = true) {
  if (value == null) return '—'
  return `${estimated ? '~' : ''}${flops(value)}`
}
