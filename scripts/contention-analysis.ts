export function distribution(values: readonly number[]) {
  const xs = [...values].sort((x, y) => x - y)
  return {
    samples: xs.length,
    undersampled: xs.length < 20,
    min: xs[0] ?? null,
    median: xs.length ? (xs[Math.floor((xs.length - 1) / 2)] + xs[Math.floor(xs.length / 2)]) / 2 : null,
    p95: xs[Math.ceil(0.95 * xs.length) - 1] ?? null,
    max: xs.at(-1) ?? null,
  }
}

export class ReferenceCheck {
  private first?: { text: string, duration: number, warming: boolean }
  constructor(private supplied: string | undefined, private target: number | undefined, private tolerance: number) {}

  get source() {
    if (this.supplied !== undefined) return 'supplied'
    return !this.first ? 'missing' : this.first.warming ? 'warmup' : 'first_success'
  }

  compare(text: string, duration: number, warming: boolean, expected: boolean) {
    const baseline = this.first
    const exactRepeat = !!baseline && text === baseline.text && duration === baseline.duration
    const transcriptMatched = text === (this.supplied ?? baseline?.text ?? text)
    const target = this.target ?? baseline?.duration ?? duration
    const delta = Math.abs(duration - target)
    const durationMatched = delta <= this.tolerance ||
      (this.tolerance > 0 && delta - this.tolerance <= Number.EPSILON * Math.max(duration,target))
    const matched = expected && transcriptMatched && durationMatched
    if (matched && !baseline) this.first = { text, duration, warming }
    return { matched, exactRepeat, durationMatched, transcriptMatched }
  }
}
