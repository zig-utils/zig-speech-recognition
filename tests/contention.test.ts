import { expect, test } from 'bun:test'
import { distribution, ReferenceCheck } from '../scripts/contention-analysis.ts'

test('external expectations survive failed warmup and tolerant duration comparisons', () => {
  const ref = new ReferenceCheck('expected', 1, 0.02)
  expect(ref.compare('wrong', 1, true, true).matched).toBe(false)
  expect(ref.compare('expected', 1, false, true).matched).toBe(true)
  const near = ref.compare('expected', 1.02, false, true)
  expect(near.durationMatched).toBe(true)
  expect(near.exactRepeat).toBe(false)
  expect(ref.compare('expected', 1.021, false, true).durationMatched).toBe(false)
  expect(ref.compare('expected', 1, false, true).exactRepeat).toBe(true)
  expect(new ReferenceCheck('', 0, 0).compare('word', 1, true, true).matched).toBe(false)
})

test('a failed warmup leaves an explicit fallback and p95 includes its sample count', () => {
  const ref = new ReferenceCheck(undefined, undefined, 0)
  expect(ref.compare('', 1, true, false).matched).toBe(false)
  expect(ref.source).toBe('missing')
  expect(ref.compare('test', 1, false, true).matched).toBe(true)
  expect(ref.source).toBe('first_success')
  for (const n of [0, 1, 19, 20]) {
    const d = distribution(Array.from({length:n}, (_,i) => i+1))
    expect(d.samples).toBe(n)
    expect(d.undersampled).toBe(n<20)
    expect(d.p95).toBe(n ? Math.ceil(n*0.95) : null)
  }
})

test('duration zero and chronological samples survive analysis', () => {
  const xs = Object.freeze([2, 1, 5, 3])
  expect(distribution(xs).median).toBe(2.5)
  expect(xs).toEqual([2, 1, 5, 3])
  const zero = new ReferenceCheck('', 0, 0)
  expect(zero.compare('', 1, true, true).matched).toBe(false)
  const inferred = new ReferenceCheck(undefined, undefined, 0)
  expect(inferred.compare('', 0, true, true).matched).toBe(true)
  expect(inferred.compare('', 1, false, true).matched).toBe(false)
})
