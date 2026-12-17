import { expect, it } from 'vitest'
import {
  applyPhrase,
  beatAt,
  timeAt,
  free,
  legatoSource,
  legatoLabel,
  positions,
  tunings,
  barCount,
  transpose,
  type Note,
  type Score,
} from './music'
it('transposes chord root and independent bass without changing quality', () => {
  expect(transpose('Cm7/G', 2)).toBe('Dm7/A')
  expect(transpose('Bbmaj7', -1)).toBe('Amaj7')
})
const score = {
  beats: [0.25, 0.75, 1.4, 2],
  bpm: 100,
  meter: 4,
  capo: 0,
  tuning: tunings['标准调弦'],
  duration: 3,
  notes: [],
} as unknown as Score
it('tempo map locates media times including the last partial bar', () => {
  for (const beat of [0, 0.5, 1.5, 2.95, 3, 4])
    expect(beatAt(score, timeAt(score, beat))).toBeCloseTo(beat, 5)
  expect(barCount(score)).toBe(2)
})
it('capo and overlapping notes constrain manual fingering', () => {
  expect(positions(score, 64).slice(0, 2)).toEqual([
    { string: 1, fret: 0 },
    { string: 2, fret: 5 },
  ])
  expect(positions({ ...score, capo: 2 }, 64)[0]).toEqual({
    string: 2,
    fret: 3,
  })
  const n = { id: 'a', pitch: 64, string: 1, beat: 0, length: 2 } as Note
  expect(free({ ...score, notes: [n] }, { ...n, id: 'b', beat: 1 })[0].string).toBe(2)
  expect(free({ ...score, notes: [n] }, { ...n, id: 'b', beat: 2 })[0].string).toBe(1)
})

const first = {
  id: 'a',
  pitch: 64,
  start: 0,
  end: 1,
  beat: 0,
  length: 2,
  string: 1,
  fret: 0,
  source: 'audio',
  technique: 'vibrato',
  locked: false,
} as Note
it('resolves legato chains and protects explicit sources', () => {
  const a = { ...first, beat: 0, length: 1, fret: 0, technique: null } as Note
  const b = { ...a, id: 'b', beat: 1, fret: 2, pitch: 66, technique: 'hammer' as const }
  const c = { ...a, id: 'c', beat: 2, technique: 'pull' as const, legato_from: 'b' }
  expect(legatoSource([c, a, b], b).source?.id).toBe('a')
  expect(legatoLabel(b, a)).toBe('1 弦 0h2')
  expect(legatoSource([a, b, c], c).source?.id).toBe('b')
  expect(legatoSource([a, { ...b, string: 2 }, c], c).error).toMatch(/来源音已改变/)
  expect(legatoSource([a, { ...b, beat: 1.01 }], { ...b, beat: 1.01 }).error).toMatch(/休止/)
  expect(legatoSource([{ ...a, technique: 'dead' }, b], b).error).toMatch(/X/)
  expect(legatoSource([{ ...a, technique: 'slide' }, b], b).error).toMatch(/滑音/)
  expect(legatoSource([a, { ...b, fret: 0 }], { ...b, fret: 0 }).error).toMatch(/高于/)
  expect(legatoSource([a, { ...b, fret: 12 }], { ...b, fret: 12 }).source?.id).toBe('a')
})
const second = { ...first, id: 'b', pitch: 65, string: 2, fret: 6 }
const swap = [
  { note_id: 'a', string: 2, fret: 5 },
  { note_id: 'b', string: 1, fret: 1 },
]

it('applies a simultaneous swap as one immutable edit with original timing and techniques', () => {
  const before = { ...score, notes: [first, second] }
  const after = applyPhrase(before, swap)
  expect(after.notes).toEqual([
    { ...first, string: 2, fret: 5, source: 'manual', locked: true },
    { ...second, string: 1, fret: 1, source: 'manual', locked: true },
  ])
  expect(before.notes.map((n) => n.string)).toEqual([1, 2])
  expect(before.notes.every((n) => !n.locked)).toBe(true)
})

it('rejects the entire plan on stale IDs, duplicate edits, invalid pitches and sustained strings', () => {
  const s = { ...score, notes: [first, second] }
  expect(() => applyPhrase(s, [swap[0]])).toThrow(/延音冲突/)
  expect(() => applyPhrase(s, [...swap, swap[0]])).toThrow(/重复/)
  expect(() => applyPhrase(s, [{ ...swap[0], fret: 6 }])).toThrow(/音高/)
  expect(() => applyPhrase(s, [{ ...swap[0], note_id: 'gone' }])).toThrow(/已更新/)
})

it('offers unoccupied strings for dead notes regardless of anchor pitch and rejects fingering changes', () => {
  const dead = { ...first, technique: 'dead' as const, pitch: 64 }
  const occupied = { ...second, string: 3 }
  const s = { ...score, capo: 2, notes: [dead, occupied] }
  expect(free(s, dead)).toEqual([1, 2, 4, 5, 6].map((string) => ({ string, fret: 0 })))
  expect(() => applyPhrase(s, [{ note_id: dead.id, string: 2, fret: 3 }])).toThrow(/锁定/)
})

it('protects manual, locked and video-supported fingerings', () => {
  for (const change of [
    { locked: true },
    { source: 'manual' as const },
    { source: 'vision' as const },
  ]) {
    expect(() => applyPhrase({ ...score, notes: [first, { ...second, ...change }] }, swap)).toThrow(
      /锁定/,
    )
  }
})
