import type { Mark, Piece } from './model'

// Matches PracticePlayer.Note. An X carries a string number instead of a MIDI pitch.
export function playbackRow(n: Mark) {
  const kind = n.technique === 'dead' ? 1 : n.technique === 'palm_mute' ? 2 : 0
  return [n.beat, n.length, kind === 1 ? (n.string ?? 3) : n.pitch, n.velocity ?? 96, kind]
}

export type Book = {
  id: string
  sample?: boolean
  file: string
  title: string
  ext: string
  favorite: boolean
  last: number
  position: number
  track: number
  page: number
  count: number
  bpm: number
  thumbnail: string
  preview: number[][]
}
export type Document = { ticket: string; book: Book; piece?: Piece; text?: string }
export type Time = { kind: 'time'; id: string; beat: number; playing: boolean }
export type Voice = 'backing' | 'original' | 'synth'
export type GuitarTone = { program: number; brightness: number; reverb: number }
export type Mix = {
  kind: 'mix'
  tone: GuitarTone
  followsDefault: boolean
  id: string
  firstBeat: number
  automatic: boolean
  channels: Record<Voice, { enabled: boolean; volume: number; file: string; available: boolean }>
}
export type Event =
  | Mix
  | { kind: 'library'; items: Book[] }
  | { kind: 'home'; search: boolean }
  | { kind: 'load'; item: Book; ticket: string; source: string; batch: boolean }
  | { kind: 'error'; message: string; locate?: string }
  | { kind: 'page'; id: string; page: number }
  | Time

declare global {
  interface Window {
    webkit?: {
      messageHandlers: { reader: { postMessage: (message: Record<string, unknown>) => void } }
    }
    receive: (event: Event) => void
  }
}
export function send(cmd: string, fields: Record<string, unknown> = {}) {
  window.webkit?.messageHandlers.reader.postMessage({ cmd, ...fields })
}
export function format(ext: string) {
  return (
    (
      { mid: 'MIDI', midi: 'MIDI', xml: 'MusicXML', musicxml: 'MusicXML', json: 'JSON' } as Record<
        string,
        string
      >
    )[ext] || ext.toUpperCase()
  )
}
export const isStatic = (book: Book) => book.ext === 'pdf' || book.ext === 'txt'
export const locationLabel = (b: Book) =>
  b.ext === 'txt'
    ? '文本六线谱'
    : b.ext === 'pdf'
      ? `第 ${b.page} / ${b.count} 页`
      : `第 ${b.page} / ${b.count} 小节`

export function bytesToString(bytes: Uint8Array) {
  let result = ''
  for (let i = 0; i < bytes.length; i += 16384)
    result += String.fromCharCode(...bytes.subarray(i, i + 16384))
  return btoa(result)
}
export function beatsFor(piece: Piece) {
  const clicks: number[][] = []
  for (const bar of piece.bars) {
    if (
      !Number.isFinite(bar.beat) ||
      !Number.isFinite(bar.end) ||
      bar.end <= bar.beat ||
      bar.denominator <= 0 ||
      bar.denominator > 128 ||
      bar.numerator > 64
    )
      throw Error('拍号或小节时长无效')
    for (let k = 0; k < bar.numerator; k++) {
      const beat = bar.beat + (k * 4) / bar.denominator
      if (beat >= bar.end - 1e-6) break
      clicks.push([beat, k === 0 ? 1 : 0])
    }
    if (clicks.length > 100000) throw Error('曲谱过长，请先分段')
  }
  return clicks
}
export function indexAt<T extends { beat: number }>(items: T[], value: number) {
  let lo = 0,
    hi = items.length
  while (lo < hi) {
    const mid = (lo + hi) >>> 1
    if (items[mid].beat <= value) lo = mid + 1
    else hi = mid
  }
  return Math.max(0, lo - 1)
}
