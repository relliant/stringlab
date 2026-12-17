import type { model } from '@coderline/alphatab'

// Time in quarter notes from the start of playback (repeats unfolded).
export type Mark = {
  beat: number
  length: number
  pitch: number
  velocity?: number
  // For X, fret and pitch are file placeholders, never a playable open string.
  technique?: 'dead' | 'palm_mute'
  string: number | null
  fret: number | null
}
export type Harmony = {
  beat: number
  name: string
  diagram?: { strings: number[]; firstFret: number; barreFrets: number[] }
}
export type Bar = { beat: number; end: number; numerator: number; denominator: number; index: number }
export type Part = {
  name: string
  tuning: number[] // high to low
  capo: number
  notes: Mark[]
  chords: Harmony[]
  index: number // alphaTab track index, or source MIDI track
  inferred?: boolean
}
export type Piece = {
  title: string
  parts: Part[]
  bars: Bar[]
  tempos: { beat: number; bpm: number }[]
  midi: Uint8Array
  mediaStart?: number // original recording time in seconds at beat zero
  alpha?: model.Score
}
export type Loop = [number, number] // quarter note range [start,end)
export type SheetProps = {
  piece: Piece
  part: Part
  bar: Bar
  beat: number
  loop: Loop | null
  zoom: number
  notation: boolean
  follow: boolean
  seek: (beat: number) => void
}
