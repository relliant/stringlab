import * as alphaTab from '@coderline/alphatab'
import { parseMidi, writeMidi, type MidiEvent } from 'midi-file'
import type { Bar, Harmony, Mark, Part, Piece } from './model'

import { tunings } from '../music'

const STANDARD = tunings['标准调弦']
const PPQ = 960

type ScoreJson = {
  version: number
  title: string
  duration: number
  bpm: number
  meter: number
  beats?: number[]
  tuning: number[]
  capo: number
  notes: (Omit<Mark, 'technique'> & { technique?: string | null })[]
  chords: Harmony[]
}

function barsFor(
  end: number,
  signatures: { beat: number; numerator: number; denominator: number }[],
): Bar[] {
  const changes = signatures.slice().sort((a, b) => a.beat - b.beat)
  if (!changes.length || changes[0].beat > 0) changes.unshift({ beat: 0, numerator: 4, denominator: 4 })
  const bars: Bar[] = []
  let beat = 0,
    i = 0
  while (beat < Math.max(end, 0.000001)) {
    while (i + 1 < changes.length && changes[i + 1].beat <= beat + 1e-8) i++
    const { numerator, denominator } = changes[i]
    const next = Math.min(beat + (numerator * 4) / denominator, changes[i + 1]?.beat ?? Infinity)
    if (!(next > beat) || bars.length >= 100000) throw new Error('无效的小节或拍号')
    bars.push({ beat, end: next, numerator, denominator, index: bars.length })
    beat = next
  }
  return bars
}

function midiFromParts(parts: Part[], tempos: Piece['tempos'], bars: Bar[]): Uint8Array {
  type Timed = { tick: number; order: number; event: MidiEvent }
  const meta: Timed[] = [
    ...tempos.map((t) => ({
      tick: Math.round(t.beat * PPQ),
      order: 0,
      event: {
        deltaTime: 0,
        meta: true as const,
        type: 'setTempo' as const,
        microsecondsPerBeat: Math.round(60000000 / t.bpm),
      },
    })),
    ...bars
      .filter(
        (b, i) =>
          !i || b.numerator !== bars[i - 1].numerator || b.denominator !== bars[i - 1].denominator,
      )
      .map((b) => ({
        tick: Math.round(b.beat * PPQ),
        order: 0,
        event: {
          deltaTime: 0,
          meta: true as const,
          type: 'timeSignature' as const,
          numerator: b.numerator,
          denominator: b.denominator,
          metronome: 24,
          thirtyseconds: 8,
        },
      })),
  ]
  const track = (events: Timed[], endTick = 0): MidiEvent[] => {
    events.sort((a, b) => a.tick - b.tick || a.order - b.order)
    let last = 0
    const result = events.map(({ tick, event }) => {
      const deltaTime = tick - last
      last = tick
      return { ...event, deltaTime } as MidiEvent
    })
    result.push({ deltaTime: Math.max(0, endTick - last), meta: true, type: 'endOfTrack' })
    return result
  }
  const tracks = [
    track(meta, Math.round((bars.at(-1)?.end ?? 0) * PPQ)),
    ...parts.map((part, index) => {
      const channel = index % 15 >= 9 ? (index % 15) + 1 : index % 15
      const events: Timed[] = [
        { tick: 0, order: 0, event: { deltaTime: 0, meta: true, type: 'trackName', text: part.name } },
      ]
      for (const n of part.notes) {
        // The two muted articulations are sent separately to the native samplers.
        if (n.technique) continue
        const start = Math.max(0, Math.round(n.beat * PPQ)),
          end = Math.max(start + 1, Math.round((n.beat + n.length) * PPQ))
        events.push({
          tick: start,
          order: 1,
          event: {
            deltaTime: 0,
            type: 'noteOn',
            channel,
            noteNumber: n.pitch,
            velocity: n.velocity ?? 85,
          },
        })
        events.push({
          tick: end,
          order: 0,
          event: { deltaTime: 0, type: 'noteOff', channel, noteNumber: n.pitch, velocity: 0 },
        })
      }
      return track(events)
    }),
  ]
  return Uint8Array.from(
    writeMidi({ header: { format: 1, numTracks: tracks.length, ticksPerBeat: PPQ }, tracks }),
  )
}

function fromJson(value: unknown): Piece {
  const s = value as ScoreJson
  if (
    !s ||
    s.version !== 1 ||
    typeof s.title !== 'string' ||
    s.title.length > 128 ||
    !Array.isArray(s.notes) ||
    s.notes.length > 60000 ||
    !Array.isArray(s.chords) ||
    s.chords.length > 40000 ||
    !Array.isArray(s.tuning) ||
    s.tuning.length !== 6 ||
    s.tuning.some((p) => !Number.isInteger(p) || p < 25 || p > 80) ||
    !Number.isInteger(s.capo) ||
    s.capo < 0 ||
    s.capo > 12 ||
    !Number.isFinite(s.bpm) ||
    s.bpm < 30 ||
    s.bpm > 300 ||
    !Number.isInteger(s.meter) ||
    s.meter < 2 ||
    s.meter > 7 ||
    !Number.isFinite(s.duration) ||
    s.duration <= 0 ||
    s.duration > 7200 ||
    (s.beats !== undefined && (!Array.isArray(s.beats) || s.beats.length > 40000))
  )
    throw new Error('无效的工程 JSON')
  if (
    s.beats?.some(
      (b, i) =>
        !Number.isFinite(b) ||
        Math.abs(b) > s.duration + 20 ||
        (i > 0 && (b <= s.beats![i - 1] || b - s.beats![i - 1] > 0xffffff / 1e6)),
    )
  )
    throw new Error('无效的节拍时间')
  if (
    s.chords.some(
      (c) =>
        !c ||
        !Number.isFinite(c.beat) ||
        c.beat < 0 ||
        c.beat > s.duration * 5 + 16 ||
        typeof c.name !== 'string' ||
        !c.name.length ||
        c.name.length > 24,
    )
  )
    throw new Error('无效的和弦')
  const notes = s.notes.map((n): Mark => {
    if (
      !n ||
      !Number.isFinite(n.beat) ||
      n.beat < 0 ||
      !Number.isFinite(n.length) ||
      n.length <= 0 ||
      n.beat + n.length > s.duration * 5 + 16 ||
      !Number.isInteger(n.pitch) ||
      n.pitch < 0 ||
      n.pitch > 127 ||
      (n.string == null) !== (n.fret == null) ||
      (n.string != null &&
        (!Number.isInteger(n.string) ||
          n.string < 1 ||
          n.string > 6 ||
          !Number.isInteger(n.fret) ||
          n.fret! < 0 ||
          n.fret! + s.capo > 24 ||
          s.tuning[n.string - 1] + s.capo + n.fret! !== n.pitch))
    )
      throw new Error('无效的音符')
    if (
      n.velocity !== undefined &&
      (!Number.isInteger(n.velocity) || n.velocity < 1 || n.velocity > 127)
    )
      throw new Error('无效的音符力度')
    if (n.technique === 'dead' && (!n.string || n.fret !== 0))
      throw new Error('X 闷音需要指定琴弦和零品占位')
    return {
      beat: n.beat,
      length: n.length,
      technique: n.technique === 'dead' || n.technique === 'palm_mute' ? n.technique : undefined,
      pitch: n.pitch,
      string: n.string ?? null,
      fret: n.fret ?? null,
      velocity: n.velocity,
    }
  })
  const part: Part = {
    name: 'Guitar',
    index: 0,
    tuning: [...s.tuning],
    capo: s.capo ?? 0,
    notes,
    chords: s.chords.map((c) => ({ beat: c.beat, name: c.name })),
  }
  const tempos: Piece['tempos'] = []
  const beats = s.beats ?? []
  for (let i = 0; i + 1 < beats.length; i++) {
    const bpm = 60 / (beats[i + 1] - beats[i])
    if (!Number.isFinite(bpm) || bpm <= 0) throw new Error('无效的节拍时间')
    if (!tempos.length || Math.abs(tempos.at(-1)!.bpm - bpm) > 1e-6) tempos.push({ beat: i, bpm })
  }
  if (!tempos.length) tempos.push({ beat: 0, bpm: s.bpm })
  const durationBeat = beats.length
    ? beats.length - 1 + (Math.max(0, s.duration - beats[beats.length - 1]) * tempos.at(-1)!.bpm) / 60
    : (s.duration * s.bpm) / 60
  let end = durationBeat
  for (const note of notes) end = Math.max(end, note.beat + note.length)
  for (const chord of part.chords) end = Math.max(end, chord.beat + 1e-6)
  const bars = barsFor(end, [{ beat: 0, numerator: s.meter, denominator: 4 }])
  return {
    title: s.title || '未命名',
    parts: [part],
    bars,
    tempos,
    midi: midiFromParts([part], tempos, bars),
    mediaStart: beats[0],
  }
}

function inferFingering(notes: Mark[]): void {
  const occupied = Array<number>(STANDARD.length).fill(0)
  notes.sort((a, b) => a.beat - b.beat || a.pitch - b.pitch)
  for (let i = 0; i < notes.length;) {
    let end = i + 1
    while (end < notes.length && notes[end].beat === notes[i].beat) end++
    const group = notes
      .slice(i, end)
      .map((note) => ({
        note,
        positions: STANDARD.flatMap((pitch, index) => {
          const fret = note.pitch - pitch
          return fret >= 0 && fret <= 24 && occupied[index] <= note.beat + 1e-9 ? [{ index, fret }] : []
        }).sort((a, b) => a.fret - b.fret || a.index - b.index),
      }))
      .sort((a, b) => a.positions.length - b.positions.length)
    for (const { note, positions } of group) {
      const position = positions.find((p) => occupied[p.index] <= note.beat + 1e-9)
      if (position) {
        note.string = position.index + 1
        note.fret = position.fret
        occupied[position.index] = note.beat + note.length
      }
    }
    i = end
  }
}

function fromMidi(bytes: Uint8Array, title: string): Piece {
  const file = parseMidi(bytes)
  const ppq = file.header.ticksPerBeat
  if (!ppq || file.header.format > 1) throw new Error('不支持 SMPTE 或格式 2 MIDI')
  const tempos: Piece['tempos'] = [],
    signatures: { beat: number; numerator: number; denominator: number }[] = []
  const parts: Part[] = []
  if (file.header.numTracks !== file.tracks.length || file.tracks.length > 256)
    throw new Error('MIDI 轨道无效或过多')
  let extent = 0,
    total = 0
  file.tracks.forEach((events, index) => {
    let tick = 0,
      name = `Track ${index + 1}`
    const notes: Mark[] = [],
      active = new Map<string, { beat: number; velocity: number }[]>()
    for (const e of events) {
      if (++total > 500000 || !Number.isFinite(e.deltaTime) || e.deltaTime < 0)
        throw new Error('MIDI 事件异常或过多')
      tick += e.deltaTime
      const beat = tick / ppq
      extent = Math.max(extent, beat)
      if (e.type === 'trackName') {
        try {
          name = new TextDecoder('utf-8', { fatal: true }).decode(
            Uint8Array.from(e.text, (c) => c.charCodeAt(0)),
          )
        } catch {
          name = e.text
        }
      } else if (e.type === 'setTempo' && e.microsecondsPerBeat > 0)
        tempos.push({ beat, bpm: 60000000 / e.microsecondsPerBeat })
      else if (e.type === 'timeSignature' && e.numerator > 0 && e.denominator > 0)
        signatures.push({ beat, numerator: e.numerator, denominator: e.denominator })
      else if (e.type === 'noteOn' || e.type === 'noteOff') {
        const key = `${e.channel}:${e.noteNumber}`
        if (e.type === 'noteOn' && e.velocity > 0) {
          const pending = active.get(key) ?? []
          pending.push({ beat, velocity: e.velocity })
          active.set(key, pending)
        } else {
          const start = active.get(key)?.shift()
          if (start && beat > start.beat)
            notes.push({
              beat: start.beat,
              length: beat - start.beat,
              velocity: start.velocity,
              pitch: e.noteNumber,
              string: null,
              fret: null,
            })
        }
      }
    }
    if (notes.length) {
      inferFingering(notes)
      parts.push({ name, index, tuning: [...STANDARD], capo: 0, notes, chords: [], inferred: true })
    }
  })
  tempos.sort((a, b) => a.beat - b.beat)
  if (!tempos.length || tempos[0].beat > 0) tempos.unshift({ beat: 0, bpm: 120 })
  return { title, parts, bars: barsFor(extent, signatures), tempos, midi: bytes }
}

// alphaTab attaches direction words to the nearest beat. Read MusicXML directions
// separately where a DOM parser is available, preserving their exact offsets.
function chordText(text: string | null | undefined) {
  const name = text?.trim()
  return name &&
    /^[A-G][#♯b♭]?(?:m|maj|min|dim|aug|sus|add|M|mM)?(?:[0-9]{1,2})?(?:[b#][0-9]+)?(?:\/[A-G][#♯b♭]?)?$/.test(
      name,
    )
    ? name
    : null
}

function xmlDirections(bytes: Uint8Array): Harmony[][][] | null {
  if (typeof DOMParser === 'undefined') return null
  const text = new TextDecoder().decode(bytes)
  if (!/^\s*(?:<\?xml[^>]*>\s*)?(?:<!DOCTYPE[^>]*>\s*)?<score-partwise[\s>]/i.test(text)) return null
  const doc = new DOMParser().parseFromString(text, 'application/xml')
  if (doc.querySelector('parsererror')) return null
  const children = (e: Element, name: string) =>
    Array.from(e.children).filter((c) => c.localName === name)
  const number = (e: Element | undefined, fallback = 0) => {
    const n = Number(e?.textContent)
    return e && Number.isFinite(n) ? n : fallback
  }
  return children(doc.documentElement, 'part').map((part) => {
    let divisions = 1
    return children(part, 'measure').map((measure) => {
      let cursor = 0
      const directions: Harmony[] = []
      for (const element of Array.from(measure.children)) {
        if (element.localName === 'attributes')
          divisions = number(children(element, 'divisions')[0], divisions) || divisions
        else if (element.localName === 'direction') {
          const offset = number(children(element, 'offset')[0]) / divisions
          for (const type of children(element, 'direction-type'))
            for (const words of children(type, 'words')) {
              const name = chordText(words.textContent)
              if (name) directions.push({ beat: cursor + offset, name })
            }
        } else if (element.localName === 'backup')
          cursor -= number(children(element, 'duration')[0]) / divisions
        else if (element.localName === 'forward')
          cursor += number(children(element, 'duration')[0]) / divisions
        else if (element.localName === 'note' && !children(element, 'chord').length)
          cursor += number(children(element, 'duration')[0]) / divisions
      }
      return directions
    })
  })
}

function fromAlpha(bytes: Uint8Array): Piece {
  const score = alphaTab.importer.ScoreLoader.loadScoreFromBytes(bytes)
  const file = new alphaTab.midi.MidiFile()
  const generator = new alphaTab.midi.MidiFileGenerator(
    score,
    new alphaTab.Settings(),
    new alphaTab.midi.AlphaSynthMidiFileHandler(file, true),
  )
  // alphaTab otherwise generates a pitched note even for X. Exclude only those
  // attacks destined for separate samplers, not their whole beat (or other
  // strings playing the same pitch). Keep the tempo, repeats and normal effects.
  const mutedBeats = new Map<alphaTab.model.Beat, alphaTab.model.Note[]>()
  for (const track of score.tracks)
    for (const staff of track.staves)
      for (const bar of staff.bars)
        for (const voice of bar.voices)
          for (const beat of voice.beats) {
            if (!beat.notes.some((n) => n.isDead || n.isPalmMute)) continue
            mutedBeats.set(beat, beat.notes)
            beat.notes = beat.notes.filter((n) => !n.isDead && !n.isPalmMute)
          }
  try {
    generator.generate()
  } finally {
    for (const [beat, notes] of mutedBeats) beat.notes = notes
  }
  const lookup = generator.tickLookup.masterBars
  const bars: Bar[] = lookup.map((b) => ({
    beat: b.start / PPQ,
    end: b.end / PPQ,
    numerator: b.masterBar.timeSignatureNumerator,
    denominator: b.masterBar.timeSignatureDenominator,
    index: b.masterBar.index,
  }))
  const tempos: Piece['tempos'] = []
  for (const b of lookup) {
    if (!tempos.length || tempos.at(-1)!.bpm !== b.tempo)
      tempos.push({ beat: b.start / PPQ, bpm: b.tempo })
    for (const t of b.tempoChanges)
      if (!tempos.length || tempos.at(-1)!.bpm !== t.tempo)
        tempos.push({ beat: t.tick / PPQ, bpm: t.tempo })
  }
  const directions = xmlDirections(bytes)
  const parts: Part[] = score.tracks.map((track) => {
    const staff = track.staves[0]
    const notes: Mark[] = [],
      chords: Harmony[] = []
    const lastTies = new Map<number, Mark>()
    for (const occurrence of lookup) {
      for (const direction of directions?.[track.index]?.[occurrence.masterBar.index] ?? [])
        chords.push({ ...direction, beat: occurrence.start / PPQ + direction.beat })
      for (const st of track.staves) {
        const bar = st.bars[occurrence.masterBar.index]
        if (!bar) continue
        for (const voice of bar.voices)
          for (const beat of voice.beats) {
            const at = (occurrence.start + beat.playbackStart) / PPQ
            const chord = beat.chord
            if (chord?.name)
              chords.push({
                beat: at,
                name: chord.name,
                ...(chord.strings.length
                  ? {
                      diagram: {
                        strings: [...chord.strings],
                        firstFret: chord.firstFret,
                        barreFrets: [...chord.barreFrets],
                      },
                    }
                  : {}),
              })
            else if (!directions && chordText(beat.text))
              chords.push({ beat: at, name: beat.text!.trim() })
            for (const note of beat.notes) {
              const length = beat.playbackDuration / PPQ
              const previous = note.tieOrigin && lastTies.get(note.tieOrigin.id)
              if (
                note.isTieDestination &&
                previous &&
                Math.abs(previous.beat + previous.length - at) < 1e-5
              ) {
                previous.length += length
                lastTies.set(note.id, previous)
              } else {
                const mark: Mark = {
                  beat: at,
                  length,
                  pitch: note.realValue,
                  technique: note.isDead ? 'dead' : note.isPalmMute ? 'palm_mute' : undefined,
                  velocity: Math.min(127, 15 + 16 * note.dynamics),
                  string: note.isStringed ? st.tuning.length + 1 - note.string : null,
                  fret: note.isStringed ? (note.isDead ? 0 : note.fret) : null,
                }
                notes.push(mark)
                lastTies.set(note.id, mark)
              }
            }
          }
      }
    }
    return {
      name: track.name,
      index: track.index,
      tuning: staff?.tuning.length ? [...staff.tuning] : [...STANDARD],
      capo: staff?.capo ?? 0,
      notes: notes.sort((a, b) => a.beat - b.beat),
      chords: chords.sort((a, b) => a.beat - b.beat),
    }
  })
  return {
    title: score.title || '未命名',
    parts,
    bars,
    tempos: tempos.length ? tempos : [{ beat: 0, bpm: score.tempo || 120 }],
    midi: file.toBinary(),
    alpha: score,
  }
}

export function parsePiece(extension: string, bytes: Uint8Array): Piece {
  if (!bytes.length || bytes.byteLength > 32 * 1024 * 1024) throw new Error('文件为空或超过大小限制')
  if (extension === 'json')
    return fromJson(JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(bytes)))
  if (extension === 'mid' || extension === 'midi') {
    if (bytes.length < 22 || String.fromCharCode(...bytes.subarray(0, 4)) !== 'MThd')
      throw new Error('不是标准 MIDI 文件')
    return fromMidi(bytes, 'MIDI')
  }
  if (extension === 'gp5') {
    const header = new TextDecoder().decode(bytes.subarray(1, 30))
    if (!header.startsWith('FICHIER GUITAR PRO v5.')) throw new Error('不是 Guitar Pro 5 文件')
  } else if (extension === 'xml' || extension === 'musicxml') {
    if (!/<score-(partwise|timewise)\b/.test(new TextDecoder().decode(bytes.subarray(0, 16384))))
      throw new Error('不是有效的 MusicXML 曲谱')
  } else throw new Error('不支持的格式')
  return fromAlpha(bytes)
}
