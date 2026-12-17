import { describe, expect, it } from 'vitest'
// Vitest runs in Node; the browser tsconfig intentionally excludes Node types.
// @ts-expect-error Node types are not part of the frontend compiler configuration.
import { readFileSync } from 'node:fs'
import { parseMidi, writeMidi, type MidiEvent } from 'midi-file'
import { parsePiece } from './parse'
import { playbackRow } from './bridge'

const sample = (name: string) =>
  readFileSync(
    new URL(`../../../output/guitar/video-assisted/Style-Video.${name}`, import.meta.url),
  )

describe('parsePiece', () => {
  it('reads a backend JSON score and generates a playable MIDI tempo map', () => {
    const source = JSON.parse(sample('json').toString())
    const piece = parsePiece('json', sample('json'))
    expect(piece.parts[0].notes).toHaveLength(source.notes.length)
    expect(piece.parts[0].notes[0]).toMatchObject({
      pitch: source.notes[0].pitch,
      beat: source.notes[0].beat,
      string: source.notes[0].string,
    })
    expect(piece.mediaStart).toBeCloseTo(source.beats[0], 8)
    expect(piece.tempos[0].bpm).toBeCloseTo(60 / (source.beats[1] - source.beats[0]))
    expect(parseMidi(piece.midi).tracks.length).toBe(2)
    expect(parsePiece('mid', piece.midi).parts[0].notes).toHaveLength(source.notes.length)
  })
  it.each(['gp5', 'json'])('separates X and palm mute from pitched MIDI in %s', (ext) => {
    const piece = parsePiece(
      ext,
      readFileSync(new URL(`../../reader-e2e/fixtures/Mutes.${ext}`, import.meta.url)),
    )
    const notes = piece.parts[0].notes
    expect(notes.filter((n) => n.technique === 'dead')).toHaveLength(5)
    expect(notes.filter((n) => n.technique === 'palm_mute')).toHaveLength(4)
    expect(notes.slice(0, 3).map(playbackRow)).toEqual([
      [0, 0.5, 55, expect.any(Number), 0],
      [1, 0.25, 3, ext === 'gp5' ? 63 : 64, 1],
      [2, 1, 47, expect.any(Number), 2],
    ])
    // Beats 4 and 5 contain an ordinary G3 alongside X and P.M. with the same stored pitch.
    const ons = parseMidi(piece.midi).tracks.flatMap((track) =>
      track.flatMap((e) => (e.type === 'noteOn' && e.velocity > 0 ? [e.noteNumber] : [])),
    )
    expect(ons).toEqual([55, 64, 55, 55, 57])
    if (ext === 'gp5') {
      const original = piece.alpha!.tracks[0].staves[0].bars.flatMap((bar) =>
        bar.voices.flatMap((v) => v.beats.flatMap((b) => b.notes)),
      )
      expect(original.filter((n) => n.isDead)).toHaveLength(5)
      expect(original.filter((n) => n.isPalmMute).length).toBeGreaterThanOrEqual(4)
    }
  })
  it('keeps a tempo map for X-only JSON and treats unrelated techniques as pitched notes', () => {
    const source = JSON.parse(sample('json').toString())
    const parse = (technique: string) =>
      parsePiece(
        'json',
        new TextEncoder().encode(
          JSON.stringify({
            ...source,
            notes: [
              {
                beat: 0,
                length: 1,
                string: 3,
                fret: 0,
                pitch: source.tuning[2] + source.capo,
                technique,
              },
            ],
          }),
        ),
      )
    const dead = parseMidi(parse('dead').midi).tracks.flat()
    expect(dead.some((e) => e.type === 'setTempo')).toBe(true)
    expect(dead.some((e) => e.type === 'noteOn')).toBe(false)
    expect(
      parseMidi(parse('vibrato').midi)
        .tracks.flat()
        .some((e) => e.type === 'noteOn'),
    ).toBe(true)
  })
  it('keeps negative recording origins separate from video offsets and MIDI timing', () => {
    const source = JSON.parse(sample('json').toString())
    source.video_offset = 1.7
    source.beats = source.beats.map((s: number) => s - 0.5)
    const piece = parsePiece('json', new TextEncoder().encode(JSON.stringify(source)))
    expect(piece.mediaStart).toBeLessThan(0)
    expect(piece.mediaStart).toBe(source.beats[0])
    expect(parsePiece('mid', piece.midi).mediaStart).toBeUndefined()
    expect(parsePiece('mid', piece.midi).parts[0].notes[0].velocity).toBe(source.notes[0].velocity)
  })
  it.each(['gp5', 'musicxml'])('loads backend %s with alphaTab and generates MIDI', (format) => {
    const piece = parsePiece(format, sample(format))
    expect(piece.alpha).toBeTruthy()
    const source = JSON.parse(sample('json').toString())
    expect(piece.parts[0].notes).toHaveLength(
      format === 'musicxml'
        ? source.notes.length
        : source.notes.filter((n: { string: number | null }) => n.string !== null).length,
    )
    expect(piece.parts[0].tuning).toEqual(source.tuning)
    const matched = piece.parts[0].notes.find((n) => n.string !== null)!
    expect(
      source.notes.some(
        (n: { pitch: number; beat: number; string: number; fret: number }) =>
          n.pitch === matched.pitch &&
          Math.abs(n.beat - matched.beat) < 0.04 &&
          n.string === matched.string &&
          n.fret === matched.fret,
      ),
    ).toBe(true)
    expect(piece.tempos).toHaveLength(1)
    expect(piece.bars.length).toBeGreaterThan(10)
    expect(
      piece.parts[0].notes.every(
        (n) => n.beat >= 0 && n.length > 0 && n.pitch >= 0 && n.pitch <= 127,
      ),
    ).toBe(true)
    expect(parseMidi(piece.midi).tracks.length).toBeGreaterThan(0)
  })
  it('unfolds repeats in MusicXML for bars, notes and generated MIDI', () => {
    const xml = `<?xml version="1.0"?><score-partwise version="4.0"><part-list><score-part id="P1"><part-name>Guitar</part-name></score-part></part-list><part id="P1"><measure number="1"><attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time><clef><sign>G</sign><line>2</line></clef></attributes><barline location="left"><repeat direction="forward"/></barline><note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><type>whole</type></note><barline location="right"><repeat direction="backward"/></barline></measure></part></score-partwise>`
    const piece = parsePiece('musicxml', new TextEncoder().encode(xml))
    expect(piece.bars.map((b) => [b.beat, b.end, b.index])).toEqual([
      [0, 4, 0],
      [4, 8, 0],
    ])
    expect(piece.parts[0].notes.map((n) => n.beat)).toEqual([0, 4])
    expect(parsePiece('mid', piece.midi).parts[0].notes.map((n) => n.beat)).toEqual([0, 4])
  })
  it('reads MIDI notes on separate channels, tempo and changing meter', () => {
    const events: MidiEvent[] = [
      {
        deltaTime: 0,
        meta: true,
        type: 'timeSignature',
        numerator: 3,
        denominator: 4,
        metronome: 24,
        thirtyseconds: 8,
      },
      { deltaTime: 0, meta: true, type: 'setTempo', microsecondsPerBeat: 500000 },
      { deltaTime: 0, type: 'noteOn', channel: 0, noteNumber: 60, velocity: 90 },
      { deltaTime: 0, type: 'noteOn', channel: 1, noteNumber: 60, velocity: 90 },
      { deltaTime: 480, type: 'noteOn', channel: 1, noteNumber: 60, velocity: 0 },
      { deltaTime: 480, type: 'noteOff', channel: 0, noteNumber: 60, velocity: 0 },
      {
        deltaTime: 480,
        meta: true,
        type: 'timeSignature',
        numerator: 6,
        denominator: 8,
        metronome: 24,
        thirtyseconds: 8,
      },
      { deltaTime: 1440, meta: true, type: 'endOfTrack' },
    ]
    const bytes = Uint8Array.from(
      writeMidi({ header: { format: 0, numTracks: 1, ticksPerBeat: 480 }, tracks: [events] }),
    )
    const p = parsePiece('mid', bytes)
    expect(p.parts[0].notes.map((n) => n.length).sort()).toEqual([1, 2])
    expect(p.bars.map((b) => [b.beat, b.end, b.numerator, b.denominator])).toEqual([
      [0, 3, 3, 4],
      [3, 6, 6, 8],
    ])
    expect(p.tempos).toEqual([{ beat: 0, bpm: 120 }])
  })
  it('infers playable MIDI fingering without simultaneous string collisions', () => {
    const ons: MidiEvent[] = Array.from({ length: 7 }, () => ({
      deltaTime: 0,
      type: 'noteOn',
      channel: 0,
      noteNumber: 64,
      velocity: 90,
    }))
    const offs: MidiEvent[] = Array.from({ length: 7 }, (_, i) => ({
      deltaTime: i ? 0 : 480,
      type: 'noteOff',
      channel: 0,
      noteNumber: 64,
      velocity: 0,
    }))
    const bytes = Uint8Array.from(
      writeMidi({
        header: { format: 0, numTracks: 1, ticksPerBeat: 480 },
        tracks: [[...ons, ...offs, { deltaTime: 0, meta: true, type: 'endOfTrack' }]],
      }),
    )
    const part = parsePiece('mid', bytes).parts[0]
    expect(part.inferred).toBe(true)
    const assigned = part.notes.filter((n) => n.string !== null)
    expect(new Set(assigned.map((n) => n.string)).size).toBe(assigned.length)
    expect(assigned.length).toBeLessThan(part.notes.length)
    expect(assigned.every((n) => part.tuning[n.string! - 1] + n.fret! === n.pitch)).toBe(true)
  })
  it('rejects unsupported versions and malformed JSON score data', () => {
    const source = JSON.parse(sample('json').toString())
    for (const invalid of [
      { version: 2 },
      { tuning: [64] },
      { bpm: 0 },
      { beats: [0, 0] },
      { capo: 13 },
      { duration: 1e9 },
      { chords: [{ beat: -1, name: 'C' }] },
      { notes: [{ beat: 0, length: 1, pitch: 64, string: 1, fret: 2 }] },
      { notes: [{ beat: 0, length: 1, pitch: 64, technique: 'dead' }] },
      { notes: [{ beat: 0, length: 1, pitch: 66, string: 1, fret: 2, technique: 'dead' }] },
    ]) {
      expect(() =>
        parsePiece('json', new TextEncoder().encode(JSON.stringify({ ...source, ...invalid }))),
      ).toThrow()
    }
  })
  it('rejects invalid JSON score and MIDI timing formats', () => {
    expect(() => parsePiece('json', new TextEncoder().encode('{}'))).toThrow()
    expect(() =>
      parsePiece(
        'midi',
        Uint8Array.from(
          writeMidi({
            header: { format: 2, numTracks: 1, ticksPerBeat: 480 },
            tracks: [[{ deltaTime: 0, meta: true, type: 'endOfTrack' }]],
          }),
        ),
      ),
    ).toThrow(/格式 2/)
  })
})
