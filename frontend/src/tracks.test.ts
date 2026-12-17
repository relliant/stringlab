import { describe, expect, it } from 'vitest'
import { defaults, stemOptions, targetTrack, transcriptionOptions } from './music'

describe('track requests', () => {
  it('preserves legacy selection and explicitly sets transcription flags', () => {
    expect(targetTrack({ ...defaults, separate: true })).toBe('guitar')
    expect(
      transcriptionOptions({ ...defaults, separate: false, track: 'overdub', stems_only: true }),
    ).toMatchObject({
      track: 'overdub',
      separate: true,
      stems_only: false,
    })
    expect(transcriptionOptions({ ...defaults, separate: true, track: 'original' })).toMatchObject({
      track: 'original',
      separate: false,
      stems_only: false,
    })
  })
  it('never sends a section for stem separation', () => {
    expect(stemOptions({ ...defaults, section: [1, 2] })).toMatchObject({
      stems_only: true,
      separate: true,
      section: null,
    })
  })
})
