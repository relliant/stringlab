import { describe, expect, it } from 'vitest'
import { createElement } from 'react'
import { renderToStaticMarkup } from 'react-dom/server'
import { ChordDiagrams, Fingerboard, chordSelection } from './ChordDiagrams'
import type { Harmony, Part } from './model'

const part: Part = {
  name: '吉他',
  tuning: [64, 59, 55, 50, 45, 40],
  capo: 0,
  index: 0,
  notes: [],
  chords: [],
}
const chords: Harmony[] = [
  { beat: 0, name: 'C' },
  { beat: 2, name: 'C' },
  { beat: 4, name: 'G' },
  { beat: 8, name: 'Am' },
]
const chordHtml = (p: Part, beat = 0) =>
  renderToStaticMarkup(createElement(ChordDiagrams, { part: p, beat, loop: null }))
const boardHtml = (p: Part, beat: number) =>
  renderToStaticMarkup(createElement(Fingerboard, { part: p, beat }))

describe('和弦指法', () => {
  it('省略没有和弦的整行，跳过重复和弦并在循环末尾回跳', () => {
    expect(chordHtml(part)).toBe('')
    expect(chordSelection(chords, 1, null).next?.name).toBe('G')
    expect(chordSelection(chords, 5, [1, 8]).next?.name).toBe('C')
    expect(chordSelection(chords, 5, [4, 8]).next).toBeUndefined()
    expect(chordSelection(chords, 5, null).next?.name).toBe('Am')
  })
  it('优先原谱指法并显示空弦、不弹、起始品和横按', () => {
    const html = chordHtml({
      ...part,
      capo: 2,
      chords: [
        {
          beat: 0,
          name: 'F',
          diagram: { strings: [3, 3, 4, 5, 5, -1], firstFret: 3, barreFrets: [3] },
        },
      ],
    })
    expect(html).toContain('原谱指法')
    expect(html).toContain('3品')
    expect(html).toContain('×')
    expect(html).toContain('stroke-linecap="round"')
    expect(chordHtml({ ...part, chords: [{ beat: 0, name: 'C' }] })).toContain('○')
  })
  it('仅对可靠的标准调弦和弦提供参考，其他保留名称', () => {
    for (const name of ['Bm', 'F#m', 'Bb', 'C♯'])
      expect(chordHtml({ ...part, chords: [{ beat: 0, name }] })).toContain('参考指法')
    for (const p of [
      { ...part, capo: 2, chords: [{ beat: 0, name: 'C' }] },
      { ...part, tuning: [64, 59, 55, 50, 45, 38], chords: [{ beat: 0, name: 'C' }] },
      { ...part, chords: [{ beat: 0, name: 'Cmaj9/G' }] },
    ])
      expect(chordHtml(p)).toContain('暂无指法图')
  })
})

describe('动态指板', () => {
  const notes: Part['notes'] = [
    { beat: 0, length: 3, pitch: 64, string: 1, fret: 0 },
    { beat: 1, length: 1, pitch: 84, string: 2, fret: 23 },
    { beat: 1, length: 2, pitch: 40, string: 6, fret: 0 },
    { beat: 1, length: 1, pitch: 96, string: null, fret: null },
    { beat: 3, length: 1, pitch: 65, string: 1, fret: 1 },
  ]
  it('同显延音、高把位、多个空弦及未分配音，并标注推算指法', () => {
    const html = boardHtml({ ...part, notes, inferred: true, capo: 2 }, 1.5)
    expect(html).toContain('参考指法')
    expect(html).toContain('变调夹 2 品')
    expect(html).toContain('1弦 空弦 E4')
    expect(html).toContain('6弦 空弦 E2')
    expect(html).toContain('2弦 23品 C6')
    expect(html).toContain('弦品待定：C7')
    expect(html).toContain('F♯4')
  })
  it('同拍区分 X、掌根制音和真实空弦，不把 X 的占位音高显示成按弦点', () => {
    const mixed: Part = {
      ...part,
      notes: [
        { beat: 0, length: 1, string: 1, fret: 0, pitch: 64 },
        { beat: 0, length: 0.25, string: 3, fret: 0, pitch: 55, technique: 'dead' },
        { beat: 0, length: 0.5, string: 5, fret: 2, pitch: 47, technique: 'palm_mute' },
      ],
    }
    const html = boardHtml(mixed, 0)
    expect(html).toContain('1弦 空弦 E4')
    expect(html).toContain('3弦 X 闷音')
    expect(html).not.toContain('3弦 空弦')
    expect(html).toContain('5弦 2品 B2 P.M. 掌根制音')
    expect(boardHtml(mixed, 0.25)).not.toContain('3弦 X')
    expect(boardHtml(mixed, 0.5)).not.toContain('5弦 2品')
  })
  it('按半开区间处理起音、结束、暂停位置与跳转', () => {
    const p = { ...part, notes }
    expect(boardHtml(p, 1)).toContain('2弦 23品')
    expect(boardHtml(p, 2)).not.toContain('2弦 23品')
    expect(boardHtml(p, 2)).toContain('1弦 空弦')
    expect(boardHtml(p, 3)).not.toContain('1弦 空弦')
    expect(boardHtml(p, 3)).toContain('1弦 1品')
    expect(boardHtml(p, 1.5)).toBe(boardHtml(p, 1.5))
    expect(boardHtml(p, -1)).not.toContain('弦品待定')
  })
})
