import { memo, useEffect, useMemo, useRef, useState } from 'react'
import { AlphaTabApi, StaveProfile, NotationElement } from '@coderline/alphatab'
import { pitchName } from '../music'
import { indexAt } from './bridge'
import type { Bar, Mark, Part, SheetProps } from './model'
import './sheet.css'

type Box = { x: number; y: number; w: number; h: number; beats: { beat: number; x: number }[] }
const clamp = (value: number, min: number, max: number) => Math.max(min, Math.min(max, value))
const fraction = (beat: number, bar: Bar) =>
  clamp((beat - bar.beat) / Math.max(0.001, bar.end - bar.beat), 0, 1)

function noteName(n: Mark) {
  if (n.technique === 'dead') return 'X 闷音 · 无固定音高'
  return pitchName(n.pitch) + (n.technique === 'palm_mute' ? ' · P.M. 掌根制音' : '')
}

function tabLayout(bars: Bar[], part: Part) {
  const groups = bars.map((bar) => ({ bar, notes: [] as Mark[], chords: [] as Part['chords'] }))
  for (const note of part.notes) groups[indexAt(bars, note.beat)].notes.push(note)
  for (const chord of part.chords) groups[indexAt(bars, chord.beat)].chords.push(chord)
  return groups
}

// Static bar contents must not be laid out again for each tick of the playhead.
const TabLines = memo(function TabLines({ group }: { group: ReturnType<typeof tabLayout>[number] }) {
  const { bar, notes, chords } = group
  const count = Math.ceil(((bar.end - bar.beat) * bar.denominator) / 4)
  return (
    <>
      {Array.from({ length: count }, (_, n) => (
        <div
          key={n}
          className="reader-pulse"
          style={{ left: `${fraction(bar.beat + (n * 4) / bar.denominator, bar) * 100}%` }}
        >
          <span>{n + 1}</span>
        </div>
      ))}
      {Array.from({ length: 6 }, (_, line) => (
        <div key={line} className="reader-string" style={{ top: `${line * 20}%` }} />
      ))}
      {chords.map((c, j) => (
        <span key={j} className="reader-chord" style={{ left: `${fraction(c.beat, bar) * 100}%` }}>
          {c.name}
        </span>
      ))}
      {notes.map((n, j) => {
        const x = fraction(n.beat, bar) * 100
        const length = Math.min(100 - x, (100 * n.length) / (bar.end - bar.beat))
        return n.string && n.fret !== null ? (
          <span
            className="reader-tone"
            data-technique={n.technique}
            key={j}
            style={{ left: `${x}%`, width: `${length}%`, top: `${(n.string - 1) * 20}%` }}
          >
            <span
              className="reader-note"
              title={`${noteName(n)} · ${+n.length.toFixed(3)} 拍 · 第 ${+(n.beat - bar.beat + 1).toFixed(3)} 拍`}
            >
              {n.technique === 'dead' ? 'X' : n.fret}
            </span>
          </span>
        ) : null
      })}
    </>
  )
})

export function Sheet({ piece, part, bar, beat, loop, zoom, notation, follow, seek }: SheetProps) {
  const paper = useRef<HTMLDivElement>(null)
  const host = useRef<HTMLDivElement>(null)
  const current = useRef<HTMLDivElement>(null)
  const latest = useRef({ piece, beat, seek })
  latest.current = { piece, beat, seek }
  const [boxes, setBoxes] = useState<Map<number, Box>>(new Map())
  const [error, setError] = useState('')
  const scale = clamp(Number.isFinite(zoom) ? zoom : 1, 0.4, 3)
  const groups = useMemo(() => (piece.alpha ? [] : tabLayout(piece.bars, part)), [piece, part])
  const loopBars = useMemo(() => {
    const selected = new Map<number, Bar>()
    if (loop)
      for (const b of piece.bars)
        if (b.end > loop[0] && b.beat < loop[1] && !selected.has(b.index)) selected.set(b.index, b)
    return [...selected.values()]
  }, [piece, loop])

  useEffect(() => {
    if (!piece.alpha || !host.current) return
    const element = host.current
    let alive = true
    setBoxes(new Map())
    setError('')
    const api = new AlphaTabApi(element, {
      core: {
        fontDirectory: './font/',
        useWorkers: false,
        includeNoteBounds: true,
        enableLazyLoading: false,
      },
      player: { enablePlayer: false, enableUserInteraction: true },
      notation: {
        elements: new Map(
          [
            NotationElement.ScoreTitle,
            NotationElement.EffectDynamics,
            NotationElement.EffectTempo,
            NotationElement.GuitarTuning,
            NotationElement.TrackNames,
          ].map((n) => [n, false]),
        ),
      },
      display: {
        staveProfile: notation ? StaveProfile.ScoreTab : StaveProfile.Tab,
        scale,
        barsPerRow: -1,
        padding: [30, 30, 30, 30],
      },
    })
    api.beatMouseDown.on((b) => {
      const occurrences = latest.current.piece.bars.filter((item) => item.index === b.voice.bar.index)
      const target = occurrences.reduce<Bar | undefined>(
        (best, item) =>
          !best || Math.abs(item.beat - latest.current.beat) < Math.abs(best.beat - latest.current.beat)
            ? item
            : best,
        undefined,
      )
      if (target)
        latest.current.seek(clamp(target.beat + b.displayStart / 960, target.beat, target.end))
    })
    api.postRenderFinished.on(() => {
      if (!alive) return
      const lookup = api.renderer.boundsLookup
      if (!lookup) return
      const result = new Map<number, Box>()
      for (const item of piece.bars) {
        if (result.has(item.index)) continue
        const bounds = lookup.findMasterBarByIndex(item.index)
        if (!bounds) continue
        const { x, y, w, h } = bounds.lineAlignedBounds
        result.set(item.index, {
          x,
          y,
          w,
          h,
          beats: (bounds.bars[0]?.beats ?? [])
            .map((v) => ({ beat: v.beat.displayStart / 960, x: v.onNotesX }))
            .sort((a, b) => a.beat - b.beat),
        })
      }
      setBoxes(result)
    })
    api.error.on(() => {
      if (alive) setError('谱面加载失败，请检查谱文件。')
    })
    const track = piece.alpha.tracks[part.index]
    if (track) api.renderTracks([track])
    else setError('找不到所选曲目。')
    return () => {
      alive = false
      api.destroy()
      element.replaceChildren()
    }
  }, [piece, part.index, notation, scale])

  useEffect(() => {
    if (follow && current.current && paper.current) {
      const viewport = paper.current.getBoundingClientRect()
      const target = current.current.getBoundingClientRect()
      if (
        target.top < viewport.top ||
        target.bottom > viewport.bottom ||
        target.left < viewport.left ||
        target.right > viewport.right
      )
        current.current.scrollIntoView({ behavior: 'smooth', block: 'nearest', inline: 'nearest' })
    }
  }, [bar, boxes, follow])

  const box = boxes.get(bar.index)
  const position = (b: Bar, bounds: Box, value: number) => {
    const relative = clamp(value - b.beat, 0, b.end - b.beat)
    const points = [
      { beat: 0, x: bounds.x },
      ...bounds.beats,
      { beat: b.end - b.beat, x: bounds.x + bounds.w },
    ]
    let right = points.findIndex((p) => p.beat > relative)
    if (right < 0) right = points.length - 1
    const left = points[Math.max(0, right - 1)],
      next = points[right]
    return (
      left.x +
      (next.x - left.x) * clamp((relative - left.beat) / Math.max(0.001, next.beat - left.beat), 0, 1)
    )
  }
  return (
    <div className="reader-sheet" ref={paper}>
      {piece.alpha ? (
        <div className="reader-engraving">
          {error && <p className="reader-message">{error}</p>}
          <div ref={host} />
          {loop &&
            loopBars.map((b) => {
              const bounds = boxes.get(b.index)
              if (!bounds) return null
              const x = position(b, bounds, Math.max(b.beat, loop[0])),
                end = position(b, bounds, Math.min(b.end, loop[1]))
              return (
                <div
                  key={b.index}
                  className="reader-loop"
                  style={{ left: x, top: bounds.y, width: Math.max(2, end - x), height: bounds.h }}
                />
              )
            })}
          {box && (
            <>
              <div
                ref={current}
                className="reader-current"
                style={{ left: box.x, top: box.y, width: box.w, height: box.h }}
              />
              <div
                className="reader-needle"
                style={{ left: position(bar, box, beat), top: box.y, height: box.h }}
              />
            </>
          )}
        </div>
      ) : (
        <div className="reader-bars" style={{ fontSize: `${scale}em` }}>
          <div className="reader-guide">
            {part.inferred ? '标准调弦 · 参考指法　' : ''}短线表示时值，悬停品号查看音名与拍数。
          </div>
          {groups.map((group, i) => {
            const { bar: b, notes } = group
            const active = b === bar
            const other = notes.filter((n) => !n.string)
            return (
              <div
                key={i}
                ref={active ? current : undefined}
                className={`reader-bar${active ? ' is-current' : ''}`}
                onClick={(e) => {
                  const r = e.currentTarget.querySelector('.reader-staff')!.getBoundingClientRect()
                  seek(b.beat + clamp((e.clientX - r.left) / r.width, 0, 0.9999) * (b.end - b.beat))
                }}
              >
                <div className="reader-bar-heading">
                  第 {i + 1} 小节 · {b.numerator}/{b.denominator}
                  {notes.some((n) => n.technique === 'palm_mute') && (
                    <span className="reader-palm-label">P.M. 掌根制音</span>
                  )}
                </div>
                <div className="reader-staff">
                  {loop && b.end > loop[0] && b.beat < loop[1] && (
                    <div className="reader-loop" style={{ left: 0, right: 0 }} />
                  )}
                  <TabLines group={group} />
                  {active && (
                    <div
                      className="reader-needle"
                      style={{ left: `${fraction(beat, b) * 100}%`, top: '-12%', height: '124%' }}
                    />
                  )}
                </div>
                {other.length > 0 && (
                  <div className="reader-unplaced">
                    弦品待定：
                    {other
                      .map((n) => `${noteName(n)}（第 ${+(n.beat - b.beat + 1).toFixed(2)} 拍）`)
                      .join('、')}
                  </div>
                )}
              </div>
            )
          })}
        </div>
      )}
    </div>
  )
}
