import { useEffect, useMemo, useRef, useState } from 'react'
import { AlphaTabApi, model, NotationElement, StaveProfile } from '@coderline/alphatab'
import { barCount, chordAt, needCheck, transpose, type Note, type Score } from '../music'

interface Target {
  x: number
  y: number
  w: number
  h: number
}
interface BarBox extends Target {
  beats: { x: number; index: number }[]
}
interface Layout {
  bars: BarBox[]
  marks: (Target & { n: Note })[]
}
export function Sheet({
  src,
  score,
  beat,
  selected,
  zoom,
  notation,
  choose,
  seek,
}: {
  src: string
  score: Score
  beat: number
  selected?: string
  zoom: number
  notation: boolean
  choose: (n: Note) => void
  seek: (b: number) => void
}) {
  const host = useRef<HTMLDivElement>(null),
    paper = useRef<HTMLDivElement>(null),
    marker = useRef<HTMLDivElement>(null)
  const [layout, layoutSet] = useState<Layout>({ bars: [], marks: [] })
  const [error, fail] = useState('')
  const handlers = useRef({ seek, choose })
  handlers.current = { seek, choose }
  const current = Math.floor(beat / score.meter)
  const [width, setWidth] = useState(0)
  useEffect(() => {
    const observer = new ResizeObserver(([entry]) => setWidth(entry.contentRect.width))
    observer.observe(paper.current!)
    return () => observer.disconnect()
  }, [])
  const barWidth = useMemo(() => {
    const starts = new Map<number, Set<number>>()
    let densest = 0
    for (const n of score.notes) {
      if (!n.string) continue
      const index = Math.floor(n.beat / score.meter)
      const bar = starts.get(index) ?? new Set<number>()
      starts.set(index, bar.add(n.beat))
      densest = Math.max(densest, bar.size)
    }
    return Math.ceil((100 + Math.min(40, densest) * 21) * zoom)
  }, [score, zoom])
  const barsPerRow = Math.max(1, Math.min(4, Math.floor(width / Math.max(240, barWidth))))
  useEffect(() => {
    const el = host.current!,
      controller = new AbortController()
    let alive = true
    const api = new AlphaTabApi(el, {
      core: {
        fontDirectory: '/font/',
        useWorkers: false,
        includeNoteBounds: true,
        enableLazyLoading: false,
      },
      player: { enablePlayer: false, enableUserInteraction: true },
      display: {
        staveProfile: notation ? StaveProfile.ScoreTab : StaveProfile.Tab,
        barsPerRow,
        scale: 1.06 * zoom,
        padding: [24, 22, 24, 24],
      },
      notation: {
        elements: new Map(
          [
            NotationElement.ScoreTitle,
            NotationElement.ScoreSubTitle,
            NotationElement.TrackNames,
            NotationElement.GuitarTuning,
            NotationElement.ChordDiagrams,
            NotationElement.EffectTempo,
            NotationElement.EffectDynamics,
          ].map((k) => [k, false]),
        ),
      },
    })
    const point = (b: model.Beat) => b.voice.bar.index * score.meter + b.displayStart / 960
    const mapping = new Map<string, Note>()
    for (const n of score.notes)
      if (n.string) mapping.set(`${Math.round(n.beat * 16)}-${n.string}`, n)
    const find = (n: model.Note) => mapping.get(`${Math.round(point(n.beat) * 16)}-${7 - n.string}`)
    api.scoreLoaded.on((loaded) => {
      for (const track of loaded.tracks)
        for (const staff of track.staves)
          for (const bar of staff.bars)
            for (const voice of bar.voices)
              for (const beat of voice.beats)
                for (const note of beat.notes) {
                  const item = find(note)
                  if (item) {
                    note.isDead = item.technique === 'dead'
                    note.isPalmMute = item.technique === 'palm_mute'
                  }
                }
    })
    api.beatMouseDown.on((b) => handlers.current.seek(point(b)))
    api.noteMouseDown.on((n) => {
      const item = find(n)
      if (item) handlers.current.choose(item)
    })
    api.postRenderFinished.on(() => {
      if (!alive) return
      const lookup = api.renderer.boundsLookup
      if (!lookup) return
      const bars: BarBox[] = [],
        marks: Layout['marks'] = []
      for (let i = 0; i < barCount(score); i++) {
        const bar = lookup.findMasterBarByIndex(i)
        if (!bar) break
        const { x, y, w, h } = bar.lineAlignedBounds
        const beats = bar.bars[0]?.beats ?? []
        bars.push({
          x,
          y,
          w,
          h,
          beats: beats.map((v) => ({ index: point(v.beat), x: v.onNotesX })),
        })
        for (const b of bar.bars.at(-1)?.beats ?? [])
          for (const nb of b.notes ?? []) {
            const n = find(nb.note)
            if (n) {
              const { x, y, w, h } = nb.noteHeadBounds
              marks.push({ x, y, w, h, n })
            }
          }
      }
      layoutSet({ bars, marks })
    })
    fail('')
    const showError = () => {
      if (alive) fail('专业谱面暂不可用，请切换至音符列表进行校对。')
    }
    api.error.on(showError)
    fetch(src, { signal: controller.signal })
      .then((r) => {
        if (!r.ok) throw Error()
        return r.arrayBuffer()
      })
      .then((b) => {
        if (alive) api.load(new Uint8Array(b))
      })
      .catch(showError)
    return () => {
      alive = false
      controller.abort()
      api.destroy()
      el.replaceChildren()
    }
  }, [src, score, zoom, notation, barsPerRow])
  const bar = layout.bars[current]
  const i = bar?.beats.findIndex((b) => b.index > beat) ?? -1
  const left = bar?.beats[i < 0 ? bar.beats.length - 1 : Math.max(i - 1, 0)],
    right = bar?.beats[i]
  const x =
    bar && left
      ? left.x +
        ((right?.x ?? bar.x + bar.w) - left.x) *
          Math.max(
            0,
            (beat - left.index) /
              Math.max(0.001, (right?.index ?? (current + 1) * score.meter) - left.index),
          )
      : bar?.x
  useEffect(() => {
    if (!marker.current || !paper.current) return
    const f = paper.current.getBoundingClientRect(),
      b = marker.current.getBoundingClientRect()
    if (
      b.top < f.top ||
      b.bottom > f.bottom ||
      (b.width <= f.width && (b.left < f.left || b.right > f.right))
    )
      marker.current.scrollIntoView({
        behavior: 'smooth',
        block: 'nearest',
        inline: 'nearest',
      })
  }, [current, layout])
  useEffect(() => {
    const el = paper.current
    if (!el || !bar || x === undefined || bar.w <= el.clientWidth) return
    if (x < el.scrollLeft + 12 || x > el.scrollLeft + el.clientWidth - 12)
      el.scrollLeft = Math.max(0, x - el.clientWidth * 0.2)
  }, [x, bar, width])
  return (
    <div className="paper" ref={paper}>
      {error && <p className="err">{error}</p>}
      <div className="engraving" style={{ minWidth: barWidth }}>
        <div ref={host} />
        {bar && (
          <>
            <div
              className="bar-marker"
              ref={marker}
              style={{
                left: bar.x,
                top: bar.y - 14,
                width: bar.w,
                height: bar.h + 28,
              }}
            />
            <div className="needle" style={{ left: x, top: bar.y - 14, height: bar.h + 28 }} />
          </>
        )}
        {layout.marks
          .filter((m) => needCheck(m.n) || m.n.id === selected || m.n.locked)
          .map((m) => (
            <button
              type="button"
              key={m.n.id}
              className={`pin ${m.n.id === selected ? 'selected' : ''} ${m.n.locked ? 'locked' : ''}`}
              style={{ left: m.x + m.w / 2, top: m.y - 9 }}
              aria-label={'校对音符 ' + m.n.id}
              title={m.n.locked ? '手动锁定' : needCheck(m.n) ? '待校对' : '选中音符'}
              onClick={() => choose(m.n)}
            >
              {m.n.locked ? '✓' : needCheck(m.n) ? '▴' : '•'}
            </button>
          ))}
      </div>
    </div>
  )
}

export function ChordSheet({
  s,
  beat,
  open,
}: {
  s: Score
  beat: number
  open: (b: number) => void
}) {
  const [shift, setShift] = useState(0)
  const current = useRef<HTMLButtonElement>(null)
  const bar = Math.floor(beat / s.meter)
  useEffect(() => {
    current.current?.scrollIntoView({ block: 'nearest' })
  }, [bar])
  const names = Array.from({ length: barCount(s) }, (_, i) =>
    transpose(chordAt(s, i * s.meter)?.name || '—', shift),
  )
  const text =
    `${s.title} · ${s.bpm.toFixed(1)} BPM · ${s.meter}/4 · 移调 ${shift} 半音\n` +
    names.map((n, i) => `| ${n} ${(i + 1) % 4 === 0 ? '|\n' : ''}`).join('')
  return (
    <div className="paper">
      <div className="row transpose">
        <select aria-label="和弦移调" value={shift} onChange={(e) => setShift(+e.target.value)}>
          {Array.from({ length: 25 }, (_, i) => (
            <option key={i} value={i - 12}>
              {i === 12 ? '原调' : `${i > 12 ? '+' : ''}${i - 12} 半音`}
            </option>
          ))}
        </select>
        <span>{shift ? '仅移调和弦，音频不变' : '点击小节修改和弦'}</span>
        <a
          download={s.title + '-和弦谱.txt'}
          href={'data:text/plain;charset=utf-8,' + encodeURIComponent(text)}
          className="push"
        >
          下载和弦谱
        </a>
      </div>
      <div className="chords">
        {names.map((label, i) => (
          <button
            ref={i === bar ? current : undefined}
            className={bar === i ? 'now' : ''}
            key={i}
            onClick={() => {
              if (shift) setShift(0)
              open(i * s.meter)
            }}
          >
            <small>{i + 1}</small>
            <strong>{label}</strong>
            <div className="strum">{'／ '.repeat(s.meter)}</div>
          </button>
        ))}
      </div>
    </div>
  )
}
