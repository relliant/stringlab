import { useId, useMemo } from 'react'
import { pitchName } from '../music'
import type { Harmony, Loop, Mark, Part } from './model'
import './ChordDiagrams.css'

type Diagram = NonNullable<Harmony['diagram']>

// The shapes are written from the first (highest) string to the sixth.
const shapes: Record<string, number[]> = {
  C: [0, 1, 0, 2, 3, -1],
  D: [2, 3, 2, 0, -1, -1],
  E: [0, 0, 1, 2, 2, 0],
  F: [1, 1, 2, 3, 3, 1],
  G: [3, 0, 0, 0, 2, 3],
  A: [0, 2, 2, 2, 0, -1],
  B: [2, 4, 4, 4, 2, -1],
  Am: [0, 1, 2, 2, 0, -1],
  Bm: [2, 3, 4, 4, 2, -1],
  Cm: [3, 4, 5, 5, 3, -1],
  Dm: [1, 3, 2, 0, -1, -1],
  Em: [0, 0, 0, 2, 2, 0],
  Fm: [1, 1, 1, 3, 3, 1],
  Gm: [3, 3, 3, 5, 5, 3],
  A7: [0, 2, 0, 2, 0, -1],
  B7: [2, 0, 2, 1, 2, -1],
  C7: [0, 1, 3, 2, 3, -1],
  D7: [2, 1, 2, 0, -1, -1],
  E7: [0, 0, 1, 0, 2, 0],
  G7: [1, 0, 0, 0, 2, 3],
}
const standard = [64, 59, 55, 50, 45, 40]
const referenceBarres: Record<string, number[]> = { F: [1], B: [2], Bm: [2], Cm: [3], Fm: [1], Gm: [3] }

function diagramFor(chord: Harmony, part: Part): { diagram: Diagram; reference: boolean } | null {
  if (
    chord.diagram &&
    chord.diagram.strings.length === part.tuning.length &&
    chord.diagram.strings.some((f) => f >= 0) &&
    chord.diagram.strings.every((f) => Number.isInteger(f) && f >= -1 && f <= 36)
  )
    return { diagram: chord.diagram, reference: false }
  const name = chord.name.trim().replace('♯', '#').replace('♭', 'b')
  if (part.capo !== 0 || part.tuning.length !== 6 || !part.tuning.every((v, i) => v === standard[i]))
    return null
  if (Object.hasOwn(shapes, name))
    return {
      diagram: { strings: shapes[name], firstFret: 1, barreFrets: referenceBarres[name] || [] },
      reference: true,
    }
  // Movable E and A shapes cover the remaining sharp/flat triads exported by StringLab.
  const match = /^([A-G])([#b]?)(m?)$/.exec(name)
  if (!match) return null
  const root = 'C D EF G A B'.indexOf(match[1]) + (match[2] === '#' ? 1 : match[2] === 'b' ? -1 : 0)
  const e = (root + 8) % 12,
    a = (root + 3) % 12,
    barre = Math.min(e, a)
  const strings = shapes[(e <= a ? 'E' : 'A') + match[3]].map((f) => (f < 0 ? -1 : f + barre))
  return {
    diagram: { strings, firstFret: Math.max(1, barre), barreFrets: barre ? [barre] : [] },
    reference: true,
  }
}

function upperBound<T>(items: T[], beat: number, getBeat: (item: T) => number): number {
  let left = 0,
    right = items.length
  while (left < right) {
    const mid = (left + right) >>> 1
    if (getBeat(items[mid]) <= beat) left = mid + 1
    else right = mid
  }
  return left
}

export function chordSelection(chords: Harmony[], beat: number, loop: Loop | null) {
  const currentIndex = upperBound(chords, beat, (c) => c.beat) - 1
  const current = chords[currentIndex]
  const loopActive = !!loop && loop[0] < loop[1] && beat >= loop[0] && beat < loop[1]
  let next: Harmony | undefined
  for (let i = currentIndex + 1; i < chords.length && (!loopActive || chords[i].beat < loop![1]); i++) {
    if (chords[i].name !== current?.name) {
      next = chords[i]
      break
    }
  }
  if (!next && loopActive) {
    // A chord already in force at the loop start remains in force on the jump.
    const atStart = upperBound(chords, loop![0], (c) => c.beat) - 1
    if (atStart >= 0 && chords[atStart].name !== current?.name) next = chords[atStart]
    if (!next) {
      for (
        let i = atStart + 1;
        i < chords.length && chords[i].beat < loop![1] && chords[i].beat <= beat;
        i++
      ) {
        if (chords[i].name !== current?.name) {
          next = chords[i]
          break
        }
      }
    }
  }
  return { current, next }
}

function MiniDiagram({ diagram, name }: { diagram: Diagram; name: string }) {
  const strings = [...diagram.strings].reverse()
  const positive = strings.filter((f) => f > 0)
  const first = Math.max(1, diagram.firstFret || 1)
  const rows = Math.max(4, ...positive.map((f) => f - first + 1), 4)
  const x = (i: number) => 15 + i * 12
  const y = (f: number) => 20 + (f - first + 0.5) * 13
  const width = Math.max(30, 30 + (strings.length - 1) * 12)
  return (
    <svg
      className="reader-chord-svg"
      viewBox={`0 0 ${width} ${27 + rows * 13}`}
      role="img"
      aria-label={`${name}和弦指法图，左侧为低音弦`}
    >
      {first > 1 && (
        <text x="1" y="30" fontSize="9" fill="currentColor">
          {first}品
        </text>
      )}
      {Array.from({ length: rows + 1 }, (_, i) => (
        <line
          key={`f${i}`}
          x1={x(0)}
          x2={x(strings.length - 1)}
          y1={20 + i * 13}
          y2={20 + i * 13}
          stroke="currentColor"
          strokeWidth={i === 0 && first === 1 ? 2.5 : 0.7}
        />
      ))}
      {strings.map((fret, i) => (
        <g key={i}>
          <line
            x1={x(i)}
            x2={x(i)}
            y1="20"
            y2={20 + rows * 13}
            stroke="currentColor"
            strokeWidth="0.7"
          />
          {fret <= 0 && (
            <text x={x(i)} y="15" textAnchor="middle" fontSize="12" fill="currentColor">
              {fret === 0 ? '○' : '×'}
            </text>
          )}
          {fret > 0 && fret >= first && <circle cx={x(i)} cy={y(fret)} r="4" fill="#e3483f" />}
        </g>
      ))}
      {diagram.barreFrets.map((fret, i) => {
        const indexes = strings.flatMap((f, j) => (f === fret ? [j] : []))
        if (indexes.length < 2 || fret < first) return null
        return (
          <line
            key={i}
            x1={x(indexes[0])}
            x2={x(indexes[indexes.length - 1])}
            y1={y(fret)}
            y2={y(fret)}
            stroke="#e3483f"
            strokeWidth="7"
            strokeLinecap="round"
          />
        )
      })}
    </svg>
  )
}

export function ChordDiagrams({ part, beat, loop }: { part: Part; beat: number; loop: Loop | null }) {
  const chords = useMemo(() => [...part.chords].sort((a, b) => a.beat - b.beat), [part.chords])
  if (!chords.length) return null
  const { current, next } = chordSelection(chords, beat, loop)
  return (
    <section className="reader-chords" aria-label="和弦指法">
      <div className="reader-chords-heading">
        <strong>和弦指法</strong>
        <span>跟随谱面</span>
      </div>
      <div className="reader-chord-list">
        {current ? (
          <ChordCard part={part} chord={current} label="当前和弦" active />
        ) : (
          <div className="reader-chord-empty">尚未进入和弦</div>
        )}
        {next && <ChordCard part={part} chord={next} label="下一和弦" />}
      </div>
    </section>
  )
}

function ChordCard({
  part,
  chord,
  label,
  active = false,
}: {
  part: Part
  chord: Harmony
  label: string
  active?: boolean
}) {
  const result = diagramFor(chord, part)
  return (
    <div className={`reader-chord-card${active ? ' is-active' : ''}`}>
      {result && <MiniDiagram diagram={result.diagram} name={chord.name} />}
      <div className="reader-chord-copy">
        <span>{label}</span>
        <strong>{chord.name}</strong>
        <small>{result ? (result.reference ? '参考指法' : '原谱指法') : '暂无指法图'}</small>
      </div>
    </div>
  )
}

type NoteIndex = { notes: Mark[]; maxEnd: number[]; size: number }
function buildNoteIndex(notes: Mark[]): NoteIndex {
  const sorted = notes
    .filter((n) => n.length > 0)
    .slice()
    .sort((a, b) => a.beat - b.beat)
  let size = 1
  while (size < sorted.length) size *= 2
  const maxEnd = Array<number>(size * 2).fill(-Infinity)
  sorted.forEach((note, i) => {
    maxEnd[size + i] = note.beat + note.length
  })
  for (let i = size - 1; i > 0; i--) maxEnd[i] = Math.max(maxEnd[i * 2], maxEnd[i * 2 + 1])
  return { notes: sorted, maxEnd, size }
}
function activeNotes(index: NoteIndex, beat: number): Mark[] {
  const limit = upperBound(index.notes, beat, (n) => n.beat)
  const result: Mark[] = []
  function visit(node: number, left: number, right: number) {
    if (left >= limit || index.maxEnd[node] <= beat) return
    if (right - left === 1) {
      result.push(index.notes[left])
      return
    }
    const mid = (left + right) >>> 1
    visit(node * 2, left, mid)
    visit(node * 2 + 1, mid, right)
  }
  visit(1, 0, index.size)
  return result
}

export function Fingerboard({ part, beat }: { part: Part; beat: number }) {
  const index = useMemo(() => buildNoteIndex(part.notes), [part.notes])
  const playing = activeNotes(index, beat)
  const hasMutes = useMemo(() => part.notes.some((n) => n.technique), [part.notes])
  const valid = playing.filter(
    (n) =>
      n.string !== null &&
      Number.isInteger(n.string) &&
      n.string >= 1 &&
      n.string <= part.tuning.length &&
      n.fret !== null &&
      Number.isInteger(n.fret) &&
      n.fret >= 0,
  )
  const unassigned = playing.filter((n) => !valid.includes(n))
  const frets = valid.flatMap((n) => (n.fret! > 0 ? [n.fret!] : []))
  const min = frets.length ? Math.min(...frets) : 1
  const max = frets.length ? Math.max(...frets) : 12
  const start = max > 12 ? Math.max(0, min - 2) : 0
  const count = Math.max(12, max - start)
  const end = start + count
  const fretX = (f: number) => 84 + ((f - start) * 680) / count
  const noteX = (f: number) => (f === 0 ? 66 : (fretX(f - 1) + fretX(f)) / 2)
  const stringY = (i: number) => 17 + i * (76 / Math.max(1, part.tuning.length - 1))
  const gradient = `reader-wood-${useId().replace(/:/g, '')}`
  return (
    <section className="reader-fingerboard" aria-label="动态指板">
      <div className="reader-board-heading">
        <strong>动态指板</strong>
        {hasMutes && (
          <span className="reader-articulations">
            <span><b className="dead">X</b> 刮弦闷音</span>
            <span><b className="palm_mute">P.M.</b> 掌根制音</span>
          </span>
        )}
        <span>
          {part.inferred ? '参考指法 · ' : ''}
          {part.capo ? `变调夹 ${part.capo} 品` : '原调'}
        </span>
      </div>
      <svg viewBox="0 0 780 116" role="img" aria-label="指板，上方为一弦；品位相对变调夹">
        <defs>
          <linearGradient id={gradient} x2="0" y2="1">
            <stop stopColor="#634639" />
            <stop offset=".5" stopColor="#483126" />
            <stop offset="1" stopColor="#694b39" />
          </linearGradient>
        </defs>
        <rect x="84" y="9" width="680" height="92" rx="3" fill={`url(#${gradient})`} />
        {Array.from({ length: count + 1 }, (_, i) => (
          <g key={i}>
            <line
              x1={fretX(start + i)}
              x2={fretX(start + i)}
              y1="9"
              y2="101"
              stroke={i === 0 && start === 0 ? '#eadcc2' : '#baa18a'}
              strokeWidth={i === 0 && start === 0 ? 4 : 1.5}
            />
            {i > 0 && [3, 5, 7, 9].includes((start + i) % 12) && (
              <circle cx={noteX(start + i)} cy="55" r="3" fill="#a38872" />
            )}
            {i > 0 &&
              (start + i) % 12 === 0 &&
              [37, 73].map((y) => (
                <circle key={y} cx={noteX(start + i)} cy={y} r="3" fill="#a38872" />
              ))}
            {i > 0 && (
              <text x={noteX(start + i)} y="113" textAnchor="middle" fontSize="9" fill="#8d817a">
                {start + i}
              </text>
            )}
          </g>
        ))}
        {part.tuning.map((pitch, i) => (
          <g key={i}>
            <text x="3" y={stringY(i) + 3} fontSize="10" fill="#766962">
              {pitchName(pitch + part.capo)}
            </text>
            <line
              x1="84"
              x2="764"
              y1={stringY(i)}
              y2={stringY(i)}
              stroke="#e2d1bc"
              strokeWidth={0.8 + i * 0.22}
            />
          </g>
        ))}
        {valid.map((note, i) => {
          const y = stringY(note.string! - 1)
          const dead = note.technique === 'dead',
            palm = note.technique === 'palm_mute'
          const pos = note.fret === 0 ? '空弦' : `${note.fret}品`
          const label = dead
            ? 'X 闷音'
            : `${pos} ${pitchName(note.pitch)}${palm ? ' P.M. 掌根制音' : ''}`
          return (
            <g key={i} data-technique={note.technique} transform={`translate(0 ${y})`}>
              <title>{`${note.string}弦 ${label}`}</title>
              {note.technique && (
                <g className={`reader-articulation ${note.technique}`}>
                  <rect x="25" y="-7" width="29" height="14" rx="4" fill="currentColor" />
                  <text
                    x="39.5"
                    y="3.5"
                    textAnchor="middle"
                    fontWeight="bold"
                    fontSize={dead ? 12 : 10}
                    fill="white"
                  >
                    {dead ? 'X' : 'P.M.'}
                  </text>
                </g>
              )}
              {!dead && (
                <g transform={`translate(${noteX(note.fret!)} 0)`}>
                  <circle
                    r="8"
                    fill={palm ? '#ac610c' : '#e3483f'}
                    stroke="#fff6ed"
                    strokeWidth="1"
                  />
                  <text y="3" textAnchor="middle" fontSize="8" fill="white">
                    {pitchName(note.pitch).replace(/-?\d+$/, '')}
                  </text>
                </g>
              )}
            </g>
          )
        })}
      </svg>
      {unassigned.length > 0 && (
        <div className="reader-unassigned">
          弦品待定：
          {unassigned
            .map((n) =>
              n.technique === 'dead' ? 'X 闷音' : pitchName(n.pitch) + (n.technique ? ' P.M.' : ''),
            )
            .join('、')}
        </div>
      )}
    </section>
  )
}
