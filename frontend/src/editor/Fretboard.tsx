import { chordAt, pitchName, type Note, type Position, type Score } from '../music'

export function Fretboard({
  s,
  beat,
  focus,
  suggest,
}: {
  s: Score
  beat: number
  focus?: Note
  suggest?: Position
}) {
  const playing = s.notes.filter(
    (a) => a.string && a.beat <= beat + 0.015 && a.beat + a.length > beat + 0.015,
  )
  const highest = Math.max(
    12,
    ...playing.map((a) => a.fret ?? 0),
    focus?.fret ?? 0,
    suggest?.fret ?? 0,
  )
  const start = highest > 12 ? highest - 12 : 0
  const x = (i: number) => 61 + (1 - 2 ** (-i / 12)) * 1458,
    y = (i: number) => 18 + (i - 1) * 17
  const mid = (f: number) => (f === 0 ? 42 : (x(f - start - 1) + x(f - start)) / 2)
  const active = chordAt(s, beat)
  const next = s.chords.find((c) => c.beat > beat && c.name !== active?.name)
  return (
    <div className="fretboard">
      <div className="row board-title">
        <div className="chord-name">{active?.name || '—'}</div>
        {next && (
          <span>
            下一和弦　<b>{next.name}</b>
          </span>
        )}
        <span className="push number">
          {+s.bpm.toFixed(1)} BPM　　 {s.meter}/4
        </span>
      </div>
      <svg viewBox="0 0 820 131" role="img" aria-label="六弦吉他指板，上方为一弦">
        <defs>
          <linearGradient id="wood" x2="0" y2="1">
            <stop stopColor="#45352d" />
            <stop offset=".5" stopColor="#302724" />
            <stop offset="1" stopColor="#493931" />
          </linearGradient>
        </defs>
        <rect x={61} y={10} width={732} height={100} rx={3} fill="url(#wood)" />
        {Array.from({ length: 13 }, (_, i) => (
          <g key={i}>
            <rect
              x={x(i)}
              y={10}
              width={i || start ? 2 : 5}
              height={100}
              fill={i || start ? '#aa9681' : '#e9dbba'}
            />
            {[3, 5, 7, 9, 12, 15, 17, 19, 21, 24].includes(i + start) && i > 0 && (
              <>
                {(i + start) % 12 === 0 ? (
                  [35, 86].map((py) => (
                    <circle key={py} cx={mid(i + start)} cy={py} r="4" fill="#a28d7d" />
                  ))
                ) : (
                  <circle cx={mid(i + start)} cy={60} r="4" fill="#a28d7d" />
                )}
              </>
            )}
            <text
              x={i === 0 ? 44 : mid(i + start)}
              y="128"
              textAnchor="middle"
              fill="#a7afb8"
              fontSize="13"
            >
              {i || !start ? i + start : '0'}
            </text>
          </g>
        ))}
        {s.tuning.map((pitch, i) => (
          <g key={i}>
            <text x="5" y={y(i + 1) + 4} fill="#c5cacc" fontSize="12">
              {pitchName(pitch + s.capo)}
            </text>
            <path
              d={`M61 ${y(i + 1)} H793`}
              stroke="#d8c5aa"
              strokeOpacity={0.85}
              strokeWidth={0.75 + i * 0.24}
            />
          </g>
        ))}
        {playing.map(
          (n) =>
            n.fret !== null &&
            (!n.fret || n.fret > start) && (
              <g key={n.id}>
                <circle
                  r={8}
                  cx={mid(n.fret)}
                  cy={y(n.string!)}
                  fill="#52e3b6"
                  stroke="#082d26"
                  strokeWidth={1.8}
                />
                {n.technique === 'dead' && (
                  <text
                    x={mid(n.fret)}
                    y={y(n.string!) + 4}
                    textAnchor="middle"
                    fill="#082d26"
                    fontSize="12"
                    fontWeight="bold"
                  >
                    X
                  </text>
                )}
              </g>
            ),
        )}
        {focus?.string && focus.fret !== null && (!focus.fret || focus.fret > start) && (
          <g>
            <circle
              r={10}
              cx={mid(focus.fret)}
              cy={y(focus.string)}
              fill="none"
              stroke="#fff"
              strokeWidth={1.5}
            />
            {focus.technique === 'dead' && !playing.some((n) => n.id === focus.id) && (
              <text
                x={mid(focus.fret)}
                y={y(focus.string) + 4}
                textAnchor="middle"
                fill="#fff"
                fontSize="12"
                fontWeight="bold"
              >
                X
              </text>
            )}
          </g>
        )}
        {suggest && (!suggest.fret || suggest.fret > start) && (
          <circle
            r={9}
            cx={mid(suggest.fret)}
            cy={y(suggest.string)}
            fill="none"
            stroke="#c0aaff"
            strokeDasharray="4,2"
            strokeWidth={2.5}
          />
        )}
      </svg>
    </div>
  )
}
