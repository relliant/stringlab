import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from 'react'
import {
  ArrowLeft,
  ChevronLeft,
  ChevronRight,
  Columns3,
  Crosshair,
  Guitar,
  ListMusic,
  Maximize2,
  Minus,
  Music2,
  Pause,
  Play,
  Plus,
  Repeat2,
  SkipBack,
  SkipForward,
  Timer,
  Volume2,
} from 'lucide-react'
import { HeartButton } from './Library'
import { ChordDiagrams, Fingerboard } from './ChordDiagrams'
import { Sheet } from './Sheet'
import { Mixer } from './Mixer'
import { format, indexAt, send, type Book, type Document, type Event } from './bridge'
import type { Loop, Piece } from './model'

function useMessages(id: string) {
  const [time, update] = useState<{ playing: boolean; beat: number }>(),
    [page, setPage] = useState<number>()
  useLayoutEffect(() => {
    function receive(e: globalThis.Event) {
      const detail = (e as CustomEvent<Event>).detail
      if (detail.kind === 'time' && detail.id === id) update(detail)
      if (detail.kind === 'page' && detail.id === id) setPage(detail.page)
    }
    window.addEventListener('reader-event', receive)
    return () => window.removeEventListener('reader-event', receive)
  }, [id])
  return { time, page }
}
function Header({ book, children }: { book: Book; children?: ReactNode }) {
  return (
    <header className="practice-head">
      <button title="返回曲谱库　⌘ 1" className="back" onClick={() => send('home')}>
        <ArrowLeft size={18} />
        曲谱库
      </button>
      <span className="tag">{format(book.ext)}</span>
      <h1 title={book.file}>{book.title}</h1>
      <HeartButton book={book} />
      <div className="tools">{children}</div>
    </header>
  )
}
function Zoom({ zoom, adjust }: { zoom: number; adjust: (value: number) => void }) {
  return (
    <div className="zoom">
      <button
        title="缩小"
        disabled={zoom <= 0.6}
        onClick={() => adjust(Math.round(zoom * 10 - 1) / 10)}
      >
        <Minus size={15} />
      </button>
      <button title="重置缩放" onClick={() => adjust(1)}>
        {Math.round(zoom * 100)}%
      </button>
      <button
        title="放大"
        disabled={zoom >= 2}
        onClick={() => adjust(Math.round(zoom * 10 + 1) / 10)}
      >
        <Plus size={15} />
      </button>
    </div>
  )
}
function Dots({ n, active }: { n: number; active: number }) {
  return (
    <div className="dots" aria-label={`第 ${active + 1} 拍`}>
      {Array.from({ length: Math.min(n, 12) }, (_, i) => (
        <i key={i} className={i === active ? 'lit' : ''} />
      ))}
    </div>
  )
}
function StaticView({ book: b, text }: { book: Book; text?: string }) {
  const { id } = b,
    { time, page } = useMessages(id),
    curr = page ?? b.page
  const [bpm, tempo] = useState(92),
    [beats, meter] = useState(4),
    [zoom, adjust] = useState(1),
    [input, set] = useState('')
  const playing = !!time?.playing,
    ref = useRef<HTMLPreElement>(null)
  const pdf = (action: string, page?: number) => send('pdf', { id, action, page })
  useLayoutEffect(() => {
    if (ref.current) ref.current.scrollTop = b.position
  }, [])
  useEffect(() => {
    set(String(curr))
  }, [curr])
  function manual(value: number, count: number) {
    send('manual', { id, value, beats: count })
  }
  return (
    <div className="practice">
      <Header book={b}>
        {text === undefined ? (
          <>
            <div className="pages">
              <button title="上一页" disabled={curr < 2} onClick={() => pdf('go', curr - 1)}>
                <ChevronLeft size={17} />
              </button>
              <form
                onSubmit={(e) => {
                  e.preventDefault()
                  pdf('go', Math.min(b.count, Math.max(1, Math.floor(+input) || 1)))
                }}
              >
                <input
                  value={input}
                  aria-label="跳转页码"
                  onChange={(e) => set(e.target.value)}
                  onBlur={() => set(String(curr))}
                />{' '}
                / {b.count}
              </form>
              <button title="下一页" disabled={curr >= b.count} onClick={() => pdf('go', curr + 1)}>
                <ChevronRight size={17} />
              </button>
            </div>
            <button onClick={() => pdf('out')} title="缩小">
              <Minus size={16} />
            </button>
            <button onClick={() => pdf('in')} title="放大">
              <Plus size={16} />
            </button>
            <button onClick={() => pdf('width')}>
              <Maximize2 size={15} />
              适合宽度
            </button>
            <button onClick={() => pdf('auto')}>整页</button>
          </>
        ) : (
          <Zoom zoom={zoom} adjust={adjust} />
        )}
      </Header>
      {text === undefined ? (
        <div className="pdf-slot" />
      ) : (
        <pre
          ref={ref}
          className="text-sheet"
          style={{ fontSize: 16 * zoom }}
          onScroll={(e) => send('position', { id, value: e.currentTarget.scrollTop })}
        >
          {text}
        </pre>
      )}
      <footer className="manual">
        <span>静态谱 · 独立节拍器</span>
        <Dots n={beats} active={playing ? Math.floor(time!.beat) : -1} />
        <input
          type="range"
          min={30}
          max={240}
          value={bpm}
          aria-label="节拍器速度"
          onChange={(e) => {
            const n = +e.target.value
            tempo(n)
            if (playing) manual(n, beats)
          }}
        />
        <b>{bpm} BPM</b>
        <select
          aria-label="拍号"
          value={beats}
          onChange={(e) => {
            meter(+e.target.value)
            if (playing) manual(bpm, +e.target.value)
          }}
        >
          {[2, 3, 4, 5, 6, 7].map((n) => (
            <option key={n} value={n}>
              {n}/4
            </option>
          ))}
        </select>
        <button className="primary" onClick={() => manual(playing ? 0 : bpm, beats)}>
          <Timer size={17} />
          {playing ? '停止节拍' : '开始打拍'}
        </button>
      </footer>
    </div>
  )
}

function Player({ piece, book: b }: { piece: Piece; book: Book }) {
  const { id } = b,
    { time } = useMessages(id)
  const [track, select] = useState(Math.max(0, Math.min(piece.parts.length - 1, b.track))),
    [zoom, adjust] = useState(1)
  const [notation, mode] = useState(false),
    [follow, lock] = useState(true),
    [board, showBoard] = useState(true),
    [chords, showChords] = useState(true)
  const [rate, speed] = useState(1),
    [volume, level] = useState(0.45),
    [click, enable] = useState(false)
  const [loop, repeat] = useState<Loop | null>(null),
    [panel, popup] = useState(''),
    [from, start] = useState(1),
    [to, finish] = useState(1)
  const part = piece.parts[track],
    bars = piece.bars,
    end = bars.at(-1)!.end
  const beat = Math.max(0, Math.min(time?.beat ?? b.position, end)),
    playing = !!time?.playing
  const ix = indexAt(bars, beat),
    bar = bars[ix],
    tempo = piece.tempos[indexAt(piece.tempos, beat)]?.bpm || b.bpm
  const pulse = Math.max(
    0,
    Math.min(bar.numerator - 1, Math.floor(((beat - bar.beat) * bar.denominator) / 4)),
  )
  const next = (cmd: string, value?: number) => send(cmd, { id, value })
  function seek(value: number) {
    if (loop && (value < loop[0] || value >= loop[1])) setLoop(null)
    next('seek', value)
  }
  function jump(delta: number) {
    seek(bars[Math.max(0, Math.min(ix + delta, bars.length - 1))].beat)
  }
  function setLoop(range: Loop | null) {
    repeat(range)
    popup('')
    send('loop', { id, value: range?.[0], end: range?.[1] })
  }
  function metronome(on: boolean) {
    enable(on)
    next('click', on ? volume : 0)
  }
  function toggle() {
    next(playing ? 'pause' : 'play')
  }
  useLayoutEffect(() => {
    if (piece.parts.length > 1)
      send('part', {
        id,
        notes: part.notes.map((n) => [n.beat, n.length, n.pitch, n.velocity ?? 96]),
      })
  }, [id, piece, part])
  useEffect(() => {
    send('position', { id, track, page: ix + 1 })
  }, [id, track, ix])
  useEffect(() => {
    function key(e: KeyboardEvent) {
      if (
        e.metaKey ||
        e.ctrlKey ||
        e.altKey ||
        (e.target as HTMLElement).matches('input:not([type=range]),select,textarea,.mixer input')
      )
        return
      switch (e.code) {
        case 'Space':
          if (!e.repeat) toggle()
          break
        case 'ArrowLeft':
          jump(-1)
          break
        case 'ArrowRight':
          jump(1)
          break
        case 'KeyL':
          setLoop(loop ? null : [bar.beat, bar.end])
          break
        case 'KeyM':
          metronome(!click)
          break
        case 'KeyV':
          showBoard(!board)
          break
        case 'Escape':
          popup('')
          break
        default:
          return
      }
      e.preventDefault()
    }
    document.addEventListener('keydown', key)
    return () => document.removeEventListener('keydown', key)
  })
  const valid =
    Number.isInteger(from) && Number.isInteger(to) && from >= 1 && from <= to && to <= bars.length
  const range = loop ? `${indexAt(bars, loop[0]) + 1}–${indexAt(bars, loop[1] - 1e-6) + 1}` : ''
  return (
    <div
      className="practice"
      onPointerDown={(e) => {
        if (!(e.target as Element).closest('.popover, .popup-toggle')) popup('')
      }}
    >
      <Header book={b}>
        {piece.parts.length > 1 ? (
          <label className="track">
            <ListMusic size={16} />
            <select
              aria-label="显示音轨"
              title="切换谱面、动态指板和合成吉他的音轨"
              value={track}
              onChange={(e) => select(+e.target.value)}
            >
              {piece.parts.map((p, i) => (
                <option key={i} value={i}>
                  {p.name || `音轨 ${i + 1}`}
                </option>
              ))}
            </select>
          </label>
        ) : part.inferred ? (
          <small>参考指法</small>
        ) : null}
        {piece.alpha && (
          <button className={notation ? 'on' : ''} onClick={() => mode(!notation)}>
            <Music2 size={16} />
            {notation ? '双谱' : '六线谱'}
          </button>
        )}
        <button title="自动滚动跟随" className={follow ? 'on' : ''} onClick={() => lock(!follow)}>
          <Crosshair size={16} />
          跟随
        </button>
        <Zoom zoom={zoom} adjust={adjust} />
      </Header>
      <div className="score-area">
        <Sheet {...{ piece, part, bar, beat, loop, zoom, notation, follow, seek }} />
      </div>
      {chords && <ChordDiagrams {...{ part, beat, loop }} />}
      {board && <Fingerboard {...{ part, beat }} />}
      <footer className="transport">
        <div className="scrub">
          <div className="progress" style={{ width: `${(beat / end) * 100}%` }} />
          {loop && (
            <div
              className="loop-span"
              style={{
                left: `${(loop[0] / end) * 100}%`,
                width: `${((loop[1] - loop[0]) / end) * 100}%`,
              }}
            />
          )}
          <input
            type="range"
            min={0}
            max={end}
            step="any"
            value={beat}
            aria-label="播放位置"
            onChange={(e) => seek(+e.target.value)}
          />
        </div>
        <div className="controls">
          <button title="上一小节　←" onClick={() => jump(-1)}>
            <SkipBack size={18} />
          </button>
          <button
            className="play"
            title={playing ? '暂停　空格' : '播放　空格'}
            aria-label={playing ? '暂停' : '播放'}
            onClick={toggle}
          >
            {playing ? (
              <Pause fill="currentColor" size={19} />
            ) : (
              <Play fill="currentColor" size={19} />
            )}
          </button>
          <button title="下一小节　→" onClick={() => jump(1)}>
            <SkipForward size={18} />
          </button>
          <div className="counter">
            <b>
              {ix + 1} / {bars.length} 小节
            </b>
            <small>
              {Math.round(tempo * rate)} BPM · {bar.numerator}/{bar.denominator}
            </small>
          </div>
          <Dots n={bar.numerator} active={pulse} />
          <div className="grow" />
          <select
            aria-label="播放速度"
            title="练习速度"
            value={rate}
            onChange={(e) => {
              speed(+e.target.value)
              next('rate', +e.target.value)
            }}
          >
            {[0.25, 0.5, 0.6, 0.75, 0.85, 1, 1.25, 1.5, 2].map((n) => (
              <option key={n} value={n}>
                {n}×
              </option>
            ))}
          </select>
          <div className="group">
            <button
              className={`popup-toggle ${loop ? 'on' : ''}`}
              title="选择循环小节　L"
              onClick={() => {
                start(loop ? indexAt(bars, loop[0]) + 1 : ix + 1)
                finish(loop ? indexAt(bars, loop[1] - 1e-6) + 1 : ix + 1)
                popup(panel === 'loop' ? '' : 'loop')
              }}
            >
              <Repeat2 size={18} />
              {loop ? range : '循环'}
            </button>
            {panel === 'loop' && (
              <form
                className="popover"
                onSubmit={(e) => {
                  e.preventDefault()
                  if (valid) setLoop([bars[from - 1].beat, bars[to - 1].end])
                }}
              >
                <h3>循环练习</h3>
                <div>
                  第{' '}
                  <input
                    aria-label="起始小节"
                    type="number"
                    value={from || ''}
                    min={1}
                    max={bars.length}
                    onChange={(e) => start(+e.target.value)}
                  />{' '}
                  至{' '}
                  <input
                    aria-label="结束小节"
                    type="number"
                    min={from}
                    max={bars.length}
                    value={to || ''}
                    onChange={(e) => finish(+e.target.value)}
                  />{' '}
                  小节
                </div>
                <button className="primary" disabled={!valid}>
                  设置循环
                </button>
                {loop && (
                  <button type="button" onClick={() => setLoop(null)}>
                    取消循环
                  </button>
                )}
              </form>
            )}
          </div>
          <button
            className={click ? 'on' : ''}
            title="开启或关闭节拍器　M"
            onClick={() => metronome(!click)}
          >
            <Timer size={18} />
            节拍器
          </button>
          <div className="group">
            <button
              className="popup-toggle"
              title="节拍器音量"
              onClick={() => popup(panel === 'volume' ? '' : 'volume')}
            >
              <Volume2 size={17} />
            </button>
            {panel === 'volume' && (
              <div className="popover">
                <h3>节拍器音量　{Math.round(volume * 100)}%</h3>
                <input
                  type="range"
                  aria-label="节拍器音量"
                  min={0}
                  max={1}
                  step={0.01}
                  value={volume}
                  onChange={(e) => {
                    const n = +e.target.value
                    level(n)
                    next('click', click ? n : 0)
                  }}
                />
              </div>
            )}
          </div>
          <Mixer
            id={id}
            open={panel === 'mix'}
            toggle={() => popup(panel === 'mix' ? '' : 'mix')}
            hasMap={piece.mediaStart !== undefined}
          />
          <i className="divider" />
          {!!part.chords.length && (
            <button className={chords ? 'on' : ''} onClick={() => showChords(!chords)}>
              <Columns3 size={17} />
              和弦图
            </button>
          )}
          <button
            className={board ? 'on' : ''}
            title="动态吉他指板　V"
            onClick={() => showBoard(!board)}
          >
            <Guitar size={17} />
            指板
          </button>
        </div>
      </footer>
    </div>
  )
}
export function Practice({ doc, book }: { doc: Document; book: Book }) {
  return doc.piece ? (
    <Player book={book} piece={doc.piece} />
  ) : (
    <StaticView book={book} text={doc.text} />
  )
}
