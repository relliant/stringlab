import { Component, useEffect, useState, type ReactNode } from 'react'
import { createRoot } from 'react-dom/client'
import { X } from 'lucide-react'
import { Library } from './Library'
import { Practice } from './Practice'
import {
  beatsFor,
  bytesToString,
  playbackRow,
  send,
  type Book,
  type Document,
  type Event,
} from './bridge'
import { parsePiece } from './parse'
import './reader.css'

class ScoreBoundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false }
  static getDerivedStateFromError() {
    return { failed: true }
  }
  render() {
    return this.state.failed ? (
      <div className="empty">
        无法显示这份曲谱。<button onClick={() => send('home')}>返回曲谱库</button>
      </div>
    ) : (
      this.props.children
    )
  }
}

function readFile(job: Extract<Event, { kind: 'load' }>): Document {
  const { item: book, source, ticket, batch } = job
  const data = Uint8Array.from(atob(source), (c) => c.charCodeAt(0))
  if (book.ext === 'pdf' || book.ext === 'txt') {
    const text =
      book.ext === 'txt' ? new TextDecoder('utf-8', { fatal: true }).decode(data) : undefined
    if (text?.includes('\0')) throw Error('不是 UTF-8 文本谱')
    send('accepted', { ticket })
    return { ticket, book, text }
  }
  const piece = parsePiece(book.ext, data)
  if (!piece.parts.length || !piece.bars.length) throw Error('没有可读的音轨或小节')
  const clicks = beatsFor(piece)
  const title =
    book.sample || !piece.title || /^(未命名|MIDI|\?+)$/.test(piece.title)
      ? book.title
      : piece.title
  const part = piece.parts.find((p) => p.notes.some((n) => n.string)) || piece.parts[0]
  const preview = part.notes
    .filter((n) => n.string)
    .slice(0, 24)
    .map((n) => [n.beat, n.string, n.fret, n.technique === 'dead' ? 1 : 0])
  const count = piece.bars.length,
    bpm = piece.tempos[0]?.bpm ?? 0
  send('accepted', {
    ticket,
    title,
    count,
    bpm,
    preview,
    ...(!batch
      ? {
          midi: bytesToString(piece.midi),
          // Multi-track playback is replaced by the selected part on mount and on track changes.
          muted:
            piece.parts.length === 1 ? part.notes.filter((n) => n.technique).map(playbackRow) : [],
          clicks,
          end: piece.bars.at(-1)!.end,
          mediaStart: piece.mediaStart ?? 0,
        }
      : {}),
  })
  return { ticket, book: { ...book, title, count, bpm }, piece }
}

function Reader() {
  const [items, setItems] = useState<Book[]>([]),
    [doc, show] = useState<Document>()
  const [notice, notify] = useState<{ message: string; locate?: string }>()
  const [search, focus] = useState(0)
  useEffect(() => {
    window.receive = (event) => {
      switch (event.kind) {
        case 'library':
          setItems(event.items)
          break
        case 'home':
          show(undefined)
          if (event.search) focus((n) => n + 1)
          break
        case 'error':
          notify(event)
          break
        case 'load':
          try {
            const loaded = readFile(event)
            if (!event.batch) {
              show(loaded)
              notify(undefined)
            }
          } catch (e) {
            const explanation = e instanceof Error ? e.message : String(e)
            notify({ message: `${event.item.file}：无法读取曲谱。${explanation.slice(0, 100)}` })
            send('invalid', { ticket: event.ticket })
          }
          break
        default:
          window.dispatchEvent(new CustomEvent('reader-event', { detail: event }))
      }
    }
    send('ready')
  }, [])
  useEffect(() => {
    if (!notice || notice.locate) return
    const t = setTimeout(() => notify(undefined), 7500)
    return () => clearTimeout(t)
  }, [notice])
  const book = doc && (items.find((b) => b.id === doc.book.id) ?? doc.book)
  return (
    <>
      <Library items={items} hidden={!!doc} search={search} />
      {doc && book && (
        <ScoreBoundary key={doc.ticket}>
          <Practice doc={doc} book={book} />
        </ScoreBoundary>
      )}
      {notice && (
        <section role="alert" className="toast">
          <span>{notice.message}</span>
          {notice.locate && (
            <button
              onClick={() => {
                send('locate', { id: notice.locate })
                notify(undefined)
              }}
            >
              重新定位
            </button>
          )}
          <button aria-label="关闭提示" onClick={() => notify(undefined)}>
            <X size={16} />
          </button>
        </section>
      )}
    </>
  )
}
createRoot(document.getElementById('reader')!).render(<Reader />)
