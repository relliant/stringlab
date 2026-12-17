import { useEffect, useRef, useState } from 'react'
import {
  AudioLines,
  ChevronRight,
  Clock3,
  FileMusic,
  FolderOpen,
  Heart,
  History,
  Music2,
  Play,
  Plus,
  Search,
  X,
} from 'lucide-react'
import { send, format, locationLabel, type Book } from './bridge'

export function HeartButton({ book }: { book: Book }) {
  return (
    <button
      className={'icon heart' + (book.favorite ? ' liked' : '')}
      aria-label={book.favorite ? '取消收藏' : '收藏曲谱'}
      aria-pressed={book.favorite}
      title={book.favorite ? '取消收藏' : '收藏曲谱'}
      onClick={() => send('favorite', { id: book.id })}
    >
      <Heart fill={book.favorite ? 'currentColor' : 'none'} size={18} />
    </button>
  )
}
function Preview({ book }: { book: Book }) {
  if (book.id === 'demo')
    return (
      <div className="cover photo">
        <span>拾弦练习曲</span>
        <strong>初晴</strong>
      </div>
    )
  if (book.sample)
    return (
      <div className={`cover etude ${book.id}`}>
        <div className="music-staff" />
        <span>{book.ext === 'pdf' ? '和弦转换' : `${book.bpm} BPM`}</span>
        <strong>{book.title.split(' · ')[0]}</strong>
        <Music2 strokeWidth={1.1} />
      </div>
    )
  if (book.thumbnail)
    return (
      <div className="cover scan">
        <img alt="" src={book.thumbnail} />
      </div>
    )
  const notes = book.preview.slice(0, 14)
  const times = [...new Set(notes.map((n) => n[0]))]
  return (
    <div className={`cover paper ${book.ext}`}>
      <div className="mini">
        <b>{book.title}</b>
        {notes.length > 0 ? (
          <div className="tab-fragment">
            {notes.map(([at, s, f, dead], i) => (
              <i
                key={i}
                style={{
                  left: `${5 + (times.indexOf(at) * 90) / Math.max(1, times.length - 1)}%`,
                  top: `${(s - 1) * 20}%`,
                }}
              >
                {dead ? 'X' : f}
              </i>
            ))}
          </div>
        ) : (
          <FileMusic size={36} />
        )}
      </div>
    </div>
  )
}
function Card({ book: b }: { book: Book }) {
  const [confirm, set] = useState(false)
  return (
    <article className="card">
      <button className="open-card" title={b.file} onClick={() => send('open', { id: b.id })}>
        <Preview book={b} />
        <strong>{b.title}</strong>
        <span className="meta">
          <b>{format(b.ext)}</b>
          {b.ext === 'pdf'
            ? `${b.count} 页`
            : b.ext === 'txt'
              ? '文本谱'
              : `${b.count} 小节 · ${Math.round(b.bpm)} BPM`}
        </span>
      </button>
      <HeartButton book={b} />
      {b.id !== 'demo' && (
        <button className="remove" aria-label="从曲库移除" title="从曲库移除" onClick={() => set(true)}>
          <X size={15} />
        </button>
      )}
      {confirm && (
        <div className="confirm">
          <b>从曲库移除？</b>
          <span>原文件不会被删除</span>
          <div>
            <button onClick={() => set(false)}>取消</button>
            <button onClick={() => send('remove', { id: b.id })}>移除</button>
          </div>
        </div>
      )}
    </article>
  )
}
export function Library({ items, hidden, search }: { items: Book[]; hidden: boolean; search: number }) {
  const [query, setQuery] = useState(''),
    [filter, change] = useState('全部'),
    [liked, toggle] = useState(false)
  const input = useRef<HTMLInputElement>(null)
  useEffect(() => {
    if (search) input.current?.focus()
  }, [search])
  const recent = items.filter((b) => b.last > 0).sort((a, b) => b.last - a.last)
  const hero = recent[0] ?? items.find((b) => b.id === 'demo')
  const catalog = items.filter((b) => !liked || b.favorite)
  const shown = catalog.filter(
    (b) =>
      (filter === '全部' || format(b.ext) === filter) &&
      `${b.title} ${b.file}`.toLowerCase().includes(query.trim().toLowerCase()),
  )
  const main = !liked && !query.trim()
  return (
    <div className="library" hidden={hidden}>
      <nav>
        <div className="shell nav-inner">
          <div className="brand">
            <i>
              <AudioLines size={23} strokeWidth={2.6} />
            </i>
            拾弦<span>StringLab</span>
          </div>
          <button
            className={liked ? '' : 'selected'}
            onClick={() => {
              toggle(false)
              change('全部')
            }}
          >
            曲谱库
          </button>
          <button
            className={liked ? 'selected' : ''}
            onClick={() => {
              toggle(true)
              change('全部')
            }}
          >
            我的收藏
          </button>
          <div className="search">
            <Search size={17} />
            <input
              ref={input}
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="搜索曲名、文件名"
              aria-label="搜索曲谱"
            />
            {query ? (
              <button aria-label="清除搜索" onClick={() => setQuery('')}>
                <X size={15} />
              </button>
            ) : (
              <kbd>⌘ F</kbd>
            )}
          </div>
          <button className="primary" onClick={() => send('choose')}>
            <Plus size={18} />
            导入曲谱
          </button>
        </div>
      </nav>
      <main className="shell home">
        {main && hero && (
          <div className="featured">
            <section className="spotlight">
              <div className="overline">
                {hero.last ? (
                  <>
                    <History size={16} />
                    继续练习
                  </>
                ) : (
                  <>
                    <Music2 size={16} />
                    拾弦 · 入门练习
                  </>
                )}
              </div>
              <h1>{hero.title}</h1>
              <div className="detail">
                {hero.last
                  ? `${format(hero.ext)}　·　${locationLabel(hero)}`
                  : 'C 调　·　4/4 拍　·　84 BPM　·　12 小节'}
              </div>
              <button className="primary" onClick={() => send('open', { id: hero.id })}>
                <Play size={16} fill="currentColor" /> {hero.last ? '继续练习' : '试弹这首曲子'}
              </button>
            </section>
            {recent.length > 1 ? (
              <section className="recent">
                <h3>
                  <Clock3 size={18} />
                  最近练习
                </h3>
                {recent.slice(0, 4).map((b, i) => (
                  <button key={b.id} title={b.file} onClick={() => send('open', { id: b.id })}>
                    <span>0{i + 1}</span>
                    <b>{b.title}</b>
                    <small>{format(b.ext)}</small>
                    <ChevronRight size={15} />
                  </button>
                ))}
              </section>
            ) : (
              <button className="drop" onClick={() => send('choose')}>
                <FolderOpen size={34} strokeWidth={1.5} />
                <strong>拖入你的吉他谱</strong>
                <span>
                  GP5、PDF、MIDI、MusicXML
                  <br />
                  StringLab JSON 与 TXT
                </span>
                <em>选择本机文件　⌘ O</em>
              </button>
            )}
          </div>
        )}
        <div className="heading">
          <h2>{liked ? '我的收藏' : query.trim() ? '搜索结果' : '全部曲谱'}</h2>
          <span>{shown.length} 份</span>
          <div className="filters">
            {['全部', 'GP5', 'PDF', 'MIDI', 'MusicXML', 'JSON', 'TXT'].map((ext) => (
              <button className={filter === ext ? 'active' : ''} key={ext} onClick={() => change(ext)}>
                {ext}
              </button>
            ))}
          </div>
        </div>
        <section className="cards">
          {shown.map((b) => (
            <Card key={b.id} book={b} />
          ))}
        </section>
        {!shown.length && (
          <div className="empty">
            <FileMusic size={37} />
            {liked && !catalog.length
              ? '在曲谱上点亮爱心，就可以在这里找到它。'
              : '没有匹配的曲谱，请更换关键词或格式。'}
          </div>
        )}
      </main>
    </div>
  )
}
