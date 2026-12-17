import { StemActions } from '../Tracks'
import { lazy, Suspense, useEffect, useRef, useState } from 'react'
import {
  ArrowLeft,
  AudioLines,
  Check,
  ChevronRight,
  Download,
  Focus,
  History,
  KeyboardMusic,
  ListMusic,
  Minus,
  Music2,
  PanelTopClose,
  PanelTopOpen,
  Plus,
  Redo2,
  Repeat2,
  Settings2,
  TriangleAlert,
  Undo2,
  WandSparkles,
  X,
} from 'lucide-react'
import {
  api,
  beatAt,
  chordAt,
  clock,
  describe,
  free,
  legatoSource,
  legatoLabel,
  needCheck,
  pitchName,
  request,
  techniques,
  timeAt,
  type Detail,
  type Note,
  type Position,
  type Score,
} from '../music'
import { Player, useTransport } from '../player/Transport'
import { Fretboard } from './Fretboard'
import { BoardCalibration } from './BoardCalibration'
import { EditPanel, Export, LoopPanel, RetryPanel, Versions } from './Panels'
const Sheet = lazy(() => import('./Sheet').then((m) => ({ default: m.Sheet })))
const ChordSheet = lazy(() => import('./Sheet').then((m) => ({ default: m.ChordSheet })))
const panels = {
  edit: '指法校正',
  loop: '练习与分轨',
  retry: '分析设置',
  history: '版本与提示',
  export: '导出乐谱',
  chord: '编辑和弦',
}
type Panel = keyof typeof panels
const tabs = ['六线谱', '双行谱', '和弦谱', '音符']
export function Studio({
  project,
  initial,
  refresh,
  notify,
}: {
  project: Detail
  initial: Score
  refresh: () => void
  notify: (s: string) => void
}) {
  const [p, projectSet] = useState(project)
  const [rev, view] = useState(p.rev)
  const [s, set] = useState(initial)
  const [panel, open] = useState<Panel | null>(p.pending ? 'history' : null)
  const [tab, switchTab] = useState(p.options.mode === 'chords' ? 2 : 0)
  const [focus, focusSet] = useState(false),
    [hide, fold] = useState(false)
  const [zoom, resize] = useState(1)
  const [selected, select] = useState<Note>(),
    [hint, suggest] = useState<Position>()
  const [points, calibrate] = useState<number[][]>(p.options.corners)
  const [busy, wait] = useState(false)
  const [undo, back] = useState<number[]>([]),
    [redo, forward] = useState<number[]>([])
  const [chord, name] = useState('')
  const [chordBeat, at] = useState(0)
  const [weak, filter] = useState(false)
  const pending = useRef(false)
  const dirty = useRef(false)
  const m = useTransport(p, s, notify)
  const preview = p.rev !== rev
  const config = panel === 'retry' && !!p.video
  function side(next: Panel | null) {
    if (
      panel === 'edit' &&
      next !== 'edit' &&
      dirty.current &&
      !window.confirm('离开编辑会丢弃尚未保存的修改，继续吗？')
    )
      return
    if (next !== 'edit') dirty.current = false
    if (config && next !== 'retry') m.syncVideo(m.t, false)
    if (next === 'retry') {
      calibrate(p.options.corners)
      m.stop()
      fold(false)
      focusSet(false)
    }
    open(next)
    suggest(undefined)
    if (next !== 'edit') select(undefined)
  }
  function choose(n?: Note) {
    if (
      panel === 'edit' &&
      dirty.current &&
      !window.confirm('离开编辑会丢弃尚未保存的修改，继续吗？')
    )
      return
    dirty.current = false
    if (preview && n) {
      notify('正在预览历史版本，请先采用此版本')
      return
    }
    m.stop()
    select(n)
    if (n) m.seek(timeAt(s, n.beat))
    side(n ? 'edit' : null)
  }
  function pickChord(b: number) {
    if (preview) return
    m.stop()
    m.seek(timeAt(s, b))
    name(chordAt(s, b)?.name || '')
    at(b)
    side('chord')
  }
  function blank() {
    const beat = Math.max(0, Math.round(m.beat * 4) / 4),
      start = timeAt(s, beat)
    if (start >= s.duration) {
      notify('请先定位到曲中')
      return
    }
    const n: Note = {
      id: 'm' + Date.now(),
      pitch: 64,
      start,
      end: Math.min(s.duration, start + 0.25),
      beat,
      length: 0.5,
      velocity: 85,
      locked: false,
      string: null,
      fret: null,
      source: 'manual',
      confidence: 1,
      candidates: [],
      technique: null,
    }
    choose({ ...n, ...free(s, n)[0] })
  }
  async function commit(
    score: Score,
    action: 'edit' | 'undo' | 'redo' | 'restore' = 'edit',
    old?: number,
  ) {
    if (pending.current || (preview && action !== 'restore')) return false
    if (action === 'edit') {
      const originals = new Map(s.notes.map((note) => [note.id, note]))
      const notes = score.notes.map((note) => {
        const original = originals.get(note.id)
        const source = original && legatoSource(s.notes, original).source
        return source && note.technique === original?.technique
          ? { ...note, legato_from: source.id }
          : note
      })
      for (const original of s.notes) {
        const source = legatoSource(s.notes, original).source
        const target = notes.find((note) => note.id === original.id)
        if (source && target && target.technique === original.technique) {
          const result = legatoSource(notes, target)
          if (result.error) {
            notify(`修改会破坏原有击勾弦连接：${result.error}。请先修改目标音的技巧。`)
            return false
          }
        }
      }
      score = { ...score, notes }
    }
    pending.current = true
    wait(true)
    try {
      const out = await request<{ rev: number }>(
        old ? `${api(p)}/restore/${old}?base=${p.rev}` : `${api(p)}/score?base=${p.rev}`,
        old ? 'POST' : 'PUT',
        old ? undefined : score,
      )
      back(action === 'undo' ? undo.slice(0, -1) : [...undo, p.rev])
      forward(action === 'undo' ? [...redo, p.rev] : action === 'redo' ? redo.slice(0, -1) : [])
      projectSet({
        ...p,
        rev: out.rev,
        pending: old === p.pending ? 0 : p.pending,
        history: [
          {
            rev: out.rev,
            created: Date.now() / 1000,
            source: old ? 'restore' : 'manual',
            track: score.track,
          },
          ...p.history,
        ],
      })
      view(out.rev)
      set(score)
      return true
    } catch (e) {
      notify(String(e))
      return false
    } finally {
      pending.current = false
      wait(false)
    }
  }
  async function show(r?: number, action?: 'undo' | 'redo') {
    if (!r || pending.current) return
    m.stop()
    try {
      const d = await request<Detail>(api(p) + '?rev=' + r)
      if (!d.score) return
      if (action) {
        if (await commit(d.score, action, r)) side(null)
      } else {
        set(d.score)
        view(r)
        side('history')
      }
    } catch (e) {
      notify(String(e))
    }
  }
  function inspect() {
    const n =
      s.notes.find((v) => v.beat >= m.beat - 0.05 && needCheck(v)) ||
      s.notes.find(needCheck) ||
      s.notes.find((v) => v.beat >= m.beat - 0.05) ||
      s.notes[0]
    if (n) choose(n)
    else blank()
  }
  function step(dir: number) {
    const item =
      dir === 1
        ? s.notes.find((n) => n.beat > m.beat + 0.005)
        : s.notes.filter((n) => n.beat < m.beat - 0.005).at(-1)
    if (item) m.seek(timeAt(s, item.beat))
  }
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).matches('input,select,textarea,[contenteditable]')) return
      if (e.metaKey || e.ctrlKey) {
        if (e.key === 'z') {
          e.preventDefault()
          void show(e.shiftKey ? redo.at(-1) : undo.at(-1), e.shiftKey ? 'redo' : 'undo')
        }
        return
      }
      switch (e.code) {
        case 'Space':
          e.preventDefault()
          m.toggle()
          break
        case 'KeyF':
          focusSet(!focus)
          break
        case 'KeyL':
          m.loopBar()
          break
        case 'KeyM':
          m.metro(!m.click)
          break
        case 'KeyA':
          inspect()
          break
        case 'KeyV':
          fold(!hide)
          break
        case 'Escape':
          if (preview) void show(p.rev)
          else side(null)
          focusSet(false)
          break
        case 'ArrowLeft':
        case 'ArrowRight': {
          e.preventDefault()
          const dir = e.code === 'ArrowLeft' ? -1 : 1
          if (e.shiftKey) m.jump(dir)
          else step(dir)
        }
      }
    }
    window.addEventListener('keydown', key)
    return () => window.removeEventListener('keydown', key)
  })
  const warnings = s.notes.filter(needCheck).length
  return (
    <main className={'studio ' + (focus ? 'focus ' : '') + (panel ? 'with-panel' : '')}>
      <header className="worktop row">
        <a href="#" className="icon" title="返回工作台">
          <ArrowLeft size={20} />
        </a>
        <a href="#" className="brand">
          <AudioLines />
          <strong>拾弦</strong>
        </a>
        <ChevronRight className="muted crumb" size={16} />
        <strong className="truncate">{s.title}</strong>
        <span className="saved">
          <Check size={14} />
          {busy ? '保存中' : preview ? '历史预览' : `已保存 · v${rev}`}
        </span>
        <div className="grow" />
        <button
          className="icon undo"
          title="撤销"
          disabled={!undo.length || busy || preview}
          onClick={() => show(undo.at(-1), 'undo')}
        >
          <Undo2 />
        </button>
        <button
          className="icon undo"
          title="重做"
          disabled={!redo.length || busy || preview}
          onClick={() => show(redo.at(-1), 'redo')}
        >
          <Redo2 />
        </button>
        <button className="ghost short" onClick={() => side('history')} title="版本与提示">
          <History />
          {p.pending ? '新版本' : '版本'}
        </button>
        <button className="primary short" onClick={() => side('export')}>
          <Download />
          导出
        </button>
      </header>
      <div className="surface">
        <aside className="rail">
          {(
            [
              ['edit', '校正', WandSparkles],
              ['loop', '练习', Repeat2],
              ['chord', '和弦', Music2],
              ['retry', '分析', Settings2],
              ['history', '记录', History],
            ] as const
          ).map(([k, label, Icon]) => (
            <button
              key={k}
              className={panel === k ? 'active' : ''}
              onClick={() =>
                panel === k
                  ? side(null)
                  : k === 'edit'
                    ? inspect()
                    : k === 'chord'
                      ? pickChord(m.bar * s.meter)
                      : side(k)
              }
            >
              <Icon size={19} />
              {label}
            </button>
          ))}
        </aside>
        <section className="desk">
          {!focus && !hide && (
            <div className="monitors">
              {!!p.video && (
                <div className={'camera ' + (config ? 'calibrating' : '')}>
                  {config ? (
                    <BoardCalibration
                      src={api(p) + '/media/cover.jpg'}
                      points={points}
                      onChange={calibrate}
                    />
                  ) : (
                    <video
                      muted
                      playsInline
                      ref={m.video}
                      src={api(p) + '/media/video.mp4'}
                      onLoadedMetadata={() => m.syncVideo(m.t, m.playing)}
                      onClick={m.toggle}
                    />
                  )}
                </div>
              )}
              <Fretboard s={s} beat={m.beat} focus={selected} suggest={hint} />
            </div>
          )}
          <div className="sheettools row">
            <div className="tabs">
              {tabs.map((label, i) => (
                <button
                  key={label}
                  className={tab === i ? 'active' : ''}
                  onClick={() => switchTab(i)}
                >
                  {label}
                </button>
              ))}
            </div>
            <button className="icon" title="添加音符" onClick={blank}>
              <Plus />
            </button>
            <span className="grow" />
            {preview ? (
              <button className="notice" onClick={() => show(p.rev)}>
                返回 v{p.rev}
              </button>
            ) : (
              <button
                className="review"
                title="转到待校对音符"
                onClick={() => {
                  filter(true)
                  switchTab(3)
                }}
              >
                <TriangleAlert size={14} />
                {warnings}
                <span> 待校对</span>
              </button>
            )}
            <span className="muted meta">
              {s.tuning.map(pitchName).join(' ')}　Capo {s.capo}
            </span>
            {tab < 2 && (
              <div className="zoom row">
                <button
                  className="icon"
                  aria-label="缩小"
                  onClick={() => resize(Math.max(0.8, zoom - 0.1))}
                >
                  <Minus />
                </button>
                <span>{Math.round(zoom * 100)}%</span>
                <button
                  className="icon"
                  aria-label="放大"
                  onClick={() => resize(Math.min(1.5, zoom + 0.1))}
                >
                  <Plus />
                </button>
              </div>
            )}
            <button className="icon" title="切换指板与视频" onClick={() => fold(!hide)}>
              {hide ? <PanelTopOpen /> : <PanelTopClose />}
            </button>
            <button
              className={'icon ' + (focus ? 'green' : '')}
              title="专注模式 (F)"
              onClick={() => {
                side(null)
                focusSet(!focus)
              }}
            >
              <Focus />
            </button>
          </div>
          <Suspense fallback={<div className="paper empty">正在载入乐谱排版…</div>}>
            {tab === 3 ? (
              <div className="paper note-list">
                <div className="row">
                  <ListMusic />
                  <strong>音符列表</strong>
                  <label className="inline push">
                    <input
                      type="checkbox"
                      checked={weak}
                      onChange={(e) => filter(e.target.checked)}
                    />
                    仅待校对
                  </label>
                </div>
                {s.notes
                  .filter((n) => !weak || needCheck(n))
                  .map((n) => (
                    <button
                      key={n.id}
                      onClick={() => choose(n)}
                      className={selected?.id === n.id ? 'now' : ''}
                    >
                      <span>{clock(n.start)}</span>
                      <span>{Math.floor(n.beat / s.meter) + 1} 小节</span>
                      <strong>{n.technique === 'dead' ? 'X' : pitchName(n.pitch)}</strong>
                      <span>{describe(n)}</span>
                      <span>
                        {legatoSource(s.notes, n).source
                          ? legatoLabel(n, legatoSource(s.notes, n).source!)
                          : n.technique && techniques[n.technique]}
                      </span>
                      <span>{n.locked ? '锁定' : needCheck(n) ? '待校对' : '推断'}</span>
                    </button>
                  ))}
                {(!s.notes.length || (weak && !warnings)) && <p>当前没有匹配的音符。</p>}
              </div>
            ) : tab === 2 ? (
              <ChordSheet s={s} beat={m.beat} open={pickChord} />
            ) : !s.notes.some((n) => n.string) ? (
              <div className="paper empty">
                没有已分配弦品的音符。可从音符列表校对，或重新分析。
              </div>
            ) : (
              <Sheet
                src={`${api(p)}/export/gp5?rev=${rev}`}
                score={s}
                beat={m.beat}
                selected={selected?.id}
                zoom={zoom}
                notation={tab === 1}
                choose={choose}
                seek={(b) => m.seek(timeAt(s, b))}
              />
            )}
          </Suspense>
        </section>
        {panel && (
          <aside className="drawer" key={panel}>
            <div className="row drawer-title">
              <h3>{panels[panel]}</h3>
              <button title="关闭" className="icon push" onClick={() => side(null)}>
                <X />
              </button>
            </div>
            {panel === 'edit' && selected && (
              <EditPanel
                key={selected.id}
                n={selected}
                p={p}
                s={s}
                rev={rev}
                commit={commit}
                suggest={suggest}
                select={choose}
                notify={notify}
                onDirty={(value) => {
                  dirty.current = value
                }}
                add={!s.notes.some((a) => a.id === selected.id)}
              />
            )}
            {panel === 'history' && (
              <Versions
                s={s}
                p={p}
                rev={rev}
                current={p.rev}
                show={show}
                restore={() => commit(s, 'restore', rev)}
              />
            )}
            {panel === 'export' && <Export p={p} s={s} rev={rev} notify={notify} />}
            {panel === 'retry' && (
              <RetryPanel
                s={s}
                p={p}
                m={m}
                points={points}
                setPoints={calibrate}
                refresh={refresh}
                notify={notify}
              />
            )}
            {panel === 'loop' && (
              <>
                <LoopPanel m={m} s={s} />
                <StemActions p={p} refresh={refresh} notify={notify} m={m} />
                <button className="ghost" onClick={() => side('retry')}>
                  选择音轨重新生成乐谱
                </button>
              </>
            )}
            {panel === 'chord' && (
              <div className="stack">
                <p>第 {Math.floor(chordBeat / s.meter) + 1} 小节</p>
                <label>
                  和弦名称
                  <input
                    autoFocus
                    maxLength={24}
                    value={chord}
                    onChange={(e) => name(e.target.value)}
                  />
                </label>
                <button
                  className="primary"
                  disabled={busy || !chord.trim()}
                  onClick={async () => {
                    if (
                      await commit({
                        ...s,
                        chords: [
                          ...s.chords.filter((c) => c.beat !== chordBeat),
                          {
                            beat: chordBeat,
                            name: chord.trim(),
                            confidence: 1,
                            locked: true,
                          },
                        ].sort((a, b) => a.beat - b.beat),
                      })
                    )
                      side(null)
                  }}
                >
                  <KeyboardMusic />
                  保存和弦
                </button>
              </div>
            )}
          </aside>
        )}
      </div>
      <Player m={m} p={p} s={s} />
    </main>
  )
}
