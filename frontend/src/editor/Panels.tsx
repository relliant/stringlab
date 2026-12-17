import { TrackTarget } from '../Tracks'
import { transcriptionOptions, trackNames } from '../music'
import { useEffect, useRef, useState } from 'react'
import {
  WandSparkles,
  Check,
  TriangleAlert,
  Trash2,
  ArrowRight,
  History,
  Download,
  CornerDownLeft,
  RefreshCw,
  LockKeyhole,
} from 'lucide-react'
import {
  api,
  barCount,
  clock,
  describe,
  free,
  legatoLabel,
  manualNote,
  modes,
  needCheck,
  pitchName,
  positions,
  request,
  resolveTechnique,
  slideLabel,
  techniques,
  techniqueSources,
  timeAt,
  type Detail,
  type Note,
  type Options,
  type Position,
  type Score,
} from '../music'
import type { Transport } from '../player/Transport'
import { Params, GuitarModels, AutoFretboard } from '../Params'
import { PhraseAdvice } from './PhraseAdvice'

type Commit = (score: Score) => Promise<boolean>
interface Advice {
  elapsed?: string
  options: Position[]
  source: string
  position: Position
  reason: string
  message: string
  chord: string | null
}
export function EditPanel({
  p,
  s,
  n,
  linked,
  rev,
  commit,
  suggest,
  select,
  notify,
  add,
  onDirty,
}: {
  p: Detail
  s: Score
  n: Note
  linked?: 'legato' | 'slide'
  rev: number
  commit: Commit
  suggest: (pos?: Position) => void
  select: (n?: Note) => void
  notify: (msg: string) => void
  add: boolean
  onDirty: (dirty: boolean) => void
}) {
  const [draft, set] = useState(n),
    [advice, get] = useState<Advice>(),
    [goal, change] = useState('comfort'),
    [loading, wait] = useState(false)
  const pending = useRef<AbortController | null>(null)
  useEffect(() => {
    get(undefined)
    suggest(undefined)
    return () => pending.current?.abort()
  }, [goal, n.id, rev])
  const [extraStrings, setExtraStrings] = useState<number[]>([])
  const pitched = useRef(n)
  const choices = free(s, draft)
  const scores = draft.technique !== 'dead' && draft.pitch === n.pitch ? n.string_scores : null
  const favored = scores ? scores.indexOf(Math.max(...scores)) + 1 : null
  const link = resolveTechnique(s.notes, draft)
  const evidence = [
    n.technique_source && `技巧来源：${techniqueSources[n.technique_source]}`,
    n.technique_confidence != null && `技巧识别置信度 ${Math.round(n.technique_confidence * 100)}%`,
  ]
    .filter(Boolean)
    .join(' · ')
  async function ask() {
    const current = new AbortController()
    pending.current = current
    wait(true)
    try {
      const started = performance.now()
      const answer = await request<Advice>(
        api(p) + '/advice?base=' + rev,
        'POST',
        {
          note_id: n.id,
          goal,
        },
        current.signal,
      )
      if (current.signal.aborted) return
      get({
        ...answer,
        elapsed: ((performance.now() - started) / 1000).toFixed(1),
      })
      suggest(answer.position)
    } catch (e) {
      if (!current.signal.aborted) notify(String(e))
    } finally {
      wait(false)
    }
  }
  async function save(note: Note | null) {
    const notes = s.notes.filter((a) => a.id !== n.id)
    if (note) {
      if (
        !note.string ||
        note.fret === null ||
        !free(s, note).some((pos) => pos.string === note.string)
      ) {
        notify('请选择未被占用的弦品')
        return
      }
      if (note.length <= 0 || note.beat < 0 || timeAt(s, note.beat) >= s.duration) {
        notify('节拍或时值超出曲长')
        return
      }
      const resolved = resolveTechnique(s.notes, note)
      if (resolved.error) {
        notify(resolved.error)
        return
      }
      const edited = manualNote({
        ...note,
        legato_from: resolved.source?.id ?? null,
        slide_to: resolved.target?.id ?? null,
        candidates: note.technique === 'dead' ? [] : positions(s, note.pitch),
        string_scores: note.technique !== 'dead' && note.pitch === n.pitch ? n.string_scores : null,
      })
      notes.push(edited)
      if (edited.technique === 'dead') {
        for (const string of extraStrings) {
          if (string === edited.string || !choices.some((pos) => pos.string === string)) continue
          notes.push({
            ...edited,
            id: `x${Date.now()}_${string}`,
            string,
            pitch: s.tuning[string - 1] + s.capo,
          })
        }
      }
    }
    if (await commit({ ...s, notes: notes.sort((a, b) => a.beat - b.beat) })) {
      onDirty(false)
      suggest()
      select(undefined)
    }
  }
  function edit(diff: Partial<Note>) {
    pending.current?.abort()
    suggest(undefined)
    get(undefined)
    let candidate = { ...draft, ...diff }
    if (diff.technique !== undefined && diff.technique !== draft.technique) {
      candidate.legato_from = null
      candidate.slide_to = null
      candidate.bend_semitones = null
      candidate.technique_source = null
      candidate.technique_confidence = null
    }
    if (candidate.technique === 'dead') {
      if (draft.technique !== 'dead') pitched.current = draft
      const available = free(s, candidate)
      const position = available.find((pos) => pos.string === candidate.string) ?? available[0]
      candidate = position
        ? {
            ...candidate,
            ...position,
            pitch: s.tuning[position.string - 1] + s.capo,
          }
        : { ...candidate, string: null, fret: null }
    } else if (
      diff.pitch !== undefined ||
      (draft.technique === 'dead' && diff.technique !== undefined)
    ) {
      // Keep the last real pitch and fingering when comparing X with P.M.
      const back = draft.technique === 'dead' && pitched.current.technique !== 'dead'
      if (back) candidate.pitch = pitched.current.pitch
      const available = free(s, candidate)
      const original = back && available.find((pos) => pos.string === pitched.current.string)
      candidate = {
        ...candidate,
        ...(original || available[0] || { string: null, fret: null }),
      }
    }
    const extra =
      candidate.technique === 'dead'
        ? extraStrings.filter(
            (v) => v !== candidate.string && free(s, candidate).some((p) => p.string === v),
          )
        : []
    setExtraStrings(extra)
    onDirty(extra.length > 0 || JSON.stringify(candidate) !== JSON.stringify(n))
    set(candidate)
  }
  return (
    <div className="stack">
      <div className="eyebrow">
        第 {Math.floor(n.beat / s.meter) + 1} 小节 · 第 {+((n.beat % s.meter) + 1).toFixed(2)} 拍
      </div>
      <div className="row">
        <h2>{draft.technique === 'dead' ? 'X' : pitchName(draft.pitch)}</h2>
        <span>{describe(draft)}</span>
        <span className="push muted">
          {add || draft !== n || extraStrings.length
            ? '编辑中'
            : n.locked
              ? '已锁定'
              : n.source === 'vision'
                ? '视频辅助'
                : '音频推断'}
        </span>
      </div>
      {draft === n && n.visual_evidence && !n.locked && (
        <small className="green">
          {
            {
              tip: '连续画面中同一指尖的位置与音高相符',
              hand: '手部把位与琴弦音色相符',
              context: '指尖与多帧把位相符，邻近音也有指尖支持',
              phrase: '根据整句手部把位推断，具体弦品仍需核对',
              range: '由品位点和手部遮挡范围推断，未确认指尖接触的琴弦',
            }[n.visual_evidence]
          }
        </small>
      )}
      {favored && n.candidates.length > 1 && !n.locked && (
        <small>音色模型倾向 {favored} 弦，实际指法还会考虑延音和换把。</small>
      )}
      <div className="two">
        <label>
          音高 MIDI
          <input
            type="number"
            disabled={draft.technique === 'dead'}
            min={0}
            max={127}
            value={draft.technique === 'dead' ? '' : draft.pitch}
            onChange={(e) =>
              edit({
                pitch: Math.min(127, Math.max(0, Math.round(+e.target.value))),
              })
            }
          />
        </label>
        <label>
          弦品
          <select
            value={draft.string ?? ''}
            onChange={(e) => edit(choices.find((v) => v.string === +e.target.value) || {})}
          >
            <option disabled value="">
              待分配
            </option>
            {choices.map((pos) => (
              <option key={pos.string} value={pos.string}>
                {describe({ ...pos, technique: draft.technique })}
              </option>
            ))}
          </select>
        </label>
        <label>
          起始拍（从 0 起）
          <input
            type="number"
            step={0.125}
            min={0}
            value={draft.beat}
            onChange={(e) => edit({ beat: +e.target.value })}
          />
        </label>
        <label>
          时值（拍）
          <input
            type="number"
            min={0.0625}
            step={0.0625}
            value={draft.length}
            onChange={(e) => edit({ length: +e.target.value })}
          />
        </label>
      </div>
      <label>
        演奏技巧
        <select
          value={draft.technique ?? ''}
          onChange={(e) => edit({ technique: (e.target.value || null) as Note['technique'] })}
        >
          <option value="">无</option>
          {Object.entries(techniques).map(([key, v]) => (
            <option key={key} value={key}>
              {v}
            </option>
          ))}
        </select>
      </label>
      {draft.technique === 'bend' && (
        <label>
          推弦幅度（半音，可选）
          <input
            type="number"
            min={0.5}
            max={4}
            step={0.5}
            placeholder="如 1.5，留空表示未知"
            value={draft.bend_semitones ?? ''}
            onChange={(e) =>
              edit({ bend_semitones: e.target.value === '' ? null : +e.target.value })
            }
          />
        </label>
      )}
      {link.error && <small className="purple">{link.error}</small>}
      {link.source && (
        <small className="green">
          {legatoLabel(draft, link.source)} · 来源：第 {(link.source.beat + 1).toFixed(2)} 拍，
          {describe(link.source)}
        </small>
      )}
      {link.target && (
        <small className="green">
          {slideLabel(draft, link.target)} · 目标：第 {(link.target.beat + 1).toFixed(2)} 拍，
          {describe(link.target)}
        </small>
      )}
      {draft === n && !extraStrings.length && n.technique && evidence && <small>{evidence}</small>}
      {draft.technique === 'dead' && (
        <div className="stack">
          <small>同拍加 X · 可多选空闲弦，灰色弦已有音符</small>
          <div className="seg equal" role="group" aria-label="同拍加 X">
            {[1, 2, 3, 4, 5, 6].map((string) => {
              const active = string === draft.string || extraStrings.includes(string)
              return (
                <button
                  key={string}
                  className={active ? 'on' : ''}
                  aria-pressed={active}
                  disabled={string === draft.string || !choices.some((v) => v.string === string)}
                  onClick={() => {
                    const next = active
                      ? extraStrings.filter((v) => v !== string)
                      : [...extraStrings, string]
                    setExtraStrings(next)
                    onDirty(next.length > 0 || JSON.stringify(draft) !== JSON.stringify(n))
                  }}
                >
                  {string}弦
                </button>
              )
            })}
          </div>
        </div>
      )}
      <div className="row">
        <button className="primary grow" disabled={!!link.error} onClick={() => save(draft)}>
          <LockKeyhole />
          {add ? '添加音符' : '保存并锁定'}
        </button>
        {!add && (
          <button className="ghost" title="删除音符" onClick={() => save(null)}>
            <Trash2 />
          </button>
        )}
      </div>
      {draft.technique === 'dead' && (
        <small>X 为无固定音高的闷音。掌根制音后仍能听清音高时，请选 P.M. 并保留实际品位。</small>
      )}
      {!add && n.technique !== 'dead' && draft.technique !== 'dead' && (
        <>
          <hr />
          <div className="row purple">
            <WandSparkles size={18} />
            智能指法校正
          </div>
          <div className="seg equal">
            {[
              ['original', '原版优先'],
              ['comfort', '舒适'],
              ['easy', '初学者'],
            ].map(([k, v]) => (
              <button
                key={k}
                className={goal === k ? 'on' : ''}
                disabled={loading}
                onClick={() => change(k)}
              >
                {v}
              </button>
            ))}
          </div>
          {draft === n ? (
            <PhraseAdvice
              key={`${rev}-${goal}-${n.id}`}
              url={`${api(p)}/phrase-advice?base=${rev}`}
              noteId={n.id}
              goal={goal}
              score={s}
              notify={notify}
              commit={async (next) => {
                if (!(await commit(next))) return false
                select(undefined)
                return true
              }}
            />
          ) : (
            <small>请先保存当前编辑，再获取指法建议。</small>
          )}
          {draft !== n ? null : linked === 'slide' ? (
            <small>
              此音参与滑音连接。整段校正会保留这组指法，单独换弦前请先取消起点音的滑音技巧。
            </small>
          ) : linked === 'legato' ? (
            <small>
              此音参与击勾弦连接。整段校正会保留这组指法，单独换弦前请先取消目标音的技巧。
            </small>
          ) : !advice ? (
            <button className="ghost" disabled={loading} onClick={ask}>
              {loading ? '正在校对…' : '获取指法建议'}
              <ArrowRight />
            </button>
          ) : (
            <div className="well stack">
              <small>
                {advice.source === 'qwen'
                  ? `Qwen 35B · 候选排序 · ${advice.elapsed} 秒`
                  : advice.message}
              </small>
              <strong>
                {describe(n)} → {describe(advice.position)}
              </strong>
              <p>{advice.reason}</p>
              {advice.chord && <p>和弦参考：{advice.chord}</p>}
              <small>这是弹法建议，不是原版指法的证据。采纳仅改变所选音的弦品。</small>
              <button className="primary" onClick={() => save({ ...n, ...advice.position })}>
                <Check />
                采纳指法
              </button>
            </div>
          )}
        </>
      )}
    </div>
  )
}

export function LoopPanel({ s, m }: { s: Score; m: Transport }) {
  const [from, start] = useState(m.bar + 1),
    [to, stop] = useState(m.bar + 1)
  const max = barCount(s)
  return (
    <div className="stack">
      <h3>循环练习</h3>
      <div className="two">
        <label>
          从第几小节
          <input
            type="number"
            min={1}
            max={max}
            value={from}
            onChange={(e) => start(+e.target.value)}
          />
        </label>
        <label>
          到第几小节
          <input
            type="number"
            min={from}
            max={max}
            value={to}
            onChange={(e) => stop(+e.target.value)}
          />
        </label>
      </div>
      <button
        disabled={from < 1 || to < from || max < to}
        className="primary"
        onClick={() => {
          const pos = timeAt(s, (from - 1) * s.meter)
          m.repeat([pos, Math.min(s.duration, timeAt(s, to * s.meter))])
          m.seek(pos)
        }}
      >
        设置循环
      </button>
      {m.loop && (
        <button className="ghost" onClick={() => m.repeat(null)}>
          停止循环 · {clock(m.loop[0])} 至 {clock(m.loop[1])}
        </button>
      )}
      <hr />
      <small>当前试听 · {m.track}。切换音轨会保留播放位置与循环区间。</small>
    </div>
  )
}

export function RetryPanel({
  p,
  s,
  m,
  refresh,
  notify,
  points,
  setPoints,
}: {
  p: Detail
  s: Score
  m: Transport
  refresh: () => void
  notify: (msg: string) => void
  points: number[][]
  setPoints: (pts: number[][]) => void
}) {
  const [opts, set] = useState<Options>({ ...p.options, section: null })
  const [part, region] = useState(false)
  const [finding, setFinding] = useState(false)
  const [feedback, explain] = useState('')
  const active = useRef<AbortController | null>(null)
  useEffect(() => {
    setFinding(false)
    return () => {
      active.current?.abort()
      active.current = null
    }
  }, [p.id, points])
  async function findBoard() {
    const controller = new AbortController()
    active.current = controller
    setFinding(true)
    explain('')
    try {
      type Suggestion = {
        corners: number[][]
        confidence: number
        reference_fret: number
        span: number
      }
      const { suggestion } = await request<{ suggestion: Suggestion | null }>(
        api(p) + '/calibration',
        'POST',
        undefined,
        controller.signal,
      )
      if (controller.signal.aborted) return
      if (!suggestion) {
        explain('首帧未找到完整指板。可不标记四角，开启整句把位识别后重新分析，也可手动标记。')
        return
      }
      set((prev) => ({
        ...prev,
        reference_fret: suggestion.reference_fret,
        span: suggestion.span,
      }))
      setPoints(suggestion.corners)
      explain(
        `自动定位的几何拟合分数为 ${Math.round(suggestion.confidence * 100)}/100。请核对琴枕、12 品和弦序，再重新分析。`,
      )
    } catch (e) {
      if (!controller.signal.aborted) explain(String(e))
    } finally {
      if (!controller.signal.aborted) setFinding(false)
    }
  }
  async function retry() {
    try {
      m.stop()
      await request(api(p) + '/retry', 'POST', {
        ...transcriptionOptions(opts),
        corners: points,
        section: part ? m.loop : null,
      })
      refresh()
    } catch (e) {
      notify(String(e))
    }
  }
  return (
    <div className="stack">
      <p>重新生成独立版本，当前乐谱将保留。点击版本记录可切换。</p>
      <label>
        模式
        <select
          value={opts.mode}
          onChange={(e) => set({ ...opts, mode: e.target.value as Options['mode'] })}
        >
          {Object.entries(modes).map(([k, v]) => (
            <option key={k} value={k}>
              {v}
            </option>
          ))}
        </select>
      </label>
      <TrackTarget opts={opts} update={set} />
      <Params opts={opts} update={set} />
      <GuitarModels opts={opts} update={set} />
      {!!p.video && opts.track !== 'overdub' && (
        <>
          <hr />
          <h3>视频指板校准</h3>
          {points.length === 0 ? (
            <>
              <AutoFretboard opts={opts} update={set} />
              <small>
                {opts.auto_fretboard === false
                  ? '未标记四角时只用音频推断指法。'
                  : '无需标记四角。根据多帧指尖或品位点与手部范围判断把位，证据不足时保留原指法。'}
              </small>
            </>
          ) : (
            <small>优先使用四角校准跟踪指尖。清除校准点可切换回自动识别。</small>
          )}
          <label>
            视频偏移（秒）
            <input
              type="number"
              value={opts.video_offset ?? ''}
              step=".05"
              placeholder={'自动 · 当前 ' + s.video_offset.toFixed(2)}
              onChange={(e) =>
                set({
                  ...opts,
                  video_offset: e.target.value ? +e.target.value : null,
                })
              }
            />
          </label>
          <button className="ghost" disabled={finding} onClick={findBoard}>
            {finding ? '正在查找指板…' : '自动定位指板'}
          </button>
          {feedback && <p role="status">{feedback}</p>}
          {points.length === 4 ? (
            <>
              <p>1、2 在一弦，3、4 在六弦。拖动圆点或用方向键微调。</p>
              <button
                className="ghost"
                onClick={() => {
                  setPoints([...points].reverse())
                  explain('已翻转弦序，请核对标记。')
                }}
              >
                翻转弦序
              </button>
            </>
          ) : (
            <p>手动标记时，先沿一弦从起始品点到结束品，再沿六弦反方向点回。默认从琴枕到 12 品。</p>
          )}
          <div className="two">
            <label>
              起始品
              <input
                type="number"
                min={0}
                max={20}
                value={opts.reference_fret}
                onChange={(e) => set({ ...opts, reference_fret: +e.target.value })}
              />
            </label>
            <label>
              跨度
              <input
                type="number"
                min={1}
                max={24}
                value={opts.span}
                onChange={(e) => set({ ...opts, span: +e.target.value })}
              />
            </label>
          </div>
          <button
            className="ghost"
            onClick={() => {
              setPoints([])
              explain('')
            }}
          >
            清除校准点 · {points.length}/4
          </button>
        </>
      )}
      {m.loop && (
        <label className="inline">
          <input type="checkbox" checked={part} onChange={(e) => region(e.target.checked)} />
          仅替换循环区间的未锁定音符
        </label>
      )}
      <button
        className="primary"
        disabled={finding || (points.length > 0 && points.length !== 4)}
        onClick={retry}
      >
        <RefreshCw />
        重新分析
      </button>
    </div>
  )
}

export function Versions({
  s,
  p,
  rev,
  current,
  show,
  restore,
}: {
  s: Score
  p: Detail
  rev: number
  current: number
  show: (r: number) => void
  restore: () => void
}) {
  return (
    <div className="stack">
      {s.track && <p>本版转谱音轨：{s.track === 'mixed' ? '混合' : trackNames[s.track]}</p>}
      {s.warnings.map((w, i) => (
        <div className="notice" key={i}>
          <TriangleAlert size={15} />
          {w}
        </div>
      ))}
      <p>
        本版有 {s.notes.filter(needCheck).length}{' '}
        个音符待校对。点击版本可预览，采用后仍能回到旧版本。
      </p>
      {current !== rev && (
        <button className="primary" onClick={restore}>
          <CornerDownLeft />
          采用此版本
        </button>
      )}
      {p.history.map((h) => (
        <button
          className={'version ' + (rev === h.rev ? 'active' : '')}
          key={h.rev}
          onClick={() => show(h.rev)}
        >
          <History size={16} />
          <span>
            v{h.rev} ·{' '}
            {h.source === 'manual' ? '人工校对' : h.source === 'analysis' ? '自动转谱' : '恢复谱面'}{' '}
            {h.track ? `· ${h.track === 'mixed' ? '混合' : trackNames[h.track]} ` : ''}
            <small>{new Date(h.created * 1000).toLocaleString('zh-CN')}</small>
          </span>
          {current === h.rev ? '当前' : p.pending === h.rev ? '新候选' : ''}
        </button>
      ))}
    </div>
  )
}

export function Export({
  p,
  s,
  rev,
  notify,
}: {
  p: Detail
  s: Score
  rev: number
  notify: (s: string) => void
}) {
  const [info, set] = useState('')
  async function download(fmt: string) {
    try {
      const res = await fetch(`${api(p)}/export/${fmt}?rev=${rev}`)
      if (!res.ok) throw Error('导出失败，请检查音符及格式限制')
      const url = URL.createObjectURL(await res.blob())
      const a = document.createElement('a')
      a.href = url
      a.download = `${s.title}.${fmt}`
      a.click()
      setTimeout(() => URL.revokeObjectURL(url), 3000)
      set(decodeURIComponent(res.headers.get('X-Export-Warnings') || '') || '导出完成')
    } catch (e) {
      notify(String(e))
    }
  }
  return (
    <div className="stack">
      <p>导出预览中的第 {rev} 版。工程 JSON 会保留音符、时间和人工校订信息。</p>
      {info && <div className="notice">{info}</div>}
      {[
        ['gp5', 'Guitar Pro 5'],
        ['musicxml', 'MusicXML'],
        ['mid', 'MIDI 音轨'],
        ['pdf', '可打印 PDF'],
        ['txt', '文本六线谱'],
        ['json', '工程 JSON'],
      ].map(([fmt, label]) => (
        <button className="version" key={fmt} onClick={() => download(fmt)}>
          {label}
          <Download size={17} className="push" />
        </button>
      ))}
    </div>
  )
}
