import { useEffect, useRef, useState } from 'react'
import { Check, ListMusic } from 'lucide-react'
import {
  applyPhrase,
  describe,
  pitchName,
  request,
  type FingeringChange,
  type Score,
} from '../music'

interface Phrase {
  source: 'local' | 'qwen'
  selected: string
  local_ranked?: boolean
  review_count?: number
  reason: string
  message: string
  first_bar: number
  last_bar: number
  notes: number
  options: {
    id: string
    label: string
    summary: string
    changes: FingeringChange[]
  }[]
}

export function PhraseAdvice({
  url,
  noteId,
  goal,
  score,
  commit,
  notify,
}: {
  url: string
  noteId: string
  goal: string
  score: Score
  commit: (next: Score) => Promise<boolean>
  notify: (msg: string) => void
}) {
  const [elapsed, setElapsed] = useState('')
  const [answer, setAnswer] = useState<Phrase>()
  const [choice, choose] = useState('')
  const [loading, wait] = useState(false)
  const controller = useRef<AbortController | null>(null)
  const panel = useRef<HTMLDivElement>(null)
  useEffect(() => () => controller.current?.abort(), [])
  useEffect(() => {
    if (answer) panel.current?.scrollIntoView({ block: 'start' })
  }, [answer])
  async function ask() {
    const current = new AbortController()
    controller.current = current
    wait(true)
    try {
      const started = performance.now()
      const result = await request<Phrase>(url, 'POST', { note_id: noteId, goal }, current.signal)
      if (current.signal.aborted) return
      setElapsed(((performance.now() - started) / 1000).toFixed(1))
      setAnswer(result)
      choose(result.selected)
    } catch (e) {
      if (!current.signal.aborted) notify(String(e))
    } finally {
      wait(false)
    }
  }
  const plan = answer?.options.find((v) => v.id === choice)
  if (!answer || !plan)
    return (
      <button className="ghost" onClick={ask} disabled={loading}>
        <ListMusic />
        {loading ? '正在比较整段指法…' : '校对整段指法'}
      </button>
    )
  const from =
    answer.first_bar === answer.last_bar
      ? answer.first_bar
      : `${answer.first_bar}–${answer.last_bar}`
  return (
    <div ref={panel} className="well stack" aria-label="乐句指法建议">
      <strong>
        第 {from} 小节 · {answer.notes} 个音
      </strong>
      <small>
        {answer.source === 'qwen'
          ? `Qwen 35B · 乐句排序 · ${elapsed} 秒`
          : answer.message || '本机指法排序'}
      </small>
      {answer.local_ranked && (
        <small>
          本机按演奏标注模型排列了 {answer.options.length} 种指法。
          {answer.source === 'qwen' &&
            `Qwen 复核了其中 ${answer.review_count} 种，${answer.selected === answer.options[0].id ? '与本机首选一致' : '可与本机首选对比'}。`}
        </small>
      )}
      <label>
        对比指法
        <select value={choice} onChange={(e) => choose(e.target.value)}>
          {answer.options.map((option) => (
            <option key={option.id} value={option.id}>
              {option.id === answer.selected
                ? '推荐 · '
                : answer.local_ranked && option.id === answer.options[0].id
                  ? '本机首选 · '
                  : ''}
              {option.label}（改 {option.changes.length} 处）
            </option>
          ))}
        </select>
      </label>
      <p>{plan.summary}</p>
      {choice === answer.selected && answer.source === 'qwen' && <p>{answer.reason}</p>}
      {plan.changes.length ? (
        <>
          <ul className="phrase-changes">
            {plan.changes.map((pos) => {
              const note = score.notes.find((n) => n.id === pos.note_id)
              if (!note) return null
              return (
                <li key={note.id}>
                  <small>
                    第 {Math.floor(note.beat / score.meter) + 1} 小节 · 第{' '}
                    {+((note.beat % score.meter) + 1).toFixed(2)} 拍 · {pitchName(note.pitch)}
                  </small>
                  <div>
                    {describe(note)} → {describe(pos)}
                  </div>
                </li>
              )
            })}
          </ul>
          <small>只锁定列出的弦品，保留音高和时值。可一次撤销。</small>
          <button
            className="primary"
            disabled={loading}
            onClick={async () => {
              wait(true)
              try {
                await commit(applyPhrase(score, plan.changes))
              } catch (e) {
                notify(String(e))
              } finally {
                wait(false)
              }
            }}
          >
            <Check />
            采纳并锁定 {plan.changes.length} 处
          </button>
        </>
      ) : (
        <small>保留当前指法，无需修改。</small>
      )}
      <button className="ghost" onClick={() => setAnswer(undefined)}>
        收起乐句建议
      </button>
    </div>
  )
}
