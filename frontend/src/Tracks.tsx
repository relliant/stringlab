import { useRef, useState } from 'react'
import { AudioLines, Download, Headphones, Pause, Play, Split } from 'lucide-react'
import {
  api,
  clock,
  request,
  stemFiles,
  stemNames,
  stemOptions,
  targetTrack,
  trackNames,
  transcriptionOptions,
  type Detail,
  type Options,
  type Track,
} from './music'
import type { Transport } from './player/Transport'

export function TrackTarget({
  opts,
  update,
  layers = true,
}: {
  opts: Options
  update: (opts: Options) => void
  layers?: boolean
}) {
  const track = targetTrack(opts)
  return (
    <label>
      转谱音轨
      <select
        aria-label="转谱音轨"
        value={track}
        onChange={(e) => {
          const next = e.target.value as Track
          update({ ...opts, track: next, separate: next !== 'original' })
        }}
      >
        {Object.entries(trackNames).map(([key, name]) => (
          <option key={key} value={key} disabled={!layers && (key === 'lead' || key === 'overdub')}>
            {name}
          </option>
        ))}
      </select>
      {!layers && <small>主奏与叠录模型未加载，可用原曲或合并吉他转谱。</small>}
      {track === 'overdub' && <small>叠录转谱仅用音频，跳过视频指法识别。</small>}
    </label>
  )
}

type Props = { p: Detail; refresh: () => void; notify: (message: string) => void }
type Audition = { current: string; playing: boolean; listen: (file: string) => void }

function TrackList({ p, current, playing, listen }: { p: Detail } & Audition) {
  return (
    <div className="stem-list">
      {stemFiles(p).map((file) => {
        const name = stemNames[file]
        const active = name === current
        const action = active && playing ? '暂停' : '试听'
        return (
          <div className={'stem-row' + (active ? ' active' : '')} key={file}>
            <button aria-label={action + name} aria-pressed={active} onClick={() => listen(file)}>
              {active && playing ? <Pause size={15} /> : <Play size={15} />}
              {name}
            </button>
            <a
              download={`${p.title}-${file}`}
              aria-label={`下载${name}`}
              title={`下载${name}`}
              href={`${api(p)}/media/${file}`}
            >
              {file.split('.')[1].toUpperCase()}
              <Download size={15} />
            </a>
          </div>
        )
      })}
    </div>
  )
}

function Notices({ p }: { p: Detail }) {
  return (
    <>
      {p.stem_warnings?.map((w) => (
        <p key={w} className="notice">
          {w}
        </p>
      ))}
      {p.assets.includes('lead.flac') && (
        <small>
          主奏和叠录由合并吉他分离。两把琴声像相近或同时演奏时，可能互相串音。去主奏伴奏中也可能听到残留。
        </small>
      )}
    </>
  )
}

function useSubmit({ p, refresh, notify }: Props) {
  const [waiting, setWaiting] = useState(false)
  async function submit(opts: Options) {
    setWaiting(true)
    try {
      await request(api(p) + '/retry', 'POST', opts)
      refresh()
    } catch (e) {
      notify(String(e))
      setWaiting(false)
    }
  }
  return { submit, waiting }
}

export function StemActions({ m, ...props }: Props & { m: Transport }) {
  const { p } = props
  const { submit, waiting } = useSubmit(props)
  return (
    <div className="stack">
      <h3 className="row">
        <Headphones size={17} />
        音轨试听与下载
      </h3>
      {!p.assets.includes('lead.flac') && (
        <>
          <small>提取乐器与人声，进一步分出主奏、叠录和去主奏伴奏。保留当前乐谱。</small>
          <button
            className="primary"
            disabled={waiting}
            onClick={() => {
              m.stop()
              void submit(stemOptions(p.options))
            }}
          >
            <Split />
            分离音轨
          </button>
        </>
      )}
      <TrackList
        p={p}
        current={m.track}
        playing={m.playing}
        listen={(file) => m.audition(stemNames[file])}
      />
      <Notices p={p} />
    </div>
  )
}

export function StemPlayer(props: Props) {
  const { p, notify } = props
  const available = stemFiles(p)
  const [track, setTrack] = useState(available.includes('lead.flac') ? 'lead.flac' : available[0])
  const [opts, setOpts] = useState<Options>({
    ...p.options,
    track:
      track === 'lead.flac' ? 'lead' : available.includes('guitar.flac') ? 'guitar' : 'original',
  })
  const { submit, waiting } = useSubmit(props)
  const audio = useRef<HTMLAudioElement>(null)
  const position = useRef(p.playhead)
  const resume = useRef(false)
  const [playing, run] = useState(false)
  const [rate, speed] = useState(1)
  const [loop, repeat] = useState(false)
  function play(a: HTMLAudioElement) {
    void a.play().catch((e) => {
      if (e.name !== 'AbortError') notify('暂时无法试听，可下载音轨在本地播放。')
    })
  }
  function change(file: string, start: boolean) {
    const a = audio.current
    if (!a) return
    if (file === track) {
      if (start) {
        if (a.paused) play(a)
        else a.pause()
      }
      return
    }
    if (a.readyState >= 1) position.current = a.currentTime
    resume.current = start || !a.paused
    setTrack(file)
  }
  return (
    <main className="stem-page stack">
      <small className="row green">
        <AudioLines size={18} /> 音轨试听与下载 · {clock(p.duration)}
      </small>
      <h1 className="truncate">{p.title}</h1>
      <div className="stem-workspace">
        <section className="stem-parts stack">
          <h3 className="row">
            <Headphones size={17} />
            切换声部<small className="push">切换时保留播放位置</small>
          </h3>
          <TrackList
            p={p}
            current={stemNames[track]}
            playing={playing}
            listen={(file) => change(file, true)}
          />
          <Notices p={p} />
        </section>
        <section className="stack stem-deck">
          <div className="stack stem-controls">
            <label>
              试听音轨
              <select
                aria-label="试听音轨"
                value={track}
                onChange={(e) => change(e.target.value, false)}
              >
                {available.map((name) => (
                  <option key={name} value={name}>
                    {stemNames[name]}
                  </option>
                ))}
              </select>
            </label>
            {track && (
              <audio
                ref={audio}
                controls
                loop={loop}
                src={`${api(p)}/media/${track}`}
                onPlay={() => run(true)}
                onPause={() => run(false)}
                onLoadedMetadata={(e) => {
                  const a = e.currentTarget
                  a.currentTime = Math.min(position.current, a.duration || position.current)
                  a.playbackRate = rate
                  if (resume.current) play(a)
                }}
              />
            )}
            <div className="row wrap">
              <label className="inline">
                播放速度
                <select
                  aria-label="播放速度"
                  value={rate}
                  onChange={(e) => {
                    speed(+e.target.value)
                    if (audio.current) audio.current.playbackRate = +e.target.value
                  }}
                >
                  {[0.5, 0.75, 1, 1.25, 1.5].map((value) => (
                    <option key={value} value={value}>
                      {value}×
                    </option>
                  ))}
                </select>
              </label>
              <label className="inline push">
                <input type="checkbox" checked={loop} onChange={(e) => repeat(e.target.checked)} />
                循环播放
              </label>
            </div>
          </div>
          <div className="stack stem-controls">
            <TrackTarget opts={opts} update={setOpts} layers={available.includes('lead.flac')} />
            <button
              className="primary"
              disabled={waiting}
              onClick={() => submit({ ...transcriptionOptions(opts), section: null })}
            >
              生成吉他谱
            </button>
            <small>用原曲确定节拍和和弦，从所选音轨识别音符。分离结果会保留在作品中。</small>
            {!available.includes('lead.flac') && (
              <button
                className="ghost"
                disabled={waiting}
                onClick={() => submit(stemOptions(opts))}
              >
                重试分离音轨
              </button>
            )}
          </div>
        </section>
      </div>
    </main>
  )
}
