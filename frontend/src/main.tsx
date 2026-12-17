import { StemPlayer, TrackTarget } from './Tracks'
import { stemOptions, transcriptionOptions } from './music'
import { Params, GuitarModels, AutoFretboard } from './Params'
import { createRoot } from 'react-dom/client'
import { useEffect, useRef, useState } from 'react'
import {
  AudioLines,
  ArrowRight,
  Upload,
  Play,
  ChevronRight,
  Settings2,
  Music2,
  Film,
  AudioWaveform,
  Plus,
  X,
  Check,
  Library,
  RotateCcw,
  Volume2,
  LoaderCircle,
  FileAudio2,
  FolderOpen,
} from 'lucide-react'
import {
  api,
  busy,
  clock,
  defaults,
  modes,
  request,
  type Options,
  type Project,
  type Status,
  type Detail,
  type Mode,
} from './music'
import { Studio } from './editor/Studio'
import './style.css'

function Brand() {
  return (
    <a className="brand" href="#">
      <AudioLines size={29} strokeWidth={2.6} />
      <strong>拾弦</strong>
      <span>StringLab</span>
    </a>
  )
}
function App() {
  const [route, setRoute] = useState(location.hash.slice(1))
  const [status, setStatus] = useState<Status>()
  const [error, setError] = useState('')
  const [settings, setSettings] = useState(false)
  const [diag, setDiag] = useState('')
  const [verified, setVerified] = useState('')
  useEffect(() => {
    const sync = () => {
      setRoute(location.hash.slice(1))
      window.scrollTo(0, 0)
      setError('')
    }
    window.addEventListener('hashchange', sync)
    request<Status>('/api/status')
      .then(setStatus)
      .catch((e) => setError(e.message))
    return () => window.removeEventListener('hashchange', sync)
  }, [])
  const doctor = async () => {
    setDiag('正在校验…')
    try {
      const info = await request<{
        configured: boolean
        model: boolean
        chat: boolean
        json: boolean
        phrase: boolean
        error?: string
        error_status?: string
      }>('/api/doctor', 'POST')
      setVerified(
        info.error_status === 'auth_failed'
          ? '认证失败'
          : info.model && info.chat && info.json && info.phrase
            ? '连接检查通过'
            : '连接检查未通过',
      )
      setStatus((prev) => prev && { ...prev, qwen: info.configured })
      setDiag(
        !info.configured
          ? '请在后端环境中配置模型地址、ID 与密钥。'
          : info.error ||
              (
                [
                  ['model', '模型'],
                  ['chat', '对话'],
                  ['json', '单音建议'],
                  ['phrase', '乐句建议'],
                ] as const
              )
                .map(([k, label]) => label + (info[k] ? ' ✓' : ' ×'))
                .join('　'),
      )
    } catch (e) {
      setVerified('连接检查未完成')
      setDiag(String(e))
    }
  }
  return (
    <>
      {!route || route === 'library' ? (
        <>
          <header className="top">
            <div className="topin">
              <Brand />
              <nav>
                <a href="#" className={!route ? 'active' : ''}>
                  工作台
                </a>
                <a className={route ? 'active' : ''} href="#library">
                  我的作品
                </a>
              </nav>
              <span className="grow" />
              <button onClick={() => setSettings(true)} className="settings" aria-label="本地设置">
                <i className={status ? 'online' : ''} />
                <span>{status ? '本地工作区' : '连接中'}</span>
                <Settings2 size={18} />
              </button>
            </div>
          </header>
          <Home library={!!route} status={status} onError={setError} />
        </>
      ) : (
        <ProjectView key={route} id={route} onError={setError} />
      )}
      {error && (
        <button className="toast" onClick={() => setError('')}>
          {error}
          <X size={15} />
        </button>
      )}
      {settings && (
        <div className="shade" onMouseDown={() => setSettings(false)}>
          <section role="dialog" className="modal stack" onMouseDown={(e) => e.stopPropagation()}>
            <div className="row">
              <h2>本地工作区</h2>
              <button className="icon push" onClick={() => setSettings(false)}>
                <X />
              </button>
            </div>
            <p>
              音视频保留在本机。主动校正时仅发送音符、调弦、和弦、琴弦概率与指法候选及统计。整段校对最多包含两个小节及前后各两个音。
            </p>
            <div className="well stack">
              <div>
                可用空间 <b>{status?.free_gb} GB</b>
              </div>
              <div>六轨分离 · {status?.demucs ? '已安装' : '未安装'}</div>
              <div>主奏与叠录分离 · {status?.layer_model ? '模型可用' : '模型未加载'}</div>
              <div>
                音色辨弦 ·{' '}
                {status?.string_model
                  ? status.string_context_model
                    ? '单音与乐句模型可用'
                    : '单音模型可用'
                  : '模型未加载，按可弹位置推断'}
              </div>
              <div>
                短音与弱音复核 · {status?.attack_model ? '模型可用' : '未加载，使用基础转录'}
              </div>
              <div>X 闷音识别 · {status?.mute_model ? '模型可用' : '模型未加载'}</div>
              <div>
                多音转录 ·{' '}
                {status?.polyphonic_model
                  ? status.drive_model
                    ? '通用与失真模型可用'
                    : '通用模型可用'
                  : '未加载，使用原有转录'}
              </div>
              <div>
                整句指法排序 · {status?.phrase_ranker ? '演奏标注模型可用' : '按指法规则排序'}
              </div>
              <div>
                Qwen 35B · {status?.qwen ? verified || '已配置，待验证' : '未配置，使用本机指法'}
              </div>
            </div>
            {diag && <p>{diag}</p>}
            <button className="primary" disabled={diag === '正在校验…'} onClick={doctor}>
              检查模型连接
            </button>
          </section>
        </div>
      )}
    </>
  )
}

function Home({
  library,
  status,
  onError,
}: {
  library: boolean
  status?: Status
  onError: (s: string) => void
}) {
  const [projects, set] = useState<Project[]>([])
  const [file, choose] = useState<File>()
  const [side, pair] = useState<File>()
  const [drag, setDrag] = useState(false)
  const [opts, update] = useState<Options>(defaults)
  const [loading, wait] = useState(false)
  const input = useRef<HTMLInputElement>(null)
  const [query, filter] = useState('')
  useEffect(() => {
    let live = true
    const poll = () =>
      request<Project[]>('/api/projects')
        .then((items) => live && set(items))
        .catch((e) => onError(e.message))
    poll()
    const timer = setInterval(poll, 3500)
    return () => {
      live = false
      clearInterval(timer)
    }
  }, [])
  function select(f?: File) {
    choose(f)
    pair(undefined)
    onError('')
  }
  async function create(f?: File, params = opts) {
    if (!f) return
    wait(true)
    try {
      const form = new FormData()
      form.append('file', f)
      if (side) form.append('audio', side)
      form.append(
        'options',
        JSON.stringify(params.stems_only ? stemOptions(params) : transcriptionOptions(params)),
      )
      const p = await request<Project>('/api/projects', 'POST', form)
      select()
      location.hash = p.id
    } catch (e) {
      onError(String(e))
    } finally {
      wait(false)
    }
  }
  async function example() {
    wait(true)
    try {
      const r = await fetch('/api/example.wav')
      if (!r.ok) throw new Error('示例未能生成')
      await create(new File([await r.blob()], '雨后练习曲 · 合成示例.wav'), {
        ...defaults,
        mode: 'fingerstyle',
        bpm: 96,
        offset: 0,
      })
    } catch (e) {
      onError(String(e))
      wait(false)
    }
  }
  const previous = projects.find((p) => p.rev > 0 && p.playhead > 0.1)
  const list = library
    ? projects.filter((p) => p.title.toLowerCase().includes(query.toLowerCase()))
    : projects.slice(0, 5)
  return (
    <main className="home">
      <div className="row title">
        <div>
          <h1>{library ? '我的作品' : '从一段演奏开始'}</h1>
          <p>
            {library
              ? '音视频、乐谱和校订历史，保存在你的本地工作区。'
              : '上传音乐或演奏视频，分离音轨，或生成可试听、可编辑的吉他谱。'}
          </p>
        </div>
        {library && (
          <a className="primary push" href="#">
            <Plus />
            新建作品
          </a>
        )}
      </div>
      {!library && (
        <>
          <div className={'import-grid ' + (!file && previous ? 'resume' : '')}>
            <div
              className={'hero ' + (drag ? 'drag ' : '') + (file ? 'chosen' : '')}
              onDragOver={(e) => {
                e.preventDefault()
                setDrag(true)
              }}
              onDragLeave={() => setDrag(false)}
              onDrop={(e) => {
                e.preventDefault()
                setDrag(false)
                select(e.dataTransfer.files[0])
              }}
            >
              <input
                type="file"
                hidden
                ref={input}
                accept="audio/*,video/*,.flac,.mov"
                onChange={(e) => {
                  select(e.target.files?.[0])
                  e.target.value = ''
                }}
              />
              {!file ? (
                <div className="drop">
                  <div className="file-emblem">
                    <Upload size={24} />
                  </div>
                  <h2>{drag ? '松开即可导入' : '拖放音频或视频到这里'}</h2>
                  <p>MP3、WAV、FLAC、MP4、MOV · 最大 {status?.limit || 500} MB</p>
                  <div className="row actions">
                    <button
                      className="primary"
                      disabled={loading}
                      onClick={() => input.current?.click()}
                    >
                      选择文件 <ArrowRight />
                    </button>
                    <button className="ghost" disabled={loading} onClick={example}>
                      <Play />
                      试用合成示例
                    </button>
                  </div>
                </div>
              ) : (
                <div className="stack filebox">
                  <div className="row">
                    <FileAudio2 className="green" />
                    <strong className="truncate">{file.name}</strong>
                    <span className="muted">{(file.size / 1048576).toFixed(1)} MB</span>
                    <button className="icon push" aria-label="取消选择" onClick={() => select()}>
                      <X />
                    </button>
                  </div>
                  <div className="seg equal task-choice">
                    <button
                      aria-pressed={!opts.stems_only}
                      className={!opts.stems_only ? 'on' : ''}
                      onClick={() => update({ ...opts, stems_only: false })}
                    >
                      <Music2 size={16} />
                      生成吉他谱
                    </button>
                    <button
                      aria-pressed={!!opts.stems_only}
                      className={opts.stems_only ? 'on' : ''}
                      onClick={() => update({ ...opts, stems_only: true })}
                    >
                      <AudioLines size={16} />
                      仅分离音轨
                    </button>
                  </div>
                  {opts.stems_only ? (
                    <p>
                      {status?.layer_model
                        ? '生成主奏吉他、叠录吉他和去主奏伴奏，同时保留合并吉他、人声、鼓、贝斯、钢琴及其他声部。'
                        : '分离吉他、人声、鼓、贝斯、钢琴及其他声部。主奏与叠录模型未加载。'}
                      完成后可试听、下载无损 FLAC，或选轨转谱。
                    </p>
                  ) : (
                    <>
                      <div className="modebar">
                        {Object.entries(modes).map(([k, v]) => (
                          <button
                            key={k}
                            onClick={() =>
                              update({
                                ...opts,
                                mode: k as Mode,
                                separate: k === 'mix' || k === 'chords',
                                track: k === 'mix' || k === 'chords' ? 'guitar' : 'original',
                              })
                            }
                            className={opts.mode === k ? 'on' : ''}
                          >
                            {v}
                          </button>
                        ))}
                      </div>
                      <TrackTarget opts={opts} update={update} layers={status?.layer_model} />
                      {opts.separate && (
                        <small>
                          先分离音轨再转谱。各声部将保留在「练习与分轨」中，供试听和下载。
                        </small>
                      )}
                      <Params opts={opts} update={update} />
                    </>
                  )}
                  <div className="row wrap">
                    {!opts.stems_only && <GuitarModels opts={opts} update={update} />}
                    {(file.type.startsWith('video') ||
                      /\.(mov|mp4|mkv|webm)$/i.test(file.name)) && (
                      <>
                        {!opts.stems_only && opts.track !== 'overdub' && (
                          <AutoFretboard opts={opts} update={update} />
                        )}
                        <label className="ghost btn">
                          <Volume2 />
                          {side?.name || '另配音轨'}
                          <input
                            hidden
                            type="file"
                            accept="audio/*"
                            onChange={(e) => pair(e.target.files?.[0])}
                          />
                        </label>
                      </>
                    )}
                    {side && (
                      <button className="ghost" onClick={() => pair(undefined)}>
                        移除配轨
                      </button>
                    )}
                    <button
                      className="primary push"
                      disabled={loading}
                      onClick={() => create(file)}
                    >
                      {loading ? '上传中…' : opts.stems_only ? '开始分离音轨' : '开始生成吉他谱'}
                      <ArrowRight />
                    </button>
                  </div>
                </div>
              )}
            </div>
            {!file && previous && (
              <a className="again" href={'#' + previous.id}>
                <div
                  className="preview"
                  style={
                    previous.video
                      ? {
                          backgroundImage: `url(${api(previous)}/media/cover.jpg)`,
                        }
                      : {}
                  }
                >
                  <span>
                    <Play size={18} />
                    继续上次练习
                  </span>
                </div>
                <div className="clipping">
                  <strong className="truncate">{previous.title}</strong>
                  <span>
                    {clock(previous.playhead)} / {clock(previous.duration)}
                    　继续练习 →
                  </span>
                </div>
              </a>
            )}
          </div>
          {!file && (
            <div className="modes">
              {Object.entries(modes)
                .slice(1)
                .map(([k, name], i) => {
                  const Icon = [AudioWaveform, Film, Music2, Volume2][i]
                  return (
                    <button
                      key={k}
                      onClick={() => {
                        update({
                          ...defaults,
                          mode: k as Mode,
                          separate: k === 'mix' || k === 'chords',
                          track: k === 'mix' || k === 'chords' ? 'guitar' : 'original',
                        })
                        input.current?.click()
                      }}
                    >
                      <Icon />
                      <span>
                        {name}
                        <small>
                          {
                            [
                              '提取歌曲中的吉他',
                              '结合视频分析指法',
                              '标出和弦与节拍',
                              '识别旋律和演奏技巧',
                            ][i]
                          }
                        </small>
                      </span>
                      <ChevronRight size={15} />
                    </button>
                  )
                })}
            </div>
          )}
        </>
      )}
      <div className="row section-title">
        <h2>
          <Library size={19} />
          {library ? `${projects.length} 个作品` : '最近作品'}
        </h2>
        {!library ? (
          <a href="#library" className="link push">
            查看全部 <ArrowRight size={15} />
          </a>
        ) : (
          <input
            className="push search"
            placeholder="搜索作品"
            value={query}
            onChange={(e) => filter(e.target.value)}
          />
        )}
      </div>
      <section className="projects">
        {list.length === 0 ? (
          <div className="empty">
            <FolderOpen />
            <span>{query ? '没有匹配的作品' : '还没有作品，导入一段演奏后会显示在这里。'}</span>
          </div>
        ) : (
          list.map((p) => (
            <a href={'#' + p.id} key={p.id} className="project">
              <div className="avatar">
                {p.video && (p.rev || p.status === 'ready') ? (
                  <img src={api(p) + '/media/cover.jpg'} alt="" />
                ) : p.video ? (
                  <Film />
                ) : (
                  <AudioLines />
                )}
              </div>
              <div className="truncate">
                <strong>{p.title}</strong>
                <small>
                  {p.options.stems_only && !p.rev ? '音轨分离' : modes[p.options.mode]} ·{' '}
                  {clock(p.duration)}
                </small>
              </div>
              <div className={'badge ' + p.status}>
                {p.pending
                  ? '有新候选'
                  : p.status === 'ready'
                    ? '已完成'
                    : busy(p)
                      ? `${p.progress}% ${p.message}`
                      : p.status === 'cancelled'
                        ? '已取消'
                        : '分析失败'}
              </div>
              <time>
                {new Date(p.updated * 1000).toLocaleString('zh-CN', {
                  month: 'short',
                  day: 'numeric',
                  hour: '2-digit',
                  minute: '2-digit',
                })}
              </time>
              <ChevronRight size={17} />
            </a>
          ))
        )}
      </section>
    </main>
  )
}

function ProjectView({ id, onError }: { id: string; onError: (s: string) => void }) {
  const [data, set] = useState<Detail>()
  const [refresh, bump] = useState(0)
  const reload = () => bump((x) => x + 1)
  useEffect(() => {
    let alive = true
    let t: number
    async function load() {
      try {
        const d = await request<Detail>('/api/projects/' + id)
        if (!alive) return
        set(d)
        if (busy(d)) t = window.setTimeout(load, 900)
      } catch (e) {
        if (alive) onError(String(e))
      }
    }
    load()
    return () => {
      alive = false
      clearTimeout(t)
    }
  }, [id, refresh, onError])
  if (data?.score && !busy(data) && data.status === 'ready')
    return (
      <Studio
        key={`${id}-${data.rev}-${refresh}`}
        project={data}
        initial={data.score}
        refresh={reload}
        notify={onError}
      />
    )
  if (data && data.status === 'ready' && !data.score)
    return (
      <>
        <header className="top">
          <div className="topin">
            <Brand />
            <a className="push link" href="#">
              返回工作台
            </a>
          </div>
        </header>
        <StemPlayer key={id} p={data} refresh={reload} notify={onError} />
      </>
    )
  return (
    <>
      <header className="top">
        <div className="topin">
          <Brand />
          <a className="push link" href="#">
            返回工作台
          </a>
        </div>
      </header>
      <main className="processing modal stack">
        {!data || busy(data) ? <LoaderCircle className="green spinning" /> : <Music2 />}
        <h2 className="truncate">{data?.title || '打开作品'}</h2>
        {data && (
          <>
            <p>{data.message}</p>
            <progress max="100" value={data.progress} />
            <div className="row">
              <span className="muted">{data.progress}%</span>
              {busy(data) ? (
                <button
                  className="ghost push"
                  onClick={() =>
                    request(api(data) + '/cancel', 'POST')
                      .then(reload)
                      .catch((e) => onError(e.message))
                  }
                >
                  取消分析
                </button>
              ) : (
                <>
                  <button
                    className="primary push"
                    onClick={() =>
                      request(
                        api(data) + '/retry',
                        'POST',
                        data.options.stems_only
                          ? stemOptions(data.options)
                          : {
                              ...transcriptionOptions(data.options),
                              section: null,
                            },
                      )
                        .then(reload)
                        .catch((e) => onError(e.message))
                    }
                  >
                    <RotateCcw />
                    重新分析
                  </button>
                  {data.rev === 0 && data.assets.includes('guitar.flac') && (
                    <button className="ghost" onClick={() => set({ ...data, status: 'ready' })}>
                      打开已分离音轨
                    </button>
                  )}
                  {data.rev > 0 && (
                    <button className="ghost" onClick={() => set({ ...data, status: 'ready' })}>
                      <Check />
                      打开已保存版本
                    </button>
                  )}
                </>
              )}
            </div>
          </>
        )}
      </main>
    </>
  )
}

createRoot(document.getElementById('root')!).render(<App />)
