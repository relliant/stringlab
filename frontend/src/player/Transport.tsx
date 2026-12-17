import { useEffect, useRef, useState } from 'react'
import { Pause, Play, Repeat, SkipBack, SkipForward, Timer, Volume2, VolumeX } from 'lucide-react'
import {
  api,
  barCount,
  beatAt,
  clock,
  request,
  stemNames,
  stemFiles,
  timeAt,
  type Detail,
  type Note,
  type Score,
} from '../music'

function tone(ctx: AudioContext, pitch: number, duration: number, level: number) {
  const o = ctx.createOscillator(),
    g = ctx.createGain(),
    t = ctx.currentTime
  o.type = 'triangle'
  o.frequency.value = 440 * 2 ** ((pitch - 69) / 12)
  g.gain.setValueAtTime(0.0001, t)
  g.gain.linearRampToValueAtTime(level, t + 0.008)
  g.gain.exponentialRampToValueAtTime(0.0001, t + Math.max(0.04, duration))
  o.connect(g).connect(ctx.destination)
  o.start(t)
  o.stop(t + duration + 0.02)
}
function deadNote(ctx: AudioContext, duration: number, level: number) {
  if (level <= 0) return
  const length = Math.max(0.01, Math.min(0.07, duration))
  const buffer = ctx.createBuffer(1, Math.ceil(ctx.sampleRate * length), ctx.sampleRate)
  const samples = buffer.getChannelData(0)
  for (let i = 0; i < samples.length; i++) samples[i] = Math.random() * 2 - 1
  const source = ctx.createBufferSource()
  const filter = ctx.createBiquadFilter()
  const gain = ctx.createGain()
  const t = ctx.currentTime
  source.buffer = buffer
  filter.type = 'bandpass'
  filter.frequency.value = 1200
  gain.gain.setValueAtTime(level, t)
  gain.gain.exponentialRampToValueAtTime(0.0001, t + length)
  source.connect(filter).connect(gain).connect(ctx.destination)
  source.start(t)
  source.stop(t + length)
}
// Some score producers provide an explicit source note; older scores only mark
// the destination technique. Keep this optional until it is in the shared model.
type LegatoNote = Note & { legato_from?: string | null }

function legatoLinks(s: Score, rate: number) {
  const previous = new Map<number, LegatoNote>()
  const next = new Map<string, LegatoNote>()
  for (const note of s.notes as LegatoNote[]) {
    if (note.string == null) continue
    const old = previous.get(note.string)
    previous.set(note.string, note)
    if (!old || (note.technique !== 'hammer' && note.technique !== 'pull')) continue
    const gap = timeAt(s, note.beat) - timeAt(s, old.beat + old.length)
    const interval = note.pitch - old.pitch
    if (
      (note.legato_from != null && note.legato_from !== old.id) ||
      old.technique === 'dead' || old.technique === 'palm_mute' ||
      note.beat <= old.beat ||
      (note.technique === 'hammer' ? interval <= 0 : interval >= 0) ||
      Math.abs(interval) > 3 || gap < -0.02 || gap > 0.09 ||
      (timeAt(s, note.beat) - timeAt(s, old.beat)) / rate > 3
    ) continue
    next.set(old.id, note)
  }
  return next
}

export function useTransport(p: Detail, s: Score, notify: (message: string) => void) {
  const voices = useRef(new Set<OscillatorNode>())
  const scheduled = useRef(new Set<string>())
  function clearVoices() {
    for (const voice of voices.current) {
      try { voice.stop() } catch { /* Already stopped. */ }
    }
    voices.current.clear()
    scheduled.current.clear()
  }
  const audio = useRef<HTMLAudioElement>(null),
    video = useRef<HTMLVideoElement>(null),
    ctx = useRef<AudioContext | null>(null)
  const [t, set] = useState(p.playhead),
    [playing, run] = useState(false),
    [track, select] = useState('原曲'),
    [rate, speed] = useState(1),
    [click, metro] = useState(false),
    [volume, adjust] = useState(0.85),
    [loop, repeat] = useState<[number, number] | null>(null)
  const beat = beatAt(s, t),
    bar = Math.floor((beat + 0.00001) / s.meter),
    last = useRef(-1),
    current = useRef(t)
  const files = stemFiles(p)
  function audition(next: string) {
    if (next === track) return toggle()
    select(next)
    if (!playing) {
      if (track === '谱音' && next === '原曲') return toggle()
      preparePlayback()
      run(true)
    }
  }
  const source =
    api(p) +
    '/media/' +
    (track === '谱音'
      ? 'original.m4a'
      : files.find((name) => stemNames[name] === track) || 'original.m4a')
  const remember = () => {
    if (current.current >= 0)
      void request(api(p) + '/playhead?seconds=' + current.current, 'POST').catch(() => {})
  }
  function syncVideo(now: number, play: boolean) {
    const v = video.current
    if (!v) return
    const target = now + s.video_offset
    v.playbackRate = rate
    if (target < 0 || target >= v.duration) {
      v.pause()
      if (target < 0 && v.currentTime !== 0) v.currentTime = 0
      return
    }
    if (Math.abs(v.currentTime - target) > (play ? 0.1 : 0.014)) v.currentTime = target
    if (play && v.paused) void v.play().catch(() => {})
    if (!play) v.pause()
  }
  function seek(sec: number) {
    clearVoices()
    const next = Math.max(0, Math.min(s.duration, sec))
    current.current = next
    set(next)
    if (audio.current) audio.current.currentTime = next
    last.current = -1
    syncVideo(next, playing && !audio.current?.paused)
  }
  function stop() {
    clearVoices()
    audio.current?.pause()
    video.current?.pause()
    run(false)
    remember()
    if (ctx.current?.state === 'running') void ctx.current.suspend()
  }
  function preparePlayback() {
    if (!ctx.current) ctx.current = new AudioContext()
    else void ctx.current.resume()
    if (loop && (t < loop[0] || t >= loop[1])) seek(loop[0])
    else if (t >= s.duration - 0.02) seek(0)
  }
  function toggle() {
    const a = audio.current
    if (!a) return
    if (playing) {
      stop()
      return
    }
    preparePlayback()
    void a
      .play()
      .then(() => run(true))
      .catch(() => {
        notify('音频尚未加载或浏览器不支持此格式')
        run(false)
      })
  }
  function ready() {
    const a = audio.current!
    a.playbackRate = rate
    a.currentTime = current.current
    syncVideo(current.current, playing)
    if (playing)
      void a.play().catch((e) => {
        if (e.name !== 'AbortError') {
          stop()
          notify('无法自动播放，请点播放键重试。')
        }
      })
  }
  function jump(offset: number) {
    seek(timeAt(s, Math.max(0, Math.min(bar + offset, barCount(s) - 1)) * s.meter))
  }
  function loopBar() {
    if (loop) repeat(null)
    else {
      const b = Math.min(bar, barCount(s) - 1) * s.meter
      const start = timeAt(s, b)
      repeat([start, Math.min(timeAt(s, b + s.meter), s.duration)])
      seek(start)
    }
  }
  useEffect(() => {
    const a = audio.current
    if (a) {
      a.playbackRate = rate
      a.volume = volume
      a.muted = track === '谱音'
    }
  }, [rate, volume, track])
  useEffect(() => {
    const h = setInterval(remember, 6000)
    return () => {
      clearInterval(h)
      remember()
      void ctx.current?.close()
    }
  }, [p.id])
  useEffect(() => {
    if (!playing) return
    let frame = 0
    const links = legatoLinks(s, rate)
    function tick() {
      const a = audio.current
      if (!a) return
      if (a.readyState >= 2 && !a.seeking && !a.paused) {
        let now = a.currentTime
        if (loop && now >= loop[1]) {
          seek(loop[0])
          now = loop[0]
        }
        const b = beatAt(s, now),
          prev = last.current < 0 ? b - 0.06 : last.current
        if (ctx.current && click && Math.floor(b) > Math.floor(prev))
          tone(ctx.current, Math.floor(b) % s.meter === 0 ? 93 : 87, 0.064, 0.15 * volume)
        if (track === '谱音' && ctx.current) {
          let lo = 0,
            hi = s.notes.length
          while (lo < hi) {
            const mid = (lo + hi) >> 1
            if (s.notes[mid].beat <= prev) lo = mid + 1
            else hi = mid
          }
          for (let j = lo; j < s.notes.length && s.notes[j].beat <= b; j++) {
            const n = s.notes[j]
            if (scheduled.current.delete(n.id)) continue
            const duration = Math.min(3, (n.length * 60) / s.bpm / rate)
            const level = (volume * 0.14 * n.velocity) / 100
            const firstNext = links.get(n.id)
            if (firstNext && level > 0 && (!loop || timeAt(s, firstNext.beat) < loop[1])) {
              const context = ctx.current
              const oscillator = context.createOscillator()
              const gain = context.createGain()
              const start = context.currentTime
              const origin = timeAt(s, n.beat)
              let lastNote: Note = n
              oscillator.type = 'triangle'
              oscillator.frequency.setValueAtTime(440 * 2 ** ((n.pitch - 69) / 12), start)
              gain.gain.setValueAtTime(0.0001, start)
              gain.gain.linearRampToValueAtTime(level, start + 0.008)
              let next: LegatoNote | undefined = firstNext
              while (next && (!loop || timeAt(s, next.beat) < loop[1])) {
                const at = start + (timeAt(s, next.beat) - origin) / rate
                oscillator.frequency.setValueAtTime(440 * 2 ** ((lastNote.pitch - 69) / 12), at)
                oscillator.frequency.linearRampToValueAtTime(440 * 2 ** ((next.pitch - 69) / 12), at + 0.025)
                gain.gain.setTargetAtTime(Math.max(0.0001, (volume * 0.14 * next.velocity) / 100), at, 0.01)
                scheduled.current.add(next.id)
                lastNote = next
                next = links.get(next.id)
              }
              const end = start + (timeAt(s, lastNote.beat) - origin) / rate +
                Math.max(0.04, Math.min(3, (lastNote.length * 60) / s.bpm / rate))
              gain.gain.setTargetAtTime(0.0001, end, 0.015)
              oscillator.connect(gain).connect(context.destination)
              voices.current.add(oscillator)
              oscillator.onended = () => voices.current.delete(oscillator)
              oscillator.start(start)
              oscillator.stop(end + 0.1)
            } else if (n.technique === 'dead') deadNote(ctx.current, duration, level)
            else if (level > 0)
              tone(
                ctx.current,
                n.pitch,
                n.technique === 'palm_mute' ? Math.min(duration, 0.12) : duration,
                level,
              )
          }
        }
        last.current = b
        syncVideo(now, true)
        if (Math.abs(now - current.current) > 0.025) {
          current.current = now
          set(now)
        }
      }
      frame = requestAnimationFrame(tick)
    }
    frame = requestAnimationFrame(tick)
    return () => {
      cancelAnimationFrame(frame)
      clearVoices()
    }
  }, [playing, s, track, click, loop, rate, volume])
  return {
    t,
    beat,
    bar,
    loop,
    repeat,
    seek,
    jump,
    playing,
    toggle,
    stop,
    loopBar,
    track,
    audition,
    select,
    rate,
    speed,
    click,
    metro,
    volume,
    adjust,
    audio,
    video,
    source,
    ready,
    syncVideo,
    remember,
  }
}
export type Transport = ReturnType<typeof useTransport>
export function Player({ m, p, s }: { m: Transport; p: Detail; s: Score }) {
  const tracks = [...stemFiles(p).map((name) => stemNames[name]), '谱音']
  return (
    <footer className="player">
      <audio
        ref={m.audio}
        src={m.source}
        onLoadedMetadata={m.ready}
        preload="auto"
        onEnded={() => {
          if (m.loop) {
            m.seek(m.loop[0])
            void m.audio.current?.play()
          } else {
            m.stop()
            m.seek(0)
          }
        }}
      />
      <input
        aria-label="播放进度"
        type="range"
        min="0"
        max={s.duration}
        step=".001"
        value={m.t}
        style={{
          background: `linear-gradient(to right,var(--mint) ${(100 * m.t) / s.duration}%,#3f4647 0)`,
        }}
        onChange={(e) => m.seek(+e.target.value)}
        className="scrub"
      />
      <div className="row leftplay">
        {tracks.length > 3 ? (
          <select
            className="track-picker"
            aria-label="播放音轨"
            value={m.track}
            onChange={(e) => m.select(e.target.value)}
          >
            {tracks.map((k) => (
              <option key={k}>{k}</option>
            ))}
          </select>
        ) : (
          <div className="seg" aria-label="播放音轨">
            {tracks.map((k) => (
              <button key={k} onClick={() => m.select(k)} className={m.track === k ? 'on' : ''}>
                {k}
              </button>
            ))}
          </div>
        )}
        <span className="number time">
          {clock(m.t)} <span>/ {clock(s.duration)}</span>
        </span>
      </div>
      <div className="row centerplay">
        <button
          className={'icon ' + (m.loop ? 'green' : '')}
          title="循环当前小节 (L)"
          onClick={m.loopBar}
        >
          <Repeat />
        </button>
        <button className="icon" title="上一小节" onClick={() => m.jump(-1)}>
          <SkipBack />
        </button>
        <button className="play" aria-label={m.playing ? '暂停' : '播放'} onClick={m.toggle}>
          {m.playing ? <Pause fill="currentColor" /> : <Play fill="currentColor" />}
        </button>
        <button className="icon" title="下一小节" onClick={() => m.jump(1)}>
          <SkipForward />
        </button>
        <button
          title="节拍器 (M)"
          className={'icon ' + (m.click ? 'green' : '')}
          onClick={() => m.metro(!m.click)}
        >
          <Timer />
        </button>
      </div>
      <div className="row rightplay">
        <select aria-label="播放速度" value={m.rate} onChange={(e) => m.speed(+e.target.value)}>
          {[0.25, 0.5, 0.75, 1, 1.25, 1.5].map((r) => (
            <option key={r} value={r}>
              {r}×
            </option>
          ))}
        </select>
        <button
          className="icon volume"
          title="静音"
          onClick={() => m.adjust(m.volume > 0 ? 0 : 0.85)}
        >
          {m.volume ? <Volume2 /> : <VolumeX />}
        </button>
        <input
          type="range"
          aria-label="音量"
          min="0"
          max="1"
          step=".01"
          value={m.volume}
          onChange={(e) => m.adjust(+e.target.value)}
        />
      </div>
    </footer>
  )
}
