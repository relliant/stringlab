import { useLayoutEffect, useState } from 'react'
import {
  AudioLines,
  Minus,
  Plus,
  RotateCcw,
  Settings2,
  SlidersHorizontal,
  Unlink,
  Volume2,
  VolumeX,
  X,
} from 'lucide-react'
import { send, type Event, type Mix, type Voice } from './bridge'

const voices: [Voice, string, string][] = [
  ['backing', '原曲伴奏', '选择 backing 分轨或原曲'],
  ['original', '吉他原声', '选择 lead 或 guitar 分轨'],
  ['synth', '合成吉他', '按当前谱面音符演奏'],
]

// General MIDI program numbers (zero-based), matching the bundled sound bank.
const guitars = [
  '尼龙弦古典吉他',
  '钢弦木吉他',
  '爵士电吉他',
  '清音电吉他',
  '闷音电吉他',
  '过载电吉他',
  '失真电吉他',
  '吉他泛音',
]

function ToneSettings({ mix }: { mix: Mix }) {
  const [expanded, expand] = useState(false)
  const { id, tone, followsDefault, channels } = mix
  function adjust(key: keyof Mix['tone'], value: number) {
    send('mix', { id, action: 'tone', key, value })
  }
  const muted = !channels.synth.enabled || !channels.synth.volume
  return (
    <div className="tone-settings">
      <div className="mix-line">
        <label htmlFor="guitar-tone">音色</label>
        <select
          id="guitar-tone"
          aria-label="合成吉他音色"
          value={tone.program}
          onChange={(e) => adjust('program', +e.target.value)}
        >
          {guitars.map((name, i) => (
            <option key={name} value={24 + i}>
              {name}
            </option>
          ))}
        </select>
        <button
          className={expanded ? 'on' : ''}
          aria-expanded={expanded}
          onClick={() => expand(!expanded)}
        >
          <Settings2 size={15} />
          音色设置
        </button>
      </div>
      {expanded && (
        <div className="tone-detail">
          <label className="mix-line" title="向左更温暖，向右更明亮">
            亮度
            <input
              type="range"
              aria-label="吉他亮度"
              min={-12}
              max={12}
              value={tone.brightness}
              onChange={(e) => adjust('brightness', +e.target.value)}
            />
            <output>
              {tone.brightness > 0 ? '+' : ''}
              {tone.brightness} dB
            </output>
          </label>
          <label className="mix-line">
            混响
            <input
              type="range"
              aria-label="吉他混响"
              min={0}
              max={100}
              value={tone.reverb}
              onChange={(e) => adjust('reverb', +e.target.value)}
            />
            <output>{tone.reverb}%</output>
          </label>
          <div className="mix-line tone-actions">
            <button
              onClick={() => send('mix', { id, action: 'factoryTone' })}
              title="尼龙弦、亮度 0、无混响"
            >
              <RotateCcw size={13} />
              恢复初始
            </button>
            <button
              disabled={followsDefault}
              onClick={() => send('mix', { id, action: 'useDefault' })}
            >
              跟随默认
            </button>
            <button
              disabled={followsDefault}
              onClick={() => send('mix', { id, action: 'saveDefault' })}
              title="用于所有未单独设置音色的曲谱"
            >
              {followsDefault ? '已用默认' : '设为默认'}
            </button>
          </div>
        </div>
      )}
      {muted && <small>合成吉他已静音，开启并调高音量后可听到音色。</small>}
    </div>
  )
}

function Alignment({ mix, hasMap }: { mix: Mix; hasMap: boolean }) {
  const ms = Math.round(mix.firstBeat * 1000)
  const [draft, edit] = useState<string>()
  function align(n: number) {
    edit(undefined)
    if (Number.isFinite(n) && n !== ms && Math.abs(n) <= 86400000)
      send('mix', { id: mix.id, action: 'align', value: n / 1000 })
  }
  return (
    <div className="mix-align">
      <div className="mix-line">
        <b>录音首拍</b>
        <button aria-label="首拍减 10 毫秒" onClick={() => align(ms - 10)}>
          <Minus size={14} />
        </button>
        <input
          type="number"
          aria-label="录音首拍毫秒"
          value={draft ?? ms}
          step={1}
          min={-86400000}
          max={86400000}
          onChange={(e) => edit(e.target.value)}
          onBlur={(e) => align(e.target.valueAsNumber)}
          onKeyDown={(e) => {
            if (e.key === 'Enter') e.currentTarget.blur()
            if (e.key === 'Escape') edit(undefined)
          }}
        />{' '}
        毫秒
        <button aria-label="首拍加 10 毫秒" onClick={() => align(ms + 10)}>
          <Plus size={14} />
        </button>
        <button
          className="mix-reset"
          disabled={mix.automatic}
          onClick={() => send('mix', { id: mix.id, action: 'reset' })}
        >
          <RotateCcw size={13} />
          {hasMap ? '按谱对齐' : '归零'}
        </button>
      </div>
      <small>
        {hasMap && mix.automatic ? '已按工程首拍对齐。' : ''}
        两条录音一起调整：正值跳过前奏，负值延后起播。
      </small>
    </div>
  )
}

export function Mixer({
  id,
  open,
  toggle,
  hasMap,
}: {
  id: string
  open: boolean
  toggle: () => void
  hasMap: boolean
}) {
  const [mix, update] = useState<Mix>()
  useLayoutEffect(() => {
    function receive(e: globalThis.Event) {
      const evt = (e as CustomEvent<Event>).detail
      if (evt.kind === 'mix' && evt.id === id) update(evt)
    }
    window.addEventListener('reader-event', receive)
    send('mix', { id, action: 'state' })
    return () => window.removeEventListener('reader-event', receive)
  }, [id])
  const linked = mix && (mix.channels.backing.file || mix.channels.original.file)
  function level(voice: Voice, value: { enabled: boolean } | { volume: number }) {
    send('mix', { id, action: 'level', voice, ...value })
  }
  return (
    <div className="group">
      <button
        className={`mix-trigger popup-toggle ${open || linked ? 'on' : ''}`}
        aria-expanded={open}
        onClick={toggle}
      >
        <SlidersHorizontal size={17} />
        混音
      </button>
      {open && mix && (
        <section className="popover mixer" aria-label="练习混音">
          <div className="mix-line">
            <AudioLines size={18} />
            <h3>练习混音</h3>
            <small>设置随曲谱保存</small>
            <button aria-label="关闭混音" onClick={toggle}>
              <X size={16} />
            </button>
          </div>
          {voices.map(([voice, name, hint]) => {
            const { enabled, volume, available, file } = mix.channels[voice]
            const on = available && enabled
            return (
              <div className="mix-track" key={voice}>
                <div className="mix-line">
                  <button
                    role="switch"
                    aria-label={name}
                    aria-checked={on}
                    className={on ? 'on' : ''}
                    disabled={!available}
                    onClick={() => level(voice, { enabled: !enabled })}
                  >
                    {on ? <Volume2 size={16} /> : <VolumeX size={16} />}
                    {name}
                  </button>
                  <input
                    type="range"
                    aria-label={name + '音量'}
                    min={0}
                    max={1}
                    step={0.01}
                    disabled={!available}
                    value={volume}
                    onChange={(e) => level(voice, { volume: +e.target.value })}
                  />
                  <output>{available ? Math.round(volume * 100) + '%' : '—'}</output>
                </div>
                {voice === 'synth' ? (
                  <ToneSettings mix={mix} />
                ) : (
                  <div className="mix-line mix-file">
                    <span title={file || hint} className={file && !available ? 'missing' : ''}>
                      {file && !available ? '文件失效 · ' : ''}
                      {file || hint}
                    </span>
                    <button
                      aria-label={'选择' + name}
                      onClick={() => send('mix', { id, voice, action: 'choose' })}
                    >
                      {!file ? '选择音频…' : available ? '更换' : '重新定位'}
                    </button>
                    {file && (
                      <button
                        title="只解除关联，不删除原文件"
                        aria-label={'解除' + name + '关联'}
                        onClick={() => send('mix', { id, voice, action: 'unlink' })}
                      >
                        <Unlink size={14} />
                      </button>
                    )}
                  </div>
                )}
              </div>
            )
          })}
          {linked ? (
            <Alignment mix={mix} hasMap={hasMap} />
          ) : (
            <small>合成吉他跟随当前谱轨。录音可选 FLAC、WAV、MP3、M4A 等。</small>
          )}
        </section>
      )}
    </div>
  )
}
