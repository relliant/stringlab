import { tunings, type Options } from './music'

export function GuitarModels({ opts, update }: { opts: Options; update: (p: Options) => void }) {
  const supported = !opts.capo && String(opts.tuning) === String(tunings['标准调弦'])
  return (
    <>
      <label className="inline">
        <input
          type="checkbox"
          checked={opts.polyphonic_model ?? true}
          onChange={(e) => update({ ...opts, polyphonic_model: e.target.checked })}
        />
        用多音模型复核起音和延音
      </label>
      <label className="inline">
        <input
          type="checkbox"
          disabled={!supported}
          checked={supported && (opts.string_model ?? true)}
          onChange={(e) => update({ ...opts, string_model: e.target.checked })}
        />
        {supported ? '用音色辨别琴弦' : '音色模型仅支持标准调弦、无变调夹'}
      </label>
    </>
  )
}

export function AutoFretboard({ opts, update }: { opts: Options; update: (p: Options) => void }) {
  return (
    <label className="inline">
      <input
        type="checkbox"
        checked={opts.auto_fretboard ?? true}
        onChange={(e) => update({ ...opts, auto_fretboard: e.target.checked })}
      />
      <span>
        自动识别指板与整句把位
        <small>
          结合音频核对同步六线谱中的八度音、X、击勾弦（H/P）、滑音、推弦、揉弦和掌根闷音（P.M.）
        </small>
      </span>
    </label>
  )
}

export function Params({ opts, update }: { opts: Options; update: (p: Options) => void }) {
  return (
    <div className="params">
      <label>
        调弦
        <select
          value={Object.keys(tunings).find((k) => String(tunings[k]) === String(opts.tuning))}
          onChange={(e) => update({ ...opts, tuning: tunings[e.target.value] })}
        >
          {Object.keys(tunings).map((k) => (
            <option key={k}>{k}</option>
          ))}
        </select>
      </label>
      <label>
        变调夹
        <select value={opts.capo} onChange={(e) => update({ ...opts, capo: +e.target.value })}>
          {Array.from({ length: 13 }, (_, i) => (
            <option key={i} value={i}>
              {i ? `${i} 品` : '无'}
            </option>
          ))}
        </select>
      </label>
      <label>
        速度 BPM
        <input
          type="number"
          min={30}
          max={300}
          placeholder="自动检测"
          value={opts.bpm ?? ''}
          onChange={(e) => update({ ...opts, bpm: e.target.value ? +e.target.value : null })}
        />
      </label>
      <label>
        拍号
        <select value={opts.meter} onChange={(e) => update({ ...opts, meter: +e.target.value })}>
          {[2, 3, 4, 5, 6, 7].map((i) => (
            <option value={i} key={i}>
              {i}/4
            </option>
          ))}
        </select>
      </label>
      <label>
        第一拍（秒）
        <input
          type="number"
          step="0.01"
          min={0}
          max={60}
          placeholder="自动检测"
          value={opts.offset ?? ''}
          onChange={(e) => update({ ...opts, offset: e.target.value ? +e.target.value : null })}
        />
      </label>
    </div>
  )
}
