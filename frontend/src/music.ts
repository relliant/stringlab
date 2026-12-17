export const modes = {
  auto: "自动",
  mix: "整曲扒谱",
  fingerstyle: "指弹还原",
  chords: "弹唱和弦",
  solo: "电吉他 Solo",
};
export type Mode = keyof typeof modes;
export const tunings: Record<string, number[]> = {
  标准调弦: [64, 59, 55, 50, 45, 40],
  "Drop D": [64, 59, 55, 50, 45, 38],
  降半音: [63, 58, 54, 49, 44, 39],
  DADGAD: [62, 57, 55, 50, 45, 38],
};
export const techniques = {
  slide: "滑音",
  bend: "推弦",
  hammer: "击弦",
  pull: "勾弦",
  vibrato: "揉弦",
  dead: "X 闷音",
  palm_mute: "P.M. 掌根闷音",
};
export const techniqueSources = {
  tab: "同步六线谱",
  mute_model: "音频闷音模型",
};
export type Track = "original" | "guitar" | "lead" | "overdub";
export type ScoreTrack = Track | "mixed" | null;
export const trackNames: Record<Track, string> = {
  original: "原曲",
  guitar: "合并吉他",
  lead: "主奏吉他",
  overdub: "叠录吉他",
};
export const stemNames: Record<string, string> = {
  "original.m4a": "原曲",
  "guitar.flac": trackNames.guitar,
  "guitar.m4a": "吉他（旧版）",
  "lead.flac": trackNames.lead,
  "overdub.flac": trackNames.overdub,
  "backing.flac": "去主奏伴奏",
  "vocals.flac": "人声",
  "bass.flac": "贝斯",
  "piano.flac": "钢琴",
  "drums.flac": "鼓",
  "other.flac": "其他",
};
export const stemFiles = (p: Detail) =>
  [
    "original.m4a",
    "lead.flac",
    "overdub.flac",
    "backing.flac",
    p.assets.includes("guitar.flac") ? "guitar.flac" : "guitar.m4a",
    "vocals.flac",
    "drums.flac",
    "bass.flac",
    "piano.flac",
    "other.flac",
  ].filter((f) => p.assets.includes(f));
export const targetTrack = (opts: Options): Track =>
  opts.track ?? (opts.separate ? "guitar" : "original");
export const transcriptionOptions = (opts: Options): Options => {
  const track = targetTrack(opts);
  return { ...opts, track, separate: track !== "original", stems_only: false };
};
export const stemOptions = (opts: Options): Options => ({
  ...opts,
  separate: true,
  stems_only: true,
  section: null,
});
export interface Options {
  mode: Mode;
  tuning: number[];
  capo: number;
  bpm: number | null;
  meter: number;
  offset: number | null;
  separate: boolean;
  track?: Track;
  stems_only?: boolean;
  string_model?: boolean;
  polyphonic_model?: boolean;
  auto_fretboard?: boolean;
  video_offset: number | null;
  corners: number[][];
  reference_fret: number;
  span: number;
  section: [number, number] | null;
}
export const defaults: Options = {
  mode: "auto",
  tuning: tunings["标准调弦"],
  capo: 0,
  bpm: null,
  meter: 4,
  offset: null,
  separate: false,
  video_offset: null,
  corners: [],
  reference_fret: 0,
  span: 12,
  section: null,
};
export interface Position {
  string: number;
  fret: number;
}
export interface Note {
  id: string;
  pitch: number;
  start: number;
  end: number;
  beat: number;
  length: number;
  velocity: number;
  string: number | null;
  fret: number | null;
  candidates: Position[];
  locked: boolean;
  confidence: number;
  source: "audio" | "vision" | "manual";
  string_scores?: number[] | null;
  visual_evidence?: "tip" | "hand" | "context" | "phrase" | "range" | null;
  technique: keyof typeof techniques | null;
  legato_from?: string | null;
  slide_to?: string | null;
  bend_semitones?: number | null;
  technique_source?: keyof typeof techniqueSources | null;
  technique_confidence?: number | null;
}

export function legatoSource(
  notes: Note[],
  target: Note,
): { source?: Note; error?: string } {
  if (target.technique !== "hammer" && target.technique !== "pull") return {};
  if (target.string == null || target.fret == null)
    return { error: "请先为目标音选择弦品" };
  const previous = notes
    .filter(
      (note) =>
        note.id !== target.id &&
        note.string === target.string &&
        note.beat < target.beat,
    )
    .sort((a, b) => b.beat - a.beat);
  const source = previous[0];
  if (!source) return { error: "同弦缺少前一个音，请添加来源音或调整起始拍" };
  if (target.legato_from != null && source.id !== target.legato_from)
    return { error: "原来源音已改变，请恢复原连接或重新选择技巧" };
  if (source.technique === "dead" || source.fret == null)
    return { error: "前一个同弦音是 X 或缺少品位，请选择有音高的来源音" };
  if (source.technique === "slide" || source.technique === "bend")
    return { error: "来源音不能是滑音或推弦，请先修改来源音技巧" };
  if (Math.abs(source.beat + source.length - target.beat) > 0.001)
    return {
      error: "来源音与目标音未相接（有休止或重叠），请调整起始拍或时值",
    };
  if (
    previous.some(
      (note) =>
        note.id !== source.id && Math.abs(note.beat - source.beat) < 0.000001,
    )
  )
    return { error: "同弦来源音不唯一，请调整重叠音符" };
  if (
    target.technique === "hammer"
      ? target.fret <= source.fret
      : target.fret >= source.fret
  )
    return {
      error:
        target.technique === "hammer"
          ? "击弦目标品位须高于来源音，请调整品位或选择勾弦"
          : "勾弦目标品位须低于来源音，请调整品位或选择击弦",
    };
  return { source };
}

export function slideTarget(
  notes: Note[],
  source: Note,
): { target?: Note; error?: string } {
  if (source.technique !== "slide") return {};
  if (source.string == null || source.fret == null)
    return { error: "请先为滑音起点选择弦品" };
  let target: Note | undefined;
  let ambiguous = false;
  for (const note of notes) {
    if (
      note.id === source.id ||
      note.string !== source.string ||
      note.beat < source.beat
    )
      continue;
    if (note.beat === source.beat)
      return { error: "同弦滑音起点不唯一，请调整重叠音符" };
    if (!target || note.beat < target.beat) {
      target = note;
      ambiguous = false;
    } else if (note.beat === target.beat) ambiguous = true;
  }
  if (!target) return { error: "同弦缺少下一个音，请先添加滑音目标音" };
  if (ambiguous) return { error: "同弦滑音目标音不唯一，请调整重叠音符" };
  if (source.slide_to != null && source.slide_to !== target.id)
    return { error: "滑音目标已改变，请先取消滑音再重新连接" };
  if (target.technique === "dead" || target.fret == null)
    return { error: "滑音目标音不能是 X 或缺少品位" };
  if (target.technique === "hammer" || target.technique === "pull")
    return { error: "滑音目标音不能同时是击弦或勾弦" };
  if (target.fret === source.fret)
    return { error: "滑音起点与目标音的品位必须不同" };
  if (Math.abs(source.beat + source.length - target.beat) > 0.001)
    return { error: "滑音与目标音未相接（有休止或重叠），请调整起始拍或时值" };
  return { target };
}

export function resolveTechnique(
  notes: Note[],
  note: Note,
): { source?: Note; target?: Note; error?: string } {
  if (note.technique === "slide") return slideTarget(notes, note);
  const amount = note.bend_semitones;
  if (
    note.technique === "bend" &&
    amount != null &&
    (amount < 0.5 || amount > 4 || !Number.isInteger(amount * 2))
  )
    return {
      error: "推弦幅度可留空，或填写 0.5 至 4 之间的半音数，步长为 0.5",
    };
  return legatoSource(notes, note);
}

// Check each adjacent pair once. Legacy H/P marks imply a source, but older
// slide marks without a destination may describe a single note's pitch contour.
export function techniqueLinks(notes: Note[]) {
  const sources = new Map<string, Note>();
  const slides = new Map<string, Note>();
  const endpoints = new Map<string, "legato" | "slide">();
  const strings = new Map<number, Note[]>();
  for (const note of notes) {
    if (!note.string) continue;
    const row = strings.get(note.string);
    if (row) row.push(note);
    else strings.set(note.string, [note]);
  }
  for (const row of strings.values()) {
    row.sort((a, b) => a.beat - b.beat);
    for (let i = 1; i < row.length; i++) {
      const a = row[i - 1];
      const b = row[i];
      if (
        a.beat === b.beat ||
        row[i - 2]?.beat === a.beat ||
        row[i + 1]?.beat === b.beat
      )
        continue;
      if (a.slide_to != null && slideTarget([b], a).target) {
        slides.set(a.id, b);
        endpoints.set(a.id, "slide").set(b.id, "slide");
      } else if (legatoSource([a], b).source) {
        sources.set(b.id, a);
        endpoints.set(a.id, "legato").set(b.id, "legato");
      }
    }
  }
  return { sources, slides, endpoints };
}

export function legatoSources(notes: Note[]) {
  return techniqueLinks(notes).sources;
}

export function protectLinks(
  previous: Note[],
  notes: Note[],
  before = techniqueLinks(previous),
) {
  if (!before.endpoints.size) return notes;
  const originals = new Map(previous.map((note) => [note.id, note]));
  const after = techniqueLinks(notes);
  return notes.map((note) => {
    if (note.technique !== originals.get(note.id)?.technique) return note;
    const target = before.slides.get(note.id);
    if (target && after.slides.get(note.id)?.id !== target.id)
      throw new Error("修改会破坏原有滑音连接，请先取消起点音的滑音技巧。");
    const source = before.sources.get(note.id);
    if (source && after.sources.get(note.id)?.id !== source.id)
      throw new Error("修改会破坏原有击勾弦连接，请先取消目标音的技巧。");
    const other = target ?? source;
    const edited = after.slides.get(note.id) ?? after.sources.get(note.id);
    const linked = source ? { ...note, legato_from: source.id } : note;
    if (
      other &&
      edited &&
      (other.fret !== edited.fret ||
        other.string !== edited.string ||
        other.start !== edited.start ||
        other.beat !== edited.beat)
    )
      return { ...linked, technique_source: null, technique_confidence: null };
    return linked;
  });
}

export function legatoLabel(target: Note, source: Note) {
  return `${target.string} 弦 ${source.fret}${target.technique === "hammer" ? "h" : "p"}${target.fret}`;
}
export function slideLabel(source: Note, target: Note) {
  return `${source.string} 弦 ${source.fret}${source.fret! < target.fret! ? "/" : "\\"}${target.fret}`;
}

export function techniqueLabel(
  note: Note,
  links: ReturnType<typeof techniqueLinks>,
) {
  const source = links.sources.get(note.id);
  if (source) return legatoLabel(note, source);
  const target = links.slides.get(note.id);
  if (target) return slideLabel(note, target);
  if (note.technique === "bend" && note.bend_semitones != null)
    return `推弦 ${note.bend_semitones} 半音`;
  return note.technique && techniques[note.technique];
}

export function manualNote(note: Note): Note {
  const edited: Note = { ...note, source: "manual", locked: true };
  for (const key of [
    "visual_evidence",
    "technique_source",
    "technique_confidence",
  ] as const) {
    if (key in edited) edited[key] = null;
  }
  if (
    edited.legato_from &&
    edited.technique !== "hammer" &&
    edited.technique !== "pull"
  )
    edited.legato_from = null;
  if (edited.slide_to && edited.technique !== "slide") edited.slide_to = null;
  if (edited.bend_semitones != null && edited.technique !== "bend")
    edited.bend_semitones = null;
  return edited;
}

export interface Chord {
  beat: number;
  name: string;
  confidence: number;
  locked: boolean;
}
export interface Score {
  title: string;
  duration: number;
  version: number;
  bpm: number;
  meter: number;
  beats: number[];
  tuning: number[];
  capo: number;
  notes: Note[];
  chords: Chord[];
  video_offset: number;
  warnings: string[];
  track?: ScoreTrack;
}
export interface Project {
  id: string;
  title: string;
  video: number;
  paired: number;
  updated: number;
  status: "queued" | "running" | "ready" | "failed" | "cancelled";
  progress: number;
  message: string;
  duration: number;
  playhead: number;
  rev: number;
  pending: number;
  options: Options;
}
export interface Detail extends Project {
  score: Score | null;
  assets: string[];
  history: {
    rev: number;
    source: string;
    created: number;
    track?: ScoreTrack;
  }[];
  stem_warnings?: string[];
}
export interface Status {
  layer_model?: boolean;
  attack_model?: boolean;
  mute_model?: boolean;
  drive_model?: boolean;
  phrase_ranker?: boolean;
  string_context_model?: boolean;
  polyphonic_model?: boolean;
  string_model: boolean;
  qwen: boolean;
  demucs: boolean;
  limit: number;
  free_gb: number;
}
export const busy = (p: Project) =>
  p.status === "queued" || p.status === "running";
export const api = (p: Project) => `/api/projects/${p.id}`;
export function clock(s: number) {
  s = Math.max(0, Math.floor(s || 0));
  return `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
}
export const pitchName = (v: number) =>
  "C C♯ D E♭ E F F♯ G A♭ A B♭ B".split(" ")[v % 12] + (Math.floor(v / 12) - 1);
export function beatAt(s: Score, t: number) {
  const b = s.beats;
  if (!b.length) return (t * s.bpm) / 60;
  if (t <= b[0]) return 0;
  if (t >= b.at(-1)!) return b.length - 1 + ((t - b.at(-1)!) * s.bpm) / 60;
  let l = 0,
    r = b.length - 1;
  while (r - l > 1) {
    const mid = (l + r) >> 1;
    if (b[mid] <= t) l = mid;
    else r = mid;
  }
  return l + (t - b[l]) / (b[r] - b[l]);
}
export function timeAt(s: Score, beat: number) {
  const b = s.beats;
  const i = Math.floor(beat);
  return i < 0 || !b.length
    ? Math.max(0, (beat * 60) / s.bpm)
    : i >= b.length - 1
      ? b.at(-1)! + ((beat - b.length + 1) * 60) / s.bpm
      : b[i] + (beat - i) * (b[i + 1] - b[i]);
}
export function barCount(s: Score) {
  return Math.max(
    1,
    Math.ceil((beatAt(s, s.duration) - 0.001) / s.meter),
    Math.floor((s.notes.at(-1)?.beat ?? 0) / s.meter) + 1,
  );
}
export const chordAt = (s: Score, b: number) =>
  s.chords.filter((c) => c.beat <= b + 0.0001).at(-1);
export function transpose(chord: string, shift: number) {
  if (!shift) return chord;
  const pitch: Record<string, number> = {
    C: 0,
    D: 2,
    E: 4,
    F: 5,
    G: 7,
    A: 9,
    B: 11,
  };
  return chord.replace(
    /(^|\/)([A-G])([b#]?)/g,
    (_, slash, root, acc) =>
      slash +
      "C Db D Eb E F F# G Ab A Bb B".split(" ")[
        (pitch[root] + (acc === "#" ? 1 : acc === "b" ? -1 : 0) + shift + 24) %
          12
      ],
  );
}
export const needCheck = (n: Note) =>
  !n.locked &&
  (!n.string ||
    n.confidence < 0.48 ||
    (!!n.technique && !(n.technique === "dead" && n.source === "vision")));
export function positions(s: Score, pitch: number) {
  return s.tuning.flatMap((v, i) =>
    pitch - v >= s.capo && pitch - v <= 24
      ? [{ string: i + 1, fret: pitch - v - s.capo }]
      : [],
  );
}
export function free(s: Score, n: Note) {
  return (
    n.technique === "dead"
      ? s.tuning.map((_, i) => ({ string: i + 1, fret: 0 }))
      : positions(s, n.pitch)
  ).filter(
    (pos) =>
      !s.notes.some(
        (a) =>
          a.id !== n.id &&
          a.string === pos.string &&
          n.beat < a.beat + a.length - 0.001 &&
          a.beat < n.beat + n.length - 0.001,
      ),
  );
}
export type FingeringChange = Position & { note_id: string };

export function applyPhrase(score: Score, changes: FingeringChange[]): Score {
  const updates = new Map(changes.map((change) => [change.note_id, change]));
  if (updates.size !== changes.length) throw new Error("乐句建议里有重复音符");
  const { endpoints } = techniqueLinks(score.notes);
  const changed: Note[] = [];
  const notes = score.notes.map((note) => {
    const change = updates.get(note.id);
    if (!change) return note;
    const { string, fret } = change;
    if (
      note.locked ||
      endpoints.has(note.id) ||
      note.technique === "dead" ||
      note.source !== "audio" ||
      !positions(score, note.pitch).some(
        (p) => p.string === string && p.fret === fret,
      )
    ) {
      throw new Error("建议与锁定指法或音高不符，请重新校对");
    }
    updates.delete(note.id);
    const edited = manualNote({ ...note, string, fret });
    changed.push(edited);
    return edited;
  });
  if (updates.size) throw new Error("乐句已更新，请重新校对");
  // Check the final arrangement so simultaneous string swaps are allowed.
  const next = { ...score, notes };
  for (const note of changed) {
    if (!free(next, note).some((p) => p.string === note.string)) {
      throw new Error("建议与其他延音冲突，请重新校对");
    }
  }
  return next;
}

export const describe = (
  n: Pick<Note, "string" | "fret"> & { technique?: Note["technique"] },
) =>
  !n.string
    ? "弦品待定"
    : `${n.string} 弦 ${n.technique === "dead" ? "X" : n.fret === 0 ? "空弦" : n.fret + " 品"}`;
export async function request<T>(
  url: string,
  method = "GET",
  body?: unknown,
  signal?: AbortSignal,
): Promise<T> {
  const form = body instanceof FormData;
  const res = await fetch(url, {
    method,
    headers: body && !form ? { "Content-Type": "application/json" } : undefined,
    body: form ? body : body ? JSON.stringify(body) : undefined,
    signal,
  });
  const json = await res.json().catch(() => null);
  if (!res.ok || !json)
    throw new Error(
      typeof json?.detail === "string"
        ? json.detail
        : `请求失败，请检查参数或后端服务 (${res.status})`,
    );
  return json;
}
