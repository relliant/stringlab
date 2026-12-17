import { expect, it } from "vitest";
import {
  applyPhrase,
  beatAt,
  timeAt,
  free,
  legatoSource,
  legatoLabel,
  legatoSources,
  manualNote,
  positions,
  protectLinks,
  resolveTechnique,
  slideTarget,
  techniqueLabel,
  techniqueLinks,
  tunings,
  barCount,
  transpose,
  type Note,
  type Score,
} from "./music";
it("transposes chord root and independent bass without changing quality", () => {
  expect(transpose("Cm7/G", 2)).toBe("Dm7/A");
  expect(transpose("Bbmaj7", -1)).toBe("Amaj7");
});
const score = {
  beats: [0.25, 0.75, 1.4, 2],
  bpm: 100,
  meter: 4,
  capo: 0,
  tuning: tunings["标准调弦"],
  duration: 3,
  notes: [],
} as unknown as Score;
it("tempo map locates media times including the last partial bar", () => {
  for (const beat of [0, 0.5, 1.5, 2.95, 3, 4])
    expect(beatAt(score, timeAt(score, beat))).toBeCloseTo(beat, 5);
  expect(barCount(score)).toBe(2);
});
it("capo and overlapping notes constrain manual fingering", () => {
  expect(positions(score, 64).slice(0, 2)).toEqual([
    { string: 1, fret: 0 },
    { string: 2, fret: 5 },
  ]);
  expect(positions({ ...score, capo: 2 }, 64)[0]).toEqual({
    string: 2,
    fret: 3,
  });
  const n = { id: "a", pitch: 64, string: 1, beat: 0, length: 2 } as Note;
  expect(
    free({ ...score, notes: [n] }, { ...n, id: "b", beat: 1 })[0].string,
  ).toBe(2);
  expect(
    free({ ...score, notes: [n] }, { ...n, id: "b", beat: 2 })[0].string,
  ).toBe(1);
});

const first = {
  id: "a",
  pitch: 64,
  start: 0,
  end: 1,
  beat: 0,
  length: 2,
  string: 1,
  fret: 0,
  source: "audio",
  technique: "vibrato",
  locked: false,
} as Note;
it("resolves legato chains and protects explicit sources", () => {
  const a = { ...first, beat: 0, length: 1, fret: 0, technique: null } as Note;
  const b = {
    ...a,
    id: "b",
    beat: 1,
    fret: 2,
    pitch: 66,
    technique: "hammer" as const,
  };
  const c = {
    ...a,
    id: "c",
    beat: 2,
    technique: "pull" as const,
    legato_from: "b",
  };
  expect(legatoSources([c, a, b])).toEqual(
    new Map([
      ["b", a],
      ["c", b],
    ]),
  );
  expect(protectLinks([a, b, c], [a, b, c])[1].legato_from).toBe("a");
  expect(() => protectLinks([a, b, c], [b, c])).toThrow(/击勾弦连接/);
  expect(() => protectLinks([a, b, c], [{ ...a, id: "new" }, b, c])).toThrow(
    /击勾弦连接/,
  );
  expect(legatoSource([c, a, b], b).source?.id).toBe("a");
  expect(legatoLabel(b, a)).toBe("1 弦 0h2");
  expect(legatoSource([a, b, c], c).source?.id).toBe("b");
  expect(legatoSource([a, { ...b, string: 2 }, c], c).error).toMatch(
    /来源音已改变/,
  );
  expect(
    legatoSource([a, { ...b, beat: 1.01 }], { ...b, beat: 1.01 }).error,
  ).toMatch(/休止/);
  expect(legatoSource([{ ...a, technique: "dead" }, b], b).error).toMatch(/X/);
  expect(legatoSource([{ ...a, technique: "slide" }, b], b).error).toMatch(
    /滑音/,
  );
  expect(legatoSource([a, { ...b, fret: 0 }], { ...b, fret: 0 }).error).toMatch(
    /高于/,
  );
  expect(
    legatoSource([a, { ...b, fret: 12 }], { ...b, fret: 12 }).source?.id,
  ).toBe("a");
});

const slide: Note = {
  ...first,
  fret: 3,
  pitch: 67,
  length: 1,
  technique: "slide",
  slide_to: "b",
};
const destination: Note = {
  ...first,
  id: "b",
  fret: 5,
  pitch: 69,
  beat: 1,
  length: 1,
  technique: null,
};

it("resolves the next same-string attack and displays ascending and descending slides", () => {
  const next: Note = { ...destination, technique: "slide", slide_to: "c" };
  const end = { ...destination, id: "c", beat: 2, fret: 2, pitch: 66 };
  const notes = [
    end,
    next,
    { ...first, id: "other", string: 2, beat: 0.5 },
    slide,
  ];
  expect(resolveTechnique(notes, { ...slide, slide_to: null }).target).toBe(
    next,
  );
  const links = techniqueLinks(notes);
  expect(links.slides).toEqual(
    new Map([
      ["a", next],
      ["b", end],
    ]),
  );
  expect(techniqueLabel(slide, links)).toBe("1 弦 3/5");
  expect(techniqueLabel(next, links)).toBe("1 弦 5\\2");
  expect(links.sources.size).toBe(0);
  expect(links.endpoints.get(end.id)).toBe("slide");
});

it("refuses ambiguous, non-adjacent, or incompatible slide targets without skipping attacks", () => {
  const draft = { ...slide, slide_to: undefined };
  for (const change of [
    { string: 2 },
    { fret: slide.fret },
    { fret: null },
    { beat: 1.01 },
    { beat: 0.99 },
    { technique: "dead" },
    { technique: "hammer" },
    { technique: "pull" },
  ] as const) {
    const target = { ...destination, ...change };
    expect(slideTarget([target], draft).error).toBeTruthy();
    expect(techniqueLinks([slide, target]).slides.size).toBe(0);
  }
  for (const beat of [0, 0.5, 1]) {
    const notes = [slide, destination, { ...destination, beat, id: "extra" }];
    expect(slideTarget(notes, draft).error).toBeTruthy();
    expect(techniqueLinks(notes).slides.size).toBe(0);
  }
  expect(slideTarget([{ ...destination, id: "new" }], slide).error).toMatch(
    /目标已改变/,
  );
});

it("protects slide targets through edits, deletes and advice until the slide is removed", () => {
  const notes = [slide, destination];
  expect(() => protectLinks(notes, [slide])).toThrow(/滑音连接/);
  expect(() =>
    protectLinks(notes, [slide, { ...destination, string: 2 }]),
  ).toThrow(/滑音连接/);
  expect(() =>
    protectLinks(notes, [
      { ...slide, slide_to: "c" },
      { ...destination, id: "c" },
    ]),
  ).toThrow(/滑音连接/);
  const cleared = manualNote({ ...slide, technique: null });
  expect(protectLinks(notes, [cleared, destination])[0].slide_to).toBeNull();
  expect(
    protectLinks(notes, [slide, { ...destination, length: 2 }])[0].slide_to,
  ).toBe("b");
  for (const n of notes) {
    expect(() =>
      applyPhrase({ ...score, notes }, [
        { note_id: n.id, string: 2, fret: n.fret! + 5 },
      ]),
    ).toThrow(/锁定/);
  }
});

it("clears printed slide evidence immediately when the destination fret changes", () => {
  const start: Note = {
    ...slide,
    technique_source: "tab",
    technique_confidence: 0.92,
  };
  const moved = manualNote({ ...destination, fret: 6, pitch: 70 });
  expect(protectLinks([start, destination], [start, moved])[0]).toMatchObject({
    slide_to: destination.id,
    technique_source: null,
    technique_confidence: null,
  });
  expect(start.technique_source).toBe("tab");
});

it("keeps old slide marks unbound and leaves unrelated orphan H/P marks intact", () => {
  const legacy: Note = { ...first, technique: "slide", length: 1 };
  const orphan: Note = { ...destination, technique: "hammer", string: 2 };
  const notes = [legacy, destination, orphan];
  expect(techniqueLinks(notes).endpoints.size).toBe(0);
  expect(protectLinks(notes, [legacy, orphan])).toEqual([legacy, orphan]);
});

it("allows unspecified bends and half-semitone increments, and clears obsolete evidence on edits", () => {
  const bend: Note = {
    ...first,
    technique: "bend",
    technique_source: "tab",
    technique_confidence: 0.8,
    bend_semitones: 1.5,
  };
  for (const bend_semitones of [undefined, null, 0.5, 1.5, 4])
    expect(
      resolveTechnique([], { ...bend, bend_semitones }).error,
    ).toBeUndefined();
  for (const bend_semitones of [0, 1.25, 4.5, NaN])
    expect(resolveTechnique([], { ...bend, bend_semitones }).error).toMatch(
      /推弦幅度/,
    );
  expect(techniqueLabel(bend, techniqueLinks([bend]))).toBe("推弦 1.5 半音");
  expect(
    manualNote({ ...bend, technique: "vibrato" }).bend_semitones,
  ).toBeNull();
  expect(
    manualNote({ ...bend, technique: "dead", technique_source: "mute_model" }),
  ).toMatchObject({
    technique_source: null,
    technique_confidence: null,
    bend_semitones: null,
  });
  const after = applyPhrase({ ...score, notes: [bend] }, [
    { note_id: bend.id, string: 2, fret: 5 },
  ]);
  expect(after.notes[0]).toMatchObject({
    technique_source: null,
    technique_confidence: null,
    bend_semitones: 1.5,
    source: "manual",
  });
  expect(bend.technique_source).toBe("tab");
});

const second = { ...first, id: "b", pitch: 65, string: 2, fret: 6 };
const swap = [
  { note_id: "a", string: 2, fret: 5 },
  { note_id: "b", string: 1, fret: 1 },
];

it("applies a simultaneous swap as one immutable edit with original timing and techniques", () => {
  const before = { ...score, notes: [first, second] };
  const after = applyPhrase(before, swap);
  expect(after.notes).toEqual([
    { ...first, string: 2, fret: 5, source: "manual", locked: true },
    { ...second, string: 1, fret: 1, source: "manual", locked: true },
  ]);
  expect(before.notes.map((n) => n.string)).toEqual([1, 2]);
  expect(before.notes.every((n) => !n.locked)).toBe(true);
});

it("rejects the entire plan on stale IDs, duplicate edits, invalid pitches and sustained strings", () => {
  const s = { ...score, notes: [first, second] };
  expect(() => applyPhrase(s, [swap[0]])).toThrow(/延音冲突/);
  expect(() => applyPhrase(s, [...swap, swap[0]])).toThrow(/重复/);
  expect(() => applyPhrase(s, [{ ...swap[0], fret: 6 }])).toThrow(/音高/);
  expect(() => applyPhrase(s, [{ ...swap[0], note_id: "gone" }])).toThrow(
    /已更新/,
  );
});

it("offers unoccupied strings for dead notes regardless of anchor pitch and rejects fingering changes", () => {
  const dead = { ...first, technique: "dead" as const, pitch: 64 };
  const occupied = { ...second, string: 3 };
  const s = { ...score, capo: 2, notes: [dead, occupied] };
  expect(free(s, dead)).toEqual(
    [1, 2, 4, 5, 6].map((string) => ({ string, fret: 0 })),
  );
  expect(() =>
    applyPhrase(s, [{ note_id: dead.id, string: 2, fret: 3 }]),
  ).toThrow(/锁定/);
});

it("protects manual, locked and video-supported fingerings", () => {
  for (const change of [
    { locked: true },
    { source: "manual" as const },
    { source: "vision" as const },
  ]) {
    expect(() =>
      applyPhrase({ ...score, notes: [first, { ...second, ...change }] }, swap),
    ).toThrow(/锁定/);
  }
});
