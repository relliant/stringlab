import Foundation
import AVFoundation
import AudioToolbox

/// Use from the main thread. Positions and loop bounds are quarter-note beats.
@available(macOS 13.0, *)
final class PracticePlayer {
    enum PlayerError: Error { case invalidInput, noScore, noSoundBank }

    private enum Articulation: Int { case normal = 0, dead = 1, palmMute = 2 }

    private struct Note {
        let start: Double
        let end: Double
        let channel: UInt32
        let key: UInt32 // For .dead only: string number, not a pitch.
        let velocity: UInt32
        let kind: Articulation
    }

    // Shared by the single-track MIDI supplement and full multi-track selections.
    private func decode(_ rows: [[Double]], end: Double) throws -> [Note] {
        guard rows.count <= 200000 else { throw PlayerError.invalidInput }
        // A malformed or out-of-range event in a third-party part must not
        // prevent the rest of that part from replacing the previous one.
        return rows.compactMap { row in
            guard (row.count == 4 || row.count == 5), row.allSatisfy(\.isFinite),
                  row[0] >= 0, row[0] < end, row[1] > 0,
                  let key = UInt32(exactly: row[2]), key <= 127,
                  let velocity = UInt32(exactly: row[3]), (1...127).contains(velocity),
                  let code = Int(exactly: row.count == 5 ? row[4] : 0),
                  let kind = Articulation(rawValue: code),
                  kind != .dead || (1...12).contains(key) else { return nil }
            return Note(start: row[0], end: min(end, row[0] + row[1]), channel: 0,
                        key: key, velocity: velocity, kind: kind)
        }
    }

    private let engine = AVAudioEngine()
    private let recordings: Recordings
    private(set) var mix = PracticeMix()
    private(set) var mediaStart = 0.0
    var firstBeat: Double { mix.firstBeat ?? mediaStart }
    func available(_ voice: Voice) -> Bool { voice == .synth || recordings.contains(voice) }
    private let instrument = AVAudioUnitSampler()
    private let scratch = AVAudioUnitSampler()
    private let palm = AVAudioUnitSampler()
    private let scratchURL: URL?
    private var scratchLoaded = false, palmLoaded = false
    private let guitarBus = AVAudioMixerNode()
    private let equalizer = AVAudioUnitEQ(numberOfBands: 1)
    private let room = AVAudioUnitReverb()
    private let synthBus = AVAudioMixerNode()
    private let clickInstrument = AVAudioUnitSampler()
    var defaultTone = GuitarTone()
    var tone: GuitarTone { mix.tone ?? defaultTone }
    // The source sequencer has no audio engine; it only provides the MIDI tempo map.
    private var source: AVAudioSequencer?
    private var sequence: AVAudioSequencer?
    private var notes: [Note] = []
    private var clicks: [(beat: Double, accent: Bool)] = []
    private var endBeat = 0.0
    private var loop: Range<Double>?
    private var rate: Float = 1
    private var clickVolume: Float = 0
    private var timer: Timer?
    private var loadedProgram: Int?
    private var clickLoaded = false
    private var preroll: DispatchWorkItem?
    var onError: ((Error) -> Void)?

    init(scratchURL: URL? = Bundle.main.url(forResource: "Scratch", withExtension: "wav")) {
        self.scratchURL = scratchURL
        recordings = Recordings(engine: engine)
        engine.attach(guitarBus)
        for sampler in [instrument, scratch, palm] {
            engine.attach(sampler)
            engine.connect(sampler, to: guitarBus, format: nil)
        }
        engine.attach(equalizer)
        engine.attach(room)
        engine.attach(synthBus)
        engine.attach(clickInstrument)
        engine.connect(guitarBus, to: equalizer, format: nil)
        engine.connect(equalizer, to: room, format: nil)
        engine.connect(room, to: synthBus, format: nil)
        engine.connect(synthBus, to: engine.mainMixerNode, format: nil)
        engine.connect(clickInstrument, to: engine.mainMixerNode, format: nil)
        clickInstrument.volume = 0
        let shelf = equalizer.bands[0]
        shelf.filterType = .highShelf
        shelf.frequency = 1800
        shelf.bypass = false
        room.loadFactoryPreset(.mediumRoom)
        applyEffects()
    }

    private func loadProgram(_ program: Int, into sampler: AVAudioUnitSampler) throws {
        let system = URL(fileURLWithPath: "/System/Library/Components/CoreAudio.component/Contents/Resources/gs_instruments.dls")
        let bundled = Bundle.main.url(forResource: "sonivox", withExtension: "sf2")
        for bank in [bundled, system].compactMap({ $0 }) where FileManager.default.fileExists(atPath: bank.path) {
            do {
                try sampler.loadSoundBankInstrument(at: bank, program: UInt8(program),
                    bankMSB: UInt8(kAUSampler_DefaultMelodicBankMSB), bankLSB: UInt8(kAUSampler_DefaultBankLSB))
                return
            } catch { continue }
        }
        throw PlayerError.noSoundBank
    }

    private func selectProgram(_ program: Int) throws {
        guard loadedProgram != program else { return }
        try loadProgram(program, into: instrument)
        loadedProgram = program
    }

    private func applyEffects() {
        equalizer.bands[0].gain = Float(tone.brightness)
        room.wetDryMix = Float(tone.reverb)
        room.bypass = tone.reverb == 0
    }

    func setTone(_ custom: GuitarTone?) throws {
        let selected = custom ?? defaultTone
        guard selected.isValid else { throw PlayerError.invalidInput }
        // A tone change must not restart the sequencer, the recorded stems or the click.
        try selectProgram(selected.program)
        mix.tone = custom
        applyEffects()
    }

    private func prepareSound() throws {
        try selectProgram(tone.program)
        if !scratchLoaded && notes.contains(where: { $0.kind == .dead }) {
            guard let scratchURL else { throw PlayerError.noSoundBank }
            try scratch.loadAudioFiles(at: [scratchURL])
            scratchLoaded = true
        }
        if !palmLoaded && notes.contains(where: { $0.kind == .palmMute }) {
            try loadProgram(28, into: palm)
            palmLoaded = true
        }
        if !clickLoaded {
            try loadProgram(115, into: clickInstrument)
            clickLoaded = true
        }
        #if SMOKE
        engine.mainMixerNode.outputVolume = 0
        #endif
        if !engine.isRunning { try engine.start() }
    }

    func load(data: Data, clicks: [(beat: Double, accent: Bool)], end: Double,
              mediaStart: Double = 0, settings: PracticeMix = PracticeMix(), muted: [[Double]] = []) throws {
        guard mediaStart.isFinite, end.isFinite, end > 0, clicks.allSatisfy({ $0.beat.isFinite && $0.beat >= 0 && $0.beat < end }) else {
            throw PlayerError.invalidInput
        }
        let map = AVAudioSequencer()
        try map.load(from: data, options: [])
        var extracted = try decode(muted, end: end)
        for track in map.tracks {
            track.enumerateEvents(in: AVBeatRange(start: 0, length: end)) { event, timestamp, _ in
                guard let note = event as? AVMIDINoteEvent, note.velocity > 0, note.duration > 0 else { return }
                let start = timestamp.pointee
                extracted.append(Note(start: start, end: min(end, start + note.duration),
                                      channel: note.channel, key: note.key, velocity: note.velocity, kind: .normal))
            }
        }
        stop()
        source = map
        notes = extracted
        self.clicks = clicks
        endBeat = end
        self.mediaStart = mediaStart
        mix = settings
        if !tone.isValid { mix.tone = nil }
        applyEffects()
        for voice in [Voice.backing, .original] {
            // A stale or unreadable link must not disable the score or the other stem.
            if let url = try? mix[voice].resolve(), let file = try? Recordings.open(url) {
                recordings.replace(voice, with: file, engine: engine)
            }
        }
        applyLevels()
        rebuild(at: 0)
    }

    // Multi-part scores send just the displayed part, in unfolded quarter notes.
    // Keep the original MIDI tempo map for the recording and metronome.
    func selectPart(_ rows: [[Double]]) throws {
        guard source != nil else { throw PlayerError.invalidInput }
        let selected = try decode(rows, end: endBeat)
        let resume = playing, position = beat
        pause()
        notes = selected
        rebuild(at: position)
        if resume { try play() }
    }

    private func applyLevels() {
        // Post-effect fader: muting silences the reverb tail as well as dry notes.
        synthBus.outputVolume = playing ? mix[.synth].gain : 0
        recordings.mix(mix)
    }

    func setLevel(_ voice: Voice, enabled: Bool? = nil, volume: Double? = nil) {
        if let enabled { mix[voice].enabled = enabled }
        if let volume, volume.isFinite { mix[voice].volume = min(1, max(0, volume)) }
        // Keep the muted track running. Unmuting never seeks or restarts the score.
        applyLevels()
    }

    func link(_ voice: Voice, url: URL?) throws {
        guard voice != .synth, source != nil else { throw PlayerError.invalidInput }
        // Validate both the decoder and bookmark before replacing a working track.
        let file = try url.map(Recordings.open)
        var channel = mix[voice]
        if let url { try channel.link(url); channel.enabled = true }
        else { channel.bookmark = nil; channel.file = nil }
        let resume = playing
        pause()
        // Detaching a stem from a paused graph can replay buffered audio even
        // when both recordings are muted. Reinitialize before changing nodes.
        stopEngine()
        recordings.replace(voice, with: file, engine: engine)
        mix[voice] = channel
        applyLevels()
        if resume { try play() }
    }

    func setFirstBeat(_ seconds: Double?) throws {
        if let seconds, !seconds.isFinite || abs(seconds) > 86400 { throw PlayerError.invalidInput }
        let resume = playing && !recordings.isEmpty
        if resume { pause() }
        mix.firstBeat = seconds
        if resume { try play() }
    }

    private func seconds(_ beat: Double) -> Double { source?.seconds(forBeats: beat) ?? 0 }
    private func beats(_ seconds: Double) -> Double { source?.beats(forSeconds: seconds) ?? 0 }

    /// The playback sequence has a constant 60 BPM, so one of its beats is one
    /// second in the original tempo map. Its rate scales the entire performance.
    private func rebuild(at position: Double) {
        sequence?.stop()
        silence()
        // Only one sequencer associated with an engine may exist at a time.
        sequence = nil
        let player = AVAudioSequencer(audioEngine: engine)
        sequence = player
        player.tempoTrack.addEvent(AVExtendedTempoEvent(tempo: 60), at: 0)
        let music = player.createAndAppendTrack()
        music.destinationAudioUnit = instrument
        let metronome = player.createAndAppendTrack()
        metronome.destinationAudioUnit = clickInstrument
        let scratches = player.createAndAppendTrack()
        scratches.destinationAudioUnit = scratch
        let damped = player.createAndAppendTrack()
        damped.destinationAudioUnit = palm
        let lower = loop?.lowerBound ?? 0
        let upper = loop?.upperBound ?? endBeat
        let release = seconds(upper) - (loop == nil ? 0 : 0.0001)
        var strokes: [Double: Note] = [:]
        for note in notes {
            // Only a ringing pitched note can sustain into a loop from before its start.
            guard note.start < upper, note.end > lower, note.kind == .normal || note.start >= lower else { continue }
            if note.kind == .dead {
                // Multiple simultaneous X's are one rake, not six phase-aligned samples.
                if note.velocity > (strokes[note.start]?.velocity ?? 0) { strokes[note.start] = note }
                continue
            }
            let at = seconds(max(lower, note.start))
            var duration = min(release, seconds(note.end)) - at
            if note.kind == .palmMute { duration = min(0.105, duration * 0.62) }
            guard duration > 0 else { continue }
            let track = note.kind == .palmMute ? damped : music
            track.addEvent(AVMIDINoteEvent(channel: note.channel, key: note.key,
                                           velocity: note.velocity, duration: duration), at: at)
        }
        for (i, beat) in strokes.keys.sorted().enumerated() {
            let stroke = strokes[beat]!
            let at = seconds(beat), duration = min(0.15, release - at)
            guard duration > 0 else { continue }
            // The sampler holds one non-looping noise sample. Small speed changes
            // distinguish bass/treble strings and successive pick attacks.
            let key = 66 - 2 * min(6, Int(stroke.key)) + [0, 2, -1, 1][i % 4]
            scratches.addEvent(AVMIDINoteEvent(channel: 0, key: UInt32(key),
                                               velocity: stroke.velocity, duration: duration), at: at)
        }
        for click in clicks where click.beat >= lower && click.beat < upper {
            let at = seconds(click.beat)
            let duration = min(0.04, max(0.001, seconds(upper) - at))
            metronome.addEvent(AVMIDINoteEvent(channel: 0, key: click.accent ? 84 : 76,
                                               velocity: click.accent ? 125 : 85, duration: duration), at: at)
        }
        let length = seconds(endBeat)
        for track in player.tracks {
            track.lengthInBeats = length
            if let loop {
                let start = seconds(loop.lowerBound)
                track.loopRange = AVBeatRange(start: start, length: seconds(loop.upperBound) - start)
                track.numberOfLoops = -1
                track.isLoopingEnabled = true
            }
        }
        player.rate = rate
        player.currentPositionInBeats = seconds(position)
    }

    func play() throws {
        guard source != nil, let sequence else { throw PlayerError.noScore }
        if playing { return }
        try prepareSound()
        synthBus.outputVolume = mix[.synth].gain
        if loop == nil && beat >= endBeat { sequence.currentPositionInBeats = 0 }
        if recordings.isEmpty {
            try sequence.start()
            startTimer()
            return
        }
        let position = seconds(beat)
        sequence.currentPositionInBeats = position
        let range = seconds(loop?.lowerBound ?? 0)..<seconds(loop?.upperBound ?? endBeat)
        recordings.prepare(position: position, region: range, repeating: loop != nil, offset: firstBeat, rate: rate)
        sequence.prepareToPlay()
        let deadline = recordings.start(engine: engine)
        let start = DispatchWorkItem { [weak self] in
            guard let self, let sequence = self.sequence else { return }
            self.preroll = nil
            // A busy main thread (e.g. importing a PDF) must not permanently
            // leave the score behind the already running audio device.
            let late = (Double(DispatchTime.now().uptimeNanoseconds) - Double(deadline.uptimeNanoseconds)) / 1e9
            if late > 0.015 {
                var at = position + late * Double(self.rate)
                if at >= range.upperBound {
                    guard self.loop != nil else {
                        self.pause(); sequence.currentPositionInBeats = range.upperBound
                        return
                    }
                    let length = range.upperBound - range.lowerBound
                    at = range.lowerBound + (at - range.lowerBound).truncatingRemainder(dividingBy: length)
                }
                sequence.currentPositionInBeats = at
            }
            do {
                try sequence.start()
                self.startTimer()
            } catch { self.pause(); self.onError?(error) }
        }
        preroll = start
        DispatchQueue.main.asyncAfter(deadline: deadline, execute: start)
    }

    func pause() {
        preroll?.cancel(); preroll = nil
        timer?.invalidate(); timer = nil
        let position = beat
        sequence?.stop()
        recordings.stop()
        if loop != nil { sequence?.currentPositionInBeats = seconds(position) }
        silence()
    }

    func seek(_ beat: Double) {
        guard beat.isFinite, source != nil else { return }
        let wasPlaying = playing
        pause()
        var target = min(max(0, beat), endBeat)
        if let loop, !loop.contains(target) { target = loop.lowerBound }
        sequence?.currentPositionInBeats = seconds(target)
        if wasPlaying { resumePlayback() }
    }

    func setRate(_ rate: Double) {
        guard (0.25...2).contains(rate), self.rate != Float(rate) else { return }
        let resume = playing && !recordings.isEmpty
        if resume { pause() }
        self.rate = Float(rate)
        sequence?.rate = self.rate
        if resume { resumePlayback() }
    }

    private func resumePlayback() {
        do { try play() } catch { onError?(error) }
    }

    func setLoop(_ range: Range<Double>?) {
        if let range {
            guard range.lowerBound.isFinite, range.upperBound.isFinite,
                  range.lowerBound >= 0, range.lowerBound < range.upperBound,
                  range.upperBound <= endBeat, seconds(range.upperBound) > seconds(range.lowerBound) else { return }
        }
        guard source != nil else { return }
        let wasPlaying = playing
        let oldBeat = beat
        pause()
        loop = range
        let position = range?.lowerBound ?? oldBeat
        rebuild(at: position)
        if wasPlaying { resumePlayback() }
    }

    func setClick(_ volume: Double) {
        guard volume.isFinite else { return }
        clickVolume = Float(min(1, max(0, volume)))
        clickInstrument.volume = clickVolume
    }

    func manual(bpm: Double, beats: Int) throws {
        guard bpm.isFinite, bpm > 0, bpm <= 1000, beats > 0, beats <= 64 else { throw PlayerError.invalidInput }
        stop()
        let map = AVAudioSequencer()
        map.tempoTrack.addEvent(AVExtendedTempoEvent(tempo: bpm), at: 0)
        source = map
        endBeat = Double(beats)
        clicks = (0..<beats).map { (Double($0), $0 == 0) }
        notes = []
        rate = 1
        if clickVolume == 0 { setClick(0.7) }
        loop = 0..<endBeat
        rebuild(at: 0)
        try play()
    }

    func stop() {
        pause()
        sequence = nil
        source = nil
        notes = []
        clicks = []
        loop = nil
        endBeat = 0
        stopEngine()
        recordings.clear(engine: engine)
        mix = PracticeMix()
        mediaStart = 0
    }

    private func stopEngine() {
        engine.stop()
        // Core Audio can restore its default sine preset when the engine is
        // uninitialized. Never reuse a previous score's sampler load flags.
        loadedProgram = nil
        scratchLoaded = false
        palmLoaded = false
        clickLoaded = false
    }

    var beat: Double {
        guard let sequence, source != nil else { return 0 }
        var position = max(0, sequence.currentPositionInBeats)
        if let loop {
            let start = seconds(loop.lowerBound)
            let length = seconds(loop.upperBound) - start
            if position >= start + length { position = start + (position - start).truncatingRemainder(dividingBy: length) }
            return min(loop.upperBound.nextDown, max(loop.lowerBound, beats(position)))
        }
        return min(max(0, beats(position)), endBeat)
    }
    var playing: Bool { preroll != nil || sequence?.isPlaying == true }

    private func silence() {
        // A sampler's release can still feed the reverb after all-notes-off.
        synthBus.outputVolume = 0
        // Controllers queued while stopped can kill the next score's first attack.
        guard engine.isRunning else { return }
        if !room.bypass { room.reset() }
        for sampler in [instrument, scratch, palm, clickInstrument] {
            // Only imported MIDI uses channels other than zero.
            let last: UInt8 = sampler === instrument ? 15 : 0
            for channel in 0...last {
                sampler.sendController(64, withValue: 0, onChannel: channel)
                sampler.sendController(120, withValue: 0, onChannel: channel)
                sampler.sendController(123, withValue: 0, onChannel: channel)
            }
        }
    }

    private func startTimer() {
        timer?.invalidate()
        let timer = Timer(timeInterval: 0.01, repeats: true) { [weak self] _ in
            guard let self, self.playing else { return }
            if self.loop != nil { self.recordings.refill(); return }
            guard self.beat >= self.endBeat else { return }
            self.pause()
            self.sequence?.currentPositionInBeats = self.seconds(self.endBeat)
        }
        RunLoop.main.add(timer, forMode: .common)
        self.timer = timer
    }
}
