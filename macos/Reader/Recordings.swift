import AVFoundation

/// Streams both recordings through one time stretcher, so the stems stay in phase.
/// All positions here are seconds on the sequencer's unscaled performance timeline.
final class Recordings {
    private final class Stem {
        let node = AVAudioPlayerNode()
        let file: AVAudioFile
        var next: Double = 0
        init(_ file: AVAudioFile) { self.file = file }
    }

    private let busRate = 44100.0
    private let mixer = AVAudioMixerNode()
    private let stretch = AVAudioUnitTimePitch()
    private var stems: [Voice: Stem] = [:]
    private var origin = 0.0
    private var region = 0.0..<0.0
    private var repeating = false
    private var offset = 0.0
    var isEmpty: Bool { stems.isEmpty }
    func contains(_ voice: Voice) -> Bool { stems[voice] != nil }

    init(engine: AVAudioEngine) {
        engine.attach(mixer)
        engine.attach(stretch)
        let stereo = AVAudioFormat(standardFormatWithSampleRate: busRate, channels: 2)!
        engine.connect(mixer, to: stretch, format: stereo)
        engine.connect(stretch, to: engine.mainMixerNode, format: stereo)
        stretch.bypass = true
    }

    static func open(_ url: URL) throws -> AVAudioFile {
        guard url.isFileURL, try url.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true else {
            throw PracticePlayer.PlayerError.invalidInput
        }
        let file = try AVAudioFile(forReading: url)
        let format = file.processingFormat
        guard (1...2).contains(format.channelCount), (8000...192000).contains(format.sampleRate),
              file.length > 0, file.length <= Int64(UInt32.max),
              let probe = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 512) else {
            throw PracticePlayer.PlayerError.invalidInput
        }
        try file.read(into: probe)
        guard probe.frameLength > 0 else { throw PracticePlayer.PlayerError.invalidInput }
        file.framePosition = 0
        return file
    }

    func replace(_ voice: Voice, with file: AVAudioFile?, engine: AVAudioEngine) {
        if let old = stems.removeValue(forKey: voice) { engine.detach(old.node) }
        guard let file else { return }
        let stem = Stem(file)
        stems[voice] = stem
        engine.attach(stem.node)
        // scheduleSegment converts file frames to the common device-independent bus.
        let format = AVAudioFormat(standardFormatWithSampleRate: busRate, channels: file.processingFormat.channelCount)!
        engine.connect(stem.node, to: mixer, format: format)
    }

    func mix(_ settings: PracticeMix) {
        for (voice, stem) in stems { stem.node.volume = settings[voice].gain }
    }

    func prepare(position: Double, region: Range<Double>, repeating: Bool, offset: Double, rate: Float) {
        guard !isEmpty else { return }
        mixer.outputVolume = 1
        stretch.bypass = rate == 1
        stretch.rate = rate
        self.origin = position
        self.region = region
        self.repeating = repeating
        self.offset = offset
        for stem in stems.values {
            stem.next = 0
            enqueue(stem, elapsed: 0)
        }
    }

    /// Player nodes are upstream of the stretcher. Their start time advances
    /// in source seconds, while the sequencer downstream starts in real time.
    /// Preroll the file decoders and DSP without trimming the opening transient.
    func start(engine: AVAudioEngine) -> DispatchTime {
        let lead = 0.100
        // The time-pitch unit requests variable-sized input blocks. Converting a
        // host timestamp separately for each player can put them a block apart.
        // Take one shared sample anchor instead (including after seeks/rate changes).
        let anchor = stems.values.first?.node.lastRenderTime?.sampleTime ?? 0
        let now = DispatchTime.now()
        let start = anchor + Int64((lead * busRate * Double(stretch.rate)).rounded())
        let when = AVAudioTime(sampleTime: start, atRate: busRate)
        for stem in stems.values { stem.node.play(at: when) }
        // The audio graph consumes the sequencer's first events on its next
        // render quantum, not at the instant start() returns.
        var frames: UInt32 = 0
        var size = UInt32(MemoryLayout.size(ofValue: frames))
        if let unit = engine.outputNode.audioUnit {
            AudioUnitGetProperty(unit, kAudioDevicePropertyBufferFrameSize, kAudioUnitScope_Global, 0, &frames, &size)
        }
        let quantum = Double(frames) / max(1, engine.outputNode.outputFormat(forBus: 0).sampleRate)
        // At 0.25× the unit reports 10,240 frames, but transient probes on
        // the 44.1 kHz bus place the audible onset around 8,192 frames.
        let onset = min(stretch.latency, 8192 / busRate)
        return now + max(0, lead + onset - quantum)
    }

    func stop() {
        guard !isEmpty else { return }
        // Close the common bus first: stopping one player can take a render
        // block, during which the other stem would still be audible on its own.
        mixer.outputVolume = 0
        for stem in stems.values { stem.node.stop() }
        stretch.reset()
    }

    func clear(engine: AVAudioEngine) {
        for stem in stems.values { engine.detach(stem.node) }
        stems.removeAll()
    }

    // The timer only replenishes the queue. The audio device, not the timer,
    // executes each wrap at its absolute sample time, including silent gaps.
    func refill() {
        guard repeating else { return }
        for stem in stems.values {
            guard let now = stem.node.lastRenderTime, let t = stem.node.playerTime(forNodeTime: now) else { continue }
            enqueue(stem, elapsed: Double(t.sampleTime) / t.sampleRate)
        }
    }

    private func enqueue(_ stem: Stem, elapsed: Double) {
        let file = stem.file, hz = file.processingFormat.sampleRate
        let duration = Double(file.length) / hz
        for _ in 0..<64 {
            guard stem.next <= elapsed + 1 else { break }
            let start = stem.next == 0 ? origin : region.lowerBound
            let from = start + offset
            let to = min(region.upperBound + offset, duration)
            if from < duration && to > max(from, 0) {
                let first = Int64((max(0, from) * hz).rounded())
                let last = Int64((to * hz).rounded())
                // A negative first beat inserts silence. Likewise a short recording
                // ends in silence, without pulling the next iteration forward.
                let at = Int64(((stem.next + max(0, -from)) * busRate).rounded())
                if last > first {
                    stem.node.scheduleSegment(file, startingFrame: first, frameCount: UInt32(last - first),
                                              at: AVAudioTime(sampleTime: at, atRate: busRate))
                }
            }
            guard repeating else { break }
            stem.next += region.upperBound - start
        }
    }
}
