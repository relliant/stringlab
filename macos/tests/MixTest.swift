import AVFoundation

// Collect audio on the two paths before the muted output. Compare actual transients,
// not just seek properties, at a fixed interval across many loop boundaries.
private final class Probe {
    private let lock = NSLock()
    private var hits: [Double] = []
    private var peak: Float = 0
    init(_ node: AVAudioNode) {
        node.installTap(onBus: 0, bufferSize: 256, format: nil) { [weak self] buffer, time in
            guard let self, let samples = buffer.floatChannelData?[0] else { return }
            let t = AVAudioTime.seconds(forHostTime: time.hostTime)
            self.lock.lock(); defer { self.lock.unlock() }
            for i in 0..<Int(buffer.frameLength) {
                let value = abs(samples[i])
                self.peak = max(value, self.peak)
                guard value > 0.04 else { continue }
                let at = t + Double(i) / buffer.format.sampleRate
                if at - (self.hits.last ?? 0) > 0.09 { self.hits.append(at) }
            }
        }
    }
    func read() -> ([Double], Float) {
        lock.lock(); defer { lock.unlock() }
        defer { hits = []; peak = 0 }
        return (hits, peak)
    }
}

@main struct MixTest {
    static func main() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
        func pulses(_ hz: Double, _ name: String, sign: Float = 1) throws -> URL {
            let url = folder.appendingPathComponent(name + ".wav")
            let format = AVAudioFormat(standardFormatWithSampleRate: hz, channels: 1)!
            let buf = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: UInt32(hz))!
            buf.frameLength = buf.frameCapacity
            let samples = buf.floatChannelData![0]
            for i in 0..<Int(hz) {
                let t = Double(i) / hz
                samples[i] = (0.45..<0.46).contains(t) ? Float(sin(440 * 2 * .pi * t)) * 0.5 * sign : 0
            }
            let file = try AVAudioFile(forWriting: url, settings: format.settings)
            try file.write(from: buf)
            return url
        }
        let a = try pulses(44100, "伴奏"), b = try pulses(48000, "原声")
        let player = PracticePlayer()
        let engine = Mirror(reflecting: player).children.first { $0.label == "engine" }!.value as! AVAudioEngine
        let sampler = Mirror(reflecting: player).children.first { $0.label == "clickInstrument" }!.value as! AVAudioUnitSampler
        let pitch = engine.attachedNodes.compactMap { $0 as? AVAudioUnitTimePitch }.first!
        engine.mainMixerNode.outputVolume = 0
        let audio = Probe(pitch), clicks = Probe(sampler)
        func wait(_ seconds: Double) { RunLoop.current.run(until: Date(timeIntervalSinceNow: seconds)) }
        let midi: [UInt8] = [0x4d,0x54,0x68,0x64,0,0,0,6,0,0,0,1,1,0xe0,
                             0x4d,0x54,0x72,0x6b,0,0,0,13,0,0x90,60,100,0x83,0x60,0x80,60,0,0,0xff,0x2f,0]
        try player.load(data: Data(midi), clicks: [(0.7,true)], end: 5, mediaStart: 0.1)
        try player.link(.backing, url: a)
        try player.link(.original, url: b)
        player.setClick(0.5)
        player.setLevel(.synth, enabled: false)
        player.setLevel(.original, enabled: false)
        player.setLoop(0.5..<1.1) // 0.25 ... 0.55 s; click at 0.35, recording at 0.45
        for rate in [1.0, 0.75, 2.0, 0.5, 0.25] {
            player.setRate(rate)
            player.seek(0.5)
            try player.play()
            wait(0.3 * (rate >= 0.75 ? 11 : 4) / rate + 0.17)
            player.pause()
            wait(0.18)
            let (beats, _) = clicks.read(), (stems, peak) = audio.read()
            let offsets = zip(stems, beats).map { Int((($0 - $1) * 1000).rounded()) }
            print("rate", rate, "clicks", beats.count, "pulses", stems.count, "peak", peak, "offsets ms", offsets)
            let required = rate >= 0.75 ? 10 : 3
            guard offsets.count >= required, offsets.allSatisfy({ abs($0) < 55 }),
                  offsets.max()! - offsets.min()! < 24 else { fatalError("recording drift at \(rate)×: \(offsets)") }
        }
        // An inverted copy must cancel even when the stretcher pulls uneven
        // blocks and the second file was attached after the first was played.
        let inverted = try pulses(44100, "反相", sign: -1)
        try player.link(.original, url: inverted)
        for rate in [1.0, 0.75, 2.0, 0.5, 0.25] {
            player.setRate(rate); player.seek(0.5)
            try player.play(); wait(0.38 / rate + 0.35); player.pause(); wait(0.15)
            let residual = audio.read().1
            print("phase cancellation", rate, residual)
            guard residual < 0.0001 else { fatalError("stems out of phase") }
        }
        try player.link(.original, url: b)
        player.setRate(1)
        player.setLevel(.original, enabled: false)
        player.setLevel(.backing, enabled: false)
        try player.play(); wait(0.6)
        guard audio.read().1 < 0.001 else { fatalError("recordings not muted") }
        player.setLevel(.original, enabled: true); wait(0.6)
        let original = audio.read().1
        guard original > 0.1 else { fatalError("original not playing") }
        player.setLevel(.original, volume: 0.2); wait(0.25); _ = audio.read(); wait(0.5)
        let quiet = audio.read().1
        guard quiet > 0.01, quiet < original * 0.5 else { fatalError("track volume not applied") }
        player.setLoop(nil)
        player.seek(0.3)
        player.setRate(0.75)
        wait(0.65)
        guard audio.read().1 > 0.01, player.playing, (0.8...1.2).contains(player.beat) else { fatalError("seek/rate") }
        player.pause(); wait(0.25); _ = audio.read()
        player.setRate(1)
        try player.setFirstBeat(-0.2)
        player.seek(0); try player.play(); wait(0.65)
        guard audio.read().1 < 0.001 else { fatalError("negative offset failed to insert silence") }
        wait(0.45)
        guard audio.read().1 > 0.01 else { fatalError("delayed pulse missing") }
        player.seek(4.75); wait(0.55)
        guard !player.playing, abs(player.beat - 5) < 0.01 else { fatalError("natural end") }
        try player.play(); player.pause(); wait(0.3)
        guard !player.playing else { fatalError("cancelled preroll still started") }
        do { try player.link(.original, url: folder.appendingPathComponent("missing.flac")); fatalError("invalid replacement accepted") } catch {}
        guard player.available(.original), player.mix[.original].file == b.lastPathComponent else { fatalError("old file lost") }
        var broken = player.mix
        broken[.backing].bookmark = Data([1,2,3])
        try player.load(data: Data(midi), clicks: [], end: 5, settings: broken)
        guard player.available(.original), !player.available(.backing), player.mix[.backing].file != nil else { fatalError("missing file isolation") }
        player.stop()
        guard !player.playing, !player.available(.original), !player.available(.backing) else { fatalError("stem leak") }
        if CommandLine.arguments.count > 1 {
            let directory = URL(fileURLWithPath: CommandLine.arguments[1])
            try player.load(data: Data(contentsOf: directory.appendingPathComponent("Style-Lead.mid")), clicks: [], end: 180, mediaStart: 0.188291)
            for (voice, name) in [(Voice.backing, "backing"), (.original, "lead")] {
                try player.link(voice, url: directory.appendingPathComponent("Style-" + name + ".flac"))
                player.setLevel(.backing, enabled: voice == .backing)
                player.seek(70)
                try player.play(); wait(0.75); player.pause(); wait(0.2)
                let level = audio.read().1
                print("FLAC", name, level, player.beat)
                guard level > 0.005, player.beat > 70.3 else { fatalError("FLAC seek failed") }
            }
            player.stop()
        }
        pitch.removeTap(onBus: 0); sampler.removeTap(onBus: 0)
    }
}
