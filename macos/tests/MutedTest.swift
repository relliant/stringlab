import AVFoundation
import Foundation

// Pass the generated Scratch.wav as the first argument. No speaker output.
@main
struct MutedTest {
    static func main() throws {
        let url = URL(fileURLWithPath: CommandLine.arguments[1])
        let player = PracticePlayer(scratchURL: url)
        func field<T>(_ name: String, _ type: T.Type) -> T {
            Mirror(reflecting: player).children.first { $0.label == name }!.value as! T
        }
        let engine = field("engine", AVAudioEngine.self)
        engine.mainMixerNode.outputVolume = 0
        let bus = field("synthBus", AVAudioMixerNode.self)
        let monitor = AVAudioMixerNode()
        engine.attach(monitor)
        engine.disconnectNodeOutput(bus)
        engine.connect(bus, to: monitor, format: nil)
        engine.connect(monitor, to: engine.mainMixerNode, format: nil)
        let lock = NSLock()
        var pcm: [Float] = []
        monitor.installTap(onBus: 0, bufferSize: 512, format: nil) { buffer, _ in
            guard let channel = buffer.floatChannelData?[0] else { return }
            lock.lock(); defer { lock.unlock() }
            pcm.append(contentsOf: UnsafeBufferPointer(start: channel, count: Int(buffer.frameLength)))
        }
        defer { monitor.removeTap(onBus: 0) }
        func wait(_ seconds: Double) { RunLoop.current.run(until: Date(timeIntervalSinceNow: seconds)) }
        func capture() -> [Float] {
            lock.lock(); defer { lock.unlock() }
            let samples = pcm; pcm = []; return samples
        }
        func peak(_ samples: [Float]) -> Float { samples.map { abs($0) }.max() ?? 0 }
        func events(_ index: Int) -> [(at: Double, note: AVMIDINoteEvent)] {
            let track = field("sequence", AVAudioSequencer?.self)!.tracks[index]
            var result: [(Double, AVMIDINoteEvent)] = []
            track.enumerateEvents(in: AVBeatRange(start: 0, length: 4)) { event, at, _ in
                if let note = event as? AVMIDINoteEvent { result.append((at.pointee, note)) }
            }
            return result
        }
        // One real open G at beat 0.5, tempo 120. The supplement adds one
        // isolated X, one pitched B2 palm mute and a simultaneous two-string rake.
        let midi: [UInt8] = [
            0x4d,0x54,0x68,0x64, 0,0,0,6, 0,0, 0,1, 0,96,
            0x4d,0x54,0x72,0x6b, 0,0,0,19,
            0,0xff,0x51,3, 0x07,0xa1,0x20, 48,0x90,55,85, 48,0x80,55,0, 0,0xff,0x2f,0
        ]
        try player.load(data: Data(midi), clicks: [], end: 5, muted: [
            [1.5, 1, 3, 64, 1], [2.5, 1, 47, 85, 2], [3.5, 0.5, 4, 65, 1], [3.5, 0.5, 3, 85, 1]
        ])
        let x = events(2), pm = events(3)
        precondition(events(0).map { $0.note.key } == [55])
        precondition(x.count == 2 && x[0].at == 0.75 && x[0].note.key == 60 && x[1].note.velocity == 85)
        precondition(pm.count == 1 && pm[0].at == 1.25 && pm[0].note.key == 47 && pm[0].note.duration <= 0.106)
        try player.play(); wait(2.35); player.pause(); wait(0.15)
        let samples = capture(), hz = monitor.outputFormat(forBus: 0).sampleRate
        func slice(_ time: Double, _ length: Double) -> [Float] {
            Array(samples.dropFirst(Int(time * hz)).prefix(Int(length * hz)))
        }
        let levels = [0.25, 0.75, 1.25, 1.75].map { peak(slice($0 - 0.05, 0.25)) }
        print("open, X, PM, rake peaks", levels, "sample rate", hz, "frames", samples.count)
        precondition(levels.allSatisfy { $0 > 0.002 && $0 < 1 })
        precondition(peak(slice(0.95, 0.15)) < levels[1] * 0.03, "X rang like a pitched note")
        if CommandLine.arguments.count > 2 {
            let output = URL(fileURLWithPath: CommandLine.arguments[2])
            let format = AVAudioFormat(standardFormatWithSampleRate: hz, channels: 1)!
            let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(samples.count))!
            buffer.frameLength = buffer.frameCapacity
            buffer.floatChannelData![0].update(from: samples, count: samples.count)
            try AVAudioFile(forWriting: output, settings: format.settings).write(from: buffer)
        }
        // No attacks from before the loop, even if their written lengths cross its start.
        player.setLoop(2..<3.5)
        precondition(events(2).isEmpty && events(3).count == 1)
        player.setLoop(1..<2)
        try player.selectPart([[0.9, 1, 3, 90, 1], [0.95, 1, 47, 80, 2], [1, 0.25, 3, 85, 1],
                               [1, 0.25, 55, 85, 0], [1, 0.25, 55, 85, 2], [1.95, 0.25, 6, 95, 1]])
        precondition(events(2).count == 2 && events(3).count == 1 && events(0).count == 1)
        precondition(events(2).last!.at + events(2).last!.note.duration < 1)
        for track in field("sequence", AVAudioSequencer?.self)!.tracks {
            precondition(track.isLoopingEnabled && track.loopRange.start == 0.5 && track.loopRange.length == 0.5)
        }
        // Alternate special-only parts. Check the post-effects fader, not just sampler state.
        player.setRate(2)
        try player.play()
        for row: [Double] in [[1, 0.25, 6, 90, 1], [1, 0.25, 47, 90, 2]] {
            try player.selectPart([row]); try player.setTone(GuitarTone(program: 27, brightness: 3, reverb: 12))
            player.setLevel(.synth, enabled: false); wait(0.25); _ = capture(); wait(0.45)
            let muted = peak(capture())
            player.setLevel(.synth, enabled: true, volume: 0.6); wait(0.6)
            let restored = peak(capture())
            print("kind=\(row[4]) muted=\(muted) restored=\(restored)")
            precondition(muted < 0.00001 && restored > 0.001 && player.playing)
        }
        player.pause(); wait(0.3); _ = capture(); wait(0.25)
        precondition(peak(capture()) < 0.0001)
        player.stop()
        // Switching scores tears down the audio engine. A cached flag must not
        // let the default sine wave replace the WAV on the next score.
        player.setRate(1)
        try player.load(data: Data(midi), clicks: [], end: 5, muted: [[1.5, 1, 3, 64, 1]])
        _ = capture()
        try player.play(); wait(1.25); player.pause(); wait(0.15)
        let next = capture()
        let onset = peak(Array(next.dropFirst(Int(hz * 0.7)).prefix(Int(hz * 0.14))))
        let tail = peak(Array(next.dropFirst(Int(hz * 0.86)).prefix(Int(hz * 0.05))))
        print("reloaded X", onset, "tail", tail)
        precondition(onset > 0.002 && tail < onset * 0.05)
        player.stop()
        try player.load(data: Data(midi), clicks: [], end: 5)
        try player.selectPart([[0, 0.25, 3, 85, 1], [-1, 1, 43, 85], [0, 1, 55, 85, 1], [0, 1, 3, 85, 9]])
        precondition(events(0).isEmpty && events(2).count == 1 && events(3).isEmpty)
        player.seek(0); _ = capture()
        try player.play(); wait(0.3); player.pause(); wait(0.15)
        precondition(peak(capture()) > 0.002, "lost X at beat zero")
        player.stop()
        print("MUTED PASS")
    }
}
