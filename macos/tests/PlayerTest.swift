import Foundation
import AVFoundation

@main
struct PlayerTest {
    static func main() throws {
        // 480 PPQN: 300 BPM, then 150 BPM at beat 0.1. A note at
        // beat 0.05 ends at 0.35, crossing the loop's 0.2 endpoint.
        let midi: [UInt8] = [
            0x4d,0x54,0x68,0x64, 0,0,0,6, 0,0, 0,1, 1,0xe0,
            0x4d,0x54,0x72,0x6b, 0,0,0,26,
            0,0xff,0x51,3, 0x03,0x0d,0x40,
            24,0x90,60,100,
            24,0xff,0x51,3, 0x06,0x1a,0x80,
            120,0x80,60,0,
            0,0xff,0x2f,0
        ]
        let player = PracticePlayer()
        func field<T>(_ name: String, _ type: T.Type) -> T {
            Mirror(reflecting: player).children.first { $0.label == name }!.value as! T
        }
        let engine = field("engine", AVAudioEngine.self)
        let synthBus = field("synthBus", AVAudioMixerNode.self)
        let click = field("clickInstrument", AVAudioUnitSampler.self)
        engine.mainMixerNode.outputVolume = 0
        let lock = NSLock()
        var peak: Float = 0
        var clickPeak: Float = 0
        // Capture after the sampler fader, without sending audio to the speakers.
        let monitor = AVAudioMixerNode()
        engine.attach(monitor)
        engine.disconnectNodeOutput(synthBus)
        engine.connect(synthBus, to: monitor, format: nil)
        engine.connect(monitor, to: engine.mainMixerNode, format: nil)
        monitor.installTap(onBus: 0, bufferSize: 256, format: nil) { buffer, _ in
            guard let channel = buffer.floatChannelData?[0] else { return }
            var value: Float = 0
            for i in 0..<Int(buffer.frameLength) { value = max(value, abs(channel[i])) }
            lock.lock(); peak = max(peak, value); lock.unlock()
        }
        click.installTap(onBus: 0, bufferSize: 256, format: nil) { buffer, _ in
            guard let channel = buffer.floatChannelData?[0] else { return }
            var value: Float = 0
            for i in 0..<Int(buffer.frameLength) { value = max(value, abs(channel[i])) }
            lock.lock(); clickPeak = max(clickPeak, value); lock.unlock()
        }
        for rate in [0.5, 0.75, 1.0] {
            try player.load(data: Data(midi), clicks: [(0, true), (0.1, false)], end: 1)
            player.setClick(0)
            player.setRate(rate)
            player.setLoop(0..<0.2)
            let sequence = field("sequence", AVAudioSequencer?.self)!
            var noteEnds: [Double] = []
            sequence.tracks[0].enumerateEvents(in: AVBeatRange(start: 0, length: 1)) { event, time, _ in
                if let note = event as? AVMIDINoteEvent { noteEnds.append(time.pointee + note.duration) }
            }
            guard noteEnds.count == 1, abs(noteEnds[0] - 0.0599) < 0.00001 else { fatalError("cross-boundary note not clipped: \(noteEnds)") }
            try player.play()
            let start = Date()
            var previous = 0.0
            var wraps = 0
            while wraps < 12 && Date().timeIntervalSince(start) < 5 {
                RunLoop.current.run(until: Date(timeIntervalSinceNow: 0.0005))
                let position = player.beat
                if position + 0.08 < previous { wraps += 1 }
                guard position >= 0 && position < 0.2 else { fatalError("display outside loop: \(position)") }
                previous = position
            }
            let elapsed = Date().timeIntervalSince(start)
            let expected = Double(wraps) * 0.06 / rate
            print("rate=\(rate) wraps=\(wraps) elapsed=\(elapsed) expected=\(expected)")
            guard wraps >= 10, abs(elapsed - expected) < expected * 0.12 else { fatalError("loop timing failed") }
            player.pause()
            guard !player.playing else { fatalError("pause failed") }
            player.seek(0.1)
            guard abs(player.beat - 0.1) < 0.001 else { fatalError("seek failed") }
            try player.play()
            guard player.playing else { fatalError("resume failed") }
            player.stop()
            guard !player.playing, player.beat == 0 else { fatalError("stop failed") }
        }
        try player.load(data: Data(midi), clicks: [(0.05, true)], end: 1)
        player.setRate(1)
        player.setLoop(0.05..<0.2)
        try player.play()
        var previous = player.beat
        var wraps = 0
        let deadline = Date(timeIntervalSinceNow: 3)
        while wraps < 10 && Date() < deadline {
            RunLoop.current.run(until: Date(timeIntervalSinceNow: 0.0005))
            let current = player.beat
            guard current >= 0.0499 && current < 0.2 else { fatalError("nonzero loop position: \(current)") }
            if previous - current > 0.07 { wraps += 1 }
            previous = current
        }
        print("nonzero-start wraps=\(wraps)")
        guard wraps == 10 else { fatalError("nonzero-start loop failed") }
        player.stop()
        lock.lock(); let musicPeak = peak; lock.unlock()
        print("music peak=\(musicPeak)")
        guard musicPeak > 0.00001 else { fatalError("no synthesized music") }
        try player.load(data: Data(midi), clicks: [], end: 1)
        player.setLoop(0..<0.2)
        player.setLevel(.synth, enabled:false)
        try player.play()
        RunLoop.current.run(until: Date(timeIntervalSinceNow:0.25))
        lock.lock(); peak = 0; lock.unlock()
        RunLoop.current.run(until: Date(timeIntervalSinceNow:0.35))
        lock.lock(); let muted = peak; lock.unlock()
        player.setLevel(.synth, enabled:true, volume:0.4)
        RunLoop.current.run(until: Date(timeIntervalSinceNow:0.35))
        lock.lock(); let restored = peak; lock.unlock()
        print("synth muted=\(muted) restored=\(restored)")
        guard muted < 0.00001, restored > 0.01, player.playing else { fatalError("synth fader") }
        let before = field("sequence", AVAudioSequencer?.self)!
        let eq = field("equalizer", AVAudioUnitEQ.self), room = field("room", AVAudioUnitReverb.self)
        for program in 24...31 {
            try player.setTone(GuitarTone(program: program, brightness: -3, reverb: 15))
            RunLoop.current.run(until:Date(timeIntervalSinceNow:0.15))
            lock.lock(); peak = 0; lock.unlock()
            RunLoop.current.run(until:Date(timeIntervalSinceNow:0.25))
            lock.lock(); let value = peak; lock.unlock()
            print("program=\(program) peak=\(value)")
            guard player.playing, field("sequence", AVAudioSequencer?.self) === before,
                  eq.bands[0].gain == -3, room.wetDryMix == 15, !room.bypass,
                  value > 0.001, player.tone.program == program, player.mix[.synth].volume == 0.4
                  else { fatalError("tone switch interrupted sequence or changed mix") }
        }
        for invalid in [GuitarTone(program:32), GuitarTone(brightness:13), GuitarTone(reverb:-1)] {
            do { try player.setTone(invalid); fatalError("invalid tone accepted") }
            catch PracticePlayer.PlayerError.invalidInput { }
        }
        guard player.tone.program == 31 else { fatalError("invalid tone persisted") }
        player.defaultTone = GuitarTone(program:25)
        try player.setTone(nil)
        guard player.mix.tone == nil, player.tone.program == 25, room.bypass, eq.bands[0].gain == 0 else { fatalError("default tone") }
        try player.selectPart([[0.05,0.3,65,82]])
        guard player.playing else { fatalError("switch part interrupted playback") }
        player.stop()
        player.setRate(0.5)
        player.setClick(0)
        try player.manual(bpm: 600, beats: 2)
        guard field("rate", Float.self) == 1 else { fatalError("manual rate was not reset") }
        RunLoop.current.run(until: Date(timeIntervalSinceNow: 0.5))
        lock.lock(); let metronomePeak = clickPeak; lock.unlock()
        print("manual click peak=\(metronomePeak), volume=\(click.volume), beat=\(player.beat)")
        guard player.playing, click.volume > 0, metronomePeak > 0.00001 else { fatalError("manual metronome failed") }
        player.stop()
        do { try player.play(); fatalError("stop did not clear source") } catch PracticePlayer.PlayerError.noScore { }
        monitor.removeTap(onBus: 0)
        click.removeTap(onBus: 0)
        print("PASS")
    }
}
