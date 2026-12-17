// Build a dry, unpitched pick stroke once, offline. No performance recordings needed.
import AVFoundation
import Foundation

let rate = 44100.0
let format = AVAudioFormat(standardFormatWithSampleRate: rate, channels: 1)!
let frames = AVAudioFrameCount(rate * 0.090)
let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: frames)!
buffer.frameLength = frames
let samples = buffer.floatChannelData![0]
var seed: UInt32 = 91517
func noise() -> Double {
    seed = seed &* 1664525 &+ 1013904223
    return Double(seed) / 2147483648 - 1
}

// Several inharmonic, heavily damped resonances excited by the pick, not a
// sine at the string's tuning. The high metallic edge dies before the body.
struct Resonator {
    let a, b, gain: Double
    var last = 0.0, prior = 0.0
    init(_ hz: Double, decay: Double) {
        let r = exp(-1 / (rate * decay)), w = 2 * Double.pi * hz / rate
        a = 2 * r * cos(w); b = -r * r; gain = sqrt(1 - r * r) * sin(w)
    }
    mutating func tick(_ input: Double) -> Double {
        let y = gain * input + a * last + b * prior
        prior = last; last = y
        return y
    }
}
var body = Resonator(312, decay: 0.0035), wire = Resonator(1240, decay: 0.0014)
var pick = Resonator(1980, decay: 0.0009), scrape = Resonator(2680, decay: 0.00065)
var edge = Resonator(3790, decay: 0.0004)
var cabinet = 0.0, outputSample = 0.0
for i in 0..<Int(frames) {
    let t = Double(i) / rate
    // Stagger the pick contacts so the stroke has a short, audible friction tail.
    var attack = exp(-t / 0.009)
    if t >= 0.004 { attack += 0.76 * exp(-(t - 0.004) / 0.009) }
    if t >= 0.012 { attack += 0.6 * exp(-(t - 0.012) / 0.012) }
    if t >= 0.023 { attack += 0.41 * exp(-(t - 0.023) / 0.014) }
    let drive = noise() * attack
    let low = 0.46 * body.tick(drive) + 0.86 * wire.tick(drive)
    let high = pick.tick(drive) + 1.12 * scrape.tick(drive) + 0.86 * edge.tick(drive)
    // Roll off the fizz above the passband of a guitar speaker after soft clipping.
    let clipped = tanh(1.75 * (low + high * exp(-t / 0.039)))
    cabinet += 0.49 * (clipped - cabinet)
    outputSample += 0.49 * (cabinet - outputSample)
    let fade = min(1, t / 0.00025, (0.09 - t) / 0.012)
    samples[i] = Float(0.96 * fade * outputSample)
}
let settings: [String:Any] = [AVFormatIDKey:kAudioFormatLinearPCM, AVSampleRateKey:rate,
    AVNumberOfChannelsKey:1, AVLinearPCMBitDepthKey:16, AVLinearPCMIsFloatKey:false]
let output = URL(fileURLWithPath: CommandLine.arguments[1])
try AVAudioFile(forWriting: output, settings: settings).write(from: buffer)
