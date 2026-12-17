import Foundation

enum Voice: String, CaseIterable {
    case backing, original, synth
    var title: String {
        switch self {
        case .backing: return "原曲伴奏"
        case .original: return "吉他原声"
        case .synth: return "合成吉他"
        }
    }
}

struct Channel: Codable {
    var enabled = true
    var volume: Double = 0.8
    var file: String?
    var bookmark: Data?

    var gain: Float { enabled ? Float(min(1, max(0, volume))) : 0 }

    mutating func link(_ url: URL) throws {
        bookmark = try url.bookmarkData(options: .minimalBookmark, includingResourceValuesForKeys: nil, relativeTo: nil)
        file = url.lastPathComponent
    }

    func resolve() throws -> URL? {
        guard let bookmark else { return nil }
        var stale = false
        return try URL(resolvingBookmarkData: bookmark, options: [.withoutUI, .withoutMounting],
                       relativeTo: nil, bookmarkDataIsStale: &stale)
    }
}

struct GuitarTone: Codable, Equatable {
    var program = 24 // GM guitar presets, zero-based
    var brightness = 0 // high shelf, dB
    var reverb = 0 // wet signal, %

    var isValid: Bool {
        (24...31).contains(program) && (-12...12).contains(brightness) && (0...100).contains(reverb)
    }
    var info: [String:Int] { ["program":program, "brightness":brightness, "reverb":reverb] }
}

struct PracticeMix: Codable {
    var tone: GuitarTone? // nil on older books and when following the app default
    // Original-media seconds at score beat zero. nil follows the score's own beat map.
    var firstBeat: Double?
    private var channels: [String: Channel] = [:]
    subscript(_ voice: Voice) -> Channel {
        get { channels[voice.rawValue] ?? Channel(volume: voice == .synth ? 1 : 0.8) }
        set { channels[voice.rawValue] = newValue }
    }
}
