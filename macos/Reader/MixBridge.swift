import AppKit
import UniformTypeIdentifiers

extension App {
    private static let toneKey = "DefaultGuitarTone"

    func restoreToneDefault() {
        if let data = UserDefaults.standard.data(forKey: Self.toneKey),
           let tone = try? JSONDecoder().decode(GuitarTone.self, from:data), tone.isValid {
            player.defaultTone = tone
        }
    }

    // Only the filename and the current session's decoder status cross the web bridge.
    func publishMix(_ id: String) {
        guard active == id else { return }
        var channels: [String:Any] = [:]
        for voice in Voice.allCases {
            let channel = player.mix[voice]
            channels[voice.rawValue] = ["enabled":channel.enabled, "volume":channel.volume,
                                        "file":channel.file ?? "", "available":player.available(voice)] as [String:Any]
        }
        emit(["kind":"mix", "id":id, "channels":channels, "firstBeat":player.firstBeat,
              "automatic":player.mix.firstBeat == nil, "tone":player.tone.info,
              "followsDefault":player.mix.tone == nil])
    }

    private func rememberMix(_ id: String) {
        guard active == id, var book = library.find(id) else { return }
        book.mix = player.mix
        library.put(book)
        scheduleSave()
        publishMix(id)
    }

    func linkRecording(_ url: URL?, voice: Voice, id: String) {
        guard active == id, voice != .synth else { return }
        do {
            try player.link(voice, url:url)
        } catch {
            self.error("无法载入\(voice.title)，请检查文件是否为可读的单声道或双声道音频。")
        }
        rememberMix(id)
        tick()
    }

    func handleMix(_ message: [String:Any], id: String) {
        guard active == id, let book = library.find(id), !["pdf", "txt"].contains(book.ext),
              let action = message["action"] as? String else { return }
        switch action {
        case "state": publishMix(id)
        case "tone", "useDefault", "saveDefault", "factoryTone":
            do {
                switch action {
                case "tone":
                    // Only change the edited control, even during rapid slider events.
                    var tone = player.tone
                    guard let value = message["value"] as? Int else { return }
                    switch message["key"] as? String {
                    case "program": tone.program = value
                    case "brightness": tone.brightness = value
                    case "reverb": tone.reverb = value
                    default: return
                    }
                    try player.setTone(tone)
                case "factoryTone": try player.setTone(GuitarTone())
                case "saveDefault":
                    let data = try JSONEncoder().encode(player.tone)
                    player.defaultTone = player.tone
                    UserDefaults.standard.set(data, forKey: Self.toneKey)
                    try player.setTone(nil)
                default: try player.setTone(nil)
                }
                rememberMix(id)
            } catch {
                self.error("无法应用吉他音色，已保留之前的设置。")
                publishMix(id)
            }
        case "align", "reset":
            let value = message["value"] as? Double
            guard action == "reset" || value != nil else { return }
            do { try player.setFirstBeat(action == "reset" ? nil : value) }
            catch { self.error("无法设置首拍位置。") }
            rememberMix(id)
            tick()
        default:
            guard let key = message["voice"] as? String, let voice = Voice(rawValue:key) else { return }
            switch action {
            case "level":
                player.setLevel(voice, enabled:message["enabled"] as? Bool, volume:message["volume"] as? Double)
                rememberMix(id)
            case "unlink": linkRecording(nil, voice:voice, id:id)
            case "choose" where voice != .synth:
                let panel = NSOpenPanel()
                panel.canChooseDirectories = false
                panel.allowedContentTypes = ["flac", "wav", "mp3", "m4a", "aac", "aif", "aiff", "caf"].compactMap { UTType(filenameExtension:$0) }
                panel.message = voice == .backing ? "选择去主奏伴奏（backing）或原曲录音" : "选择吉他原声分轨（lead 或 guitar）"
                panel.prompt = "关联" + voice.title
                panel.beginSheetModal(for:window) { [weak self] response in
                    guard response == .OK, let url = panel.url else { return }
                    self?.linkRecording(url, voice:voice, id:id)
                }
            default: break
            }
        }
    }
}
