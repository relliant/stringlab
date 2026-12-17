// Compiled into a separate smoke-test bundle only. No accessibility or screen capture permissions.
import AppKit
import AVFoundation
import WebKit

final class Smoke {
    unowned let app: App
    let folder = URL(fileURLWithPath: CommandLine.arguments[1])
    init(app: App) { self.app = app }
    func start() {
        Task { @MainActor in
            do { try await self.run(); print("SMOKE OK"); exit(0) }
            catch { print("SMOKE ERROR: \(error)"); exit(1) }
        }
    }
    @MainActor func wait(_ seconds:Double = 0.45) async throws {
        try await Task.sleep(nanoseconds:UInt64(seconds*1e9))
    }
    @MainActor func js(_ expression:String) async throws -> String {
        let result = try await app.web.evaluateJavaScript("String((\(expression)))")
        return result as? String ?? "?"
    }
    @MainActor func snap(_ name:String) async throws {
        let image = try await app.web.takeSnapshot(configuration:nil)
        if let bytes=image.tiffRepresentation, let bitmap=NSBitmapImageRep(data:bytes) {
            try bitmap.representation(using:.png,properties:[:])!.write(to:folder.appendingPathComponent(name+".png"))
        }
    }
    @MainActor func checkMutes(_ ext: String) async throws {
        // Check the actual WKWebView -> Swift number arrays, not only the JS model.
        guard let sequence = Mirror(reflecting: app.player).children.first(where: { $0.label == "sequence" })?.value as? AVAudioSequencer else {
            throw ReaderError("闷音测试未生成播放序列")
        }
        let counts = sequence.tracks.map { track in
            var count = 0
            track.enumerateEvents(in: AVBeatRange(start: 0, length: 5)) { event, _, _ in
                if event is AVMIDINoteEvent { count += 1 }
            }
            return count
        }
        // Five X marks, including one simultaneous pair. Four P.M. attacks, five ordinary notes.
        guard counts.count == 4, counts[0] == 5, counts[2] == 4, counts[3] == 4 else {
            throw ReaderError("闷音轨事件错误：\(counts)")
        }
        app.player.seek(3.05); app.tick(); try await wait(0.3)
        guard try await js("document.querySelectorAll('.reader-fingerboard [data-technique=dead] circle').length") == "0",
              try await js("document.querySelector('.reader-fingerboard [data-technique=dead] title')?.textContent") == "3弦 X 闷音",
              try await js("document.querySelector('.reader-fingerboard [data-technique=palm_mute] title')?.textContent") == "6弦 3品 G2 P.M. 掌根制音" else {
            throw ReaderError("动态指板闷音标注错误")
        }
        try await snap("mutes-" + ext)
        app.player.seek(0); app.tick()
        _ = try await js("document.querySelector('.play').click()")
        try await wait(1.75)
        guard app.player.playing, app.player.beat > 2 else { throw ReaderError("闷音测试未播放") }
        app.player.pause(); app.tick()
        print("MUTES OK", ext, counts)
    }
    @MainActor func checkMixer(_ id: String, _ directory: URL) async throws {
        guard abs(app.player.firstBeat - 0.188291) < 0.00001 else { throw ReaderError("工程首拍偏移丢失") }
        _ = try await js("document.querySelector('.mix-trigger').click()")
        try await wait(0.15)
        guard try await js("document.querySelectorAll('.mixer [role=switch]').length") == "3" else { throw ReaderError("混音面板未打开") }
        app.linkRecording(directory.appendingPathComponent("Style-backing.flac"), voice:.backing, id:id)
        app.linkRecording(directory.appendingPathComponent("Style-lead.flac"), voice:.original, id:id)
        try await wait()
        _ = try await js("document.querySelector('[aria-label=合成吉他]').click()")
        _ = try await js("document.querySelector('.play').click()")
        try await wait(1)
        guard app.player.playing, app.player.beat > 2, !app.player.mix[.synth].enabled,
              app.player.available(.backing), app.player.available(.original) else { throw ReaderError("混音控制未生效") }
        try await snap("mac-mixer")
        _ = try await js("document.querySelector('[aria-label=吉他原声]').click()")
        _ = try await js("document.querySelector('[aria-label=合成吉他]').click()")
        _ = try await js("document.querySelector('.tone-settings button').click()")
        let start = app.player.beat
        for program in 24...31 {
            _ = try await js("((s)=>{s.value='\(program)';s.dispatchEvent(new Event('change',{bubbles:true}))})(document.querySelector('#guitar-tone'))")
            try await wait(0.12)
            guard app.player.tone.program == program, app.player.playing else { throw ReaderError("切换音色失败") }
        }
        app.handleMix(["action":"tone", "key":"brightness", "value":3], id:id)
        app.handleMix(["action":"tone", "key":"reverb", "value":18], id:id)
        app.handleMix(["action":"saveDefault"], id:id)
        app.restoreToneDefault()
        guard app.player.defaultTone == GuitarTone(program:31, brightness:3, reverb:18), app.player.mix.tone == nil else { throw ReaderError("保存默认音色失败") }
        app.handleMix(["action":"tone", "key":"program", "value":27], id:id)
        try await wait(0.25)
        guard app.player.beat > start, app.player.mix[.synth].enabled, !app.player.mix[.original].enabled,
              app.player.mix[.backing].enabled else { throw ReaderError("音色影响录音或进度") }
        try await snap("mac-tone")
        _ = try await js("document.querySelector('[aria-label=合成吉他]').click()")
        _ = try await js("document.querySelector('[aria-label=\"首拍加 10 毫秒\"]').click()")
        try await wait()
        app.goHome()
        guard !app.player.playing, !app.player.available(.backing) else { throw ReaderError("换谱未停止音频") }
        app.openBook(id)
        try await wait(1)
        guard app.active == id, !app.player.playing, app.player.available(.original), app.player.available(.backing),
              app.player.tone == GuitarTone(program:27, brightness:3, reverb:18),
              abs(app.player.firstBeat - 0.198) < 0.00001, !app.player.mix[.original].enabled, !app.player.mix[.synth].enabled
              else { throw ReaderError("混音设置未恢复") }
        app.handleMix(["action":"unlink", "voice":"original"], id:id)
        guard !app.player.available(.original), app.player.available(.backing),
              FileManager.default.fileExists(atPath:directory.appendingPathComponent("Style-lead.flac").path) else { throw ReaderError("解除关联异常") }
        print("MIX OK: FLAC pair, JSON first beat, toggles, alignment, resume and unlink")
    }
    @MainActor func run() async throws {
        try await wait(1)
        print("home:",try await js("document.body.innerText.slice(0,150)"))
        try await snap("mac-home")
        _ = try await js("document.querySelector('.spotlight button').click()")
        try await wait(1.1)
        print("practice:",try await js("document.body.innerText.slice(-240)"))
        try await snap("mac-study")
        guard app.active == "demo", try await js("!!document.querySelector('.reader-current')") == "true" else { throw ReaderError("练习曲未显示") }
        _ = try await js("document.querySelector('.practice-head .heart').click()")
        try await wait()
        guard app.library.find("demo")?.favorite == true else { throw ReaderError("收藏失败") }
        _ = try await js("document.querySelector('.play').click()")
        try await wait(0.8)
        print("audio beat:",app.player.beat, "running:",app.player.playing)
        guard app.player.playing, app.player.beat > 0 else { throw ReaderError("未开始播放") }
        _ = try await js("document.querySelector('.play').click()")
        try await wait()
        app.goHome()
        for id in ["waltz", "tide", "summer"] {
            app.openBook(id)
            try await wait(0.75)
            guard app.active == id else { throw ReaderError("内置曲谱未打开：" + id) }
            if id == "summer" {
                let center = NSPoint(x: app.web.bounds.midX, y:app.web.bounds.midY)
                guard let hit = app.web.hitTest(center), hit.isDescendant(of:app.pdf) || hit == app.pdf else {throw ReaderError("PDF 不在窗口前景")}
                _ = try await js("document.querySelector('.manual .primary').click()")
                try await wait()
                guard app.player.playing else { throw ReaderError("节拍器未运行") }
            }
            app.goHome()
        }
        if CommandLine.arguments.count>3 {
            let urls = CommandLine.arguments.dropFirst(2).map { URL(fileURLWithPath:$0) }
            app.enqueue(urls); try await wait(2)
            guard app.pending == nil, app.active == nil, app.library.books.count == 4 + urls.count else {
                throw ReaderError("批量导入异常")
            }
        }
        for path in CommandLine.arguments.dropFirst(2) {
            let url=URL(fileURLWithPath:path)
            app.enqueue([url]); try await wait(1.2)
            let state = try await js("document.querySelector('.toast')?.innerText || document.querySelector('.practice-head')?.innerText || 'empty'")
            print("input:",url.lastPathComponent,"state:",state, "active:",app.active ?? "no")
            guard let id=app.active, app.library.find(id)?.file == url.lastPathComponent else {throw ReaderError("未打开指定文件")}
            if url.pathExtension=="pdf" {
                print("PDF pages",app.pdf.document?.pageCount ?? 0)
                app.controlPDF(["action":"go", "page":2]); try await wait()
                guard (app.pdf.document?.pageCount ?? 0) > 0, !app.pdf.isHidden else {throw ReaderError("PDF 未就绪")}
                if let page=app.pdf.currentPage, let bytes=page.thumbnail(of:NSSize(width:650,height:910),for:.cropBox).tiffRepresentation, let rep=NSBitmapImageRep(data:bytes) {
                    try rep.representation(using:.png,properties:[:])!.write(to:folder.appendingPathComponent("pdf.png"))
                }
            } else if url.pathExtension != "txt" {
                guard !(app.library.find(id)?.preview.isEmpty ?? true) else { throw ReaderError("缩略谱面缺失") }
                try await snap("mac-"+url.pathExtension)
                app.player.seek(1.5)
                guard abs(app.player.beat-1.5)<0.02 else { throw ReaderError("定位失败") }
                if ["Mutes.json", "Mutes.gp5"].contains(url.lastPathComponent) {
                    try await checkMutes(url.pathExtension)
                }
                if url.lastPathComponent == "Style-Lead.json" {
                    try await checkMixer(id, url.deletingLastPathComponent())
                }
            }
            app.goHome(); try await wait(0.2)
        }
        try await snap("mac-library")
        print("books:", app.library.books.count)
    }
}
