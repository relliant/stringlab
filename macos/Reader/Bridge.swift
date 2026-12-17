import AppKit
import WebKit
import PDFKit

extension App {
    func emit(_ event: [String:Any]) {
        guard ready else { return }
        web.callAsyncJavaScript("window.receive(event)", arguments:["event":event], in:nil, in:.page) { result in
            if case .failure(let error) = result { NSLog("Reader: %@", error.localizedDescription) }
        }
    }
    func error(_ text: String, locate: String = "") { emit(["kind":"error", "message":text, "locate":locate]) }
    func save() {
        saveTask?.cancel(); saveTask = nil
        do { try library?.save() } catch { self.error(error.localizedDescription) }
    }
    func scheduleSave() {
        guard saveTask == nil else { return }
        let task = DispatchWorkItem { [weak self] in self?.save() }
        saveTask = task
        DispatchQueue.main.asyncAfter(deadline:.now()+2, execute:task)
    }
    func publish() { emit(["kind":"library", "items":library.books.map(\.info)]) }

    func enqueue(_ urls: [URL], replace: String? = nil) {
        requests.append(contentsOf: urls.map { Request(url:$0, batch:urls.count > 1, replacing:replace) })
        nextFile()
    }
    func openBook(_ id: String) {
        guard let book = library.find(id) else { return }
        do {
            let url = try library.url(for: book)
            guard FileManager.default.isReadableFile(atPath:url.path) else { throw ReaderError("文件不可读") }
            enqueue([url], replace:id)
        } catch { self.error("无法访问「\(book.file)」，请选择原文件。", locate:id) }
    }
    // Only one file is sent across the bridge at a time, including batch imports.
    func nextFile() {
        guard ready, pending == nil else { return }
        while !requests.isEmpty {
            let request = requests.removeFirst(), url = request.url
            do {
                let properties = try url.resourceValues(forKeys:[.isRegularFileKey, .fileSizeKey])
                guard properties.isRegularFile == true, let size = properties.fileSize, size > 0 else { throw ReaderError("文件为空或不可读取。") }
                var book = try library.candidate(url, replacing:request.replacing)
                let maxMB = book.ext == "pdf" ? 200 : (book.ext == "mid" || book.ext == "midi" ? 8 : 32)
                guard size <= maxMB * 1024 * 1024 else { throw ReaderError("文件超过 \(maxMB) MB 上限。") }
                var document: PDFDocument?
                var source = ""
                if book.ext == "pdf" {
                    guard let doc = PDFDocument(url:url), !doc.isLocked, doc.pageCount > 0, let first = doc.page(at:0) else {
                        throw ReaderError("无法读取 PDF，请检查文件是否损坏或有密码。")
                    }
                    document = doc
                    book.count = doc.pageCount
                    book.page = min(max(book.page,1),doc.pageCount)
                    if let image = first.thumbnail(of:NSSize(width:220,height:285), for:.cropBox).tiffRepresentation,
                       let rep = NSBitmapImageRep(data:image), let jpg = rep.representation(using:.jpeg, properties:[.compressionFactor:0.68]) {
                        book.thumbnail = "data:image/jpeg;base64," + jpg.base64EncodedString()
                    }
                } else {
                    let bytes = try Data(contentsOf:url, options:.mappedIfSafe)
                    guard bytes.count <= maxMB * 1024 * 1024 else { throw ReaderError("文件过大。") }
                    source = bytes.base64EncodedString()
                }
                let job = Pending(request:request, book:book, pdf:document)
                pending = job
                emit(["kind":"load", "ticket":job.ticket, "item":book.info, "source":source, "batch":request.batch])
                return
            } catch { self.error(url.lastPathComponent + "：" + error.localizedDescription) }
        }
    }
    func accept(_ message: [String:Any], job: Pending) {
        var item = job.book
        if item.bookmark != nil, let title = message["title"] as? String, !title.isEmpty {
            item.title = String(title.prefix(180))
        }
        item.count = message["count"] as? Int ?? item.count
        item.bpm = message["bpm"] as? Double ?? 0
        item.preview = (message["preview"] as? [[Double]]).map { Array($0.prefix(32)) } ?? []
        if !job.request.batch {
            leave()
            active = item.id
            item.last = Date().timeIntervalSince1970 * 1000
            window.title = item.title + " — 拾弦读谱"
            if let doc = job.pdf {
                pdf.document = doc
                pdf.isHidden = false
                web.layoutSubtreeIfNeeded()
                pdf.autoScales = true
                if let page = doc.page(at:item.page-1) { pdf.go(to:page) }
            } else if let encoded = message["midi"] as? String, let data = Data(base64Encoded:encoded),
                      let beats = message["clicks"] as? [[Double]], let end = message["end"] as? Double, end > 0 {
                let clicks = beats.compactMap { pair -> (Double,Bool)? in
                    guard pair.count == 2, pair[0] >= 0, pair[0] < end else { return nil }
                    return (pair[0], pair[1] > 0)
                }
                do {
                    player.onError = { [weak self] in self?.error("播放失败：" + $0.localizedDescription) }
                    try player.load(data:data, clicks:clicks, end:end, mediaStart: message["mediaStart"] as? Double ?? 0,
                                    settings:item.mix ?? PracticeMix(), muted:message["muted"] as? [[Double]] ?? [])
                    let missing = Voice.allCases.filter { player.mix[$0].bookmark != nil && !player.available($0) }
                    if !missing.isEmpty {
                        self.error(missing.map(\.title).joined(separator:"、") + "无法读取，请在「混音」中重新定位。")
                    }
                    player.seek(min(max(0,item.position),end))
                    player.setRate(1); player.setClick(0)
                    tick()
                } catch { self.error("谱面已打开，音频引擎启动失败：" + error.localizedDescription) }
            }
            window.makeFirstResponder(web)
        }
        library.put(item, url:job.request.url)
        if !job.request.batch { publish(); save() }
    }
    func leave() {
        if let id = active, var book = library?.find(id) {
            if !["pdf","txt"].contains(book.ext) { book.position = player.beat }
            library.put(book)
        }
        active = nil
        timer?.invalidate(); timer = nil
        player.stop(); lastPlaying = false
        pdf.isHidden = true; pdf.document = nil
        window?.title = "拾弦读谱 · StringLab Reader"
        save()
    }
    @objc func pdfChanged() {
        guard let page = pdf.currentPage, let doc = pdf.document, let id = active,
              var item = library.find(id), item.ext == "pdf" else { return }
        let index = doc.index(for:page)
        guard index >= 0, index < doc.pageCount else { return }
        item.page = index+1
        library.put(item); scheduleSave()
        emit(["kind":"page", "id":id, "page":item.page])
    }
    func controlPDF(_ message: [String:Any]) {
        guard let doc = pdf.document else { return }
        switch message["action"] as? String {
        case "in": pdf.zoomIn(nil)
        case "out": pdf.zoomOut(nil)
        case "width": pdf.fitWidth()
        case "auto": pdf.autoScales = true
        case "go":
            if let n = message["page"] as? Int, n > 0, n <= doc.pageCount, let page = doc.page(at:n-1) {
                pdf.go(to:page)
            }
        default: break
        }
        pdfChanged()
    }
    func tick() {
        guard let id = active else { return }
        let now = player.beat, playing = player.playing
        emit(["kind":"time", "id":id, "beat":now, "playing":playing])
        if var item = library.find(id), !["txt", "pdf"].contains(item.ext), now.isFinite, now != item.position {
            item.position = now; library.put(item); scheduleSave()
        }
        if playing && timer == nil {
            let t = Timer(timeInterval:1.0/30, repeats:true) { [weak self] _ in self?.tick() }
            timer = t
            RunLoop.main.add(t, forMode:.common)
        } else if !playing {
            timer?.invalidate(); timer = nil
            if lastPlaying { save() }
        }
        lastPlaying = playing
    }
    func userContentController(_ controller: WKUserContentController, didReceive message: WKScriptMessage) {
        guard message.frameInfo.isMainFrame, let data = message.body as? [String:Any], let name = data["cmd"] as? String else { return }
        let id = data["id"] as? String ?? ""
        switch name {
        case "ready":
            ready = true; publish(); nextFile()
            #if SMOKE
            probe?.start()
            #endif
        case "choose": choose()
        case "open": openBook(id)
        case "locate": if library.find(id)?.bookmark != nil { choose(replace:id) }
        case "home": goHome()
        case "favorite":
            if var book = library.find(id) { book.favorite.toggle(); library.put(book); save(); publish() }
        case "remove":
            if active != id { library.remove(id); save(); publish() }
        case "accepted", "invalid":
            guard let job = pending, job.ticket == data["ticket"] as? String else { return }
            if name == "accepted" { accept(data,job:job) }
            pending = nil
            nextFile()
            if job.request.batch && pending == nil { publish(); save() }
        default:
            guard active == id else { return }
            let value = data["value"] as? Double ?? 0
            do {
                switch name {
                case "pdf": controlPDF(data); return
                case "position":
                    if var book = library.find(id) {
                        book.track = data["track"] as? Int ?? book.track
                        book.page = data["page"] as? Int ?? book.page
                        if book.ext == "txt" { book.position = value }
                        library.put(book); scheduleSave()
                    }
                    return
                case "mix": handleMix(data, id:id); return
                case "part":
                    if let notes = data["notes"] as? [[Double]] { try player.selectPart(notes) }
                case "play": try player.play()
                case "pause": player.pause()
                case "seek": player.seek(max(0,value))
                case "rate": player.setRate(min(2,max(0.25,value)))
                case "click": player.setClick(min(1,max(0,value)))
                case "loop":
                    if let end = data["end"] as? Double, end > value, value >= 0 {
                        player.setLoop(value..<end)
                    } else { player.setLoop(nil) }
                case "manual":
                    if value > 0 {
                        try player.manual(bpm:min(max(30,value),300), beats:min(12,max(1,data["beats"] as? Int ?? 4)))
                    } else { player.stop() }
                default: return
                }
                tick()
            } catch { self.error("播放失败：" + error.localizedDescription); tick() }
        }
    }
}
