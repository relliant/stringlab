import AppKit
import PDFKit

struct Book: Codable {
    var id = UUID().uuidString
    var file: String
    var title: String
    var ext: String
    var bookmark: Data?
    var favorite = false
    var last = 0.0
    var position = 0.0
    var track = 0
    var page = 1
    var count = 0
    var bpm = 0.0
    var thumbnail = ""
    var preview = [[Double]]()
    var mix: PracticeMix? // Absent in the original v1 library.

    var info: [String: Any] {
        // The web view only knows opaque IDs, never paths or file bookmarks.
        ["id":id, "file":file, "title":title, "ext":ext, "favorite":favorite, "last":last,
         "position":position, "track":track, "page":page, "count":count, "bpm":bpm,
         "thumbnail":thumbnail, "preview":preview, "sample":bookmark == nil]
    }
}

struct ReaderError: LocalizedError {
    var message: String
    init(_ message: String) { self.message = message }
    var errorDescription: String? { message }
}

final class LibraryStore {
    static let formats = ["gp5", "mid", "midi", "musicxml", "xml", "pdf", "txt", "json"]
    private let index: URL
    private var paths: [URL: String] = [:]
    private(set) var books: [Book] = []
    private(set) var dirty = false
    private var blocked = false
    let examples: URL

    init(folder: URL, examples: URL) throws {
        self.examples = examples
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        // Import the legacy index on first use. A still-installed 1.0 reader
        // must not erase audio links when it next saves its own older schema.
        index = folder.appendingPathComponent("Library-v2.json")
        let legacy = folder.appendingPathComponent("Library-v1.json")
        let input = FileManager.default.fileExists(atPath: index.path) ? index : legacy
        if FileManager.default.fileExists(atPath: input.path) {
            do { books = try JSONDecoder().decode([Book].self, from: Data(contentsOf: input)) }
            catch { blocked = true } // Never overwrite an unreadable library.
        } else {
            books = [
                Book(id: "demo", file: "demo.gp5", title: "初晴 · 分解和弦练习", ext: "gp5", count: 12, bpm: 84),
                Book(id: "waltz", file: "waltz.musicxml", title: "摇曳 · 三拍圆舞曲", ext: "musicxml", count: 8, bpm: 90),
                Book(id: "tide", file: "tide.mid", title: "潮汐 · 琶音练习", ext: "mid", count: 8, bpm: 108),
                Book(id: "summer", file: "summer.pdf", title: "夏风 · 和弦转换", ext: "pdf", count: 1),
            ]
        }
        for book in books where book.bookmark != nil {
            if let url = try? url(for: book) { paths[url.standardizedFileURL] = book.id }
        }
    }

    func find(_ id: String) -> Book? { books.first { $0.id == id } }

    func url(for book: Book) throws -> URL {
        guard let bookmark = book.bookmark else {
            let samples = ["demo.gp5", "waltz.musicxml", "tide.mid", "summer.pdf"]
            guard samples.contains(book.file) else { throw ReaderError("找不到曲谱，请重新定位。") }
            return examples.appendingPathComponent(book.file)
        }
        var stale = false
        return try URL(resolvingBookmarkData: bookmark, options: [.withoutUI, .withoutMounting],
                       relativeTo: nil, bookmarkDataIsStale: &stale)
    }

    // A new reference is committed only after the corresponding parser accepts the file.
    func candidate(_ url: URL, replacing id: String?) throws -> Book {
        if let id, let sample = find(id), sample.bookmark == nil { return sample }
        let ext = url.pathExtension.lowercased()
        guard url.isFileURL, Self.formats.contains(ext) else { throw ReaderError("不支持此文件格式。") }
        let existing = paths[url.standardizedFileURL]
        if let id, let existing, existing != id { throw ReaderError("目标文件已经在曲谱库中。") }
        var item = (id ?? existing).flatMap(find) ?? Book(file: url.lastPathComponent, title: "", ext: ext)
        if item.ext != ext { throw ReaderError("请重新选择同格式的曲谱。") }
        item.file = url.lastPathComponent
        item.title = url.deletingPathExtension().lastPathComponent
        item.bookmark = try url.bookmarkData(options: .minimalBookmark, includingResourceValuesForKeys: nil, relativeTo: nil)
        return item
    }

    func put(_ item: Book, url: URL? = nil) {
        if let url, item.bookmark != nil {
            paths = paths.filter { $0.value != item.id }
            paths[url.standardizedFileURL] = item.id
        }
        if let index = books.firstIndex(where: { $0.id == item.id }) { books[index] = item }
        else { books.insert(item, at: 0) }
        dirty = true
    }

    func remove(_ id: String) {
        guard id != "demo" else { return }
        books.removeAll { $0.id == id }
        paths = paths.filter { $0.value != id }
        dirty = true
    }

    func save() throws {
        if blocked { throw ReaderError("现有曲谱库索引无法读取，已保留原文件。本次更改无法保存。") }
        guard dirty else { return }
        try JSONEncoder().encode(books).write(to: index, options: .atomic)
        dirty = false
    }
}
