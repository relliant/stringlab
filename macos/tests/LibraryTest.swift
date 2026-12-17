import Foundation

@main
struct LibraryTest {
    static func main() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        func open() throws -> LibraryStore { try LibraryStore(folder: root, examples: root) }
        let library = try open()
        let original = root.appendingPathComponent("试谱 01.gp5")
        let relocated = root.appendingPathComponent("已移动.gp5")
        let bytes = Data("Test score contents".utf8)
        try bytes.write(to: original, options: .withoutOverwriting)
        var book = try library.candidate(original, replacing: nil)
        book.favorite = true
        book.page = 11
        book.position = 41.25
        book.track = 2
        library.put(book, url: original)
        let legacy = root.appendingPathComponent("Library-v1.json")
        let legacyBytes = try JSONEncoder().encode(library.books)
        try legacyBytes.write(to: legacy, options: .withoutOverwriting)
        let restored = try open()
        let again = try restored.candidate(original, replacing: nil)
        guard again.id == book.id, again.favorite, again.page == 11, again.track == 2, again.position == 41.25 else { fatalError("duplicate or lost state") }
        guard again.mix == nil else { fatalError("unexpected mix in legacy book") }
        var linked = again, mix = PracticeMix()
        let recording = root.appendingPathComponent("原曲 伴奏.flac")
        try bytes.write(to: recording, options: .withoutOverwriting)
        try mix[.backing].link(recording)
        mix[.synth].enabled = false
        mix[.original].volume = 0.35
        mix.firstBeat = -0.25
        let oldMix = try JSONDecoder().decode(PracticeMix.self, from: JSONEncoder().encode(mix))
        guard oldMix.tone == nil, !oldMix[.synth].enabled else { fatalError("legacy mix") }
        mix.tone = GuitarTone(program:27, brightness:-3, reverb:20)
        linked.mix = mix
        restored.put(linked)
        try FileManager.default.moveItem(at: original, to: relocated)
        let found = try restored.candidate(relocated, replacing: book.id)
        restored.put(found,url:relocated)
        try restored.save()
        let loaded = try open()
        let path = try loaded.url(for: loaded.find(book.id)!)
        guard try Data(contentsOf: path) == bytes else { fatalError("stale bookmark") }
        guard let saved = loaded.find(book.id)?.mix, saved.firstBeat == -0.25, saved.tone == mix.tone, !saved[.synth].enabled,
              saved[.original].volume == 0.35, let media = try saved[.backing].resolve(),
              try Data(contentsOf:media) == bytes, found.info["mix"] == nil else { fatalError("mix round trip failed") }
        loaded.remove(book.id)
        guard try Data(contentsOf:recording) == bytes else { fatalError("removed recording") }
        try loaded.save()
        guard try open().find(book.id) == nil, try Data(contentsOf: path) == bytes else { fatalError("remove changed file") }
        guard try Data(contentsOf: legacy) == legacyBytes else { fatalError("modified legacy library") }
        print("PASS: v1 migration, mix, bookmarks, deduplication, resume, favorite, relocate, non-destructive removal")
    }
}
