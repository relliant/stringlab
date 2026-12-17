import AppKit
import PDFKit
import UniformTypeIdentifiers
import WebKit

private func droppedURLs(_ sender: NSDraggingInfo) -> [URL] {
    sender.draggingPasteboard.readObjects(forClasses: [NSURL.self],
        options: [.urlReadingFileURLsOnly:true]) as? [URL] ?? []
}

final class ReaderWebView: WKWebView {
    var files: (([URL]) -> Void)?
    override func draggingEntered(_ sender: NSDraggingInfo) -> NSDragOperation {
        droppedURLs(sender).isEmpty ? [] : .copy
    }
    override func draggingUpdated(_ sender: NSDraggingInfo) -> NSDragOperation { draggingEntered(sender) }
    override func prepareForDragOperation(_ sender: NSDraggingInfo) -> Bool { !droppedURLs(sender).isEmpty }
    override func performDragOperation(_ sender: NSDraggingInfo) -> Bool {
        let urls = droppedURLs(sender)
        guard !urls.isEmpty else { return false }
        files?(urls)
        return true
    }
}

final class ReaderPDF: PDFView {
    var files: (([URL]) -> Void)?
    override func draggingEntered(_ sender: NSDraggingInfo) -> NSDragOperation { droppedURLs(sender).isEmpty ? [] : .copy }
    override func performDragOperation(_ sender: NSDraggingInfo) -> Bool {
        let urls = droppedURLs(sender)
        files?(urls)
        return !urls.isEmpty
    }
    // Documents can contain unrelated links. The reader does not launch them.
    override func perform(_ action: PDFAction) {
        if action is PDFActionGoTo { super.perform(action) }
    }
    func fitWidth() {
        guard let page = currentPage else { return }
        let rect = page.bounds(for: displayBox)
        let width = page.rotation % 180 == 0 ? rect.width : rect.height
        if width > 0 { scaleFactor = min(6, max(0.15, (bounds.width - 36) / width)) }
    }
}

struct Request {
    let url: URL
    var batch = false
    var replacing: String?
}
struct Pending {
    let ticket = UUID().uuidString
    let request: Request
    var book: Book
    let pdf: PDFDocument?
}

@main
final class App: NSObject, NSApplicationDelegate, WKNavigationDelegate, WKScriptMessageHandler {
    static func main() {
        let application = NSApplication.shared
        let delegate = App()
        application.delegate = delegate
        application.setActivationPolicy(.regular)
        withExtendedLifetime(delegate) { application.run() }
    }
    var window: NSWindow!
    var web: ReaderWebView!
    let pdf = ReaderPDF()
    var library: LibraryStore!
    let player = PracticePlayer()
    var ready = false
    var requests: [Request] = []
    var pending: Pending?
    var active: String?
    var lastPlaying = false
    var entry: URL!
    var timer: Timer?
    var saveTask: DispatchWorkItem?
    #if SMOKE
    var probe: Smoke?
    #endif

    func applicationDidFinishLaunching(_ notification: Notification) {
        let bundle = Bundle.main
        guard let resource = bundle.resourceURL else { return }
        entry = resource.appendingPathComponent("Web/index.html")
        do {
            var folder = try FileManager.default.url(for: .applicationSupportDirectory, in: .userDomainMask,
                appropriateFor: nil, create: true).appendingPathComponent("StringLabReader", isDirectory: true)
            #if SMOKE
            folder = URL(fileURLWithPath: CommandLine.arguments[1]).appendingPathComponent("TestLibrary")
            #endif
            library = try LibraryStore(folder: folder, examples: resource.appendingPathComponent("Examples"))
        } catch { NSAlert(error: error).runModal(); NSApp.terminate(nil); return }
        restoreToneDefault()
        setupMenu()
        let config = WKWebViewConfiguration()
        config.websiteDataStore = .nonPersistent()
        config.preferences.javaScriptCanOpenWindowsAutomatically = false
        config.userContentController.add(self, name: "reader")
        let space = NSScreen.main?.visibleFrame.size ?? NSSize(width: 1340, height: 900)
        let frame = NSRect(x:0, y:0, width:min(1280,space.width-48), height:min(876,space.height-70))
        window = NSWindow(contentRect: frame, styleMask: [.titled, .closable, .miniaturizable, .resizable],
                          backing: .buffered, defer: false)
        window.title = "拾弦读谱 · StringLab Reader"
        window.minSize = NSSize(width: 850, height: 630)
        window.isReleasedWhenClosed = false
        window.center()
        web = ReaderWebView(frame: frame, configuration: config)
        web.navigationDelegate = self
        web.registerForDraggedTypes([.fileURL])
        web.files = { [weak self] urls in self?.enqueue(urls) }
        window.contentView = web
        pdf.files = web.files
        pdf.registerForDraggedTypes([.fileURL])
        pdf.displayMode = .singlePageContinuous
        pdf.displayDirection = .vertical
        pdf.displaysPageBreaks = true
        pdf.isHidden = true
        pdf.translatesAutoresizingMaskIntoConstraints = false
        web.addSubview(pdf)
        NSLayoutConstraint.activate([
            pdf.leadingAnchor.constraint(equalTo: web.leadingAnchor), pdf.trailingAnchor.constraint(equalTo: web.trailingAnchor),
            pdf.topAnchor.constraint(equalTo: web.topAnchor, constant: 65),
            pdf.bottomAnchor.constraint(equalTo: web.bottomAnchor, constant: -68)
        ])
        NotificationCenter.default.addObserver(self, selector: #selector(pdfChanged), name: .PDFViewPageChanged, object: pdf)
        window.makeKeyAndOrderFront(nil)
        #if SMOKE
        probe = Smoke(app: self)
        #else
        NSApp.activate(ignoringOtherApps: true)
        #endif
        web.loadFileURL(entry, allowingReadAccessTo: entry.deletingLastPathComponent())
    }

    func application(_ application: NSApplication, open urls: [URL]) { enqueue(urls) }
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
    func applicationWillTerminate(_ notification: Notification) { leave(); save() }
    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction,
                 decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
        decisionHandler(action.request.url?.standardizedFileURL == entry.standardizedFileURL ? .allow : .cancel)
    }
    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        leave(); pending = nil; requests.removeAll(); ready = false
        web.loadFileURL(entry, allowingReadAccessTo: entry.deletingLastPathComponent())
    }

    func setupMenu() {
        let menu = NSMenu()
        func group(_ title: String) -> NSMenu {
            let child = NSMenu(title: title)
            menu.addItem(withTitle: title, action:nil, keyEquivalent: "").submenu = child
            return child
        }
        let app = group("拾弦读谱")
        app.addItem(withTitle:"关于拾弦读谱", action:#selector(NSApplication.orderFrontStandardAboutPanel(_:)),keyEquivalent:"")
        app.addItem(.separator())
        app.addItem(withTitle:"隐藏拾弦读谱",action:#selector(NSApplication.hide(_:)),keyEquivalent:"h")
        app.addItem(withTitle:"退出拾弦读谱",action:#selector(NSApplication.terminate(_:)),keyEquivalent:"q")
        let file = group("文件")
        file.addItem(withTitle:"打开曲谱…",action:#selector(openPanel),keyEquivalent:"o").target = self
        let recent = NSMenu(title:"最近打开")
        recent.delegate = self
        file.addItem(withTitle:"最近打开", action:nil,keyEquivalent:"").submenu = recent
        file.addItem(withTitle:"返回曲谱库",action:#selector(goHome),keyEquivalent:"1").target = self
        file.addItem(withTitle:"关闭窗口",action:#selector(NSWindow.performClose(_:)),keyEquivalent:"w")
        let edit = group("编辑")
        for (label, key, name) in [("撤销","z","undo:"),("剪切","x","cut:"),("拷贝","c","copy:"),("粘贴","v","paste:"),("全选","a","selectAll:")] {
            edit.addItem(withTitle:label,action:Selector(name),keyEquivalent:key)
        }
        edit.addItem(withTitle:"搜索曲谱库",action:#selector(search),keyEquivalent:"f").target = self
        let view = group("窗口")
        view.addItem(withTitle:"最小化",action:#selector(NSWindow.performMiniaturize(_:)),keyEquivalent:"m")
        view.addItem(withTitle:"切换全屏",action:#selector(NSWindow.toggleFullScreen(_:)),keyEquivalent:"f").keyEquivalentModifierMask = [.control,.command]
        NSApp.mainMenu = menu
    }
    @objc func openPanel() { choose() }
    @objc func goHome() { publishHome(search:false) }
    @objc func search() { publishHome(search:true) }
    func publishHome(search: Bool) {
        leave(); publish(); emit(["kind":"home", "search":search]); window.makeFirstResponder(web)
    }
    func choose(replace: String? = nil) {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = replace == nil
        panel.allowedContentTypes = LibraryStore.formats.compactMap { UTType(filenameExtension: $0) }
        panel.prompt = replace == nil ? "打开" : "重新定位"
        panel.beginSheetModal(for:window) { [weak self] response in
            if response == .OK { self?.enqueue(panel.urls, replace:replace) }
        }
    }
}

extension App: NSMenuDelegate {
    func menuNeedsUpdate(_ menu: NSMenu) {
        menu.removeAllItems()
        for book in library.books.filter({ $0.last > 0 }).sorted(by: { $0.last > $1.last }).prefix(12) {
            let item = menu.addItem(withTitle:book.file, action:#selector(openRecent(_:)),keyEquivalent:"")
            item.representedObject = book.id; item.target = self
        }
        if menu.items.isEmpty { menu.addItem(withTitle:"暂无记录",action:nil,keyEquivalent:"") }
    }
    @objc func openRecent(_ sender: NSMenuItem) {
        if let id = sender.representedObject as? String { openBook(id) }
    }
}
