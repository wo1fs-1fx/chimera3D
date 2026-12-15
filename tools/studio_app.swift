// Chimera3D Studio for macOS: a window on the Chimera3D Studio server (python -m chimera3d.studio).
//
// Built by tools/make_mac_app.py with swiftc; that script writes the Chimera3D folder's path into
// Contents/Resources/chimera3d_home.txt. The server runs from that folder's .venv, prints one ready line
// (`CHIMERA3D_STUDIO {"url": ..., "token": ...}`) and stops when this app's pipe to it closes (--parent-pipe), so it
// never outlives the app. Everything the Studio does is in the page the server serves; this file adds what only an
// app can: a window and menus, Open and Save panels with real file paths, Open With / drag and drop / the
// chimera3d://open?file=<path> URL, Reveal in Finder, and asking about unsaved changes before it quits.
//
// Only the page of the server this app started, while that server is running, may drive the app: anything else
// (another page, or another program that took the port after the server stopped) gets no bridge and no navigation.

import AppKit
import UniformTypeIdentifiers
import WebKit

let readyPrefix = "CHIMERA3D_STUDIO "
let modelExtensions: Set<String> = ["c3d", "glb", "gltf", "obj", "ply", "stl", "spz", "splat"]
let pictureExtensions: Set<String> = ["png", "jpg", "jpeg", "webp", "gif"]

func jsString(_ s: String) -> String {
    let data = (try? JSONSerialization.data(withJSONObject: [s], options: [])) ?? Data("[\"\"]".utf8)
    let text = String(decoding: data, as: UTF8.self)
    return String(text.dropFirst().dropLast())          // the JSON string literal inside [ ... ]
}

func htmlEscape(_ s: String) -> String {
    s.replacingOccurrences(of: "&", with: "&amp;").replacingOccurrences(of: "<", with: "&lt;")
        .replacingOccurrences(of: ">", with: "&gt;")
}

/// A picture the page may ask the app to open (a render): an existing regular file with a picture extension, after
/// following symbolic links. Folders, packages and Finder aliases are refused, so nothing a file points at (an app, a
/// script, a .command file) is reached through it; the app then opens it with the default viewer for its type
/// (openPicture), never with whatever the file itself would open in.
func pictureFile(_ path: String) -> URL? {
    let u = URL(fileURLWithPath: path).standardizedFileURL.resolvingSymlinksInPath()
    guard pictureExtensions.contains(u.pathExtension.lowercased()),
          let v = try? u.resourceValues(forKeys: [.isRegularFileKey, .isPackageKey, .isAliasFileKey]),
          v.isRegularFile == true, v.isPackage != true, v.isAliasFile != true else { return nil }
    return u
}

/// What a POST /api/save reply means when quitting: saved only when it is ok and nothing was left out (a format that
/// cannot hold some objects keeps the document unsaved: the reply's left_out names them).
enum SaveOutcome: Equatable {
    case saved
    /// The file on disk is not the one opened or saved, or (rig) writing over it would lose some or all of its rig
    /// (skeleton, animations, shape keys, what rides its bones): replace it? With the reply's seen (the file's state
    /// when the server refused) and key (the open document), which a forced save sends back so that it holds only
    /// while both are still so.
    case conflict(String, seen: String?, key: String?, rig: Bool)
    case notSaved(String, String)               // a title and what the server said
}

/// A document's key as the server's Document.key and the page's docId spell it: kind|scene|source, "null" for none.
func docKey(_ d: [String: Any]) -> String {
    ["kind", "scene", "source"].map { (d[$0] as? String) ?? "null" }.joined(separator: "|")
}

func saveOutcome(_ obj: [String: Any]?) -> SaveOutcome {
    guard let obj = obj else { return .notSaved("The changes were not saved", "The Studio server did not answer.") }
    let message = obj["message"] as? String ?? ""
    if (obj["stale"] as? Bool) == true {        // (another document was opened meanwhile: the server did nothing)
        return .notSaved("Nothing was saved", "Another document is open in the Studio now, so the Save that was asked "
                         + "about was not done.")
    }
    if let kind = obj["conflict"] as? String {
        return .conflict(message, seen: obj["seen"] as? String, key: obj["key"] as? String, rig: kind == "rig")
    }
    if (obj["ok"] as? Bool) == true {
        if let left = obj["left_out"] as? [Any], !left.isEmpty {
            return .notSaved("Some objects are not in the file",
                             message + "\n\nFile > Save As… with .glb keeps them.")
        }
        return .saved
    }
    return .notSaved("The changes were not saved", message.isEmpty ? "The Studio server could not save them." : message)
}

// While the app waits to quit (applicationShouldTerminate answered .terminateLater) its run loop runs in the
// modal-panel mode. DispatchQueue.main blocks run there only when that wait is not itself inside a main-queue block,
// and a quit started from the close button is (windowShouldClose hands it to the main queue). So everything a quit
// waits on hops to the main thread and waits with these, which run in that mode in every case.
let quitModes: [RunLoop.Mode] = [.default, .modalPanel, .eventTracking]

func onMain(_ block: @escaping () -> Void) {
    RunLoop.main.perform(inModes: quitModes) { block() }
    CFRunLoopWakeUp(CFRunLoopGetMain())
}

func after(_ seconds: TimeInterval, _ block: @escaping () -> Void) {
    let t = Timer(timeInterval: seconds, repeats: false) { _ in block() }
    for m in quitModes { RunLoop.main.add(t, forMode: m) }
}

// MARK: - the server process

final class StudioServer {
    let home: String
    private(set) var url: URL?
    private(set) var token: String?
    private var process: Process?
    private var toServer: Pipe?
    private var outPipe: Pipe?
    private var errPipe: Pipe?
    private var output = ""
    private var pending = Data()
    private var onReady: ((String?) -> Void)?
    private var stopping = false
    private var exited = false
    /// Called on the main thread when the server ends by itself after it was ready (a crash, a kill, POST
    /// /api/shutdown); never for stop(). The text says how it ended ("exit 1", "signal 9").
    var onExit: ((String) -> Void)?
    /// Called once on the main thread when the server has not printed its ready line after `slowAfter` seconds. It
    /// is still waited for (opening a big scene from a slow drive takes time): a late ready line still calls
    /// start's done(nil).
    var onSlow: ((String) -> Void)?
    /// Past `slowAfter` without its ready line (View > Reload then starts a new server instead of waiting).
    private(set) var slow = false
    static var slowAfter: TimeInterval = 90

    init(home: String) { self.home = home }

    var logTail: String { String(output.suffix(4000)) }
    /// The server's process id while it runs (for logs).
    var pid: Int32? { process?.processIdentifier }
    /// The process is still there (it holds its port, so the page at `url` is really this server's).
    var isRunning: Bool { !exited && (process?.isRunning ?? false) }
    /// Running, and its ready line gave the page's address.
    var isLive: Bool { isRunning && url != nil }

    /// Starts the server; `done(nil)` on the main thread once it is ready, `done(message)` when it cannot start (it
    /// stopped, or could not be run). A slow start calls onSlow and goes on waiting.
    func start(_ done: @escaping (String?) -> Void) {
        let fm = FileManager.default
        guard fm.fileExists(atPath: home + "/chimera3d/studio/__main__.py") else {
            done("Chimera3D is not at \(home) any more (or it has no Studio). Put the folder back, or make the app "
                 + "again from where it is now: <the Chimera3D folder>/.venv/bin/python <the Chimera3D folder>/tools/make_mac_app.py")
            return
        }
        let venv = home + "/.venv/bin/python"
        let p = Process()
        if fm.isExecutableFile(atPath: venv) {
            p.executableURL = URL(fileURLWithPath: venv)
            p.arguments = ["-m", "chimera3d.studio", "--no-browser", "--port", "0", "--parent-pipe"]
        } else {
            p.executableURL = URL(fileURLWithPath: "/usr/bin/env")
            p.arguments = ["python3", "-m", "chimera3d.studio", "--no-browser", "--port", "0", "--parent-pipe"]
        }
        p.currentDirectoryURL = URL(fileURLWithPath: home)
        var env = ProcessInfo.processInfo.environment
        env["PYTHONPATH"] = home + (env["PYTHONPATH"].map { ":" + $0 } ?? "")
        env["PYTHONUNBUFFERED"] = "1"
        p.environment = env
        let input = Pipe(), out = Pipe(), err = Pipe()
        p.standardInput = input
        p.standardOutput = out
        p.standardError = err
        onReady = done
        // At end of file availableData is empty and the handler would be called again at once, for ever: stop it.
        out.fileHandleForReading.readabilityHandler = { [weak self] h in
            let data = h.availableData
            if data.isEmpty { h.readabilityHandler = nil; return }
            DispatchQueue.main.async { self?.took(data, isStdout: true) }
        }
        err.fileHandleForReading.readabilityHandler = { [weak self] h in
            let data = h.availableData
            if data.isEmpty { h.readabilityHandler = nil; return }
            DispatchQueue.main.async { self?.took(data, isStdout: false) }
        }
        p.terminationHandler = { [weak self] proc in
            let how = proc.terminationReason == .uncaughtSignal ? "signal \(proc.terminationStatus)"
                                                               : "exit \(proc.terminationStatus)"
            DispatchQueue.main.async {
                guard let self = self else { return }
                self.exited = true
                // (a moment for the last lines it printed to arrive, so the log shown has them)
                DispatchQueue.main.asyncAfter(deadline: .now() + 0.3) {
                    self.clearHandlers()
                    if let ready = self.onReady {
                        self.onReady = nil
                        ready("The Studio server stopped (\(how)) before it was ready.")
                    } else if !self.stopping {
                        self.onExit?(how)
                    }
                }
            }
        }
        do {
            try p.run()
        } catch {
            onReady = nil
            clearHandlers()
            done("Could not start Python for the Studio: \(error.localizedDescription)")
            return
        }
        process = p
        toServer = input
        outPipe = out
        errPipe = err
        let limit = StudioServer.slowAfter
        DispatchQueue.main.asyncAfter(deadline: .now() + limit) { [weak self] in
            guard let self = self, self.onReady != nil, !self.stopping, !self.exited else { return }
            self.slow = true
            self.onSlow?("The Studio server has not started within \(Int(limit)) seconds.")
        }
    }

    private func took(_ data: Data, isStdout: Bool) {
        if data.isEmpty { return }
        let text = String(decoding: data, as: UTF8.self)
        output += text
        if output.count > 64_000 { output = String(output.suffix(32_000)) }
        guard isStdout, onReady != nil else { return }
        pending.append(data)
        while let nl = pending.firstIndex(of: 0x0A) {
            let line = String(decoding: pending[pending.startIndex..<nl], as: UTF8.self)
            pending.removeSubrange(pending.startIndex...nl)
            guard line.hasPrefix(readyPrefix),
                  let json = line.dropFirst(readyPrefix.count).data(using: .utf8),
                  let obj = try? JSONSerialization.jsonObject(with: json) as? [String: Any],
                  let u = obj["url"] as? String, let t = obj["token"] as? String, let parsed = URL(string: u)
            else { continue }
            url = parsed
            token = t
            slow = false
            let ready = onReady
            onReady = nil
            ready?(nil)
            return
        }
    }

    private func clearHandlers() {
        outPipe?.fileHandleForReading.readabilityHandler = nil
        errPipe?.fileHandleForReading.readabilityHandler = nil
    }

    func stop() {
        stopping = true
        onReady = nil
        onExit = nil
        onSlow = nil
        try? toServer?.fileHandleForWriting.close()      // the server stops when this pipe closes
        if let p = process, p.isRunning {
            // Before its ready line the server neither reads that pipe nor handles SIGTERM (whose default ends it at
            // once; its file writes are whole-file replaces): end a server that is still starting straight away.
            if url == nil { p.terminate() }
            let deadline = Date().addingTimeInterval(3)
            while p.isRunning && Date() < deadline { usleep(50_000) }
            if p.isRunning { p.terminate() }
        }
        clearHandlers()
        process = nil
    }
}

// MARK: - a web view that takes dropped model files as paths

final class StudioWebView: WKWebView {
    var onDropFiles: (([String]) -> Void)?

    /// WebKit's own context menu offers Back and Forward once a Reload has left an earlier page in the history; the
    /// window never goes there (the navigation policy refuses it), so the items are not offered.
    override func willOpenMenu(_ menu: NSMenu, with event: NSEvent) {
        let history: Set<String> = ["WKMenuItemIdentifierGoBack", "WKMenuItemIdentifierGoForward"]
        for item in menu.items where history.contains(item.identifier?.rawValue ?? "") { menu.removeItem(item) }
        super.willOpenMenu(menu, with: event)
    }

    private func modelPaths(_ info: NSDraggingInfo) -> [String] {
        let urls = info.draggingPasteboard.readObjects(forClasses: [NSURL.self],
                                                        options: [.urlReadingFileURLsOnly: true]) as? [URL] ?? []
        return urls.filter { modelExtensions.contains($0.pathExtension.lowercased()) }.map { $0.path }
    }

    override func draggingEntered(_ sender: NSDraggingInfo) -> NSDragOperation {
        modelPaths(sender).isEmpty ? super.draggingEntered(sender) : .copy
    }

    override func draggingUpdated(_ sender: NSDraggingInfo) -> NSDragOperation {
        modelPaths(sender).isEmpty ? super.draggingUpdated(sender) : .copy
    }

    override func performDragOperation(_ sender: NSDraggingInfo) -> Bool {
        let paths = modelPaths(sender)
        if paths.isEmpty { return super.performDragOperation(sender) }
        onDropFiles?(paths)
        return true
    }
}

// MARK: - the app

final class AppDelegate: NSObject, NSApplicationDelegate, NSWindowDelegate, WKScriptMessageHandler,
                         WKNavigationDelegate, WKUIDelegate {
    var window: NSWindow!
    var web: StudioWebView!
    var server: StudioServer?
    var pageReady = false
    var queuedOpen: String?
    var lastDocPath: String?                    // the open document, from the page's 'title' message
    var home = ""
    var quitConfirmed = false                   // unsaved changes were dealt with: quit without asking again
    var quitAsking = false                      // a quit waits for its answer (its check, its question, its Save)
    var quitWhenSaved = false                   // a quit-time Save outlived saveForQuitLimit: quit once it is saved
    /// How the app quits by itself, and how it answers a waiting quit (the tests' harness puts stand-ins here). Only
    /// quitApp() and finishQuit() call them.
    var endApp: () -> Void = { NSApp.terminate(nil) }
    var replyQuit: (Bool) -> Void = { NSApp.reply(toApplicationShouldTerminate: $0) }
    private var loadCount = 0                   // each page load's address differs (?load=N): a real new document
    lazy var session = URLSession(configuration: .ephemeral)
    /// How long a Save chosen while quitting may keep the quit (and a logout) waiting.
    static var saveForQuitLimit: TimeInterval = 60

    func applicationDidFinishLaunching(_ notification: Notification) {
        buildMenus()
        let config = WKWebViewConfiguration()
        // Nothing the page keeps has to outlive a launch: its key comes in the address (and sessionStorage for a
        // reload), its settings are kept by the server. Each launch has a new port, so a persistent store would only
        // gather one dead origin's storage per launch.
        config.websiteDataStore = .nonPersistent()
        clearOldWebData()
        config.userContentController.add(self, name: "studio")
        config.preferences.setValue(true, forKey: "developerExtrasEnabled")
        web = StudioWebView(frame: NSRect(x: 0, y: 0, width: 1280, height: 800), configuration: config)
        web.navigationDelegate = self
        web.uiDelegate = self
        if #available(macOS 13.3, *) { web.isInspectable = true }
        web.onDropFiles = { [weak self] paths in if let p = paths.first { self?.openPath(p) } }
        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1280, height: 800),
                          styleMask: [.titled, .closable, .miniaturizable, .resizable], backing: .buffered, defer: false)
        window.title = "Chimera3D Studio"
        window.minSize = NSSize(width: 900, height: 600)
        window.tabbingMode = .disallowed
        window.contentView = web
        window.delegate = self
        window.center()
        window.setFrameAutosaveName("Chimera3DStudioWindow")
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)

        let res = Bundle.main.resourcePath ?? ""
        home = ((try? String(contentsOfFile: res + "/chimera3d_home.txt", encoding: .utf8)) ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        startServer()
    }

    /// Earlier versions kept the page's storage in the app's persistent WebKit store, one origin per launch: remove it
    /// (the app only ever showed its own 127.0.0.1 pages; links open in the browser).
    func clearOldWebData() {
        guard let id = Bundle.main.bundleIdentifier else { return }
        let lib = FileManager.default.urls(for: .libraryDirectory, in: .userDomainMask).first
        guard let folder = lib?.appendingPathComponent("WebKit/" + id),
              FileManager.default.fileExists(atPath: folder.path) else { return }   // (nothing there: nothing to make)
        WKWebsiteDataStore.default().removeData(ofTypes: WKWebsiteDataStore.allWebsiteDataTypes(),
                                                modifiedSince: .distantPast) { }
    }

    // MARK: the server: start, page, stop, restart

    func startServer() {
        pageReady = false
        setSavingNote(nil)
        server?.stop()
        let srv = StudioServer(home: home)
        server = srv
        showMessage("Starting Chimera3D Studio…", detail: "")
        srv.onExit = { [weak self, weak srv] how in
            guard let self = self, let srv = srv, srv === self.server else { return }
            self.serverStopped("The Studio server stopped (\(how))", log: srv.logTail)
        }
        srv.onSlow = { [weak self, weak srv] _ in
            guard let self = self, let srv = srv, srv === self.server else { return }
            self.showStarting(srv)
        }
        srv.start { [weak self, weak srv] problem in
            guard let self = self, let srv = srv, srv === self.server else { return }
            if let problem = problem {
                self.showMessage("Chimera3D Studio could not start",
                                 detail: problem + "\n\n" + srv.logTail + "\n\nView > Reload (⌘R) tries again.")
                return
            }
            self.loadPage()
        }
    }

    /// The live server's page, as a new document every time: the address differs in its query (load=N), so it is never
    /// taken for a jump within the page already showing (whose address lost its #token when it started). The key
    /// travels in the #fragment, never to the server.
    func loadPage() {
        guard let srv = server, srv.isLive, let url = srv.url, let token = srv.token,
              var comps = URLComponents(url: url, resolvingAgainstBaseURL: false) else { return }
        pageReady = false
        loadCount += 1
        comps.queryItems = [URLQueryItem(name: "app", value: "mac"), URLQueryItem(name: "load", value: String(loadCount))]
        comps.fragment = "token=" + token
        if let u = comps.url { web.load(URLRequest(url: u)) }
    }

    /// The server ended by itself: the page cannot work, and its address may soon belong to another program, so the
    /// window shows the log and offers to start the server again (on a new port, with a new key).
    func serverStopped(_ title: String, log: String) {
        pageReady = false
        window.isDocumentEdited = false
        showMessage(title, detail: log + "\n\nView > Reload (⌘R) starts it again.")
        let a = NSAlert()
        a.messageText = title + "."
        a.informativeText = "The Studio cannot work without it. Restart starts it again and opens your document again "
            + "if it is on disk; changes you had not saved to a model file may be lost."
        a.addButton(withTitle: "Restart")
        a.addButton(withTitle: "Not Now")
        a.beginSheetModal(for: window) { [weak self] r in
            if r == .alertFirstButtonReturn { self?.restartServer() }
        }
    }

    func restartServer() {
        if queuedOpen == nil, let p = lastDocPath, FileManager.default.fileExists(atPath: p) { queuedOpen = p }
        startServer()
    }

    /// What the window says while a server starts. View > Reload replaces a server only once it is past the slow
    /// limit (doReload), so only then does the window offer it (with the log); before that the page simply comes once
    /// the server is ready.
    func showStarting(_ srv: StudioServer) {
        if srv.slow {
            showMessage("Chimera3D Studio is slow to start",
                        detail: "The Studio server has not started within \(Int(StudioServer.slowAfter)) seconds. It may "
                            + "still be opening a big scene from a slow drive: the window opens it when it is ready. "
                            + "View > Reload (⌘R) starts it again.\n\n" + srv.logTail)
        } else {
            showMessage("Chimera3D Studio is still starting", detail: "The window opens it when it is ready.")
        }
    }

    // MARK: is it our page?

    /// http://127.0.0.1:<port> of the server this app started, while that server is still running.
    func isOurs(scheme: String?, host: String?, port: Int?) -> Bool {
        guard let srv = server, srv.isLive, let ours = srv.url else { return false }
        return scheme == ours.scheme && host == ours.host && port != nil && port == ours.port
    }

    func isOurs(_ url: URL?) -> Bool {
        guard let u = url else { return false }
        return isOurs(scheme: u.scheme, host: u.host, port: u.port)
    }

    /// A message from the main frame of our server's page (not a frame inside it, another page, or a page that took
    /// the port after our server stopped).
    func isFromOurPage(_ frame: WKFrameInfo) -> Bool {
        guard frame.isMainFrame else { return false }
        let o = frame.securityOrigin
        return isOurs(scheme: o.protocol, host: o.host, port: o.port)
    }

    // MARK: quitting (one place asks about unsaved changes: closing the only window quits too)

    /// The close button and File > Close Window quit (the only window), through applicationShouldTerminate's check.
    /// While a quit already waits (its check, its question, its Save), AppKit would take another terminate as "quit
    /// now" without asking again: closing then only brings the window forward, and the waiting quit goes on.
    func windowShouldClose(_ sender: NSWindow) -> Bool {
        if quitAsking { bringWindowForward(); return false }
        DispatchQueue.main.async { [weak self] in self?.quitApp() }
        return false
    }

    /// Every quit the app starts by itself: never while a quit waits for its answer (see windowShouldClose), and
    /// always through applicationShouldTerminate, which asks about unsaved changes.
    func quitApp() {
        if quitAsking { bringWindowForward(); return }
        endApp()
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        if quitConfirmed { return .terminateNow }
        quitWhenSaved = false                   // (a new quit decides by itself: a late quit-time Save leaves it alone)
        guard let srv = server, srv.isLive else { return .terminateNow }      // no document open: nothing to save
        // (the Quit item is off while a quit waits, and the app never terminates then: kept only as a safety net)
        if quitAsking { return .terminateCancel }
        quitAsking = true
        unsavedChanges { [weak self] in self?.settleQuit($0) }
        return .terminateLater
    }

    /// Answers the waiting quit from what the unsaved-changes check found.
    func settleQuit(_ answer: Unsaved) {
        switch answer {
        case .clean: finishQuit(true)
        case .dirty(let name, let key): askToSave(name, key: key)
        case .asking:                           // the page waits on a question to the person: they answer, then quit
            finishQuit(false)
            bringWindowForward()
        case .unknown: askQuitAnyway()
        }
    }

    func applicationWillTerminate(_ notification: Notification) { server?.stop() }

    /// What the unsaved-changes check found. dirty: the document's name and key (kind|scene|source, as the server's
    /// Document.key and the page's docId spell it; nil when the page did not say), so that its Save writes that
    /// document only.
    enum Unsaved { case clean, dirty(String, key: String?), asking, unknown }

    /// How long the unsaved-changes check waits for an answer (an edit may wait in the page's queue behind a long Save,
    /// Export or Render, and the server answers only once such a command has ended) before the person is asked; the
    /// answer, when it comes later, still settles the quit.
    static var quitCheckLimit: TimeInterval = 15
    var quitCheckSeq = 0                        // each unsaved-changes check
    var notAnswering: (alert: NSAlert, check: Int)?   // the "not answering" question while it is up, and its check

    /// Does a model file have unsaved changes? The page answers: it commits a number still being typed and waits for
    /// edits on their way to the server; `asking` when a question of its own is open (an edit waits on the person's
    /// answer). After 5 s the server's /api/state is asked too, as a shortcut: its "unsaved" answers at once, but its
    /// "saved" never counts while the page checks (it cannot see an edit still waiting there). When no page can answer
    /// (not loaded, gone away, its call failed), the server does (serverAnswer). When nothing has answered within
    /// quitCheckLimit, the answer is unknown: the person is asked, and the answer that comes later still settles the
    /// quit while that question is up.
    func unsavedChanges(_ done: @escaping (Unsaved) -> Void) {
        quitCheckSeq += 1
        let check = quitCheckSeq
        var answered = false, pageChecking = false, pageWent = false, serverAsked = false, serverAnswering = false
        let answer: (Unsaved) -> Void = { u in
            if answered { return }
            answered = true
            done(u)
        }
        after(AppDelegate.quitCheckLimit) { answer(.unknown) }       // (nothing has answered: the person is asked)
        let serverAnswers = { [weak self] in                         // (no page can answer: the server does, once)
            guard let self = self, !serverAnswering else { return }
            serverAnswering = true
            self.serverAnswer(check: check, answered: { answered }, answer: answer)
        }
        guard pageReady, isOurs(web.url) else { serverAnswers(); return }
        pageChecking = true
        pageWaitSeq += 1
        let wait = pageWaitSeq
        pageWaits[wait] = {                     // (another document starts to load: the server answers for this one)
            pageWent = true
            pageChecking = false
            serverAnswers()
        }
        after(5) { [weak self] in               // (the shortcut: a model the server holds unsaved needs no more waiting)
            guard let self = self, pageChecking, !answered, !serverAsked else { return }
            serverAsked = true
            self.serverJSON("api/state", post: nil, timeout: 4) { obj in
                if let d = obj?["doc"] as? [String: Any], (d["kind"] as? String) == "file", (d["dirty"] as? Bool) == true {
                    answer(.dirty(d["name"] as? String ?? "the model", key: docKey(d)))
                }
            }
        }
        web.callAsyncJavaScript("return await window.studioNative.quitCheck()", arguments: [:], in: nil,
                                in: .page) { [weak self] r in
            self?.pageWaits[wait] = nil
            if pageWent { return }
            pageChecking = false
            guard case .success(let v) = r, let d = v as? [String: Any] else { serverAnswers(); return }   // (it crashed)
            let u: Unsaved = (d["asking"] as? Bool) == true ? .asking
                : (d["dirty"] as? Bool) == true ? .dirty(d["name"] as? String ?? "the model", key: d["doc"] as? String)
                : .clean
            guard answered, let self = self else { answer(u); return }
            // (late: it settles the "not answering" question; one still waiting behind another sheet is left to the
            // server, which answers it once it shows)
            if !self.settleLate(u, check: check) && self.notAnswering?.check == check { serverAnswers() }
        }
    }

    /// The server's answer for an unsaved-changes check that no page can answer: GET /api/state waits for the
    /// document's lock, that is, until a long Save, Export or Render has ended (no page holds unsent edits then: the
    /// one asked is gone or was never ready). It answers the check, or settles its "not answering" question if that
    /// came first; no answer from it is unknown. While that question is up, a live server is asked again when it gave
    /// no answer, or when the question still waits behind another sheet.
    func serverAnswer(check: Int, answered: @escaping () -> Bool, answer: @escaping (Unsaved) -> Void) {
        serverJSON("api/state", post: nil, timeout: 600) { [weak self] obj in
            guard let self = self else { return }
            if let d = obj?["doc"] as? [String: Any] {
                let dirty = (d["kind"] as? String) == "file" && (d["dirty"] as? Bool) == true
                let u: Unsaved = dirty ? .dirty(d["name"] as? String ?? "the model", key: docKey(d)) : .clean
                if !answered() { answer(u); return }
                if self.settleLate(u, check: check) { return }
            } else if !answered() {
                answer(.unknown)
            }
            guard self.notAnswering?.check == check, self.server?.isLive == true else { return }
            after(2) { [weak self] in self?.serverAnswer(check: check, answered: answered, answer: answer) }
        }
    }

    /// An answer that came after its check gave up: while that check's "not answering" question is the sheet shown
    /// (not one waiting behind another sheet), the question goes and the answer settles the quit after all (true).
    /// Cancel or Quit Anyway, once chosen, wins.
    @discardableResult
    func settleLate(_ u: Unsaved, check: Int) -> Bool {
        guard let na = notAnswering, na.check == check, quitAsking, window.attachedSheet === na.alert.window else {
            return false
        }
        notAnswering = nil
        window.endSheet(na.alert.window)
        settleQuit(u)
        return true
    }

    func finishQuit(_ ok: Bool) {
        quitAsking = false
        if ok { quitConfirmed = true }
        replyQuit(ok)
    }

    func bringWindowForward() {
        NSApp.activate(ignoringOtherApps: true)
        guard let w = window else { return }
        if w.isMiniaturized { w.deminiaturize(nil) }
        w.makeKeyAndOrderFront(nil)
    }

    /// The quit's question about a model with unsaved changes. Its Save writes that document only (key): when another
    /// one was opened meanwhile (by another client), nothing is saved and the quit is called off, saying so.
    func askToSave(_ name: String, key: String?) {
        let path = lastDocPath                  // (the file the window shows: the one asked about when key ends with it)
        bringWindowForward()
        let a = NSAlert()
        a.messageText = "Do you want to save the changes you made to “\(name)”?"
        a.informativeText = "Your changes will be lost if you don't save them."
        a.addButton(withTitle: "Save")
        a.addButton(withTitle: "Cancel")
        let dont = a.addButton(withTitle: "Don't Save")
        dont.keyEquivalent = "d"
        dont.keyEquivalentModifierMask = [.command]
        a.beginSheetModal(for: window) { [weak self] r in
            guard let self = self else { return }
            switch r {
            case .alertFirstButtonReturn:
                // The quit stays pending while it saves (as a document app's does): a logout, restart or shutdown
                // goes on once the file is saved, and stops (the app stays open) when it is not. All of this runs in
                // the run-loop mode the pending quit uses: web view callbacks, sheets, onMain and after().
                self.saveForQuit(doc: key, name: name, path: path) { [weak self] saved in self?.quitAfterSave(saved) }
            case .alertThirdButtonReturn:
                self.finishQuit(true)
            default:
                self.finishQuit(false)
            }
        }
    }

    /// After a quit-time Save: not saved, the quit is called off (the app stays open and the page or a sheet says
    /// why); saved, the document is checked again before the app quits, so a change made while it saved is asked about.
    func quitAfterSave(_ saved: Bool) {
        guard saved else { finishQuit(false); return }
        unsavedChanges { [weak self] in self?.settleQuit($0) }
    }

    func askQuitAnyway() {
        bringWindowForward()
        let a = NSAlert()
        a.messageText = "Chimera3D Studio is not answering"
        a.informativeText = "A command may still be running, so the app cannot tell whether a model file has unsaved "
            + "changes. If you quit now, unsaved changes are lost. (If the command ends while this is open, the app "
            + "goes on by itself.)"
        a.addButton(withTitle: "Cancel")
        a.addButton(withTitle: "Quit Anyway")
        notAnswering = (a, quitCheckSeq)
        a.beginSheetModal(for: window) { [weak self] r in
            guard let self = self, self.notAnswering?.alert === a else { return }   // (the page's late answer settled it)
            self.notAnswering = nil
            self.finishQuit(r == .alertSecondButtonReturn)
        }
    }

    /// Save while the quit waits, of the document the question named (doc): done(true) once the file is saved,
    /// done(false) when it is not (the person chose Cancel in the page's own question, the format left objects out,
    /// another document was opened meanwhile, or it failed: the page or a sheet says why). A
    /// save that has not finished after saveForQuitLimit seconds hands the quit (and a logout) back to the person, and
    /// the window says it is still saving. If it then saves after all, the app quits as if asked again: the usual
    /// check asks about anything changed since. A quit the person started (or answered) meanwhile decides instead.
    /// If the page goes away before it answers (a crash, View > Reload, WebKit's own Reload, the app's own message
    /// page), its answer no longer counts (a request the navigation cut off reads as not saved while the server goes on
    /// writing the file, and a page kept in WebKit's back/forward cache never answers): the server answers for it.
    func saveForQuit(doc: String?, name: String, path: String? = nil, _ done: @escaping (Bool) -> Void) {
        var replied = false
        let finish: (Bool) -> Void = { [weak self] saved in
            if !replied { replied = true; done(saved); return }
            guard let self = self else { return }
            self.setSavingNote(nil)
            if self.quitWhenSaved {                                               // (it ended after the limit)
                self.quitWhenSaved = false
                if saved { onMain { [weak self] in self?.quitApp() } }   // (out of the web view's callback; asks as any quit does)
            }
        }
        after(AppDelegate.saveForQuitLimit) { [weak self] in
            guard !replied, let self = self else { return }
            replied = true
            self.quitWhenSaved = true
            let waiting = "Waiting for your answer in the window: the app quits once the file is written (and asks "
                + "first if you change something meanwhile)"
            self.setSavingNote(self.window.attachedSheet != nil ? waiting
                : "Still saving: the app quits once the file is written (and asks first if you change something "
                + "meanwhile)")
            done(false)
            // (a question of the page's, such as Save's about a skeleton, may be what the Save waits on)
            self.web.evaluateJavaScript("!!(window.studioNative && window.studioNative.asking && "
                                        + "window.studioNative.asking())") { [weak self] v, _ in
                guard let self = self, self.quitWhenSaved, (v as? Bool) == true else { return }
                self.setSavingNote(waiting)
            }
        }
        guard pageReady, isOurs(web.url) else { serverSave(force: false, doc: doc, finish); return }
        var pageDone = false
        pageWaitSeq += 1
        let wait = pageWaitSeq
        let gone: () -> Void = { [weak self] in
            guard !pageDone else { return }
            pageDone = true
            guard let self = self else { finish(false); return }
            self.pageWaits[wait] = nil
            self.pageSaveGone(doc: doc, name: name, path: path, handedBack: { replied }, finish)
        }
        pageWaits[wait] = gone                  // (pageGoing calls it when another document starts to load)
        // (the page saves that document only: another one open by then is not saved, and the page says so)
        web.callAsyncJavaScript("return await window.studioNative.save(doc)", arguments: ["doc": doc ?? NSNull()],
                                in: nil, in: .page) { [weak self] r in
            guard !pageDone else { return }     // (the page was going away: the server answered for it)
            guard case .success(let v) = r else { gone(); return }   // (WebKit gave up on the call: it crashed)
            pageDone = true
            self?.pageWaits[wait] = nil
            finish((v as? Bool) == true)
        }
    }

    /// What to do, for each quit-time call still waiting on the page's answer (the unsaved-changes check, a Save), if
    /// the page goes away first; by number.
    var pageWaits: [Int: () -> Void] = [:]
    var pageWaitSeq = 0

    /// The window's document is going away (a Reload, WebKit's own Reload, the app's own message page): it answers
    /// nothing more (a page kept in WebKit's back/forward cache never does), so every quit-time call still waiting on
    /// it is answered by the server instead.
    func pageGoing() {
        let waiting = pageWaits
        pageWaits = [:]
        for k in waiting.keys.sorted() { waiting[k]?() }
    }

    /// A quit-time Save whose page went away before it answered: the server says what became of it (once a write in
    /// progress has ended). Written (that document, doc, is open and not unsaved any more), it is saved. Not written,
    /// the server saves it while the quit waits (asking about a file that changed on disk), but not once the quit was
    /// handed back: nothing is saved behind the person's back then, and the window stops saying it is still saving.
    /// The person's own Save As keeps it the same document: the server lists its earlier keys (doc's was). When
    /// another document is open by then (another program opened it), the server cannot say whether the page's Save
    /// was written before that: nothing is sent (it could only be refused) and nothing is claimed; the quit is called
    /// off with a sheet that names what is open now and says the app cannot tell (name: the document the question
    /// named; path: its file, as the window showed it then). Whether that is the asked file opened again is told by
    /// its path, which the question's key ends with, never by its name (another folder can hold a file of the same
    /// name: then each one's folder is named too).
    func pageSaveGone(doc: String?, name: String, path: String? = nil, handedBack: @escaping () -> Bool,
                      _ finish: @escaping (Bool) -> Void) {
        serverJSON("api/state", post: nil, timeout: 600) { [weak self] obj in
            if let d = obj?["doc"] as? [String: Any] {
                let was = d["was"] as? [String] ?? []
                let same = doc.map { docKey(d) == $0 || was.contains($0) } ?? true
                if same && (d["dirty"] as? Bool) == false { finish(true); return }
                if !same {
                    guard let self = self, !handedBack() else { finish(false); return }
                    let now = d["name"] as? String ?? ""
                    let src = d["source"] as? String ?? ""
                    let endsKey = { (p: String) -> Bool in !p.isEmpty && (doc?.hasSuffix("|" + p) ?? false) }
                    let reopened = (d["kind"] as? String) == "file" && endsKey(src)    // (the asked file itself)
                    let twins = !now.isEmpty && now == name             // (two files of one name: say where each is)
                    let inFolder = { (p: String?) -> String in
                        guard let p = p, !p.isEmpty else { return "" }
                        let folder = (p as NSString).deletingLastPathComponent as NSString
                        return " (in " + folder.abbreviatingWithTildeInPath + ")"
                    }
                    let asked = path.flatMap { endsKey($0) ? $0 : nil }
                    self.bringWindowForward()
                    let a = NSAlert()
                    a.messageText = "The Studio cannot tell whether “\(name)” was saved"
                    a.informativeText = (reopened
                        ? "“\(name)” was opened again in the Studio meanwhile, so the app cannot tell whether your "
                            + "changes were saved before that."
                        : (now.isEmpty ? "Another document" : "“\(now)”" + (twins ? inFolder(src) : ""))
                            + " is open in the Studio now, and the app cannot tell whether your changes to "
                            + "“\(name)”" + (twins ? inFolder(asked) : "") + " were saved before it opened.")
                        + " The quit was called off."
                    a.addButton(withTitle: "OK")
                    a.beginSheetModal(for: self.window) { _ in finish(false) }
                    return
                }
            }
            guard let self = self, !handedBack() else { finish(false); return }
            self.serverSave(force: false, doc: doc, finish)
        }
    }

    /// The window's subtitle while a quit-time Save goes on after the quit was handed back (nil clears it).
    func setSavingNote(_ text: String?) {
        guard let w = window else { return }
        w.subtitle = text ?? ""
    }

    /// POST /api/save straight to the server (the page is not there to do it); done(true) when it is saved. doc: the
    /// document it is for (sent whenever known), so that when another one is open by then nothing is saved and a sheet
    /// says so. A file that changed on disk, or one with a skeleton that writing over it loses, is asked about first.
    /// Replace It sends back what that question was about
    /// (the reply's seen and key), so it replaces only the file as the question saw it, of the document that was open:
    /// a file that changed again is asked about again.
    func serverSave(force: Bool, seen: String? = nil, doc: String? = nil, _ done: @escaping (Bool) -> Void) {
        var body: [String: Any] = [:]
        if force {
            body["force"] = true
            if let s = seen { body["seen"] = s }
        }
        if let k = doc { body["doc"] = k }      // (that document only: another one open by then is not saved)
        serverJSON("api/save", post: body, timeout: 600) { [weak self] obj in
            guard let self = self else { done(false); return }
            switch saveOutcome(obj) {
            case .saved:
                done(true)
            case .conflict(let message, let seen, let key, let rig):
                self.bringWindowForward()
                let a = NSAlert()
                // (the server's message says what is lost: a skeleton is named in any question about such a file)
                a.messageText = force ? "The file on disk changed again"
                    : rig ? "Replace the file? Some or all of its rig would be lost"
                    : "The file on disk is not the one you opened"
                a.informativeText = message
                a.addButton(withTitle: "Cancel")
                a.addButton(withTitle: "Replace It")
                a.beginSheetModal(for: self.window) { r in
                    if r == .alertSecondButtonReturn { self.serverSave(force: true, seen: seen, doc: key ?? doc, done) }
                    else { done(false) }
                }
            case .notSaved(let title, let message):
                self.bringWindowForward()
                let a = NSAlert()
                a.messageText = title
                a.informativeText = message
                a.addButton(withTitle: "OK")
                a.beginSheetModal(for: self.window) { _ in done(false) }
            }
        }
    }

    /// One JSON call to the live server with its key; `done(nil)` when it does not answer in time. The answer
    /// arrives on the main thread, also while the app waits to quit.
    func serverJSON(_ path: String, post: [String: Any]?, timeout: TimeInterval,
                    _ done: @escaping ([String: Any]?) -> Void) {
        guard let srv = server, srv.isLive, let base = srv.url, let token = srv.token,
              let u = URL(string: path, relativeTo: base)?.absoluteURL else { done(nil); return }
        var req = URLRequest(url: u)
        req.timeoutInterval = timeout
        req.cachePolicy = .reloadIgnoringLocalCacheData
        req.setValue(token, forHTTPHeaderField: "X-C3D-Token")
        if let body = post {
            req.httpMethod = "POST"
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            req.httpBody = try? JSONSerialization.data(withJSONObject: body)
        }
        session.dataTask(with: req) { data, _, _ in
            let obj = data.flatMap { try? JSONSerialization.jsonObject(with: $0) as? [String: Any] }
            onMain { done(obj) }
        }.resume()
    }

    // MARK: opening files

    // Open With, a file dropped on the Dock icon, and chimera3d://open?file=<path>
    func application(_ application: NSApplication, open urls: [URL]) {
        for url in urls {
            if url.isFileURL {
                openPath(url.path)
            } else if url.scheme?.lowercased() == "chimera3d" {
                let items = URLComponents(url: url, resolvingAgainstBaseURL: false)?.queryItems ?? []
                if let file = items.first(where: { $0.name == "file" || $0.name == "path" })?.value, !file.isEmpty {
                    openPath((file as NSString).expandingTildeInPath)
                } else {
                    NSApp.activate(ignoringOtherApps: true)
                }
            }
        }
    }

    func openPath(_ path: String) {
        NSApp.activate(ignoringOtherApps: true)
        window?.makeKeyAndOrderFront(nil)
        guard pageReady, isOurs(web.url) else { queuedOpen = path; return }
        web.evaluateJavaScript("window.studioNative && window.studioNative.openPath(\(jsString(path)))")
    }

    func menu(_ name: String, _ arg: String? = nil) {
        guard pageReady, isOurs(web.url) else { return }
        let a = arg.map { jsString($0) } ?? "null"
        web.evaluateJavaScript("window.studioNative && window.studioNative.menu(\(jsString(name)), \(a))")
    }

    func showMessage(_ title: String, detail: String) {
        let html = """
        <!doctype html><meta charset="utf-8"><body style="margin:0;background:#17191d;color:#d9dce1;
        font:14px -apple-system,system-ui;display:flex;align-items:center;justify-content:center;height:100vh">
        <div style="max-width:760px;padding:24px"><h2 style="font-weight:600">\(htmlEscape(title))</h2>
        <pre style="white-space:pre-wrap;color:#9aa0aa;font:12px ui-monospace,Menlo">\(htmlEscape(detail))</pre></div>
        """
        web.loadHTMLString(html, baseURL: nil)
    }

    /// Show a file in Finder; one that is not there (yet) shows the nearest folder that is.
    func reveal(_ path: String) {
        let fm = FileManager.default
        if fm.fileExists(atPath: path) {
            NSWorkspace.shared.activateFileViewerSelecting([URL(fileURLWithPath: path)])
            return
        }
        var dir = (path as NSString).deletingLastPathComponent
        while !dir.isEmpty && dir != "/" && !fm.fileExists(atPath: dir) {
            dir = (dir as NSString).deletingLastPathComponent
        }
        if !dir.isEmpty && dir != "/" { NSWorkspace.shared.selectFile(nil, inFileViewerRootedAtPath: dir) }
    }

    // MARK: messages from the page

    func userContentController(_ controller: WKUserContentController, didReceive message: WKScriptMessage) {
        guard isFromOurPage(message.frameInfo),
              let body = message.body as? [String: Any], let type = body["type"] as? String else { return }
        switch type {
        case "ready":
            pageReady = true
            if let p = queuedOpen { queuedOpen = nil; openPath(p) }
        case "open-panel":
            openPanel()
        case "save-panel":
            savePanel(suggested: body["name"] as? String ?? "scene.c3d",
                      folder: body["folder"] as? String, purpose: body["purpose"] as? String ?? "save-as")
        case "reveal":
            if let p = body["path"] as? String, !p.isEmpty { reveal(p) }
        case "open-file":                       // a rendered picture, in the Mac's picture viewer
            if let p = body["path"] as? String, let u = pictureFile(p) { openPicture(u) }
        case "title":
            var name = (body["title"] as? String) ?? (body["name"] as? String) ?? ""
            let dirty = (body["dirty"] as? Bool) == true
            if body["dirty"] != nil, name.hasPrefix("● ") { name = String(name.dropFirst(2)) }   // (the dot shows it)
            window.title = name.isEmpty ? "Chimera3D Studio" : name
            window.isDocumentEdited = dirty
            let p = body["path"] as? String ?? ""
            lastDocPath = p.isEmpty ? nil : p
            window.representedURL = (!p.isEmpty && FileManager.default.fileExists(atPath: p)) ? URL(fileURLWithPath: p) : nil
        default:
            break
        }
    }

    /// A picture in the default viewer for its type (Preview), never in whatever the file itself would open in.
    func openPicture(_ u: URL) {
        guard let type = UTType(filenameExtension: u.pathExtension),
              let viewer = NSWorkspace.shared.urlForApplication(toOpen: type) else { return }
        NSWorkspace.shared.open([u], withApplicationAt: viewer, configuration: NSWorkspace.OpenConfiguration())
    }

    func openPanel() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        panel.message = "Open a Chimera3D scene or a model (.c3d .glb .gltf .obj .ply .stl .spz .splat)"
        panel.allowedContentTypes = modelExtensions.compactMap { UTType(filenameExtension: $0) }
        panel.beginSheetModal(for: window) { [weak self] r in
            if r == .OK, let u = panel.url { self?.openPath(u.path) }
        }
    }

    func savePanel(suggested: String, folder: String?, purpose: String) {
        let panel = NSSavePanel()
        panel.nameFieldStringValue = suggested
        panel.canCreateDirectories = true
        panel.isExtensionHidden = false
        panel.message = "Save as .c3d (the whole scene, for Chimera3D) or .glb .obj .ply .stl (a model file)"
        if let f = folder, FileManager.default.fileExists(atPath: f) { panel.directoryURL = URL(fileURLWithPath: f) }
        panel.beginSheetModal(for: window) { [weak self] r in
            if r == .OK, let u = panel.url { self?.menu(purpose, u.path) }
        }
    }

    // MARK: page loading, links, alerts

    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction,
                 decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
        // The window never steps through history. Each Reload leaves the earlier ?load=N document in WebKit's back and
        // forward cache; going Back (WebKit's context menu, the delete key with nothing selected) would bring that
        // document back, and it never says 'ready' again (didCommit has just cleared pageReady): menus, shortcuts and
        // Open With would go dead.
        if action.navigationType == .backForward { decisionHandler(.cancel); return }
        guard let url = action.request.url else { decisionHandler(.cancel); return }
        // about:blank: the app's own messages (showMessage); otherwise only the page of our running server
        if url.scheme == "about" || isOurs(url) {
            // (a new document: the page going away answers nothing more. Here, before WebKit stops its requests)
            if action.targetFrame?.isMainFrame == true && !sameDocument(action) { pageGoing() }
            decisionHandler(.allow)
            return
        }
        if action.navigationType == .linkActivated || action.targetFrame == nil, ["http", "https"].contains(url.scheme ?? "") {
            NSWorkspace.shared.open(url)            // other links open in the browser
        }
        decisionHandler(.cancel)
    }

    /// A jump to a #fragment within the window's document (it stays).
    func sameDocument(_ action: WKNavigationAction) -> Bool {
        guard action.navigationType != .reload, let to = action.request.url, to.fragment != nil,
              let now = web.url else { return false }
        return to.absoluteString.components(separatedBy: "#")[0] == now.absoluteString.components(separatedBy: "#")[0]
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) { }

    func webView(_ webView: WKWebView, didStartProvisionalNavigation navigation: WKNavigation!) { pageGoing() }

    /// A new document in the window (a load, a reload, the app's own message): only it can say 'ready' again, so the
    /// bridge never keeps talking to a page that is gone, or waits for one that has already said it.
    func webView(_ webView: WKWebView, didCommit navigation: WKNavigation!) {
        pageReady = false
        pageGoing()
    }

    func webView(_ webView: WKWebView, createWebViewWith configuration: WKWebViewConfiguration,
                 for action: WKNavigationAction, windowFeatures: WKWindowFeatures) -> WKWebView? {
        if let url = action.request.url, ["http", "https"].contains(url.scheme ?? "") { NSWorkspace.shared.open(url) }
        return nil
    }

    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        pageReady = false
        if let srv = server, srv.isLive {
            loadPage()
        } else if let srv = server, srv.isRunning {
            showStarting(srv)
        } else {
            showMessage("The Studio server is not running", detail: "View > Reload (⌘R) starts it again.")
        }
    }

    func webView(_ webView: WKWebView, runJavaScriptAlertPanelWithMessage message: String,
                 initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping () -> Void) {
        let a = NSAlert()
        a.messageText = message
        a.addButton(withTitle: "OK")
        a.beginSheetModal(for: window) { _ in completionHandler() }
    }

    func webView(_ webView: WKWebView, runJavaScriptConfirmPanelWithMessage message: String,
                 initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping (Bool) -> Void) {
        let a = NSAlert()
        a.messageText = message
        a.addButton(withTitle: "OK")
        a.addButton(withTitle: "Cancel")
        a.beginSheetModal(for: window) { r in completionHandler(r == .alertFirstButtonReturn) }
    }

    func webView(_ webView: WKWebView, runJavaScriptTextInputPanelWithPrompt prompt: String, defaultText: String?,
                 initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping (String?) -> Void) {
        let a = NSAlert()
        a.messageText = prompt
        let field = NSTextField(frame: NSRect(x: 0, y: 0, width: 280, height: 24))
        field.stringValue = defaultText ?? ""
        a.accessoryView = field
        a.addButton(withTitle: "OK")
        a.addButton(withTitle: "Cancel")
        a.window.initialFirstResponder = field
        a.beginSheetModal(for: window) { r in completionHandler(r == .alertFirstButtonReturn ? field.stringValue : nil) }
    }

    // MARK: menus

    @objc func doOpen(_ s: Any?) { menu("open") }                 // the page's Open dialog ("Choose a file…" inside)
    @objc func doOpenChimera(_ s: Any?) { menu("open-chimera") }
    @objc func doOpenAgents(_ s: Any?) { menu("open-agents-scene") }
    @objc func doSave(_ s: Any?) { menu("save") }
    @objc func doSaveAs(_ s: Any?) { menu("save-as-ask") }
    @objc func doExportBlender(_ s: Any?) { menu("export", "blender") }
    @objc func doExportMixxer(_ s: Any?) { menu("export", "mixxer") }
    @objc func doExportWeb(_ s: Any?) { menu("export", "web") }
    @objc func doReveal(_ s: Any?) { menu("reveal") }
    @objc func doUndo(_ s: Any?) { menu("undo") }
    @objc func doRedo(_ s: Any?) { menu("redo") }
    @objc func doDuplicate(_ s: Any?) { menu("duplicate") }
    @objc func doFrameAll(_ s: Any?) { menu("frame-all") }
    @objc func doFrameSelected(_ s: Any?) { menu("frame-selected") }
    @objc func doRender(_ s: Any?) { menu("render") }
    @objc func doHelp(_ s: Any?) { menu("help") }
    /// The page again, as a new document; a server that stopped, never started or is slow to start is started again.
    @objc func doReload(_ s: Any?) {
        guard let srv = server else { restartServer(); return }
        if srv.isLive {
            loadPage()
        } else if !srv.isRunning || srv.slow {
            restartServer()
        }                                       // (still starting, under the limit: wait for it)
    }

    func buildMenus() {
        let main = NSMenu()
        func item(_ title: String, _ action: Selector?, _ key: String = "", _ mods: NSEvent.ModifierFlags = .command,
                  target: AnyObject? = nil) -> NSMenuItem {
            let i = NSMenuItem(title: title, action: action, keyEquivalent: key)
            i.keyEquivalentModifierMask = mods
            if let t = target { i.target = t } else if action != nil && !isStandard(action!) { i.target = self }
            return i
        }
        func submenu(_ title: String, _ items: [NSMenuItem]) -> NSMenuItem {
            let top = NSMenuItem(title: title, action: nil, keyEquivalent: "")
            let m = NSMenu(title: title)
            items.forEach { m.addItem($0) }
            top.submenu = m
            main.addItem(top)
            return top
        }
        _ = submenu("Chimera3D Studio", [
            item("About Chimera3D Studio", #selector(NSApplication.orderFrontStandardAboutPanel(_:)), "", [], target: NSApp),
            .separator(),
            item("Hide Chimera3D Studio", #selector(NSApplication.hide(_:)), "h", target: NSApp),
            item("Hide Others", #selector(NSApplication.hideOtherApplications(_:)), "h", [.command, .option], target: NSApp),
            item("Show All", #selector(NSApplication.unhideAllApplications(_:)), "", [], target: NSApp),
            .separator(),
            item("Quit Chimera3D Studio", #selector(NSApplication.terminate(_:)), "q", target: NSApp),
        ])
        // the whole scene, into <data>/out (no dialog: the page's own Export menu also has "Only <object>")
        let export = NSMenuItem(title: "Export", action: nil, keyEquivalent: "")
        let em = NSMenu(title: "Export")
        em.addItem(item("For Blender", #selector(doExportBlender(_:)), "e"))
        em.addItem(item("For Mixxer", #selector(doExportMixxer(_:)), "e", [.command, .shift]))
        em.addItem(item("For the Web (Chimera's Chat)", #selector(doExportWeb(_:))))
        export.submenu = em
        _ = submenu("File", [
            item("Open…", #selector(doOpen(_:)), "o"),
            item("Open from Chimera…", #selector(doOpenChimera(_:))),
            item("Open the Agents' Scene", #selector(doOpenAgents(_:)), "o", [.command, .shift]),
            .separator(),
            item("Save", #selector(doSave(_:)), "s"),
            item("Save As…", #selector(doSaveAs(_:)), "s", [.command, .shift]),
            export,
            .separator(),
            item("Show in Finder", #selector(doReveal(_:)), "r", [.command, .shift]),
            .separator(),
            item("Close Window", #selector(NSWindow.performClose(_:)), "w"),
        ])
        _ = submenu("Edit", [
            item("Undo", #selector(doUndo(_:)), "z"),
            item("Redo", #selector(doRedo(_:)), "z", [.command, .shift]),
            .separator(),
            item("Cut", #selector(NSText.cut(_:)), "x"),
            item("Copy", #selector(NSText.copy(_:)), "c"),
            item("Paste", #selector(NSText.paste(_:)), "v"),
            item("Select All", #selector(NSText.selectAll(_:)), "a"),
            .separator(),
            item("Duplicate", #selector(doDuplicate(_:)), "d"),
        ])
        _ = submenu("View", [
            item("Frame All", #selector(doFrameAll(_:)), "0"),
            item("Frame Selected", #selector(doFrameSelected(_:)), "f", [.command, .option]),
            item("Render a Preview", #selector(doRender(_:)), "r", [.command, .option]),
            .separator(),
            item("Reload", #selector(doReload(_:)), "r"),
            item("Enter Full Screen", #selector(NSWindow.toggleFullScreen(_:)), "f", [.command, .control]),
        ])
        let win = submenu("Window", [
            item("Minimize", #selector(NSWindow.performMiniaturize(_:)), "m"),
            item("Zoom", #selector(NSWindow.performZoom(_:)), "", []),
        ])
        NSApp.windowsMenu = win.submenu
        _ = submenu("Help", [item("Chimera3D Studio Help", #selector(doHelp(_:)), "?")])
        NSApp.mainMenu = main
    }

    private func isStandard(_ sel: Selector) -> Bool {
        [#selector(NSText.cut(_:)), #selector(NSText.copy(_:)), #selector(NSText.paste(_:)),
         #selector(NSText.selectAll(_:)), #selector(NSWindow.performClose(_:)), #selector(NSWindow.toggleFullScreen(_:)),
         #selector(NSWindow.performMiniaturize(_:)), #selector(NSWindow.performZoom(_:))].contains(sel)
    }
}

if CommandLine.arguments.contains("--version") {
    print("Chimera3D Studio (macOS app)")
    exit(0)
}
let app = NSApplication.shared
let delegate = AppDelegate()
app.delegate = delegate
app.setActivationPolicy(.regular)
app.run()
