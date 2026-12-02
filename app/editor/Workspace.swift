// Project state shared by the modules: open files, the tree, git, attachments, layout and which
// modules are switched on.
import AppKit
import SwiftUI

enum LayoutMode: String { case chat, ide }

/// View → Zoom and Status Bar: one setting for every window, kept between runs.
final class ViewPrefs: ObservableObject {
    static let shared = ViewPrefs()
    @Published var zoom: Double {
        didSet {
            zoom = min(2.0, max(0.7, (zoom * 10).rounded() / 10))
            UserDefaults.standard.set(zoom, forKey: "editorZoom")
            NotificationCenter.default.post(name: .themeChanged, object: nil)       // repaints the text with the new size
        }
    }
    @Published var statusBar: Bool {
        didSet { UserDefaults.standard.set(statusBar, forKey: "editorStatusBar") }
    }

    init() {
        let z = UserDefaults.standard.double(forKey: "editorZoom")
        zoom = z == 0 ? 1.0 : z
        statusBar = UserDefaults.standard.object(forKey: "editorStatusBar") as? Bool ?? true
    }
}

/// The optional building blocks of the window. Each one is a separate view; switching one off removes it
/// and leaves the others working (e.g. no chat = a plain editor; no git = no Changes tab).
enum ModuleID: String, CaseIterable, Identifiable {
    case files, outline, git, chat, problems, terminal, github, preview, mcp, conductor
    var id: String { rawValue }
    /// Modules that start switched off: they bring a web view / network / external programs, so they are opt-in.
    static let offByDefault: Set<ModuleID> = [.preview, .mcp, .conductor]
    var title: String {
        switch self {
        case .github: return "GitHub"
        case .preview: return "Preview (browser)"
        case .mcp: return "Assistant Tools (MCP)"
        case .conductor: return "Conductor (multi-model)"
        case .files: return "Files"
        case .outline: return "Outline"
        case .git: return "Changes (git)"
        case .chat: return "Assistant"
        case .problems: return "Problems"
        case .terminal: return "Terminal"
        }
    }
}

final class ModuleSettings: ObservableObject {
    /// One set of switches for every window of the editor.
    static let shared = ModuleSettings()
    @Published var enabled: Set<ModuleID>
    private let key = "enabledModules"

    init() {
        if let raw = UserDefaults.standard.array(forKey: key) as? [String] {
            enabled = Set(raw.compactMap(ModuleID.init(rawValue:)))
        } else {
            enabled = Set(ModuleID.allCases).subtracting(ModuleID.offByDefault)
        }
        if !enabled.contains(.files) { enabled.insert(.files) }       // a window without files is not a window
    }
    func isOn(_ m: ModuleID) -> Bool { enabled.contains(m) }
    func toggle(_ m: ModuleID) {
        if m == .files { return }
        if enabled.contains(m) { enabled.remove(m) } else { enabled.insert(m) }
        UserDefaults.standard.set(enabled.map(\.rawValue), forKey: key)
    }
}

/// Keys of the tabs that are not files: characters no project path starts with.
enum TabKeys {
    static let preview = "\u{1}preview"
    static func diff(_ path: String) -> String { "\u{1}diff:" + path }
    static func diffPath(_ key: String) -> String? { key.hasPrefix("\u{1}diff:") ? String(key.dropFirst(6)) : nil }
}

/// What an editor tab holds: a file of the project, the Preview page, or the changes of a file (a diff).
enum TabKind: Equatable { case file, preview, diff }

final class OpenFile: ObservableObject, Identifiable {
    let path: String                       // the file's path; for the other tabs a key no file can have (TabKeys)
    var kind: TabKind = .file
    var title: String?                     // the tab's label when it is not the file's name
    @Published var text: String
    @Published var saved: String
    @Published var mtime: Int64
    @Published var language: String
    @Published var spans: [Span]
    @Published var outline: [Symbol]
    @Published var diagnostics: [Diagnostic] = []     // built-in checks + the language's parser, when run
    @Published var jumpLine: Int?          // set by the outline / search, consumed by the editor
    @Published var readOnlyNote: String?     // a large file shown as its head: nothing to edit, nothing to save
    var deepDiagnostics: [Diagnostic] = []
    var version = 0                        // bumped on every edit; stale analysis results are dropped
    var id: String { path }
    var dirty: Bool { text != saved }

    init(path: String, text: String, mtime: Int64, language: String, spans: [Span], outline: [Symbol]) {
        self.path = path; self.text = text; self.saved = text; self.mtime = mtime
        self.language = language; self.spans = spans; self.outline = outline
    }
}

@MainActor
final class Workspace: ObservableObject {
    let backend = Backend()
    let modules = ModuleSettings.shared
    var llmRoot: String
    var enginePort: Int

    @Published var root = ""
    /// The Preview tab's page — kept here, not in the panel, so the assistant can drive it and a tab switch does
    /// not reload it.
    let preview = PreviewModel()
    @Published var projectName = ""
    @Published var starting = true
    @Published var fatal: String?
    @Published var engine: EngineInfo? {
        didSet {
            if let m = engine?.model, !m.isEmpty {
                if let prev = lastObservedModel, prev != m { onModelChange?(m) }
                lastObservedModel = m
            }
        }
    }
    private var lastObservedModel: String?
    var onModelChange: ((String) -> Void)?
    @Published var mode: LayoutMode = .chat
    @Published var chatDestination: ChatDestination = .chats
    @Published var tree: [String: [TreeEntry]] = [:]
    @Published var expanded: Set<String> = [""]
    @Published var open: [OpenFile] = []
    @Published var activePath: String?
    @Published var git: GitStatus?
    @Published var attachments: [String] = []        // project files, by path
    @Published var inline: [InlineFile] = []         // files from elsewhere: their text travels with the message
    @Published var pictures: [Picture] = []
    @Published var visionSwitching = false
    @Published var engineBusy: String?                // "Starting the model…" while the llm command works
    @Published var installed: [InstalledModel] = []   // models on this Mac the engine can run
    @Published var remoteURL: String?                 // set while the assistant talks to another server
    @Published var needsProject = false               // a window with no folder yet: the welcome screen
    var onChooseProject: (() -> Void)?                // the window controller asks for a folder (non-blocking)
    var onOpenProject: ((String) -> Void)?

    static var recentProjects: [String] {
        (UserDefaults.standard.array(forKey: "recentProjects") as? [String] ?? [])
            .filter { FileManager.default.fileExists(atPath: $0) }
    }
    static func remember(project path: String) {
        var r = (UserDefaults.standard.array(forKey: "recentProjects") as? [String] ?? []).filter { $0 != path }
        r.insert(path, at: 0)
        UserDefaults.standard.set(Array(r.prefix(10)), forKey: "recentProjects")
    }
    @Published var saveTick = 0                       // bumped after every save: the preview reloads on it
    @Published var branches: BranchesResponse?
    @Published var toast: String?
    @Published var toastBad = false
    @Published var cursor = (line: 1, col: 1)
    @Published var pendingApply: (code: String, hint: String?)?
    var pendingOpen: String?                          // a file to open once the project it is in has loaded
    @Published var allFiles: [String] = []
    @Published var problemSummary = (errors: 0, warnings: 0)
    @Published var draft = ""                 // the assistant's composer text (shared so other modules can fill it)
    var onAsk: (() -> Void)?                  // set by the shell: switch to the assistant and focus the composer
    @Published var bottomVisible = false
    @Published var bottomTab = "problems"
    @Published var leftTab = 0                // 0 Files, 1 Changes (shared by IDE left column and Chat right column)
    @Published var chatRightPanelVisible: Bool = UserDefaults.standard.object(forKey: "editor.chat.rightVisible") as? Bool ?? true {
        didSet { UserDefaults.standard.set(chatRightPanelVisible, forKey: "editor.chat.rightVisible") }
    }
    @Published var palette: [PaletteItem]?      // the command palette: set while it is shown
    @Published var terminalTabs = TerminalTabs()
    private var terminals: [Int: TerminalSession] = [:]      // by the tab's serial number

    /// The shown shell, created the first time the panel asks for it (and only then started).
    func terminalSession() -> TerminalSession { terminalSession(serial: terminalTabs.activeSerial) }

    func terminalSession(serial: Int) -> TerminalSession {
        if let t = terminals[serial], t.cwd == root { return t }
        terminals[serial]?.stop()
        let t = TerminalSession(cwd: root)
        terminals[serial] = t
        return t
    }

    func newTerminal() { terminalTabs.add() }

    func closeTerminal(at index: Int) {
        guard terminalTabs.serials.indices.contains(index) else { return }
        let serial = terminalTabs.serials[index]
        if terminalTabs.close(index) {
            terminals[serial]?.stop()
            terminals[serial] = nil
        }
    }
    func showPanel(_ tab: String) { bottomTab = tab; bottomVisible = true }
    func recountProblems() {
        let all = open.flatMap(\.diagnostics)
        problemSummary = (all.filter(\.isError).count, all.filter { !$0.isError }.count)
    }

    /// Put a question in the assistant's composer (with the file attached) and bring the assistant forward.
    func ask(_ prompt: String, attach path: String? = nil) {
        if let path { attach(path) }
        draft = prompt
        onAsk?()
    }

    /// "Fix this problem": the message, the code around it and the file.
    func askAboutProblem(_ d: Diagnostic, in f: OpenFile) {
        let lines = f.text.components(separatedBy: "\n")
        let lo = max(1, d.line - 3), hi = min(lines.count, d.line + 3)
        let excerpt = (lo...max(lo, hi)).map { (n: Int) -> String in
            let mark = n == d.line ? "› " : "  "
            let num = String(format: "%4d  ", n)
            let body = n - 1 < lines.count ? lines[n - 1] : ""
            return mark + num + body
        }.joined(separator: "\n")
        ask("Fix this \(d.severity) in `\(f.path)` (line \(d.line), \(d.source)): \(d.message)\n\n```\n\(excerpt)\n```",
            attach: f.path)
    }

    func askAboutProblems(of f: OpenFile) {
        let list = f.diagnostics.prefix(15).map { "- line \($0.line): \($0.message) (\($0.source))" }.joined(separator: "\n")
        ask("`\(f.path)` has these problems — please fix them:\n\n\(list)", attach: f.path)
    }

    func askAboutTerminal(_ output: String) {
        let tail = output.components(separatedBy: "\n").suffix(60).joined(separator: "\n")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        ask("This came out of the terminal in `\((root as NSString).lastPathComponent)`. What is wrong and how do I fix it?\n\n```\n\(tail)\n```",
            attach: active?.path)
    }

    private var pollTask: Task<Void, Never>?

    init(llmRoot: String, enginePort: Int) {
        self.llmRoot = llmRoot
        self.enginePort = enginePort
    }

    /// The active tab when it is a file (saving, attaching "the current file", the assistant's "open file" note);
    /// nil on the Preview or a diff tab.
    var active: OpenFile? { open.first { $0.path == activePath && $0.kind == .file } }
    /// The active tab of any kind, for showing it.
    var activeTab: OpenFile? { open.first { $0.path == activePath } }

    /// The Preview page as an editor tab (the assistant opens it when it checks a page).
    func showPreviewTab() {
        if !ModuleSettings.shared.isOn(.preview) { ModuleSettings.shared.toggle(.preview) }
        if !open.contains(where: { $0.path == TabKeys.preview }) {
            let t = OpenFile(path: TabKeys.preview, text: "", mtime: 0, language: "", spans: [], outline: [])
            t.kind = .preview
            t.title = "Preview"
            open.append(t)
        }
        activePath = TabKeys.preview
    }

    /// The changes of `path` (a git diff) as an editor tab, refreshed if it is open already.
    func showDiffTab(_ path: String, diff: String) {
        let key = TabKeys.diff(path)
        if let t = open.first(where: { $0.path == key }) { t.text = diff; t.saved = diff }
        else {
            let t = OpenFile(path: key, text: diff, mtime: 0, language: "diff", spans: [], outline: [])
            t.kind = .diff
            t.title = PathTools.displayName(path) + " (changes)"
            open.append(t)
        }
        activePath = key
    }

    func say(_ text: String, bad: Bool = false) {
        toast = text; toastBad = bad
        let current = text
        Task { try? await Task.sleep(nanoseconds: bad ? 6_000_000_000 : 2_500_000_000)
               if self.toast == current { self.toast = nil } }
    }

    func guarded(_ what: String = "", _ work: @escaping () async throws -> Void) {
        Task { do { try await work() } catch { say((what.isEmpty ? "" : what + ": ") + error.localizedDescription, bad: true) } }
    }

    // MARK: project

    func openProject(_ path: String) {
        needsProject = false
        starting = true
        fatal = nil
        open = []; activePath = nil; tree = [:]; expanded = [""]; attachments = []; inline = []; pictures = []
        git = nil; branches = nil
        root = path
        Task {
            do {
                try await backend.start(root: path, llmRoot: llmRoot, enginePort: enginePort)
                let info: InfoResponse = try await backend.get("/api/info")
                projectName = info.name; engine = info.engine; git = info.git; remoteURL = info.endpoint
                await restoreEndpoint()
                await loadBranches()
                await loadDir("")
                starting = false
                startPolling()
                Task { await loadAllFiles() }
                if let f = pendingOpen { pendingOpen = nil; mode = .ide; openFile(f) }   // File ▸ Open… outside
            } catch {
                fatal = error.localizedDescription
                starting = false
            }
        }
    }

    func shutdown() { pollTask?.cancel(); terminals.values.forEach { $0.stop() }; backend.stop() }

    private func startPolling() {
        pollTask?.cancel()
        pollTask = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: 8_000_000_000)
                guard let self else { return }
                if let info: InfoResponse = try? await self.backend.get("/api/info") {
                    self.engine = info.engine
                    self.git = info.git
                    self.remoteURL = info.endpoint
                } else { self.engine = nil }
            }
        }
    }

    // MARK: tree / files

    func loadDir(_ path: String) async {
        if let r: TreeResponse = try? await backend.get("/api/tree?path=\(backend.encoded(path))") { tree[path] = r.entries }
    }

    func loadAllFiles() async {
        if let r: FilesResponse = try? await backend.get("/api/files") { allFiles = r.files }
    }

    func toggleDir(_ path: String) {
        if expanded.contains(path) { expanded.remove(path) } else {
            expanded.insert(path)
            Task { await loadDir(path) }
        }
    }

    func openFile(_ path: String, line: Int? = nil) {
        if let f = open.first(where: { $0.path == path }) {
            activePath = path
            if let line { f.jumpLine = line }
            return
        }
        guarded("Open \(PathTools.displayName(path))") {
            let r: FileResponse = try await self.backend.get("/api/file?path=\(self.backend.encoded(path))")
            if r.binary == true { self.say("\(path) is a binary file", bad: true); return }
            if r.too_large == true { self.say("\(path) is too large to open (over 500 MB)", bad: true); return }
            if r.not_utf8 == true { self.say("\(path) is not UTF-8 text; it is not opened (saving would damage it)", bad: true); return }
            if let again = self.open.first(where: { $0.path == r.path }) { self.activePath = again.path; return }  // opened twice quickly
            let f = OpenFile(path: r.path, text: r.text ?? "", mtime: r.mtime ?? 0, language: r.language ?? "plaintext",
                             spans: r.spans ?? [], outline: r.outline ?? [])
            f.jumpLine = line
            if r.truncated == true {
                let mb = { (n: Int64) in String(format: "%.1f MB", Double(n) / 1_000_000) }
                f.readOnlyNote = "Large file (\(mb(r.size ?? 0))): showing the first \((r.shown_bytes ?? 0) / 1000) KB, read-only"
            }
            self.open.append(f)
            self.activePath = f.path
            await self.analyze(f)                  // diagnostics for a file the moment it opens
        }
    }

    func closeFile(_ path: String) {
        guard let f = open.first(where: { $0.path == path }) else { return }
        if f.dirty {
            let a = NSAlert()
            a.messageText = "Discard unsaved changes in \(PathTools.displayName(path))?"
            a.addButton(withTitle: "Discard"); a.addButton(withTitle: "Cancel")
            if a.runModal() != .alertFirstButtonReturn { return }
        }
        open.removeAll { $0.path == path }
        if activePath == path { activePath = open.last?.path }
        recountProblems()
    }

    func save() {
        guard let f = active, f.readOnlyNote == nil else { return }
        guarded("Save") {
            _ = try await self.write(f)
            self.say("Saved \(PathTools.displayName(f.path))")
            await self.refreshGit()
        }
    }

    /// Writes the buffer as it is *now*; marks that exact text as saved (keystrokes made while the request
    /// was in flight stay unsaved).
    @discardableResult
    private func write(_ f: OpenFile) async throws -> Bool {
        let snapshot = f.text
        let r: SaveResponse = try await backend.request("PUT", "/api/file", body: [
            "path": f.path, "text": snapshot, "expected_mtime": f.mtime])
        f.saved = snapshot
        f.mtime = r.mtime
        saveTick += 1
        return true
    }

    /// Saves the active file's text under another path in the project and opens it there; the original file on
    /// disk keeps its last saved text. An existing target is overwritten only when `overwrite` is true.
    func saveAs(_ rel: String, overwrite: Bool) {
        guard let f = active, f.readOnlyNote == nil else { return }
        if rel == f.path { save(); return }
        if FileManager.default.fileExists(atPath: root + "/" + rel) && !overwrite { return }
        let text = f.text
        guarded("Save As") {
            let _: SaveResponse = try await self.backend.request("PUT", "/api/file", body: ["path": rel, "text": text])
            f.text = f.saved                       // the old tab goes back to what its file holds, then closes
            self.closeFile(f.path)
            await self.loadDir((rel as NSString).deletingLastPathComponent)
            await self.loadAllFiles()
            self.openFile(rel)
            self.say("Saved as \(rel)")
            await self.refreshGit()
        }
    }

    /// Throws away the active file's unsaved edits: its text comes back from the disk.
    func revert() {
        guard let f = active else { return }
        guarded("Revert") {
            let r: FileResponse = try await self.backend.get("/api/file?path=\(self.backend.encoded(f.path))")
            guard let t = r.text else { return }
            f.text = t; f.saved = t; f.mtime = r.mtime ?? f.mtime; f.version += 1
            await self.analyze(f)
            self.say("Reverted \(PathTools.displayName(f.path))")
        }
    }

    func saveAll() {
        for f in open where f.dirty { activePath = f.path; save() }
    }

    /// Saves every changed buffer and reports whether all of them reached the disk.
    func saveAllAndWait() async -> Bool {
        var ok = true
        for f in open where f.dirty {
            do { try await write(f) } catch { say("Save \(PathTools.displayName(f.path)): \(error.localizedDescription)", bad: true); ok = false }
        }
        await refreshGit()
        return ok
    }

    static func clearRecentProjects() { UserDefaults.standard.removeObject(forKey: "recentProjects") }

    /// A path inside the project for what the person typed, or nil (empty, absolute outside, or climbing out).
    func projectPath(_ typed: String) -> String? {
        var t = typed.trimmingCharacters(in: .whitespacesAndNewlines)
        if t.hasPrefix(root + "/") { t = String(t.dropFirst(root.count + 1)) }
        guard !t.isEmpty, !t.hasPrefix("/"), !t.hasSuffix("/") else { return nil }
        let norm = (t as NSString).standardizingPath
        guard !norm.hasPrefix(".."), !norm.split(separator: "/").contains(".git") else { return nil }
        return norm
    }

    /// The first free "untitled.txt", "untitled-2.txt"… at the project's top.
    func untitledName() -> String {
        var n = 1
        while true {
            let name = n == 1 ? "untitled.txt" : "untitled-\(n).txt"
            if !FileManager.default.fileExists(atPath: root + "/" + name) && !open.contains(where: { $0.path == name }) {
                return name
            }
            n += 1
        }
    }

    /// Creates an empty file and opens it — never over an existing one (that one is opened instead).
    func newFile(_ rel: String) {
        if FileManager.default.fileExists(atPath: root + "/" + rel) {
            say("\(rel) exists already — opened it")
            openFile(rel)
            return
        }
        guarded("New file") {
            let _: SaveResponse = try await self.backend.request("PUT", "/api/file", body: ["path": rel, "text": ""])
            await self.loadDir((rel as NSString).deletingLastPathComponent)
            await self.loadAllFiles()
            self.openFile(rel)
        }
    }

    /// Re-run highlighting/outline for the buffer (debounced by the editor).
    func analyze(_ f: OpenFile) async {
        guard f.readOnlyNote == nil else { return }          // a head of a large file: its "errors" would be the cut
        let v = f.version, text = f.text
        guard let r: AnalyzeResponse = try? await backend.request("POST", "/api/analyze", body: ["path": f.path, "text": text]),
              f.version == v else { return }
        f.spans = r.spans; f.outline = r.outline; f.language = r.language
        f.diagnostics = (r.diagnostics ?? []) + f.deepDiagnostics.filter { d in
            !(r.diagnostics ?? []).contains { $0.line == d.line } }
        recountProblems()
        scheduleDeepCheck(f)
    }

    /// The language's own parser (swiftc/node/bash…), run once the buffer has been quiet for a moment.
    private func scheduleDeepCheck(_ f: OpenFile) {
        let v = f.version
        Task {
            try? await Task.sleep(nanoseconds: 900_000_000)
            guard f.version == v, f.text.utf8.count < 400_000 else { return }
            guard let r: DiagnosticsResponse = try? await self.backend.request(
                "POST", "/api/diagnostics", body: ["path": f.path, "text": f.text, "deep": true]), f.version == v else { return }
            f.deepDiagnostics = r.diagnostics
            f.diagnostics = r.diagnostics
            self.recountProblems()
        }
    }

    func refreshGit() async {
        if let g: GitStatus = try? await backend.get("/api/git/status") { git = g }
    }

    // MARK: attachments

    func attach(_ path: String) { if !attachments.contains(path) { attachments.append(path) } }
    func detach(_ path: String) { attachments.removeAll { $0 == path } }

    /// A file picked, dropped or pasted into the composer.
    /// The first attached project file that cannot be read right now (deleted, moved, no permission), or nil.
    /// Checked before a send so a document-read error does not throw away the message the person typed.
    func unreadableAttachment() -> String? {
        for rel in attachments {
            let full = (root as NSString).appendingPathComponent(rel)
            if !FileManager.default.isReadableFile(atPath: full) { return rel }
        }
        return nil
    }

    func addAttachment(from url: URL) {
        do {
            switch try Attach.make(url, root: (root as NSString).resolvingSymlinksInPath) {
            case .project(let rel): attach(rel)
            case .inline(let f): if !inline.contains(where: { $0.name == f.name && $0.text == f.text }) { inline.append(f) }
            case .picture(let p): add(picture: p)
            }
        } catch { say(error.localizedDescription, bad: true) }
    }

    func addPastedImage(_ img: NSImage) {
        do { add(picture: try Attach.picture(img, name: "pasted-image-\(pictures.count + 1).jpg")) }
        catch { say(error.localizedDescription, bad: true) }
    }

    private func add(picture p: Picture) {
        pictures.append(p)
        if engine?.vision_capable == true, engine?.vision != true {
            say("Images are switched off for this model — tick “Images” to enable them", bad: true)
        } else if engine?.vision_capable != true, engine != nil {
            say("This model cannot read images; the picture is sent but ignored", bad: true)
        }
    }

    // MARK: image input switch (a per-model setting that needs the model restarted)

    func setVision(_ on: Bool) {
        guard !visionSwitching else { return }
        visionSwitching = true
        Task {
            let ok = await Task.detached { [llmRoot] () -> Bool in
                let p = Process()
                p.executableURL = URL(fileURLWithPath: llmRoot + "/llm")
                p.arguments = ["vision", on ? "on" : "off"]
                p.currentDirectoryURL = URL(fileURLWithPath: llmRoot)
                p.standardOutput = FileHandle.nullDevice
                p.standardError = FileHandle.nullDevice
                do { try p.run() } catch { return false }
                p.waitUntilExit()
                return p.terminationStatus == 0
            }.value
            // the restart is asynchronous: poll until the engine answers again
            for _ in 0..<60 {
                try? await Task.sleep(nanoseconds: 1_000_000_000)
                if let info: InfoResponse = try? await backend.get("/api/info"), let e = info.engine {
                    engine = e
                    if e.vision == on || !ok { break }
                }
            }
            visionSwitching = false
            say(ok ? (on ? "Images are on" : "Images are off") : "Could not change the image setting", bad: !ok)
        }
    }

    // MARK: branches

    func loadBranches() async {
        if let b: BranchesResponse = try? await backend.get("/api/git/branches") { branches = b }
    }

    func checkout(_ branch: String, create: Bool = false) {
        let dirtyOpen = open.filter(\.dirty)
        guarded(create ? "New branch" : "Switch branch") {
            let r: CheckoutResponse = try await self.backend.request("POST", "/api/git/checkout",
                                                                     body: ["branch": branch, "create": create])
            self.branches = r.branches
            self.git = r.git
            self.say("On branch \(r.branches.current ?? branch)")
            // files on disk may differ now: reload the open ones that have no unsaved work, then the tree
            for f in self.open where f.kind == .file && !dirtyOpen.contains(where: { $0.path == f.path }) {
                if let fr: FileResponse = try? await self.backend.get("/api/file?path=\(self.backend.encoded(f.path))"),
                   let t = fr.text { f.text = t; f.saved = t; f.mtime = fr.mtime ?? f.mtime }
                else { self.open.removeAll { $0.path == f.path } }        // gone on this branch
            }
            if let a = self.activePath, !self.open.contains(where: { $0.path == a }) { self.activePath = self.open.last?.path }
            self.tree = [:]
            await self.loadDir("")
            for d in self.expanded where !d.isEmpty { await self.loadDir(d) }
            await self.loadAllFiles()
        }
    }

    // MARK: discarding uncommitted work

    /// Puts files back to the last commit (new files are deleted). `paths == nil` discards everything.
    /// Always asks first: git cannot bring this back.
    func discardChanges(_ paths: [String]?) {
        let changed = git?.files ?? []
        let list = paths ?? changed.map(\.path)
        guard !list.isEmpty else { return }
        let fresh = changed.filter { list.contains($0.path) && $0.status == "untracked" }.count
        let unsaved = open.filter { $0.dirty && list.contains($0.path) }.count
        let a = NSAlert()
        a.alertStyle = .warning
        a.messageText = paths == nil ? "Discard all \(list.count) changes?"
                                     : "Discard changes in \(PathTools.displayName(list[0]))?"
        var info = "Modified files go back to the last commit. This cannot be undone."
        if fresh > 0 { info += " \(fresh) new file(s) will be deleted." }
        if unsaved > 0 { info += " Unsaved edits to these files in the editor are lost too." }
        a.informativeText = info
        a.addButton(withTitle: "Discard"); a.addButton(withTitle: "Cancel")
        a.buttons.first?.hasDestructiveAction = true
        guard a.runModal() == .alertFirstButtonReturn else { return }
        guarded("Discard") {
            struct Result: Decodable { let git: GitStatus; let discarded: [String] }
            var body: [String: Any] = ["confirm": true]
            if let p = paths { body["paths"] = p } else { body["all"] = true }
            let r: Result = try await self.backend.request("POST", "/api/git/discard", body: body)
            self.git = r.git
            for f in self.open where r.discarded.contains(f.path) {
                if let fr: FileResponse = try? await self.backend.get("/api/file?path=\(self.backend.encoded(f.path))"),
                   let t = fr.text {
                    f.text = t; f.saved = t; f.mtime = fr.mtime ?? f.mtime; f.version += 1
                    await self.analyze(f)
                } else { self.open.removeAll { $0.path == f.path } }          // a new file: gone
            }
            if let a = self.activePath, !self.open.contains(where: { $0.path == a }) { self.activePath = self.open.last?.path }
            self.tree = [:]
            await self.loadDir("")
            for d in self.expanded where !d.isEmpty { await self.loadDir(d) }
            await self.loadAllFiles()
            self.say("Discarded \(r.discarded.count) change(s)")
        }
    }

    // MARK: starting and stopping the model (the same `llm` command the menu bar app and the terminal use)

    struct InstalledModel: Decodable, Identifiable, Hashable {
        let name: String
        let size: Double?
        let supported: Bool?
        let path: String?
        let favorite: Bool?
        var id: String { path ?? name }
    }

    /// Runs `llm <args>` and returns (success, standard output). Never blocks the main thread.
    private func runCLI(_ args: [String]) async -> (Bool, Data) {
        await Task.detached { [llmRoot] () -> (Bool, Data) in
            let p = Process()
            p.executableURL = URL(fileURLWithPath: llmRoot + "/llm")
            p.arguments = args
            p.currentDirectoryURL = URL(fileURLWithPath: llmRoot)
            let out = Pipe()
            p.standardOutput = out
            p.standardError = FileHandle.nullDevice
            p.standardInput = FileHandle.nullDevice
            do { try p.run() } catch { return (false, Data()) }
            let data = out.fileHandleForReading.readDataToEndOfFile()
            p.waitUntilExit()
            return (p.terminationStatus == 0, data)
        }.value
    }

    func loadInstalled() async {
        let (ok, data) = await runCLI(["models", "--json"])
        guard ok, let text = String(data: data, encoding: .utf8),
              let line = text.split(separator: "\n").last(where: { $0.hasPrefix("[") }),
              let list = try? JSONDecoder().decode([InstalledModel].self, from: Data(line.utf8)) else { return }
        installed = list.filter { $0.supported != false }
    }

    // MARK: Conductor (optional multi-model orchestrator) — reads/writes .llm/conductor.json via the CLI
    func conductorStatus() async -> ConductorStatus? {
        let (ok, data) = await runCLI(["conduct", "--root", root, "--json"])
        guard ok, let text = String(data: data, encoding: .utf8),
              let line = text.split(separator: "\n").last(where: { $0.hasPrefix("{") }),
              let s = try? JSONDecoder().decode(ConductorStatus.self, from: Data(line.utf8)) else { return nil }
        return s
    }

    /// Map a role to a local model (`local:<name>`), a worker (`worker:<name>`), or clear it (value nil).
    func conductorSet(_ role: String, _ value: String?) async {
        if let v = value {
            _ = await runCLI(["conduct", "--root", root, "set", role, v])
        } else {
            _ = await runCLI(["conduct", "--root", root, "unset", role])
        }
    }

    /// A star on a model (`./llm fav`): starred ones lead the model menu and are offered by the other apps.
    func setFavorite(_ m: InstalledModel, _ on: Bool) {
        guard let p = m.path else { return }
        Task {
            _ = await runCLI(["fav", p, on ? "--on" : "--off"])
            await loadInstalled()
        }
    }

    /// Starts the model — `name` selects another installed one first (which also restarts a running engine).
    func startModel(_ name: String? = nil) {
        guard engineBusy == nil, remoteURL == nil else { return }
        let shown = name.map { n in installed.first { $0.path == n }?.name ?? n }
        engineBusy = shown.map { "Loading \($0)…" } ?? "Starting the model…"
        Task {
            var ok = true
            if let n = name {
                ok = await runCLI(["use", n]).0
                if ok, engine != nil { _ = await runCLI(["stop"]) }
            }
            if ok { ok = await runCLI(["start"]).0 }          // returns when the model answers (or fails)
            if let info: InfoResponse = try? await backend.get("/api/info") { engine = info.engine }
            engineBusy = nil
            say(ok ? "The model is running" : "The model did not start — see ./llm logs", bad: !ok)
        }
    }

    func stopModel() {
        guard engineBusy == nil else { return }
        engineBusy = "Stopping…"
        Task {
            _ = await runCLI(["stop"])
            engine = nil
            engineBusy = nil
            say("The model is stopped")
        }
    }

    func newBranch() {
        let a = NSAlert()
        a.messageText = "New branch"
        a.informativeText = "Created from the current commit and switched to."
        let field = NSTextField(frame: NSRect(x: 0, y: 0, width: 260, height: 24))
        field.placeholderString = "feature/name"
        a.accessoryView = field
        a.addButton(withTitle: "Create"); a.addButton(withTitle: "Cancel")
        guard a.runModal() == .alertFirstButtonReturn else { return }
        let name = field.stringValue.trimmingCharacters(in: .whitespaces)
        if !name.isEmpty { checkout(name, create: true) }
    }
}
