// The editor module of LLMBar — a native code editor for the local engine. Opened from the panel, the tool row,
// the llm://editor link or `./llm ui`; every window owns one project, its chats and a small Python backend
// (ui/server.py). It lives in the same process as the other modules and is created only when first used.
import AppKit
import SwiftUI

@MainActor
final class EditorWindowController: NSObject, NSWindowDelegate {
    let ws: Workspace
    let chat: ChatStore
    private(set) var window: NSWindow!
    weak var owner: EditorModule?

    init(llmRoot: String, enginePort: Int) {
        let w = Workspace(llmRoot: llmRoot, enginePort: enginePort)
        ws = w
        let c = ChatStore(ws: w)
        chat = c
        super.init()
        w.onModelChange = { [weak c] model in c?.recordModelSwitch(to: model) }
    }

    private static let frameKey = "editorWindowFrame"

    /// The last window frame, if it still fits a connected screen (a monitor may have been unplugged since).
    static func savedFrame() -> NSRect? {
        guard !CommandLine.arguments.contains("--module"),                       // tests and snapshots stay as they are
              let s = UserDefaults.standard.string(forKey: frameKey) else { return nil }
        let r = NSRectFromString(s)
        guard r.width >= 700, r.height >= 450 else { return nil }
        return NSScreen.screens.contains { $0.visibleFrame.intersects(r) } ? r : nil
    }

    private func rememberFrame() {
        guard !CommandLine.arguments.contains("--module"), let w = window else { return }
        UserDefaults.standard.set(NSStringFromRect(w.frame), forKey: EditorWindowController.frameKey)
    }

    func windowDidResize(_ notification: Notification) { rememberFrame() }
    func windowDidMove(_ notification: Notification) { rememberFrame() }
    func windowDidBecomeKey(_ notification: Notification) { chat.syncFromShared() }

    func show(near other: NSWindow?) {
        let host = NSHostingView(rootView: RootView(ws: ws, chat: chat, modules: ws.modules))
        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1240, height: 780),
                          styleMask: [.titled, .closable, .miniaturizable, .resizable], backing: .buffered, defer: false)
        window.title = "LLM Editor"
        window.contentView = host
        window.isReleasedWhenClosed = false
        window.appearance = ThemeSettings.shared.appearance
        window.backgroundColor = Palette.windowNS(isDark: ThemeSettings.shared.isDark)
        window.delegate = self
        if let o = other {                                     // a new window cascades from the one before it
            window.setFrame(o.frame, display: false)
            let p = window.cascadeTopLeft(from: NSPoint(x: o.frame.minX, y: o.frame.maxY))
            window.setFrameTopLeftPoint(p)
        } else if let saved = EditorWindowController.savedFrame() {
            window.setFrame(saved, display: false)             // the size and place the person left it at
        } else {
            window.center()
        }
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    func open(_ path: String) {
        let p = (path as NSString).standardizingPath
        UserDefaults.standard.set(p, forKey: "lastProject")
        Workspace.remember(project: p)
        window.title = "LLM Editor — \((p as NSString).lastPathComponent)"
        ws.openProject(p)
        chat.load(root: p)
    }

    /// The folder picker as a sheet on this window — never a blocking modal at launch (an app that opens with
    /// nothing but a panel looks like it did not start).
    func chooseProjectSheet() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.prompt = "Open"
        panel.message = "Choose the project folder"
        if let last = UserDefaults.standard.string(forKey: "lastProject") {
            panel.directoryURL = URL(fileURLWithPath: last).deletingLastPathComponent()
        }
        panel.beginSheetModal(for: window) { [weak self] r in
            if r == .OK, let url = panel.url { self?.switchProject(to: url.path) }
        }
    }

    /// Open another project in this window — from the toolbar's project menu or the recent list — after asking what
    /// to do with unsaved files.
    func switchProject(to path: String) {
        confirmLeaving { [weak self] in self?.open(path) }
    }

    /// Run `go` once nothing unsaved would be lost: at once when every file is saved, else after the person chose to
    /// save or discard (nothing when they cancel).
    private func confirmLeaving(_ go: @escaping () -> Void) {
        let dirty = ws.open.filter(\.dirty)
        if dirty.isEmpty { go(); return }
        let a = NSAlert()
        a.messageText = "\(dirty.count) file(s) have unsaved changes"
        a.informativeText = dirty.map { $0.path }.joined(separator: "\n")
        a.addButton(withTitle: "Save and switch")
        a.addButton(withTitle: "Discard and switch")
        a.addButton(withTitle: "Cancel")
        switch a.runModal() {
        case .alertFirstButtonReturn:
            Task { @MainActor in
                if await self.ws.saveAllAndWait() { go() }
                else { self.ws.say("Could not save every file; the project was not switched", bad: true) }
            }
        case .alertSecondButtonReturn: go()
        default: break
        }
    }

    /// Ask for a folder; false when the user cancelled.
    @discardableResult
    func chooseProject() -> Bool {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.prompt = "Open"
        panel.message = "Choose the project folder"
        if let last = UserDefaults.standard.string(forKey: "lastProject") {
            panel.directoryURL = URL(fileURLWithPath: last).deletingLastPathComponent()
        }
        guard panel.runModal() == .OK, let url = panel.url else { return false }
        // switching the project replaces every open buffer: unsaved work must not vanish silently
        switchProject(to: url.path)
        return true
    }

    func windowShouldClose(_ sender: NSWindow) -> Bool {
        let dirty = ws.open.filter(\.dirty)
        if dirty.isEmpty { return true }
        let alert = NSAlert()
        alert.messageText = "\(dirty.count) file(s) have unsaved changes"
        alert.informativeText = dirty.map { $0.path }.joined(separator: "\n")
        alert.addButton(withTitle: "Save all and close")
        alert.addButton(withTitle: "Discard")
        alert.addButton(withTitle: "Cancel")
        switch alert.runModal() {
        case .alertFirstButtonReturn:
            ws.saveAll()
            return false                                   // closes on the next attempt, once saved
        case .alertSecondButtonReturn: return true
        default: return false
        }
    }

    func windowWillClose(_ n: Notification) {
        ws.shutdown()                                      // this window's backend and shell go with it
        owner?.remove(self)
    }
}

/// The editor as a module of the one app: owns the editor windows, their menu and the unsaved-files check.
@MainActor
final class EditorModule: NSObject, NSMenuItemValidation, NSMenuDelegate {
    static let shared = EditorModule()

    private var controllers: [EditorWindowController] = []
    private var llmRoot: String { Paths.shared.root }
    private var enginePort: Int { Config.port }
    private var startRoot: String?
    private var menu: NSMenu?

    private override init() {
        super.init()
        let a = CommandLine.arguments
        if let i = a.firstIndex(of: "--root"), i + 1 < a.count { startRoot = a[i + 1] }
        if startRoot == nil { startRoot = UserDefaults.standard.string(forKey: "lastProject") }
    }

    var hasWindows: Bool { !controllers.isEmpty }
    func owns(_ window: NSWindow?) -> Bool { controllers.contains { $0.window === window } }

    /// The editor's own main menu, shown while one of its windows is the key window.
    var mainMenu: NSMenu {
        if menu == nil { buildMenus() }
        return menu!
    }

    /// Opens a window on `project` — or on the last project, or the welcome screen when there is none.
    func open(project: String? = nil) {
        let target = project ?? startRoot.flatMap { FileManager.default.fileExists(atPath: $0) ? $0 : nil }
        newWindow(project: target)
        NSApp.activate(ignoringOtherApps: true)
    }

    /// Driven from the command line (`--module editor --selftest | --snapshot …`): returns true when it handled it.
    func runCommandLineModes() -> Bool {
        if CommandLine.arguments.contains("--selftest") {
            let ws = Workspace(llmRoot: llmRoot, enginePort: enginePort)
            runSelfTest(ws, root: startRoot ?? FileManager.default.currentDirectoryPath)
            return true
        }
        if let out = value(after: "--snapshot") {
            open()
            scheduleSnapshot(to: out)
            return true
        }
        return false
    }

    private func value(after flag: String) -> String? {
        let a = CommandLine.arguments
        guard let i = a.firstIndex(of: flag), i + 1 < a.count else { return nil }
        return a[i + 1]
    }

    /// The window that has the focus (or the newest one).
    var current: EditorWindowController? { controllers.first { $0.window?.isKeyWindow == true } ?? controllers.last }

    func remove(_ c: EditorWindowController) {
        controllers.removeAll { $0 === c }
        AppHost.windowsChanged()                           // the last window gone: back to a menu-bar app
    }

    /// `--snapshot out.png [--layout ide|chat] [--open-file rel] [--theme light|dark] [--bottom tab] [--size WxH] [--resize WxH]`: renders the
    /// window's own view hierarchy to a PNG (no screen-recording permission needed) and quits. For checking the
    /// look of a build without a person at the screen.
    private func scheduleSnapshot(to path: String) {
        if let t = value(after: "--theme"), let m = ThemeMode(rawValue: t) { ThemeSettings.shared.mode = m }
        Task { @MainActor in
            guard let c = self.controllers.last else { exit(2) }
            for _ in 0..<150 where c.ws.starting { try? await Task.sleep(nanoseconds: 100_000_000) }
            if let z = self.value(after: "--size") {                        // WxH of the content, in points
                let p = z.split(separator: "x").compactMap { Double($0) }
                if p.count == 2 { c.window.setContentSize(NSSize(width: p[0], height: p[1])) }
            }
            if let l = self.value(after: "--layout") { c.ws.mode = l == "ide" ? .ide : .chat }
            if let f = self.value(after: "--open-file") { c.ws.openFile(f) }
            if let b = self.value(after: "--bottom") { c.ws.showPanel(b) }
            if self.value(after: "--left") == "changes" { c.ws.leftTab = 1; await c.ws.refreshGit() }
            if let d = self.value(after: "--diff") {                      // a file's changes as an editor tab
                if let r: DiffResponse = try? await c.ws.backend.get("/api/git/diff?path=\(c.ws.backend.encoded(d))") {
                    c.ws.showDiffTab(d, diff: r.diff)
                }
            }
            if CommandLine.arguments.contains("--all-modules") { ModuleID.allCases.forEach { if !ModuleSettings.shared.isOn($0) { ModuleSettings.shared.toggle($0) } } }
            if let u = self.value(after: "--preview-url") {                // the Preview tab as the assistant drives it
                c.ws.showPreviewTab()
                c.ws.preview.driven = true
                try? await Task.sleep(nanoseconds: 800_000_000)
                for cmd: [String: Any] in [["cmd": "open", "url": u], ["cmd": "click", "ref": "e1"]] {
                    _ = await withCheckedContinuation { cont in c.ws.preview.agentDriver().enqueue(cmd) { cont.resume(returning: $0) } }
                }
                try? await Task.sleep(nanoseconds: 150_000_000)            // the click's flash is still on screen
            }
            try? await Task.sleep(nanoseconds: 2_500_000_000)
            if let z = self.value(after: "--resize") {                      // widen/narrow after the file is shown
                let p = z.split(separator: "x").compactMap { Double($0) }
                if p.count == 2 { c.window.setContentSize(NSSize(width: p[0], height: p[1])) }
                try? await Task.sleep(nanoseconds: 1_000_000_000)
            }
            if let q = self.value(after: "--palette") {                       // the command palette on its own, with a query
                c.ws.palette = self.paletteItems()
                let host = NSHostingView(rootView: PaletteSheet(ws: c.ws, query: q == "-" ? "" : q)
                    .background(Palette.panel).environment(\.colorScheme, ThemeSettings.shared.isDark ? .dark : .light))
                host.frame = NSRect(origin: .zero, size: NSSize(width: 520, height: 340))
                c.window.contentView = host
                try? await Task.sleep(nanoseconds: 300_000_000)
            }
            if CommandLine.arguments.contains("--modes-panel") {           // the Modes popover on its own
                let store = ChatStore(ws: c.ws)
                let host = NSHostingView(rootView: ModesPanel(ws: c.ws, store: store, shown: .constant(true))
                    .background(Palette.panel).environment(\.colorScheme, ThemeSettings.shared.isDark ? .dark : .light))
                host.frame = NSRect(origin: .zero, size: host.fittingSize)
                c.window.contentView = host
                try? await Task.sleep(nanoseconds: 300_000_000)
            }
            guard let view = c.window.contentView,
                  let rep = view.bitmapImageRepForCachingDisplay(in: view.bounds) else { exit(3) }
            if ProcessInfo.processInfo.environment["LLM_EDITOR_DEBUG_VIEWS"] != nil {
                func walk(_ v: NSView, _ chain: [String]) {
                    let me = chain + ["\(type(of: v))(a=\(v.alphaValue))"]
                    if v is NSTextView && !(v is ComposerNSTextView) {
                        print("TEXTVIEW", me.suffix(8).joined(separator: " > "))
                        if let tv = v as? NSTextView {
                            let attrs = tv.textStorage?.attributes(at: 40, effectiveRange: nil) ?? [:]
                            print("  attrs:", attrs[.foregroundColor] as Any, "typing:", tv.typingAttributes[.foregroundColor] as Any,
                                  "textColor:", tv.textColor as Any, "textkit2:", tv.textLayoutManager != nil, "layer:", tv.layer?.opacity as Any, "appearance:", tv.effectiveAppearance.name.rawValue)
                        }
                    }
                    v.subviews.forEach { walk($0, me) }
                }
                walk(view, [])
            }
            if ProcessInfo.processInfo.environment["LLM_EDITOR_DEBUG_FRAMES"] != nil {
                func dump(_ v: NSView, _ depth: Int) {
                    let r = v.convert(v.bounds, to: nil)
                    let name = "\(type(of: v))"
                    if let ruler = v as? NSRulerView {
                        print("  RULER frame=\(ruler.frame) bounds=\(ruler.bounds) thickness=\(ruler.ruleThickness) "
                              + "required=\(ruler.requiredThickness)")
                    }
                    if let clip = v as? NSClipView, clip.documentView is NSTextView {
                        print("  CLIP bounds=\(clip.bounds) frame=\(clip.frame) doc=\(clip.documentView!.frame)")
                    }
                    if depth <= 30, r.width > 60, !name.hasPrefix("_NSInspectorBar") {
                        print(String(repeating: " ", count: min(depth, 24)), name.prefix(70),
                              "x=\(Int(r.minX))..\(Int(r.maxX)) y=\(Int(r.minY))..\(Int(r.maxY)) clip=\(v.clipsToBounds)")
                    }
                    v.subviews.forEach { dump($0, depth + 1) }
                }
                dump(view, 0)
            }
            // what the compositor really shows (layer tiles included), for the window's own pixels only —
            // cacheDisplay below redraws everything and so hides stale-layer defects
            if let out = ProcessInfo.processInfo.environment["LLM_EDITOR_WINDOW_CAPTURE"],
               let sym = dlsym(UnsafeMutableRawPointer(bitPattern: -2), "CGWindowListCreateImage") {
                typealias Capture = @convention(c) (CGRect, UInt32, UInt32, UInt32) -> Unmanaged<CGImage>?
                c.window.orderFrontRegardless()
                try? await Task.sleep(nanoseconds: 600_000_000)
                let f = unsafeBitCast(sym, to: Capture.self)
                if let img = f(CGRect.null, 8, UInt32(c.window.windowNumber), 1)?.takeRetainedValue(),
                   let png = NSBitmapImageRep(cgImage: img).representation(using: .png, properties: [:]) {
                    try? png.write(to: URL(fileURLWithPath: out))
                    print("WINDOW-CAPTURE \(out) \(img.width)x\(img.height)")
                } else { print("WINDOW-CAPTURE failed") }
            }
            view.cacheDisplay(in: view.bounds, to: rep)
            // a web page is drawn by WebKit's own process, which cacheDisplay does not see: paint its snapshot in place
            if let web = c.ws.preview.web, web.window === c.window, !web.isHidden {
                let image: NSImage? = await withCheckedContinuation { cont in
                    web.takeSnapshot(with: nil) { img, _ in cont.resume(returning: img) }
                }
                if let image {
                    let frame = web.convert(web.bounds, to: view)
                    NSGraphicsContext.saveGraphicsState()
                    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
                    let flipped = view.isFlipped ? NSRect(x: frame.minX, y: view.bounds.height - frame.maxY,
                                                          width: frame.width, height: frame.height) : frame
                    image.draw(in: flipped)
                    NSGraphicsContext.restoreGraphicsState()
                }
            }
            guard let png = rep.representation(using: .png, properties: [:]) else { exit(4) }
            try? png.write(to: URL(fileURLWithPath: path))
            print("SNAPSHOT \(path) \(Int(view.bounds.width))x\(Int(view.bounds.height))")
            fflush(stdout)
            c.ws.shutdown()
            exit(0)
        }
    }

    /// Another window, on `project` — or, without one, on a folder the user picks.
    func newWindow(project: String?) {
        let c = EditorWindowController(llmRoot: llmRoot, enginePort: enginePort)
        c.owner = self
        c.show(near: current?.window)
        controllers.append(c)
        c.ws.onChooseProject = { [weak c] in c?.chooseProjectSheet() }
        c.ws.onOpenProject = { [weak c] path in c?.switchProject(to: path) }
        if let p = project { c.open(p) }
        else { c.ws.needsProject = true; c.ws.starting = false }         // the welcome screen, with the picker on top
    }

    /// ⌘Q does not go through windowShouldClose: the host asks here, once, about every window's unsaved files.
    func shouldTerminate() -> NSApplication.TerminateReply {
        let dirty = controllers.flatMap { c in c.ws.open.filter(\.dirty).map { "\(c.ws.projectName)/\($0.path)" } }
        if dirty.isEmpty { return .terminateNow }
        let a = NSAlert()
        a.messageText = "\(dirty.count) file(s) have unsaved changes"
        a.informativeText = dirty.prefix(12).joined(separator: "\n") + (dirty.count > 12 ? "\n…" : "")
        a.addButton(withTitle: "Save all and quit")
        a.addButton(withTitle: "Quit without saving")
        a.addButton(withTitle: "Cancel")
        switch a.runModal() {
        case .alertFirstButtonReturn:
            Task { @MainActor in
                var ok = true
                for c in self.controllers { ok = await c.ws.saveAllAndWait() && ok }
                NSApp.reply(toApplicationShouldTerminate: ok)
                if !ok { self.controllers.first?.ws.say("Some files could not be saved; the editor stays open", bad: true) }
            }
            return .terminateLater
        case .alertSecondButtonReturn: return .terminateNow
        default: return .terminateCancel
        }
    }
    func willTerminate() { controllers.forEach { $0.ws.shutdown() } }

    // MARK: menus (act on the focused window)

    @objc func newEditorWindow() { newWindow(project: nil) }
    @objc func chooseProject() { current?.chooseProject() }
    @objc func save() { current?.ws.save() }

    // MARK: File menu: new / open / save as / revert, as in VS Code

    /// ⌘N: an empty "untitled.txt" (-2, -3…) at the project's top, opened — the editor's files live on disk.
    @objc func newTextFile() {
        guard let ws = current?.ws, !ws.root.isEmpty else { return }
        ws.mode = .ide
        ws.newFile(ws.untitledName())
    }

    /// ⌃⌥⌘N: asks for the new file's path in the project (folders are created; an existing file is opened).
    @objc func newFileNamed() {
        guard let ws = current?.ws, !ws.root.isEmpty else { return }
        let a = NSAlert()
        a.messageText = "New File"
        a.informativeText = "Path inside \(ws.projectName), e.g. src/app.py"
        let field = NSTextField(frame: NSRect(x: 0, y: 0, width: 320, height: 24))
        field.stringValue = ws.active.map { ($0.path as NSString).deletingLastPathComponent }.map { $0.isEmpty ? "" : $0 + "/" } ?? ""
        a.accessoryView = field
        a.addButton(withTitle: "Create"); a.addButton(withTitle: "Cancel")
        a.window.initialFirstResponder = field
        guard a.runModal() == .alertFirstButtonReturn else { return }
        guard let rel = ws.projectPath(field.stringValue) else {
            ws.say("“\(field.stringValue)” is not a file path inside the project", bad: true); return
        }
        ws.mode = .ide
        ws.newFile(rel)
    }

    /// ⌘O: a file from anywhere — inside the project it opens in a tab; outside, its folder becomes the project.
    @objc func openAnything() {
        guard let c = current else { return }
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        if !c.ws.root.isEmpty { panel.directoryURL = URL(fileURLWithPath: c.ws.root) }
        guard panel.runModal() == .OK, let url = panel.url else { return }
        let path = url.resolvingSymlinksInPath().path
        var isDir: ObjCBool = false
        FileManager.default.fileExists(atPath: path, isDirectory: &isDir)
        if isDir.boolValue { c.switchProject(to: path); return }
        let root = (c.ws.root as NSString).resolvingSymlinksInPath
        if !root.isEmpty, path.hasPrefix(root + "/") {
            c.ws.mode = .ide
            c.ws.openFile(String(path.dropFirst(root.count + 1)))
        } else {
            c.ws.pendingOpen = url.lastPathComponent              // opened once its folder is the project
            c.switchProject(to: url.deletingLastPathComponent().path)
        }
    }

    /// ⇧⌘S: the active file under another path in the project.
    @objc func saveAs() {
        guard let ws = current?.ws, let f = ws.active else { return }
        let panel = NSSavePanel()
        panel.directoryURL = URL(fileURLWithPath: ws.root + "/" + (f.path as NSString).deletingLastPathComponent)
        panel.nameFieldStringValue = (f.path as NSString).lastPathComponent
        panel.canCreateDirectories = true
        guard panel.runModal() == .OK, let url = panel.url else { return }
        let root = (ws.root as NSString).resolvingSymlinksInPath
        let target = url.deletingLastPathComponent().resolvingSymlinksInPath().path + "/" + url.lastPathComponent
        guard target.hasPrefix(root + "/"), let rel = ws.projectPath(String(target.dropFirst(root.count + 1))) else {
            ws.say("Save As works inside the project folder", bad: true); return
        }
        ws.saveAs(rel, overwrite: true)              // the save panel has asked about replacing an existing file
    }

    /// Throws away the active file's unsaved edits (asks first when there are any).
    @objc func revertFile() {
        guard let ws = current?.ws, let f = ws.active else { return }
        if f.dirty {
            let a = NSAlert()
            a.messageText = "Revert \(PathTools.displayName(f.path))?"
            a.informativeText = "Unsaved edits are lost; the file comes back as it is on disk."
            a.addButton(withTitle: "Revert"); a.addButton(withTitle: "Cancel")
            guard a.runModal() == .alertFirstButtonReturn else { return }
        }
        ws.revert()
    }

    @objc func openRecent(_ sender: NSMenuItem) {
        if let p = sender.representedObject as? String { current?.switchProject(to: p) }
    }
    @objc func clearRecent() { Workspace.clearRecentProjects() }

    /// Open Recent is filled each time it opens: the projects of this Mac, newest first.
    func menuNeedsUpdate(_ menu: NSMenu) {
        guard menu.title == "Open Recent" else { return }
        menu.removeAllItems()
        let recent = Workspace.recentProjects
        for p in recent {
            let i = NSMenuItem(title: (p as NSString).lastPathComponent, action: #selector(openRecent(_:)), keyEquivalent: "")
            i.target = self
            i.representedObject = p
            i.toolTip = p
            menu.addItem(i)
        }
        if recent.isEmpty { menu.addItem(NSMenuItem(title: "No recent projects", action: nil, keyEquivalent: "")) }
        menu.addItem(.separator())
        let clear = NSMenuItem(title: "Clear Recently Opened", action: #selector(clearRecent), keyEquivalent: "")
        clear.target = self
        clear.isEnabled = !recent.isEmpty
        menu.addItem(clear)
    }
    @objc func saveAll() { current?.ws.saveAll() }
    @objc func closeTab() { if let ws = current?.ws, let p = ws.activePath { ws.closeFile(p) } }
    @objc func toggleLayout() { if let ws = current?.ws { ws.mode = ws.mode == .chat ? .ide : .chat } }
    @objc func newChat() { current?.chat.newChat(); current?.ws.mode = .chat }
    @objc func togglePanel() { current?.ws.bottomVisible.toggle() }
    @objc func showTerminal() {
        if !ModuleSettings.shared.isOn(.terminal) { ModuleSettings.shared.toggle(.terminal) }
        current?.ws.showPanel("terminal")
    }
    @objc func showProblems() { current?.ws.showPanel("problems") }
    @objc func showBrowser() {                                  // the opt-in Preview module: switching it on shows it
        current?.ws.showPreviewTab()
    }
    @objc func showFiles() {
        guard let c = current else { return }
        c.ws.mode = .ide
        c.ws.leftTab = 0
    }
    @objc func showChanges() {
        guard let c = current else { return }
        if !ModuleSettings.shared.isOn(.git) { ModuleSettings.shared.toggle(.git) }
        c.ws.mode = .ide
        c.ws.leftTab = 1
    }
    @objc func toggleStatusBar() { ViewPrefs.shared.statusBar.toggle() }
    @objc func showPalette() { current?.ws.palette = paletteItems() }
    /// Every command of the menus (File, View and the Modules switches), flattened to "View › Zoom In" with its
    /// shortcut — the palette is the menu, so it never lists something the menus do not have.
    private func paletteItems() -> [PaletteItem] {
        var out: [PaletteItem] = []
        func walk(_ m: NSMenu, _ path: [String]) {
            for it in m.items where !it.isSeparatorItem && !it.isHidden {
                if let sub = it.submenu {
                    walk(sub, path + [it.title])
                } else if it.action != nil, it.isEnabled, it.action != #selector(showPalette) {
                    out.append(PaletteItem(title: (path + [it.title]).joined(separator: " › "),
                                           shortcut: PaletteItem.shortcut(it), item: it))
                }
            }
        }
        for top in menu?.items ?? [] {
            guard let sub = top.submenu, ["File", "View"].contains(sub.title) else { continue }
            walk(sub, [sub.title])
        }
        return out
    }
    @objc func zoomIn() { ViewPrefs.shared.zoom += 0.1 }
    @objc func zoomOut() { ViewPrefs.shared.zoom -= 0.1 }
    @objc func zoomReset() { ViewPrefs.shared.zoom = 1.0 }
    @objc func openVoiceChat() { AppHost.openVoice() }
    @objc func openPanel() { AppHost.openPanel() }
    @objc func toggleModule(_ sender: NSMenuItem) {
        if let m = sender.representedObject as? ModuleID { ModuleSettings.shared.toggle(m) }
    }

    func validateMenuItem(_ item: NSMenuItem) -> Bool {
        if let m = item.representedObject as? ModuleID {
            item.state = ModuleSettings.shared.isOn(m) ? .on : .off
            return m != .files
        }
        if item.action == #selector(toggleStatusBar) { item.state = ViewPrefs.shared.statusBar ? .on : .off }
        if item.action == #selector(zoomIn) { return ViewPrefs.shared.zoom < 2.0 }
        if item.action == #selector(zoomOut) { return ViewPrefs.shared.zoom > 0.7 }
        if item.action == #selector(save) || item.action == #selector(saveAs) || item.action == #selector(revertFile) {
            return current?.ws.active != nil
        }
        if item.action == #selector(closeTab) { return current?.ws.activeTab != nil }
        if item.action == #selector(newTextFile) || item.action == #selector(newFileNamed) {
            return !(current?.ws.root.isEmpty ?? true)
        }
        if item.action == #selector(chooseProject) || item.action == #selector(newChat) { return current != nil }
        return true
    }

    /// App · File · Edit · View · Window · Help — the same set of menus a Mac editor has, so nothing a person
    /// looks for in the menu bar is missing. Edit is titled "Edit" so the system adds Autofill, Dictation and Emoji.
    private func buildMenus() {
        let main = NSMenu()
        func add(_ title: String, _ items: [NSMenuItem]) {
            let top = NSMenuItem(); main.addItem(top)
            let m = NSMenu(title: title); items.forEach(m.addItem); top.submenu = m
        }
        func item(_ title: String, _ action: Selector?, _ key: String = "", _ mods: NSEvent.ModifierFlags = .command) -> NSMenuItem {
            let i = NSMenuItem(title: title, action: action, keyEquivalent: key)
            i.keyEquivalentModifierMask = mods
            if action != nil { i.target = self }
            return i
        }
        main.addItem(AppMenus.applicationMenu())
        let recentItem = NSMenuItem(title: "Open Recent", action: nil, keyEquivalent: "")
        let recentMenu = NSMenu(title: "Open Recent")
        recentMenu.delegate = self
        recentItem.submenu = recentMenu
        add("File", [item("New Text File", #selector(newTextFile), "n"),
                     item("New File…", #selector(newFileNamed), "n", [.command, .option, .control]),
                     item("New Chat", #selector(newChat), "n", [.command, .option]),
                     item("New Window", #selector(newEditorWindow), "n", [.command, .shift]), .separator(),
                     item("Open…", #selector(openAnything), "o"),
                     item("Open Folder…", #selector(chooseProject)),
                     recentItem, .separator(),
                     item("New Terminal", #selector(showTerminal)),
                     item("New Browser", #selector(showBrowser)),
                     .separator(),
                     item("Save", #selector(save), "s"), item("Save As…", #selector(saveAs), "s", [.command, .shift]),
                     item("Save All", #selector(saveAll), "s", [.command, .option]),
                     item("Revert File", #selector(revertFile)),
                     item("Close Tab", #selector(closeTab), "w"), .separator(),
                     item("Open Voice Chat", #selector(openVoiceChat)),
                     item("Open LLMBar Panel", #selector(openPanel))])
        add("Edit", [
            NSMenuItem(title: "Undo", action: Selector(("undo:")), keyEquivalent: "z"),
            { let r = NSMenuItem(title: "Redo", action: Selector(("redo:")), keyEquivalent: "z")
              r.keyEquivalentModifierMask = [.command, .shift]; return r }(), .separator(),
            NSMenuItem(title: "Cut", action: #selector(NSText.cut(_:)), keyEquivalent: "x"),
            NSMenuItem(title: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c"),
            NSMenuItem(title: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v"),
            .separator(),
            NSMenuItem(title: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a"),
        ])
        var view = [item("Chat ⇄ Editor", #selector(toggleLayout), "e"),
                    item("Files", #selector(showFiles), "e", [.command, .shift]),
                    item("Changes", #selector(showChanges), "g", [.control, .shift]),
                    item("Browser", #selector(showBrowser), "b", [.command, .shift]),
                    item("Terminal", #selector(showTerminal), "`", .control),
                    item("Problems", #selector(showProblems), "m", [.command, .shift]),
                    item("Show / Hide Panel", #selector(togglePanel), "j"), .separator(),
                    item("Command Palette…", #selector(showPalette), "p", [.command, .shift]),
                    item("Status Bar", #selector(toggleStatusBar)), .separator(),
                    item("Zoom In", #selector(zoomIn), "+"), item("Zoom Out", #selector(zoomOut), "-"),
                    item("Reset Zoom", #selector(zoomReset), "0"), .separator()]
        let modulesItem = NSMenuItem(title: "Modules", action: nil, keyEquivalent: "")
        let modulesMenu = NSMenu(title: "Modules")
        for m in ModuleID.allCases {
            let i = item(m.title, #selector(toggleModule(_:)))
            i.representedObject = m
            modulesMenu.addItem(i)
        }
        modulesItem.submenu = modulesMenu
        view.append(modulesItem)
        add("View", view)
        main.addItem(AppMenus.windowMenu())
        main.addItem(AppMenus.helpMenu())
        menu = main
    }
}
