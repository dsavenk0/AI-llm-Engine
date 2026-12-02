// `LLMEditor --selftest --root <dir> --llm-root <dir>`: drives the Workspace against a real backend with
// no window, prints what it checked, and exits 0/1. Used by tests/test_editor_app.py.
import AppKit

@MainActor
func runSelfTest(_ ws: Workspace, root: String) {
    var failures: [String] = []
    func check(_ ok: Bool, _ what: String) { print((ok ? "ok   " : "FAIL ") + what); if !ok { failures.append(what) } }
    Task { @MainActor in
        ws.openProject(root)
        for _ in 0..<150 where ws.starting { try? await Task.sleep(nanoseconds: 100_000_000) }
        check(!ws.starting && ws.fatal == nil, "backend started (\(ws.fatal ?? "no error"))")
        check(!ws.projectName.isEmpty, "project name: \(ws.projectName)")
        check((ws.tree[""] ?? []).contains { $0.name == "hello.py" }, "tree lists hello.py")
        check(ws.git?.repo == true && ws.git?.branch != nil, "git status decoded (\(ws.git?.branch ?? "?"))")

        ws.openFile("hello.py")
        for _ in 0..<50 where ws.active == nil { try? await Task.sleep(nanoseconds: 100_000_000) }
        let f = ws.active
        check(f?.path == "hello.py", "file opened")
        check(f?.language == "python", "language detected: \(f?.language ?? "?")")
        check((f?.outline.first?.name) == "Greeter", "outline decoded: \(f?.outline.map(\.name) ?? [])")
        check((f?.spans.contains { $0.kind == "keyword" }) == true, "spans decoded: \(f?.spans.count ?? 0)")
        check((f?.outline.first?.children.first?.name) == "hello", "method nested under the class")

        if let f {                                        // edit → analyze → save → on disk
            f.text += "\ndef added():\n    return 'é😀'\n"
            f.version += 1
            await ws.analyze(f)
            check(f.outline.contains { $0.name == "added" }, "re-analysis sees the new function")
            let map = OffsetMap(f.text)
            let emoji = f.spans.first { $0.kind == "string" && (map.range(start: $0.start, end: $0.end).map { (f.text as NSString).substring(with: $0).contains("😀") } ?? false) }
            check(emoji != nil, "a span around an emoji maps back to the right UTF-16 range")
            ws.save()
            for _ in 0..<50 where f.dirty { try? await Task.sleep(nanoseconds: 100_000_000) }
            let onDisk = (try? String(contentsOfFile: root + "/hello.py", encoding: .utf8)) ?? ""
            check(!f.dirty && onDisk.contains("def added"), "saved to disk")
        }
        await ws.refreshGit()
        check(ws.git?.files?.contains { $0.path == "hello.py" && $0.status == "modified" } == true, "git sees the modification")

        let hits: SearchResponse? = try? await ws.backend.get("/api/search?q=Greeter")
        check((hits?.hits.first?.path) == "hello.py", "search finds Greeter")
        await ws.loadAllFiles()
        check(ws.allFiles.contains("hello.py"), "quick-open file list")

        // the agent endpoint answers (the model is not running here: an error event is the proof it is wired)
        var sawError = false
        do {
            for try await ev in ws.backend.agent(messages: [["role": "user", "content": "hi"]], attachments: ["hello.py"],
                                                 think: false, autoEdit: false) {
                if case .error = ev { sawError = true }
            }
        } catch {}
        check(sawError, "agent stream delivers events (error when no model runs)")

        // problems: a file with a syntax error is flagged, counted, and can be sent to the assistant
        ws.openFile("broken.py")
        for _ in 0..<50 where !ws.open.contains(where: { $0.path == "broken.py" }) { try? await Task.sleep(nanoseconds: 100_000_000) }
        if let b = ws.open.first(where: { $0.path == "broken.py" }) {
            for _ in 0..<30 where b.diagnostics.isEmpty { try? await Task.sleep(nanoseconds: 100_000_000) }
            check(b.diagnostics.first?.line == 2 && b.diagnostics.first?.isError == true,
                  "syntax error found on line 2: \(b.diagnostics.first?.message ?? "none")")
            check(ws.problemSummary.errors >= 1, "problem counter: \(ws.problemSummary.errors)")
            if let d = b.diagnostics.first {
                var asked = false
                ws.onAsk = { asked = true }
                ws.askAboutProblem(d, in: b)
                check(asked && ws.draft.contains("broken.py") && ws.draft.contains("line 2") && ws.draft.contains(d.message),
                      "the problem is in the assistant's composer")
                check(ws.attachments.contains("broken.py"), "and the file is attached")
            }
        } else { check(false, "broken.py opened") }

        // terminal: a real shell on a pty, started lazily
        let term = ws.terminalSession()
        check(!term.running, "no shell before the panel is shown")
        term.start()
        term.send("echo pty_$((6*7))_ok\r")
        for _ in 0..<80 where !term.buffer.text.contains("pty_42_ok") { try? await Task.sleep(nanoseconds: 100_000_000) }
        check(term.buffer.text.contains("pty_42_ok"), "the shell ran a command and its output reached the buffer")
        term.send("printf '\\033[31mred\\033[0m\\n'\r")
        for _ in 0..<50 where !term.buffer.lines.contains(where: { $0.contains { $0.style.fg == .index(1) } }) {
            try? await Task.sleep(nanoseconds: 100_000_000) }
        check(term.buffer.lines.contains { $0.contains { $0.style.fg == .index(1) } }, "ANSI colour from the shell was parsed")
        ws.askAboutTerminal(term.buffer.text)
        check(ws.draft.contains("pty_42_ok") && ws.draft.contains("terminal"), "terminal output can be sent to the assistant")

        // the pty has a real size and follows the panel; a full-screen program (vim) runs on the alternate screen
        term.send("stty size\r")
        for _ in 0..<50 where !term.buffer.text.contains("30 110") { try? await Task.sleep(nanoseconds: 100_000_000) }
        check(term.buffer.text.contains("30 110"), "the pty starts at the size the screen model has")
        term.resize(rows: 20, cols: 80)
        for _ in 0..<20 where !term.buffer.text.contains("20 80") {      // the helper applies it a moment later
            term.send("stty size\r")
            try? await Task.sleep(nanoseconds: 400_000_000)
        }
        check(term.buffer.text.contains("20 80"), "a resize reaches the pty (the helper applies it)")
        if FileManager.default.isExecutableFile(atPath: "/usr/bin/vim") {
            term.send("vim -u NONE -N\r")
            for _ in 0..<80 where !term.buffer.alternateScreen { try? await Task.sleep(nanoseconds: 100_000_000) }
            check(term.buffer.alternateScreen, "vim switches to the alternate screen")
            term.send("ihello_vim_text\u{1B}")
            for _ in 0..<60 where !term.buffer.text.contains("hello_vim_text") { try? await Task.sleep(nanoseconds: 100_000_000) }
            check(term.buffer.text.contains("hello_vim_text") && term.buffer.lines.count == 20, "vim draws on a grid of the pty's size")
            term.send(":q!\r")
            for _ in 0..<80 where term.buffer.alternateScreen { try? await Task.sleep(nanoseconds: 100_000_000) }
            check(!term.buffer.alternateScreen && !term.buffer.text.contains("hello_vim_text")
                  && term.buffer.text.contains("pty_42_ok"), "leaving vim restores the scrollback, nothing of the editor stays")
        }
        term.resize(rows: 30, cols: 110)

        // a second terminal is its own shell: its output does not appear in the first, and closing it keeps the first
        ws.newTerminal()
        let term2 = ws.terminalSession()
        check(term2 !== term && ws.terminalTabs.count == 2 && ws.terminalTabs.active == 1, "a new terminal is another session, shown")
        term2.start()
        term2.send("echo second_$((5*5))_shell\r")
        for _ in 0..<80 where !term2.buffer.text.contains("second_25_shell") { try? await Task.sleep(nanoseconds: 100_000_000) }
        check(term2.buffer.text.contains("second_25_shell") && !term.buffer.text.contains("second_25_shell"),
              "the second shell ran its own command; the first did not see it")
        ws.closeTerminal(at: 1)
        check(ws.terminalTabs.count == 1 && ws.terminalSession() === term && term.running, "closing it returns to the first, still running")
        ws.closeTerminal(at: 0)
        check(ws.terminalTabs.count == 1, "the last terminal cannot be closed")

        // attachments: in the project → by path; elsewhere → its text; a binary file or an unreadable one → refused
        let realRoot = (root as NSString).resolvingSymlinksInPath
        let outside = NSTemporaryDirectory() + "llm-selftest-outside.txt"
        try? "text from elsewhere".write(toFile: outside, atomically: true, encoding: .utf8)
        if case .project(let rel)? = try? Attach.make(URL(fileURLWithPath: realRoot + "/hello.py"), root: realRoot) {
            check(rel == "hello.py", "a file in the project is attached by path")
        } else { check(false, "a file in the project is attached by path") }
        if case .inline(let f)? = try? Attach.make(URL(fileURLWithPath: outside), root: realRoot) {
            check(f.text == "text from elsewhere", "a file from elsewhere travels as text")
        } else { check(false, "a file from elsewhere travels as text") }
        let bin = NSTemporaryDirectory() + "llm-selftest.bin"
        FileManager.default.createFile(atPath: bin, contents: Data([0, 1, 2, 3, 0]))
        check((try? Attach.make(URL(fileURLWithPath: bin), root: realRoot)) == nil, "a binary file is refused")
        ws.addAttachment(from: URL(fileURLWithPath: outside))
        check(ws.inline.count == 1, "addAttachment puts it in the composer's list")

        // branches: list, create + switch, come back
        await ws.loadBranches()
        let original = ws.branches?.current ?? ""
        check(!original.isEmpty && ws.branches?.local.contains(original) == true, "branches listed (current \(original))")
        ws.checkout("selftest-branch", create: true)
        for _ in 0..<50 where ws.branches?.current != "selftest-branch" { try? await Task.sleep(nanoseconds: 100_000_000) }
        check(ws.branches?.current == "selftest-branch" && ws.git?.branch == "selftest-branch", "created and switched to a branch")
        ws.checkout(original)
        for _ in 0..<50 where ws.branches?.current != original { try? await Task.sleep(nanoseconds: 100_000_000) }
        check(ws.branches?.current == original, "switched back")

        // knowledge: chats saved before it (and by `llm chat`) still open; the choice survives a save
        let old = #"[{"id":"0F1E2D3C-4B5A-6978-8796-A5B4C3D2E1F0","title":"Old","updated":0,"items":[]}]"#
        let decoded = try? JSONDecoder().decode([ChatSession].self, from: Data(old.utf8))
        check(decoded?.first?.title == "Old" && decoded?.first?.knowledgeChoice.isOff == true,
              "a chat saved without knowledge fields opens, with Knowledge off")
        var withChoice = ChatSession()
        withChoice.knowledgeChoice = KnowledgeChoice(libraries: [3], ownDocuments: true)
        let round = (try? JSONEncoder().encode([withChoice])).flatMap { try? JSONDecoder().decode([ChatSession].self, from: $0) }
        check(round?.first?.knowledge == [3] && round?.first?.knowledgeChat == true, "the knowledge choice is saved with the chat")

        // File menu: new files never overwrite, paths stay in the project, Save As keeps the original, Revert reloads
        check(ws.untitledName() == "untitled.txt", "the first new text file is untitled.txt")
        ws.newFile("untitled.txt")
        for _ in 0..<50 where ws.activePath != "untitled.txt" { try? await Task.sleep(nanoseconds: 100_000_000) }
        check(FileManager.default.fileExists(atPath: root + "/untitled.txt"), "New Text File creates it on disk")
        check(ws.untitledName() == "untitled-2.txt", "the next one is untitled-2.txt")
        ws.newFile("hello.py")                                  // exists: opened, not emptied
        try? await Task.sleep(nanoseconds: 600_000_000)
        let keep = (try? String(contentsOfFile: root + "/hello.py", encoding: .utf8)) ?? ""
        check(keep.contains("class Greeter"), "a new file with an existing name does not empty it")
        check(ws.projectPath("../etc/passwd") == nil && ws.projectPath("/etc/hosts") == nil && ws.projectPath(".git/x") == nil,
              "paths out of the project are refused")
        check(ws.projectPath("src/new.py") == "src/new.py" && ws.projectPath(root + "/a/b.txt") == "a/b.txt",
              "project paths are accepted, absolute ones inside too")
        ws.openFile("hello.py")
        for _ in 0..<50 where ws.active?.path != "hello.py" { try? await Task.sleep(nanoseconds: 100_000_000) }
        if let f = ws.active {
            f.text += "\n# edited in the buffer\n"; f.version += 1
            ws.saveAs("copy/hello_copy.py", overwrite: true)
            for _ in 0..<50 where ws.active?.path != "copy/hello_copy.py" { try? await Task.sleep(nanoseconds: 100_000_000) }
            let copy = (try? String(contentsOfFile: root + "/copy/hello_copy.py", encoding: .utf8)) ?? ""
            let original = (try? String(contentsOfFile: root + "/hello.py", encoding: .utf8)) ?? ""
            check(copy.contains("# edited in the buffer"), "Save As writes the buffer to the new path (folders made)")
            check(!original.contains("# edited in the buffer") && !ws.open.contains { $0.path == "hello.py" },
                  "the original file keeps its saved text and its tab closes")
        }
        if let c = ws.active {
            c.text = "scribbled"; c.version += 1
            ws.revert()
            for _ in 0..<50 where ws.active?.dirty == true { try? await Task.sleep(nanoseconds: 100_000_000) }
            check(ws.active?.text.contains("# edited in the buffer") == true && ws.active?.dirty == false,
                  "Revert brings the text back from the disk")
        }

        // the assistant's browser tools on the Preview tab's own page (PageDriver): open, read, click, what it logged
        let page = NSTemporaryDirectory() + "llm-selftest-page.html"
        try? """
        <!doctype html><title>Probe</title><p id="c">Count: 0</p><button onclick="document.getElementById('c').textContent='Count: 1'">Increment</button>
        <script>console.error('selftest boom')</script>
        """.write(toFile: page, atomically: true, encoding: .utf8)
        let shown = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 900, height: 600), styleMask: [.borderless],
                             backing: .buffered, defer: false)                // the panel's place: a laid-out page
        shown.contentView = ws.preview.ensureWeb()
        @MainActor func drive(_ req: [String: Any]) async -> [String: Any] {
            await withCheckedContinuation { cont in ws.preview.agentDriver().enqueue(req) { cont.resume(returning: $0) } }
        }
        let opened = await drive(["cmd": "open", "url": URL(fileURLWithPath: page).absoluteString])
        let snap = opened["page"] as? [String: Any]
        let elements = snap?["elements"] as? [[String: Any]] ?? []
        let events = (opened["events"] as? [[String: Any]] ?? []).compactMap { $0["text"] as? String }
        check(opened["ok"] as? Bool == true && snap?["title"] as? String == "Probe", "the preview page opens for the assistant")
        check(elements.first?["name"] as? String == "Increment", "its button is offered as e1: \(elements)")
        check(events.contains { $0.contains("selftest boom") }, "the page's console error is reported: \(events)")
        let clicked = await drive(["cmd": "click", "ref": "e1"])
        check(((clicked["page"] as? [String: Any])?["text"] as? String ?? "").contains("Count: 1"), "a click works on it")
        check(ws.preview.address.hasSuffix("llm-selftest-page.html"), "the Preview's address follows: \(ws.preview.address)")
        let missing = await drive(["cmd": "open", "url": "http://127.0.0.1:9/"])
        check(missing["ok"] as? Bool == false, "a page that does not load is an error: \(missing["error"] ?? "")")
        let sized = await drive(["cmd": "resize", "width": 390, "height": 844])
        check((sized["note"] as? String ?? "").contains("keeps the size"), "the preview keeps the user's size")

        ws.shutdown()
        print(failures.isEmpty ? "SELFTEST OK" : "SELFTEST FAILED: \(failures.count)")
        exit(failures.isEmpty ? 0 : 1)
    }
}
