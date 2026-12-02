// Files, outline and git — three independent modules (each only needs the Workspace).
import SwiftUI

// MARK: - Files

struct FilesModuleView: View {
    @ObservedObject var ws: Workspace
    @State private var query = ""
    @State private var contentHits: [SearchHit] = []
    @State private var searching = false
    @State private var newName = ""
    @State private var showNew = false

    private var nameMatches: [String] {
        guard !query.isEmpty else { return [] }
        let q = query.lowercased()
        return ws.allFiles.filter { $0.lowercased().contains(q) }.prefix(60).map { $0 }
    }

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 6) {
                Image(systemName: "magnifyingglass").foregroundColor(.secondary)
                TextField("Files, text…", text: $query)
                    .textFieldStyle(.plain)
                    .onSubmit { runContentSearch() }
                if !query.isEmpty { Button { query = ""; contentHits = [] } label: { Image(systemName: "xmark.circle.fill") }
                    .buttonStyle(.plain).foregroundColor(.secondary) }
                Button { showNew = true } label: { Image(systemName: "doc.badge.plus") }
                    .buttonStyle(.plain).help("New file")
            }
            .padding(8)
            .background(Color.primary.opacity(0.05), in: RoundedRectangle(cornerRadius: 8))
            .padding(8)
            HStack { AccentCaption(text: "Files", color: Palette.accent); Spacer()
                     Text("\(ws.allFiles.count)").font(.system(size: 10, design: .monospaced)).foregroundColor(.secondary) }
                .padding(.horizontal, 10).padding(.bottom, 4)
            Divider()
            if query.isEmpty {
                ScrollView { LazyVStack(alignment: .leading, spacing: 0) { TreeRows(ws: ws, path: "", depth: 0) } }
            } else {
                List {
                    if !nameMatches.isEmpty {
                        Section("Files") {
                            ForEach(nameMatches, id: \.self) { p in
                                Button { ws.openFile(p) } label: {
                                    VStack(alignment: .leading) {
                                        Text(PathTools.displayName(p))
                                        Text(p).font(.caption).foregroundColor(.secondary)
                                    }
                                }.buttonStyle(.plain)
                            }
                        }
                    }
                    Section(searching ? "Searching…" : "Text (press Return)") {
                        ForEach(contentHits) { h in
                            Button { ws.openFile(h.path, line: Int(h.line)) } label: {
                                VStack(alignment: .leading) {
                                    Text("\(h.path):\(h.line)").font(.caption).foregroundColor(.secondary)
                                    Text(h.text.trimmingCharacters(in: .whitespaces)).lineLimit(1).font(.system(.body, design: .monospaced))
                                }
                            }.buttonStyle(.plain)
                        }
                    }
                }.listStyle(.plain)
            }
        }
        .alert("New file", isPresented: $showNew) {
            TextField("path/relative/to/project.txt", text: $newName)
            Button("Create") { if !newName.isEmpty { ws.newFile(newName); newName = "" } }
            Button("Cancel", role: .cancel) { newName = "" }
        }
    }

    private func runContentSearch() {
        guard !query.isEmpty else { return }
        searching = true
        ws.guarded("Search") {
            let r: SearchResponse = try await ws.backend.get("/api/search?q=\(ws.backend.encoded(query))")
            contentHits = r.hits
            searching = false
        }
    }
}

struct TreeRows: View {
    @ObservedObject var ws: Workspace
    let path: String
    let depth: Int

    var body: some View {
        ForEach(ws.tree[path] ?? []) { e in
            if e.isDir {
                Button { ws.toggleDir(e.path) } label: {
                    HStack(spacing: 4) {
                        Image(systemName: ws.expanded.contains(e.path) ? "chevron.down" : "chevron.right").font(.caption2).frame(width: 12)
                        Image(systemName: "folder").foregroundColor(.accentColor)
                        Text(e.name).lineLimit(1)
                        Spacer()
                    }.padding(.leading, CGFloat(depth) * 14 + 8).padding(.vertical, 3).contentShape(Rectangle())
                }.buttonStyle(.plain)
                if ws.expanded.contains(e.path) { TreeRows(ws: ws, path: e.path, depth: depth + 1) }
            } else {
                HStack(spacing: 4) {
                    FileIcon(name: e.name).frame(width: 16)
                    Text(e.name).lineLimit(1)
                    Spacer()
                    Button { ws.attach(e.path) } label: { Image(systemName: "paperclip") }
                        .buttonStyle(.plain).foregroundColor(.secondary).help("Attach to the next message")
                }
                .padding(.leading, CGFloat(depth) * 14 + 20).padding(.trailing, 8).padding(.vertical, 3)
                .background(ws.activePath == e.path ? Color.accentColor.opacity(0.18) : Color.clear)
                .contentShape(Rectangle())
                .onTapGesture { ws.openFile(e.path) }
            }
        }
    }
}

// MARK: - Outline

struct OutlineModuleView: View {
    @ObservedObject var ws: Workspace

    var body: some View {
        VStack(spacing: 0) {
            HStack { AccentCaption(text: "Outline", color: Palette.phosphor); Spacer() }
                .padding(.horizontal, 10).padding(.vertical, 6)
            Divider()
            if let f = ws.active { OutlineList(file: f, ws: ws) }
            else { Text("Open a file to see its structure").foregroundColor(.secondary).frame(maxWidth: .infinity, maxHeight: .infinity) }
        }
    }
}

private struct OutlineList: View {
    @ObservedObject var file: OpenFile
    @ObservedObject var ws: Workspace

    private func rows(_ items: [Symbol], depth: Int = 0) -> [(Symbol, Int)] {
        items.flatMap { [($0, depth)] + rows($0.children, depth: depth + 1) }
    }

    var body: some View {
        let flat = rows(file.outline)
        if flat.isEmpty {
            VStack(spacing: 4) {
                Text("No functions, classes or headings found").foregroundColor(.secondary)
                Text("The outline lists a file's structure — it fills in for source code and Markdown.")
                    .font(.caption).foregroundColor(.secondary).multilineTextAlignment(.center)
            }.padding(20).frame(maxWidth: .infinity, maxHeight: .infinity)
        } else {
            List(flat, id: \.0.id) { sym, depth in
                Button { file.jumpLine = sym.line } label: {
                    HStack(spacing: 6) {
                        Text(String(sym.kind.prefix(3)).uppercased())
                            .font(.system(size: 9, weight: .semibold)).padding(.horizontal, 4)
                            .background(Color.primary.opacity(0.08), in: RoundedRectangle(cornerRadius: 3))
                        Text(sym.name).lineLimit(1)
                        Spacer()
                        Text("\(sym.line)").font(.caption).foregroundColor(.secondary)
                    }.padding(.leading, CGFloat(depth) * 12)
                }.buttonStyle(.plain)
            }.listStyle(.plain).clipped()
        }
    }
}

// MARK: - GitHub (through the `gh` command-line tool: its login, its credentials)

struct GitHubSection: View {
    @ObservedObject var ws: Workspace
    @State private var status: GitHubStatus?
    @State private var prs: [PullRequest] = []
    @State private var expanded = false
    @State private var title = ""
    @State private var body_ = ""
    @State private var draft = false
    @State private var busy = false

    var body: some View {
        DisclosureGroup(isExpanded: $expanded) {
            VStack(alignment: .leading, spacing: 8) {
                if let s = status {
                    if !s.installed {
                        Text("The GitHub command-line tool is not installed.").foregroundColor(.secondary)
                        Button("Copy “brew install gh”") {
                            NSPasteboard.general.clearContents(); NSPasteboard.general.setString("brew install gh", forType: .string)
                        }
                    } else if !s.authenticated {
                        Text("Not signed in to GitHub.").foregroundColor(.secondary)
                        Button("Sign in in the terminal") {
                            ws.showPanel("terminal")
                            let t = ws.terminalSession(); t.start()
                            t.send("gh auth login --web --git-protocol https\r")
                        }
                        Button("I have signed in — check again") { reload() }
                    } else {
                        Label("Signed in as \(s.user ?? "?")" + (s.repo.map { " · \($0)" } ?? ""), systemImage: "checkmark.seal")
                            .foregroundColor(.secondary)
                        if s.repo == nil { createRepo() } else { pullRequests(s) }
                    }
                } else { ProgressView().controlSize(.small) }
            }.padding(.top, 6)
        } label: {
            Label("GitHub", systemImage: "network").font(.callout)
        }
        .onChange(of: expanded) { open in if open { reload() } }
    }

    private func reload() {
        Task {
            status = try? await ws.backend.get("/api/github/status")
            if status?.authenticated == true, status?.repo != nil {
                let r: PullRequestsResponse? = try? await ws.backend.get("/api/github/prs")
                prs = r?.prs ?? []
            }
        }
    }

    @ViewBuilder private func pullRequests(_ s: GitHubStatus) -> some View {
        if prs.isEmpty { Text("No open pull requests").font(.caption).foregroundColor(.secondary) }
        ForEach(prs) { pr in
            Button { if let u = URL(string: pr.url) { NSWorkspace.shared.open(u) } } label: {
                HStack { Text("#\(pr.number)").foregroundColor(.secondary); Text(pr.title).lineLimit(1); Spacer()
                         Text(pr.headRefName).font(.caption).foregroundColor(.secondary) }
            }.buttonStyle(.plain)
        }
        Divider()
        Text("New pull request from \(ws.git?.branch ?? "this branch")").font(.caption).foregroundColor(.secondary)
        TextField("Title", text: $title).textFieldStyle(.roundedBorder)
        TextField("Description", text: $body_, axis: .vertical).lineLimit(2...5).textFieldStyle(.roundedBorder)
        HStack {
            Toggle("Draft", isOn: $draft).toggleStyle(.checkbox)
            Spacer()
            Button("Create pull request…") { createPR() }
                .disabled(title.trimmingCharacters(in: .whitespaces).isEmpty || busy)
        }
    }

    private func createRepo() -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Text("This project has no GitHub remote.").font(.caption).foregroundColor(.secondary)
            Button("Create a private repository from this folder…") { newRepo() }.disabled(busy)
        }
    }

    private func createPR() {
        let a = NSAlert()
        a.messageText = "Open a pull request?"
        a.informativeText = "“\(title)” from \(ws.git?.branch ?? "this branch") — visible on GitHub as soon as it is created. Push the branch first."
        a.addButton(withTitle: "Create"); a.addButton(withTitle: "Cancel")
        guard a.runModal() == .alertFirstButtonReturn else { return }
        busy = true
        let t = title, b = body_, d = draft
        ws.guarded("Pull request") {
            defer { busy = false }
            let r: URLResponseBody = try await ws.backend.request("POST", "/api/github/pr", body: [
                "title": t, "body": b, "draft": d, "confirm": true])
            title = ""; body_ = ""
            ws.say("Pull request created")
            if let u = URL(string: r.url) { NSWorkspace.shared.open(u) }
            reload()
        }
    }

    private func newRepo() {
        let a = NSAlert()
        a.messageText = "Create a private GitHub repository"
        a.informativeText = "The folder is published as a new private repository under your account and the current branch is pushed."
        let field = NSTextField(frame: NSRect(x: 0, y: 0, width: 260, height: 24))
        field.stringValue = ws.projectName
        a.accessoryView = field
        a.addButton(withTitle: "Create and push"); a.addButton(withTitle: "Cancel")
        guard a.runModal() == .alertFirstButtonReturn else { return }
        busy = true
        let name = field.stringValue
        ws.guarded("Create repository") {
            defer { busy = false }
            let r: CreateRepoResponse = try await ws.backend.request("POST", "/api/github/create_repo", body: [
                "name": name, "private": true, "confirm": true])
            ws.git = r.git
            ws.say("Repository created")
            if let u = URL(string: r.url) { NSWorkspace.shared.open(u) }
            reload()
        }
    }
}

// MARK: - Git

struct GitModuleView: View {
    @ObservedObject var ws: Workspace
    @State private var selected: Set<String> = []
    @State private var message = ""
    @State private var busy = false

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if let g = ws.git, g.repo {
                AccentCaption(text: "Changes", color: Palette.yellow)
                HStack {
                    Image(systemName: "arrow.triangle.branch").foregroundColor(Palette.accent)
                    Text(g.branch ?? "?").bold()
                    if let a = g.ahead, a > 0 { Text("↑\(a)").foregroundColor(.secondary) }
                    if let b = g.behind, b > 0 { Text("↓\(b)").foregroundColor(.secondary) }
                    Spacer()
                    if !(g.files ?? []).isEmpty {
                        Button { ws.discardChanges(nil) } label: { Image(systemName: "arrow.uturn.backward") }
                            .buttonStyle(.plain).help("Discard all changes…")
                    }
                    Button { Task { await ws.refreshGit() } } label: { Image(systemName: "arrow.clockwise") }
                        .buttonStyle(.plain).help("Refresh")
                }
                if (g.files ?? []).isEmpty {
                    Text("Working tree clean").foregroundColor(.secondary).frame(maxWidth: .infinity, minHeight: 60)
                } else {
                    List(g.files ?? []) { f in
                        // like VS Code: the file's name first, its folder dimmed after it, the status letter at the end
                        let name = PathTools.displayName(f.path.hasSuffix("/") ? String(f.path.dropLast()) : f.path)
                        let folder = (f.path as NSString).deletingLastPathComponent
                        HStack(spacing: 6) {
                            Toggle("", isOn: Binding(get: { selected.contains(f.path) },
                                                     set: { on in if on { selected.insert(f.path) } else { selected.remove(f.path) } }))
                                .labelsHidden()
                            FileIcon(name: f.path)
                            Text(name).lineLimit(1).layoutPriority(1)
                                .strikethrough(f.status == "deleted", color: .secondary)
                            Text(folder).font(.caption).foregroundColor(.secondary).lineLimit(1).truncationMode(.head)
                            Spacer(minLength: 4)
                            Button { ws.discardChanges([f.path]) } label: { Image(systemName: "arrow.uturn.backward") }
                                .buttonStyle(.plain).foregroundColor(.secondary).help("Discard changes in this file…")
                            Text(label(f.status)).bold().foregroundColor(color(f.status)).frame(width: 14)
                                .help(f.status)
                        }
                        .contentShape(Rectangle())
                        .onTapGesture { showDiff(f.path) }
                        .help(f.path)
                    }.listStyle(.plain)
                }
                TextField("Commit message", text: $message, axis: .vertical).lineLimit(1...4).textFieldStyle(.roundedBorder)
                HStack {
                    Button("Commit selected") { commit() }.disabled(message.trimmingCharacters(in: .whitespaces).isEmpty || selected.isEmpty || busy)
                    Spacer()
                    Button("Push \(g.branch ?? "")…") { push(g) }.disabled(busy || (g.remotes ?? []).isEmpty)
                        .help((g.remotes ?? []).isEmpty ? "No remote configured" : "Send commits to the remote")
                }
                if ModuleSettings.shared.isOn(.github) { Divider(); GitHubSection(ws: ws) }
                Spacer(minLength: 0)
            } else {
                Text("Not a git repository").foregroundColor(.secondary).frame(maxWidth: .infinity, maxHeight: .infinity)
            }
        }
        .padding(8)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .onChange(of: ws.git?.files?.map(\.path) ?? []) { paths in selected = Set(paths) }
        .onAppear { selected = Set(ws.git?.files?.map(\.path) ?? []) }
    }

    private func label(_ s: String) -> String { ["modified": "M", "added": "A", "deleted": "D", "renamed": "R", "untracked": "U"][s] ?? s }
    private func color(_ s: String) -> Color { s == "deleted" ? .red : s == "modified" ? Palette.yellow : Palette.phosphor }

    private func showDiff(_ path: String) {
        ws.guarded("Diff") {
            let r: DiffResponse = try await ws.backend.get("/api/git/diff?path=\(ws.backend.encoded(path))")
            ws.showDiffTab(path, diff: r.diff)
        }
    }

    private func commit() {
        busy = true
        let paths = Array(selected), msg = message
        ws.guarded("Commit") {
            defer { busy = false }
            let r: CommitResponse = try await ws.backend.request("POST", "/api/git/commit", body: ["message": msg, "paths": paths])
            ws.git = r.git; message = ""
            ws.say("Committed: \(r.commit)")
        }
    }

    private func push(_ g: GitStatus) {
        let a = NSAlert()
        a.messageText = "Push \(g.branch ?? "") to \(g.remotes?.first ?? "origin")?"
        a.informativeText = "This sends your commits to the remote using your local git credentials. It cannot be undone from here."
        a.addButton(withTitle: "Push"); a.addButton(withTitle: "Cancel")
        guard a.runModal() == .alertFirstButtonReturn else { return }
        busy = true
        ws.guarded("Push") {
            defer { busy = false }
            let r: PushResponse = try await ws.backend.request("POST", "/api/git/push", body: ["confirm": true])
            ws.git = r.git
            ws.say("Pushed")
        }
    }
}

// MARK: - Assistant tools over MCP: a catalog of servers, install, enable, and per-tool switches

struct MCPSheet: View {
    @ObservedObject var ws: Workspace
    /// nil when the panel is mounted inside the editor instead of presented as its own window: the shell
    /// draws the frame and the close control, so the panel must not draw a second set.
    var shown: Binding<Bool>?
    @State private var servers: [MCPServer] = []
    @State private var presets: [String] = []
    @State private var probed: [String: MCPProbeResponse] = [:]      // name → its last "Test" result
    @State private var busy: String?
    @State private var note: String?
    @State private var showAdd = false
    @State private var newName = ""
    @State private var newKind = "stdio"                             // stdio | http
    @State private var newCommand = ""
    @State private var newArgs = ""
    @State private var newURL = ""

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                AccentCaption(text: "Assistant Tools · MCP")
                Spacer()
                if let shown {
                    Button("Close") { shown.wrappedValue = false }.keyboardShortcut(.cancelAction)
                }
            }
            Text("Connect MCP servers so the assistant can use their tools on this project. The tools run with "
                 + "the project as their working directory, and every call asks for your approval. A server is "
                 + "contacted only when you press Test or the assistant uses it.")
                .font(.caption).foregroundColor(.secondary)
            if let n = note { Text(n).font(.caption).foregroundColor(Palette.yellow) }
            List {
                if !servers.isEmpty {
                    Section("Configured (.llm/mcp.json)") { ForEach(servers) { serverRow($0) } }
                }
                Section("Add from the catalog") {
                    HStack {
                        ForEach(presets, id: \.self) { p in
                            Button("+ \(p)") { add(preset: p) }
                                .buttonStyle(.bordered).controlSize(.small)
                                .disabled(busy != nil || servers.contains { $0.name == p })
                        }
                        Spacer()
                        Button(showAdd ? "Cancel" : "Add your own…") { showAdd.toggle() }.buttonStyle(.borderless)
                    }
                    if showAdd { customForm }
                }
            }.listStyle(.inset)
            if let b = busy { HStack { ProgressView().controlSize(.small); Text(b).font(.caption) } }
        }
        .padding(16)
        .frame(minWidth: shown == nil ? nil : 680, minHeight: shown == nil ? nil : 500)
        .frame(maxWidth: shown == nil ? .infinity : nil, maxHeight: shown == nil ? .infinity : nil)
        .onAppear { Task { await reload() } }
    }

    private var customForm: some View {
        VStack(alignment: .leading, spacing: 6) {
            TextField("Name (e.g. files)", text: $newName).textFieldStyle(.roundedBorder)
            Picker("", selection: $newKind) {
                Text("Program (stdio)").tag("stdio"); Text("URL (HTTP)").tag("http")
            }.pickerStyle(.segmented).labelsHidden().frame(width: 260)
            if newKind == "stdio" {
                TextField("Command (e.g. npx)", text: $newCommand).textFieldStyle(.roundedBorder)
                TextField("Arguments, space-separated", text: $newArgs).textFieldStyle(.roundedBorder)
            } else {
                TextField("https://…", text: $newURL).textFieldStyle(.roundedBorder)
            }
            Button("Add") { addCustom() }
                .disabled(busy != nil || newName.trimmingCharacters(in: .whitespaces).isEmpty)
        }.padding(.vertical, 4)
    }

    private func serverRow(_ s: MCPServer) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Toggle("", isOn: Binding(get: { s.enabled }, set: { setEnabled(s, $0) }))
                    .toggleStyle(.switch).labelsHidden().controlSize(.small)
                    .help(s.enabled ? "On: the assistant may use its tools" : "Off: kept, not used")
                Text(s.name).bold().foregroundColor(s.enabled ? .primary : .secondary)
                Text(s.kind).font(.caption2).foregroundColor(.secondary)
                Spacer()
                Button("Test") { test(s) }.buttonStyle(.borderless).disabled(busy != nil)
                Button("Remove") { remove(s) }.buttonStyle(.borderless).disabled(busy != nil)
            }
            Text(s.summary).font(.caption).foregroundColor(.secondary)
            if !s.env.isEmpty {
                Text("Reads from the environment: " + s.env.map { "$\($0)" }.joined(separator: ", "))
                    .font(.caption2).foregroundColor(Palette.yellow)
            }
            if let p = probed[s.name] {
                if p.ok {
                    ForEach(p.tools, id: \.name) { t in
                        HStack(spacing: 6) {
                            Toggle("", isOn: Binding(get: { !s.tools_off.contains(t.name) },
                                                     set: { setTool(s, t.name, $0) }))
                                .toggleStyle(.checkbox).labelsHidden().controlSize(.small)
                            Text(t.name).font(.system(size: 11, design: .monospaced)).foregroundColor(Palette.accent)
                            Text(t.description).font(.caption2).foregroundColor(.secondary).lineLimit(1)
                        }
                    }
                } else {
                    Text(p.error ?? "could not connect").font(.caption2).foregroundColor(Palette.magenta)
                }
            }
        }.padding(.vertical, 2)
    }

    // ---- actions
    private func reload() async {
        if let r: MCPServersResponse = try? await ws.backend.get("/api/mcp/servers") {
            servers = r.servers; presets = r.presets
        }
    }

    private func apply(_ body: [String: Any], _ busyText: String) {
        busy = busyText; note = nil
        Task {
            defer { busy = nil }
            do {
                let r: MCPServersResponse = try await ws.backend.postJSON("/api/mcp/add", body: body)
                servers = r.servers; presets = r.presets
                showAdd = false; newName = ""; newCommand = ""; newArgs = ""; newURL = ""
            } catch { note = error.localizedDescription }
        }
    }

    private func add(preset: String) { apply(["preset": preset, "confirm": true], "Adding \(preset)…") }

    private func addCustom() {
        var body: [String: Any] = ["name": newName, "confirm": true]
        if newKind == "http" {
            body["url"] = newURL
        } else {
            body["command"] = newCommand
            let a = newArgs.split(separator: " ").map(String.init)
            if !a.isEmpty { body["args"] = a }
        }
        apply(body, "Adding \(newName)…")
    }

    private func setEnabled(_ s: MCPServer, _ on: Bool) {
        Task {
            if let r: MCPServersResponse = try? await ws.backend.postJSON("/api/mcp/enable",
                                                                          body: ["name": s.name, "enabled": on]) {
                servers = r.servers
            }
        }
    }

    private func setTool(_ s: MCPServer, _ tool: String, _ on: Bool) {
        Task {
            if let r: MCPServersResponse = try? await ws.backend.postJSON(
                "/api/mcp/tool", body: ["name": s.name, "tool": tool, "enabled": on]) {
                servers = r.servers
            }
        }
    }

    private func remove(_ s: MCPServer) {
        Task {
            if let r: MCPServersResponse = try? await ws.backend.postJSON("/api/mcp/remove", body: ["name": s.name]) {
                servers = r.servers; probed[s.name] = nil
            }
        }
    }

    private func test(_ s: MCPServer) {
        busy = "Contacting \(s.name)…"; note = nil
        Task {
            defer { busy = nil }
            do {
                let r: MCPProbeResponse = try await ws.backend.postJSON("/api/mcp/probe",
                                                                        body: ["name": s.name, "confirm": true])
                probed[s.name] = r
            } catch { note = error.localizedDescription }
        }
    }
}

// MARK: - Conductor: map the three roles to installed models or workers (optional, off by default)

struct ConductorSheet: View {
    @ObservedObject var ws: Workspace
    /// nil when the panel is mounted inside the editor instead of presented as its own window: the shell
    /// draws the frame and the close control, so the panel must not draw a second set.
    var shown: Binding<Bool>?
    @State private var status: ConductorStatus?
    @State private var busy = false
    @State private var task = ""
    @State private var files: [URL] = []

    private let roles = ["heavy", "code", "fast"]
    private let about = ["heavy": "plans and synthesizes — architecture, hard reasoning",
                         "code": "writes and fixes code to a spec",
                         "fast": "routine, fast work — find files, simple edits, checks"]

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                AccentCaption(text: "Conductor · multi-model")
                Spacer()
                if let shown {
                    Button("Close") { shown.wrappedValue = false }.keyboardShortcut(.cancelAction)
                }
            }
            Text("Optional. Split one task across models by role. A remote (API) model runs in parallel; local "
                 + "models take turns on the one engine — before a local subtask the engine switches to that "
                 + "model. Off by default: nothing runs until you start it from a terminal.")
                .font(.caption).foregroundColor(.secondary)
            if let s = status {
                List {
                    Section("Roles") { ForEach(roles, id: \.self) { roleRow($0, s) } }
                    Section("Task") {
                        TextField("What should it do?", text: $task, axis: .vertical)
                            .textFieldStyle(.roundedBorder).lineLimit(1...4)
                        HStack(spacing: 8) {
                            Button("Attach files…") { pickFiles() }
                            Text("scans, photos, recordings and documents are recognised on this Mac first")
                                .font(.caption2).foregroundColor(.secondary)
                        }
                        ForEach(files, id: \.self) { u in
                            HStack(spacing: 6) {
                                Image(systemName: "doc").font(.caption)
                                Text(u.lastPathComponent).font(.caption).lineLimit(1)
                                Spacer()
                                Button { files.removeAll { $0 == u } } label: {
                                    Image(systemName: "xmark.circle.fill").font(.caption)
                                }.buttonStyle(.plain).foregroundColor(.secondary)
                            }
                        }
                    }
                    Section {
                        Text("Run it from a terminal — it switches the engine between local models, so the model "
                             + "you have loaded will change. The line below is built from what you entered:")
                            .font(.caption).foregroundColor(.secondary)
                        HStack(alignment: .top, spacing: 8) {
                            Text(command).font(.system(size: 12, design: .monospaced))
                                .textSelection(.enabled).foregroundColor(Palette.accent)
                            Spacer()
                            Button("Copy") {
                                NSPasteboard.general.clearContents()
                                NSPasteboard.general.setString(command, forType: .string)
                            }
                        }
                        if s.installed.count < 2 {
                            Text("Only one model is installed — install more to give the roles different models "
                                 + "(the Conductor still works with one).").font(.caption2).foregroundColor(Palette.yellow)
                        }
                    }
                }.listStyle(.inset)
            } else {
                HStack { ProgressView().controlSize(.small); Text("Loading…").font(.caption) }
            }
        }
        .padding(16)
        .frame(minWidth: shown == nil ? nil : 640, minHeight: shown == nil ? nil : 460)
        .frame(maxWidth: shown == nil ? .infinity : nil, maxHeight: shown == nil ? .infinity : nil)
        .onAppear { Task { await reload() } }
    }

    private func roleRow(_ role: String, _ s: ConductorStatus) -> some View {
        let r = s.roles[role]
        return VStack(alignment: .leading, spacing: 3) {
            HStack {
                Text(role.capitalized).bold().frame(width: 60, alignment: .leading)
                Menu {
                    Button("Not set (use the selected model)") { set(role, nil) }
                    if !s.installed.isEmpty {
                        Divider()
                        ForEach(s.installed, id: \.self) { m in
                            Button("\(m)  — local") { set(role, "local:\(m)") }
                        }
                    }
                    if !s.workers.isEmpty {
                        Divider()
                        ForEach(s.workers, id: \.self) { w in
                            Button("\(w)  — worker (API)") { set(role, "worker:\(w)") }
                        }
                    }
                } label: {
                    Text(r?.set == true ? r!.label : "not set")
                        .foregroundColor(r?.set == true ? (r!.ok ? .primary : Palette.magenta) : .secondary)
                }.disabled(busy)
                Spacer()
                if r?.set == true, r?.local == true { Text("switches").font(.caption2).foregroundColor(.secondary) }
                else if r?.set == true, r?.ok == true { Text("parallel").font(.caption2).foregroundColor(.secondary) }
            }
            Text(about[role] ?? "").font(.caption2).foregroundColor(.secondary)
        }.padding(.vertical, 2)
    }

    /// The command the person is about to run, quoted so a path with a space in it survives the shell.
    private var command: String {
        let quote = { (s: String) in "'" + s.replacingOccurrences(of: "'", with: "'\\''") + "'" }
        var line = "./llm conduct " + quote(task.isEmpty ? "<task>" : task)
        for u in files { line += " --file " + quote(u.path) }
        return line
    }

    private func pickFiles() {
        let p = NSOpenPanel()
        p.allowsMultipleSelection = true
        p.canChooseDirectories = false
        p.prompt = "Attach"
        if p.runModal() == .OK {
            for u in p.urls where !files.contains(u) { files.append(u) }
        }
    }

    private func reload() async { status = await ws.conductorStatus() }

    private func set(_ role: String, _ value: String?) {
        busy = true
        Task {
            await ws.conductorSet(role, value)
            await reload()
            busy = false
        }
    }
}

// MARK: - the command palette (⇧⌘P)

struct PaletteItem: Identifiable {
    let id = UUID()
    let title: String
    let shortcut: String
    let item: NSMenuItem

    /// "⇧⌘P" from a menu item's key equivalent and modifiers.
    static func shortcut(_ it: NSMenuItem) -> String {
        guard !it.keyEquivalent.isEmpty else { return "" }
        let m = it.keyEquivalentModifierMask
        var s = ""
        if m.contains(.control) { s += "⌃" }
        if m.contains(.option) { s += "⌥" }
        if m.contains(.shift) { s += "⇧" }
        if m.contains(.command) { s += "⌘" }
        return s + it.keyEquivalent.uppercased()
    }
}

struct PaletteSheet: View {
    @ObservedObject var ws: Workspace
    @State private var query: String
    @State private var selected = 0

    init(ws: Workspace, query: String = "") {
        self.ws = ws
        _query = State(initialValue: query)
    }
    @State private var monitor: Any?
    @FocusState private var focused: Bool

    private var items: [PaletteItem] { ws.palette ?? [] }
    private var shown: [PaletteItem] {
        PaletteMatch.rank(items.map(\.title), query: query).map { items[$0] }
    }

    private func run(_ it: PaletteItem?) {
        guard let it else { return }
        ws.palette = nil
        DispatchQueue.main.async {
            if let action = it.item.action { NSApp.sendAction(action, to: it.item.target, from: it.item) }
        }
    }

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 8) {
                Image(systemName: "chevron.right.2").foregroundColor(.secondary)
                TextField("Type a command…", text: $query)
                    .textFieldStyle(.plain).font(.system(size: 15))
                    .focused($focused)
                    .onSubmit { run(shown.indices.contains(selected) ? shown[selected] : nil) }
                    .onChange(of: query) { _ in selected = 0 }
            }.padding(12)
            Divider()
            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(spacing: 0) {
                        ForEach(Array(shown.enumerated()), id: \.element.id) { i, it in
                            HStack {
                                Text(it.title).lineLimit(1)
                                Spacer()
                                Text(it.shortcut).font(.system(size: 11, design: .monospaced)).foregroundColor(.secondary)
                            }
                            .padding(.horizontal, 12).padding(.vertical, 5)
                            .background(i == selected ? Palette.accent.opacity(0.22) : Color.clear)
                            .contentShape(Rectangle())
                            .onTapGesture { run(it) }
                            .id(it.id)
                        }
                        if shown.isEmpty {
                            Text("No command matches").foregroundColor(.secondary).padding(20)
                        }
                    }
                }
                .onChange(of: selected) { _ in
                    if shown.indices.contains(selected) { proxy.scrollTo(shown[selected].id) }
                }
            }
        }
        .frame(width: 520, height: 340)
        .onAppear {
            focused = true
            monitor = NSEvent.addLocalMonitorForEvents(matching: .keyDown) { e in
                switch e.keyCode {
                case 125: selected = min(selected + 1, max(0, shown.count - 1)); return nil     // ↓
                case 126: selected = max(selected - 1, 0); return nil                           // ↑
                case 53: ws.palette = nil; return nil                                           // Esc
                default: return e
                }
            }
        }
        .onDisappear { if let m = monitor { NSEvent.removeMonitor(m); monitor = nil } }
    }
}


/// A small icon for a file by its type (the Files tree and the Changes list), in the manner of VS Code's.
struct FileIcon: View {
    let name: String
    var body: some View {
        let (symbol, color) = Self.look(name)
        Image(systemName: symbol).foregroundColor(color).font(.system(size: 11, weight: .semibold)).frame(width: 16)
    }

    static func look(_ name: String) -> (String, Color) {
        let ext = (name as NSString).pathExtension.lowercased()
        let base = (name as NSString).lastPathComponent.lowercased()
        if name.hasSuffix("/") { return ("folder", Palette.accent) }
        switch ext {
        case "sh", "bash", "zsh", "fish", "command": return ("dollarsign", .green)
        case "html", "htm", "xml", "svg", "vue", "svelte": return ("chevron.left.forwardslash.chevron.right", .orange)
        case "md", "markdown", "rst", "txt": return ("text.alignleft", Color(red: 0.35, green: 0.6, blue: 0.95))
        case "js", "mjs", "cjs", "jsx": return ("curlybraces", .yellow)
        case "ts", "tsx": return ("curlybraces", Color(red: 0.25, green: 0.55, blue: 0.95))
        case "py": return ("chevron.left.forwardslash.chevron.right", Color(red: 0.3, green: 0.6, blue: 0.9))
        case "swift": return ("swift", .orange)
        case "c", "h", "cc", "cpp", "hpp", "m", "mm", "go", "rs", "java", "kt", "rb", "php", "lua":
            return ("chevron.left.forwardslash.chevron.right", .purple)
        case "css", "scss", "less": return ("paintbrush", Color(red: 0.4, green: 0.5, blue: 0.95))
        case "json", "yaml", "yml", "toml", "ini", "conf", "cfg", "plist", "env", "lock": return ("gearshape", .secondary)
        case "png", "jpg", "jpeg", "gif", "webp", "ico", "bmp", "heic": return ("photo", .pink)
        case "pdf": return ("doc.richtext", .red)
        case "zip", "gz", "tgz", "xz", "bz2", "ipk", "deb", "bin", "img": return ("shippingbox", .brown)
        default:
            if base == "makefile" || base == "dockerfile" || base.hasPrefix(".git") { return ("gearshape", .secondary) }
            return ("doc.text", .secondary)
        }
    }
}

/// The changes of one file as an editor tab: each line with its old and new line numbers, added lines green,
/// removed lines red, the hunks' headers between them. Opened from the Changes list.
struct DiffTab: View {
    @ObservedObject var ws: Workspace
    @ObservedObject var tab: OpenFile

    struct Row: Identifiable {
        let id: Int
        let old: Int?, new: Int?
        let kind: Character                  // "+", "-", " ", "@" (a hunk header)
        let text: String
    }

    /// The diff's lines as rows: the file headers (diff --git, index, ---, +++) left out, numbers counted per hunk.
    static func rows(_ diff: String) -> [Row] {
        var out: [Row] = [], old = 0, new = 0, inHunk = false
        for line in diff.components(separatedBy: "\n") {
            if line.hasPrefix("@@") {
                let nums = line.split(separator: " ").dropFirst().prefix(2).map { part in
                    Int(part.dropFirst().split(separator: ",").first ?? "") ?? 1
                }
                old = nums.first ?? 1; new = nums.count > 1 ? nums[1] : 1
                inHunk = true
                out.append(Row(id: out.count, old: nil, new: nil, kind: "@", text: line))
            } else if !inHunk {
                continue                         // diff --git / index / --- / +++ / new file mode
            } else if line.hasPrefix("+") {
                out.append(Row(id: out.count, old: nil, new: new, kind: "+", text: String(line.dropFirst()))); new += 1
            } else if line.hasPrefix("-") {
                out.append(Row(id: out.count, old: old, new: nil, kind: "-", text: String(line.dropFirst()))); old += 1
            } else if line.hasPrefix("\\") {
                continue                         // "\ No newline at end of file"
            } else if !line.isEmpty || out.last?.kind != "@" {
                out.append(Row(id: out.count, old: old, new: new, kind: " ", text: String(line.dropFirst()))); old += 1; new += 1
            }
        }
        while out.last?.kind == " " && out.last?.text.isEmpty == true { out.removeLast() }
        return out
    }

    var body: some View {
        let path = TabKeys.diffPath(tab.path) ?? ""
        let rows = Self.rows(tab.text)
        VStack(spacing: 0) {
            HStack(spacing: 8) {
                FileIcon(name: path)
                Text(path).font(.callout.weight(.medium)).lineLimit(1).truncationMode(.middle)
                Text("+\(rows.filter { $0.kind == "+" }.count)").foregroundColor(.green).font(.caption.monospacedDigit())
                Text("−\(rows.filter { $0.kind == "-" }.count)").foregroundColor(.red).font(.caption.monospacedDigit())
                Spacer()
                if FileManager.default.fileExists(atPath: ws.root + "/" + path) {
                    Button("Open file") { ws.openFile(path) }.buttonStyle(.borderless).font(.caption)
                }
            }.padding(.horizontal, 10).padding(.vertical, 6).background(Palette.panel)
            Divider()
            if rows.isEmpty {
                Text(tab.text.isEmpty ? "No changes to show" : "Nothing to show line by line (a binary or unreadable file)")
                    .foregroundColor(.secondary).frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                GeometryReader { g in
                ScrollView([.vertical, .horizontal]) {
                    LazyVStack(alignment: .leading, spacing: 0) {
                        ForEach(rows) { r in
                            HStack(spacing: 0) {
                                Text(r.old.map(String.init) ?? "").frame(width: 44, alignment: .trailing).foregroundColor(.secondary)
                                Text(r.new.map(String.init) ?? "").frame(width: 44, alignment: .trailing).foregroundColor(.secondary)
                                Text(r.kind == "@" ? "" : String(r.kind)).frame(width: 18)
                                    .foregroundColor(r.kind == "+" ? .green : r.kind == "-" ? .red : .secondary)
                                Text(r.text.isEmpty ? " " : r.text).fixedSize(horizontal: true, vertical: false)
                                    .foregroundColor(r.kind == "@" ? Palette.accent : .primary)
                            }
                            .font(.system(size: 12, design: .monospaced))
                            .padding(.vertical, 1)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .background(r.kind == "+" ? Color.green.opacity(0.14) : r.kind == "-" ? Color.red.opacity(0.14)
                                        : r.kind == "@" ? Palette.accent.opacity(0.08) : Color.clear)
                        }
                    }.textSelection(.enabled).padding(.vertical, 4)
                    // a two-way scroll view centres what is smaller than it: pin the lines to the top left, full width
                    .frame(minWidth: g.size.width, minHeight: g.size.height, alignment: .topLeading)
                }
                }
            }
        }
    }
}
