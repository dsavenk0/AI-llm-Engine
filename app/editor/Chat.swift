// The assistant module: sessions, the streaming agent transcript, question and approval cards.
import AppKit
import SwiftUI
import UniformTypeIdentifiers

struct ApprovalInfo: Codable, Equatable {
    var id: String, kind: String
    var path: String?, old: String?, new: String?, command: String?, dangerous: String?
    /// Plan Mode's own approval (the plan text, not a file/command) — same card, different body and labels.
    var isPlanApproval: Bool { kind == "plan" }
    /// A command-like card: a command to run, a dev server to start in the background, a page off this Mac to open.
    /// None of them changes a file, so approving one does not reload the editor.
    var isCommandLike: Bool { kind == "run" || kind == "serve" || kind == "open" }
    var title: String {
        switch kind {
        case "run": return L("Run a command?", "Выполнить команду?")
        case "serve": return L("Start a server in the background?", "Запустить сервер в фоне?")
        case "open": return L("Open a page outside this Mac?", "Открыть внешнюю страницу?")
        case "plan": return L("Proceed with this plan?", "Выполнить этот план?")
        case "write": return L("Write \(path ?? "")?", "Записать \(path ?? "")?")
        default: return L("Edit \(path ?? "")?", "Изменить \(path ?? "")?")
        }
    }
    var icon: String {
        switch kind {
        case "run": return "terminal"
        case "serve": return "play.circle"
        case "open": return "globe"
        case "plan": return "list.bullet.clipboard"
        default: return "pencil.line"
        }
    }
}
struct QuestionInfo: Codable, Equatable {
    var id: String, question: String, options: [String]
}

struct ToolStepDetail: Codable, Equatable, Identifiable {
    var id: String
    var name: String
    var title: String
    var input: String
    var output: String?
    var ok: Bool?
}

struct QuickReply: Identifiable, Equatable {
    let id: String
    let label: String
    let prompt: String
}

struct ChatItem: Identifiable, Codable, Equatable {
    enum Kind: String, Codable { case user, assistant, activity, approval, question, error, image, modelSwitch }
    var id = UUID()
    var kind: Kind
    var text = ""
    var reasoning = ""
    var attached: [String] = []
    var steps: [String] = []              // activity: "search: def run" …
    var details: [ToolStepDetail]? = nil  // structured inputs & outputs for each step (optional for old saves)
    var counts = ActivityCounts()
    var approval: ApprovalInfo?
    var question: QuestionInfo?
    var resolved: String?                 // what the user decided / answered
    var imagePath: String?                // image: project-relative file of a generated picture
    var imageState: ImageCardState?        // optional so chats saved by older builds keep decoding
    var tps: Double? = nil                // generation speed (tok/s) recorded on assistant reply
    var tokenCount: Int? = nil
}

struct ChatSession: Identifiable, Codable {
    var id = UUID()
    var title = "New chat"
    var updated = Date()
    var items: [ChatItem] = []
    var knowledge: [Int] = []             // library ids this chat searches (empty: Knowledge off)
    var knowledgeChat = false             // files attached to this chat alone are in the knowledge index
    var lastModel: String?                // last model used in this chat, so switches leave a divider
    var sessionID: String?                // shared CLI session id when imported from LLMBar/sessions

    var sharedID: String { sessionID ?? id.uuidString }

    init() {}

    enum CodingKeys: String, CodingKey { case id, title, updated, items, knowledge, knowledgeChat, lastModel, sessionID }

    /// The Knowledge / model / shared-session fields are optional on disk: chats saved before them still open.
    init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        id = try c.decode(UUID.self, forKey: .id)
        title = try c.decode(String.self, forKey: .title)
        updated = try c.decode(Date.self, forKey: .updated)
        items = try c.decode([ChatItem].self, forKey: .items)
        knowledge = try c.decodeIfPresent([Int].self, forKey: .knowledge) ?? []
        knowledgeChat = try c.decodeIfPresent(Bool.self, forKey: .knowledgeChat) ?? false
        lastModel = try c.decodeIfPresent(String.self, forKey: .lastModel)
        sessionID = try c.decodeIfPresent(String.self, forKey: .sessionID)
    }

    var knowledgeChoice: KnowledgeChoice {
        get { KnowledgeChoice(libraries: knowledge, ownDocuments: knowledgeChat) }
        set { knowledge = newValue.libraries; knowledgeChat = newValue.ownDocuments }
    }
}

@MainActor
final class ChatStore: ObservableObject {
    @Published var sessions: [ChatSession] = []
    @Published var currentID: UUID?
    @Published var busy = false
    @Published var elapsedSec = 0
    @Published var liveTPS: Double? = nil
    @Published var liveTokens: Int = 0
    @Published var activeTool: String?
    @Published var lastActivityKind: String?
    private var runStartIndex = 0         // where the active run's items begin, for `planPhase` below
    private var runStartedAt: Date?
    private var statusTask: Task<Void, Never>?
    private var pendingResetContext = false
    @Published var think: Bool {
        didSet { UserDefaults.standard.set(think, forKey: "agentThink") }
    }
    @Published var effort: String? {      // nil = the model's own default level
        didSet { UserDefaults.standard.set(effort, forKey: "agentEffort") }
    }
    @Published var mode: AgentMode {
        didSet { UserDefaults.standard.set(mode.rawValue, forKey: "agentMode") }
    }
    var autoEdit: Bool { mode.autoEdit }
    @Published var web = false            // the globe: web search and page reading for the agent, off by default
    @Published var queuedMessages: [String] = []
    private var runID: String?
    private var runGen = 0
    private var task: Task<Void, Never>?
    private var file: URL?
    private var rootPath = ""
    private unowned let ws: Workspace

    init(ws: Workspace) {
        self.ws = ws
        think = UserDefaults.standard.object(forKey: "agentThink") as? Bool ?? false
        effort = UserDefaults.standard.string(forKey: "agentEffort")
        mode = AgentMode.fromSaved(UserDefaults.standard.string(forKey: "agentMode"))
    }

    var current: ChatSession? { sessions.first { $0.id == currentID } }
    var items: [ChatItem] { current?.items ?? [] }

    // MARK: persistence (per-project editor JSON + shared LLMBar/sessions/*.jsonl with CLI)

    private static var sharedSessionsDir: URL {
        if let env = ProcessInfo.processInfo.environment["LLM_SESSIONS_DIR"], !env.isEmpty {
            return URL(fileURLWithPath: env, isDirectory: true)
        }
        return FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("LLMBar/sessions", isDirectory: true)
    }

    private func sharedURL(for s: ChatSession) -> URL {
        Self.sharedSessionsDir.appendingPathComponent("\(s.sharedID).jsonl")
    }

    func load(root: String) {
        rootPath = URL(fileURLWithPath: root).resolvingSymlinksInPath().path
        let dir = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("LLMBar/editor-chats", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let key = String(root.utf8.reduce(UInt64(5381)) { ($0 &* 33) &+ UInt64($1) }, radix: 16)
        file = dir.appendingPathComponent("\((root as NSString).lastPathComponent)-\(key).json")
        if let f = file, let data = try? Data(contentsOf: f),
           let s = try? JSONDecoder().decode([ChatSession].self, from: data) { sessions = s }
        else { sessions = [] }
        syncFromShared(mirrorMissing: true)
        currentID = sessions.first?.id
        if sessions.isEmpty { newChat() }
    }

    private func save(mirrorCurrent: Bool = true) {
        guard let f = file else { return }
        lastSave = Date()
        let keep = sessions.sorted { $0.updated > $1.updated }.prefix(40)
        try? JSONEncoder().encode(Array(keep)).write(to: f, options: .atomic)
        if mirrorCurrent, let c = current { mirrorToShared(c) }
    }

    /// Plain user/assistant turns of a session, in the shared CLI JSONL message format.
    private static func plainMessages(of items: [ChatItem]) -> [[String: Any]] {
        items.compactMap { item -> [String: Any]? in
            switch item.kind {
            case .user:
                return item.text.isEmpty ? nil : ["role": "user", "content": item.text]
            case .assistant:
                guard !item.text.isEmpty else { return nil }
                var m: [String: Any] = ["role": "assistant", "content": item.text]
                if !item.reasoning.isEmpty { m["reasoning_content"] = item.reasoning }
                return m
            default:
                return nil
            }
        }
    }

    /// Deterministic UUID for a CLI-created session id (e.g. "20261202-112000-a1b2c3").
    private static func uuidForSharedID(_ sid: String) -> UUID {
        if let u = UUID(uuidString: sid) { return u }
        var bytes = [UInt8](repeating: 0, count: 16)
        let utf8 = Array(sid.utf8)
        for (i, b) in utf8.enumerated() { bytes[i % 16] ^= b &+ UInt8(i & 0xFF) }
        bytes[6] = (bytes[6] & 0x0F) | 0x40
        bytes[8] = (bytes[8] & 0x3F) | 0x80
        return UUID(uuid: (bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
                           bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15]))
    }

    private struct SharedRecord {
        let id: String
        let title: String
        let project: String?
        let updated: Date
        let messages: [(role: String, text: String, reasoning: String)]
    }

    private static func parseSharedFile(_ url: URL) -> SharedRecord? {
        guard let raw = try? String(contentsOf: url, encoding: .utf8) else { return nil }
        var header: [String: Any]?
        var msgs: [[String: Any]] = []
        for line in raw.split(separator: "\n", omittingEmptySubsequences: true) {
            guard let data = line.data(using: .utf8),
                  let obj = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] else { continue }
            if header == nil {
                guard obj["chat"] is String else { return nil }
                header = obj
            } else if let m = obj["m"] as? [String: Any] {
                msgs.append(m)
            } else if let r = obj["reset"] as? [[String: Any]] {
                msgs = r
            } else if let t = obj["title"] as? String {
                header?["title"] = t
            } else if let p = obj["project"] as? String {
                header?["project"] = p
            }
        }
        guard let h = header, let cid = h["chat"] as? String else { return nil }
        let title = (h["title"] as? String).flatMap { $0.isEmpty ? nil : $0 } ?? "New chat"
        let project = h["project"] as? String
        let mtime = (try? FileManager.default.attributesOfItem(atPath: url.path)[.modificationDate] as? Date) ?? Date()
        var plain: [(String, String, String)] = []
        for m in msgs {
            guard let role = m["role"] as? String, role == "user" || role == "assistant" else { continue }
            let text: String
            if let s = m["content"] as? String {
                text = s
            } else if let parts = m["content"] as? [[String: Any]] {
                text = parts.compactMap { ($0["type"] as? String) == "text" ? ($0["text"] as? String) : nil }.joined(separator: " ")
            } else { continue }
            if text.isEmpty { continue }
            let reasoning = (m["reasoning_content"] as? String) ?? ""
            plain.append((role, text, reasoning))
        }
        return SharedRecord(id: cid, title: title, project: project, updated: mtime, messages: plain)
    }

    private static func appendJSONL(_ objs: [[String: Any]], to url: URL) {
        try? FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        var out = ""
        for o in objs {
            if let d = try? JSONSerialization.data(withJSONObject: o),
               let s = String(data: d, encoding: .utf8) { out += s + "\n" }
        }
        guard !out.isEmpty, let data = out.data(using: .utf8) else { return }
        if FileManager.default.fileExists(atPath: url.path),
           let fh = try? FileHandle(forWritingTo: url) {
            defer { try? fh.close() }
            _ = try? fh.seekToEnd()
            try? fh.write(contentsOf: data)
        } else {
            try? data.write(to: url, options: .atomic)
        }
    }

    /// Writes `session` to `LLMBar/sessions/<sharedID>.jsonl` so CLI (`llm -c` / `llm chats`) can continue it.
    private func mirrorToShared(_ session: ChatSession, preserveMtime: Bool = false) {
        let msgs = Self.plainMessages(of: session.items)
        guard !msgs.isEmpty else { return }
        let url = sharedURL(for: session)
        let projectVal: Any = rootPath.isEmpty ? NSNull() : rootPath
        if let existing = Self.parseSharedFile(url) {
            var lines: [[String: Any]] = []
            if !rootPath.isEmpty, existing.project == nil { lines.append(["project": rootPath]) }
            if !session.title.isEmpty, session.title != "New chat", existing.title != session.title {
                lines.append(["title": session.title])
            }
            let samePrefix = msgs.count >= existing.messages.count && zip(existing.messages, msgs).allSatisfy { e, m in
                e.role == (m["role"] as? String) && e.text == (m["content"] as? String)
            }
            if samePrefix {
                for m in msgs.dropFirst(existing.messages.count) { lines.append(["m": m]) }
            } else if msgs.count != existing.messages.count || !samePrefix {
                lines.append(["reset": msgs])
            }
            if !lines.isEmpty { Self.appendJSONL(lines, to: url) }
        } else {
            var lines: [[String: Any]] = [[
                "chat": session.sharedID,
                "created": session.updated.timeIntervalSince1970,
                "project": projectVal,
                "title": session.title
            ]]
            for m in msgs { lines.append(["m": m]) }
            Self.appendJSONL(lines, to: url)
            if preserveMtime {
                try? FileManager.default.setAttributes([.modificationDate: session.updated], ofItemAtPath: url.path)
            }
        }
    }

    /// Pulls chats created or continued in CLI (`LLMBar/sessions/*.jsonl`) into this project's chat list.
    func syncFromShared(mirrorMissing: Bool = false) {
        guard !busy, !rootPath.isEmpty else { return }
        let dir = Self.sharedSessionsDir
        let files = (try? FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil))?
            .filter { $0.pathExtension == "jsonl" } ?? []
        var changed = false
        var knownIDs = Set<String>()
        for url in files {
            guard let rec = Self.parseSharedFile(url), !rec.messages.isEmpty else { continue }
            knownIDs.insert(rec.id)
            if let idx = sessions.firstIndex(where: { $0.sharedID == rec.id }) {
                let curPlain = Self.plainMessages(of: sessions[idx].items)
                if rec.messages.count > curPlain.count {
                    let samePrefix = zip(curPlain, rec.messages).allSatisfy { c, r in
                        (c["role"] as? String) == r.role && (c["content"] as? String) == r.text
                    }
                    if samePrefix {
                        for m in rec.messages.dropFirst(curPlain.count) {
                            let kind: ChatItem.Kind = m.role == "user" ? .user : .assistant
                            sessions[idx].items.append(ChatItem(kind: kind, text: m.text, reasoning: m.reasoning))
                        }
                        sessions[idx].updated = max(sessions[idx].updated, rec.updated)
                        changed = true
                    }
                }
                if rec.updated > sessions[idx].updated.addingTimeInterval(0.5), rec.title != sessions[idx].title {
                    sessions[idx].title = rec.title
                    sessions[idx].updated = rec.updated
                    changed = true
                }
                if rec.project == nil {
                    Self.appendJSONL([["project": rootPath]], to: url)
                }
            } else if let proj = rec.project {
                let resolved = URL(fileURLWithPath: proj).resolvingSymlinksInPath().path
                if resolved == rootPath {
                    var s = ChatSession()
                    s.id = Self.uuidForSharedID(rec.id)
                    s.sessionID = rec.id
                    s.title = rec.title
                    s.updated = rec.updated
                    s.items = rec.messages.map { ChatItem(kind: $0.role == "user" ? .user : .assistant,
                                                          text: $0.text, reasoning: $0.reasoning) }
                    sessions.append(s)
                    changed = true
                }
            }
        }
        if mirrorMissing {
            for s in sessions where !knownIDs.contains(s.sharedID) && !Self.plainMessages(of: s.items).isEmpty {
                mirrorToShared(s, preserveMtime: true)
            }
        }
        if changed {
            sessions.sort { $0.updated > $1.updated }
            save(mirrorCurrent: false)
        }
    }

    private var lastSave = Date.distantPast
    /// Persist at most once a second while a reply streams in, so a crash mid-generation keeps the request
    /// and the partial answer on disk (the unfinished reply can be asked again next launch).
    /// Mirroring to the shared CLI JSONL waits for turn completion so streaming does not spam reset lines.
    private func saveThrottled() {
        if Date().timeIntervalSince(lastSave) > 1.0 { save(mirrorCurrent: false) }
    }

    func newChat() {
        if let c = current, c.items.isEmpty { return }
        let s = ChatSession()
        sessions.insert(s, at: 0)
        currentID = s.id
    }

    /// Removes `.llm/context/<safe_id>.json` from disk immediately and via the backend endpoint.
    private func clearSSDContext(chatID: String) {
        let trimmed = chatID.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        if !rootPath.isEmpty {
            let safe = String(trimmed.map { ch -> Character in
                let ok = ch.isASCII && (ch.isLetter || ch.isNumber || ch == "." || ch == "_" || ch == "-")
                return ok ? ch : "_"
            }.prefix(100))
            if !safe.isEmpty {
                let p = URL(fileURLWithPath: rootPath)
                    .appendingPathComponent(".llm/context/\(safe).json")
                try? FileManager.default.removeItem(at: p)
            }
        }
        Task { try? await self.ws.backend.post("/api/context/clear", body: ["chat_id": trimmed]) }
    }

    func delete(_ id: UUID) {
        if let target = sessions.first(where: { $0.id == id }) {
            if target.knowledgeChat {
                Task { await KnowledgeStore.shared.forgetChat(id.uuidString) }   // its own documents leave the index
            }
            try? FileManager.default.removeItem(at: sharedURL(for: target))
            clearSSDContext(chatID: id.uuidString)
            if target.sharedID != id.uuidString { clearSSDContext(chatID: target.sharedID) }
        } else {
            clearSSDContext(chatID: id.uuidString)
        }
        sessions.removeAll { $0.id == id }
        if currentID == id { currentID = sessions.first?.id; if currentID == nil { newChat() } }
        save(mirrorCurrent: false)
    }

    func clearChat(_ id: UUID) {
        guard let i = sessions.firstIndex(where: { $0.id == id }) else { return }
        if currentID == id && busy { stop() }
        let target = sessions[i]
        if target.knowledgeChat {
            Task { await KnowledgeStore.shared.forgetChat(id.uuidString) }
        }
        try? FileManager.default.removeItem(at: sharedURL(for: target))
        clearSSDContext(chatID: id.uuidString)
        if target.sharedID != id.uuidString { clearSSDContext(chatID: target.sharedID) }
        sessions[i].items = []
        sessions[i].lastModel = nil
        sessions[i].title = "New chat"
        sessions[i].updated = Date()
        if currentID == id {
            queuedMessages.removeAll()
            pendingResetContext = true
            liveTPS = nil
            liveTokens = 0
        }
        save(mirrorCurrent: false)
        ws.say(L("Chat and SSD context cleared", "Чат и SSD-контекст очищены"))
    }

    func clearCurrentChat() {
        if let id = currentID { clearChat(id) }
    }

    func rename(_ id: UUID, to title: String) {
        let t = title.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !t.isEmpty, let i = sessions.firstIndex(where: { $0.id == id }) else { return }
        sessions[i].title = String(t.prefix(80))
        save(mirrorCurrent: false)
        mirrorToShared(sessions[i])
    }

    /// Asks for a new name (a small dialog, like the new-branch one).
    func promptRename(_ id: UUID) {
        guard let s = sessions.first(where: { $0.id == id }) else { return }
        let a = NSAlert()
        a.messageText = "Rename chat"
        let field = NSTextField(frame: NSRect(x: 0, y: 0, width: 280, height: 24))
        field.stringValue = s.title
        a.accessoryView = field
        a.addButton(withTitle: "Rename"); a.addButton(withTitle: "Cancel")
        a.window.initialFirstResponder = field
        if a.runModal() == .alertFirstButtonReturn { rename(id, to: field.stringValue) }
    }

    /// Deleting a chat cannot be undone, so it asks (unless the chat is empty).
    func confirmDelete(_ id: UUID) {
        guard let s = sessions.first(where: { $0.id == id }) else { return }
        if !s.items.isEmpty {
            let a = NSAlert()
            a.alertStyle = .warning
            a.messageText = "Delete “\(s.title)”?"
            a.informativeText = "The conversation is removed from this project's chats. This cannot be undone."
            a.addButton(withTitle: "Delete"); a.addButton(withTitle: "Cancel")
            a.buttons.first?.hasDestructiveAction = true
            guard a.runModal() == .alertFirstButtonReturn else { return }
        }
        delete(id)
    }

    // MARK: knowledge

    /// Which knowledge this chat reads — the composer's books button. Saved with the chat, not "touched" (the
    /// chat does not jump to the top of the list for it).
    var knowledgeChoice: KnowledgeChoice {
        get { current?.knowledgeChoice ?? KnowledgeChoice() }
        set {
            guard let i = sessions.firstIndex(where: { $0.id == currentID }) else { return }
            sessions[i].knowledgeChoice = newValue
            save()
        }
    }

    /// Files indexed for this chat alone; they leave the index when the chat is deleted.
    func addKnowledgeFiles(_ paths: [String]) {
        guard let id = currentID, !paths.isEmpty else { return }
        Task {
            let results = await KnowledgeStore.shared.add(paths, chat: id.uuidString)
            let ok = results.filter { $0.state == "ready" }.count
            if ok > 0, let i = sessions.firstIndex(where: { $0.id == id }) {
                sessions[i].knowledgeChat = true
                save()
            }
            ws.say(KnowledgeStore.shared.message ?? "Nothing was indexed", bad: ok == 0)
        }
    }

    func clearKnowledgeFiles() {
        guard let id = currentID, let i = sessions.firstIndex(where: { $0.id == id }) else { return }
        sessions[i].knowledgeChat = false
        save()
        Task { await KnowledgeStore.shared.forgetChat(id.uuidString) }
    }

    private func mutate(_ body: (inout ChatSession) -> Void) {
        guard let i = sessions.firstIndex(where: { $0.id == currentID }) else { return }
        body(&sessions[i])
        sessions[i].updated = Date()
    }

    // MARK: context

    /// The model sees the conversation plus compact summaries of prior tool calls so "continue" turns remember
    /// which files were already read, searched, or edited (instead of losing paths when assistant text is empty).
    private func plainHistory() -> [[String: String]] {
        var out: [[String: String]] = []
        var pendingSteps: [String] = []
        for item in items {
            switch item.kind {
            case .activity:
                if !item.steps.isEmpty { pendingSteps.append(contentsOf: item.steps) }
            case .user:
                if !pendingSteps.isEmpty {
                    let tail = pendingSteps.suffix(18).joined(separator: "; ")
                    out.append(["role": "assistant", "content": "[Tool actions already performed: \(tail)]"])
                    pendingSteps.removeAll()
                }
                out.append(["role": "user", "content": item.text])
            case .assistant:
                guard !item.text.isEmpty else { continue }
                var body = item.text
                if !pendingSteps.isEmpty {
                    let tail = pendingSteps.suffix(8).joined(separator: "; ")
                    body = "[Tools used: \(tail)]\n" + body
                    pendingSteps.removeAll()
                }
                out.append(["role": "assistant", "content": body])
            default:
                break
            }
        }
        return out
    }

    /// What the next request will carry, roughly (see ContextMeter).
    var contextTokens: Int {
        ContextMeter.overhead + plainHistory().reduce(0) { $0 + ContextMeter.tokens(of: $1["content"] ?? "") }
    }

    @Published var compacting = false

    /// Replaces earlier turns (or the whole conversation if <= 2 user turns) with a compact summary and resets SSD context.
    func compact() {
        guard !busy, !compacting else { return }
        guard items.count >= 2 else { ws.say(L("Nothing to compact yet", "Пока нечего сжимать")); return }
        let users = items.indices.filter { items[$0].kind == .user }
        let keepTurns = users.count > 2 ? 2 : (users.count == 2 ? 1 : 0)
        let tailStart = keepTurns == 0 ? items.count : users[users.count - keepTurns]
        let history = plainHistory()
        guard history.count >= 2 else { ws.say(L("Nothing to compact yet", "Пока нечего сжимать")); return }
        let chatID = currentID?.uuidString ?? ""
        compacting = true
        Task {
            defer { compacting = false }
            struct Result: Decodable { let summary: String; let folded: Int }
            do {
                let r: Result = try await ws.backend.request(
                    "POST", "/api/compact",
                    body: ["messages": history, "keep_user_turns": keepTurns, "chat_id": chatID]
                )
                guard !r.summary.isEmpty else { ws.say(L("Nothing to compact", "Нечего сжимать")); return }
                mutate { s in
                    let idx = min(tailStart, s.items.count)
                    let note = ChatItem(kind: .assistant, text: "**Earlier conversation (compacted)**\n\n" + r.summary)
                    s.items.replaceSubrange(0..<idx, with: [note])
                }
                pendingResetContext = true
                save()
                ws.say(L("Context compacted (\(r.folded) messages)", "Контекст сжат (\(r.folded) сообщ.)"))
            } catch { ws.say(L("Could not compact: \(error.localizedDescription)",
                               "Не удалось сжать: \(error.localizedDescription)"), bad: true) }
        }
    }

    // MARK: model switch divider & live run status

    /// Appends a subtle "Switched to <model>" divider in the active chat when the model changes mid-conversation.
    func recordModelSwitch(to model: String) {
        let name = model.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !name.isEmpty, let cur = current else { return }
        let hasConversation = cur.items.contains { $0.kind == .user || $0.kind == .assistant }
        guard hasConversation else {
            if cur.lastModel != name, let i = sessions.firstIndex(where: { $0.id == currentID }) {
                sessions[i].lastModel = name
            }
            return
        }
        guard cur.lastModel != name else { return }
        mutate { s in
            if s.items.last?.kind == .modelSwitch {
                s.items[s.items.count - 1].text = name
            } else {
                s.items.append(ChatItem(kind: .modelSwitch, text: name))
            }
            s.lastModel = name
        }
        save(mirrorCurrent: false)
    }

    private func startStatusPolling() {
        statusTask?.cancel()
        runStartedAt = Date()
        elapsedSec = 0
        activeTool = nil
        lastActivityKind = nil
        statusTask = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(nanoseconds: 1_000_000_000)
                guard let self, !Task.isCancelled else { return }
                if let start = self.runStartedAt {
                    self.elapsedSec = max(0, Int(Date().timeIntervalSince(start)))
                }
                if let resp: EngineStatusResponse = try? await self.ws.backend.get("/api/engine") {
                    if let eng = resp.engine { self.ws.engine = eng }
                }
            }
        }
    }

    private func stopStatusPolling() {
        statusTask?.cancel()
        statusTask = nil
        runStartedAt = nil
        activeTool = nil
        lastActivityKind = nil
    }

    var pendingApproval: ChatItem? {
        items.last { $0.kind == .approval && $0.resolved == nil && $0.approval != nil }
    }

    /// What the model/agent is doing right now — shown next to the spinner so a long prefill or tool call
    /// is visibly alive rather than a silent spinning wheel.
    var liveStatus: (text: String, fraction: Double?) {
        if let engBusy = ws.engineBusy { return (engBusy, nil) }
        if let pending = pendingApproval, let a = pending.approval {
            return (a.isCommandLike
                    ? L("Waiting for command approval…", "Жду подтверждения команды…")
                    : L("Waiting for your approval…", "Жду подтверждения…"), nil)
        }
        if let last = current?.items.last {
            if last.kind == .question, last.resolved == nil {
                return (L("Waiting for your answer…", "Жду вашего ответа…"), nil)
            }
        }
        if let p = ws.engine?.progress, p.total > 0 {
            let pct = min(100, p.done * 100 / p.total)
            let frac = min(1.0, max(0.0, Double(p.done) / Double(p.total)))
            return (L("Reading prompt \(pct)% · \(p.done)/\(p.total) tok",
                      "Читаю промпт \(pct)% · \(p.done)/\(p.total) ток"), frac)
        }
        if ws.engine?.state == "sleeping" {
            return (L("Waking model…", "Пробуждаю модель…"), nil)
        }
        if let tool = activeTool {
            switch tool {
            case "web": return (L("Searching the web…", "Ищу в интернете…"), nil)
            case "image": return (L("Generating image…", "Генерирую изображение…"), nil)
            default: return (L("Running \(tool)…", "Выполняю \(tool)…"), nil)
            }
        }
        switch lastActivityKind {
        case "reasoning": return (L("Thinking…", "Думаю…"), nil)
        case "delta": return (L("Generating…", "Генерирую…"), nil)
        default:
            if ws.engine?.busy == true {
                return (L("Model is working…", "Модель генерирует…"), nil)
            }
            return (L("Waiting for model…", "Ожидание модели…"), nil)
        }
    }

    // MARK: quick replies & queue

    /// Contextual one-click quick replies shown with an arrow shortcut above the composer when the agent
    /// pauses at the step limit, stops on a loop, or invites continuation.
    var suggestedReplies: [QuickReply] {
        guard !busy, let last = items.last else { return [] }
        if items.contains(where: { ($0.kind == .approval || $0.kind == .question) && $0.resolved == nil }) {
            return []
        }
        switch last.kind {
        case .error:
            let low = last.text.lowercased()
            if low.contains("continue") || low.contains("stopped after") {
                return [
                    QuickReply(id: "continue", label: L("Continue", "Продолжить"), prompt: "continue"),
                    QuickReply(id: "summary", label: L("Summarize progress", "Подведи итог"),
                               prompt: L("Briefly summarize what you found so far and what remains.",
                                         "Кратко подведи итог: что уже нашёл и что осталось сделать."))
                ]
            }
            if low.contains("three times") || low.contains("failed") {
                return [
                    QuickReply(id: "alt", label: L("Try another approach", "Другой подход"),
                               prompt: L("Stop repeating that call and try another approach to edit the code directly.",
                                         "Не повторяй этот вызов — попробуй другой подход и перейди к правке кода.")),
                    QuickReply(id: "continue", label: L("Continue", "Продолжить"), prompt: "continue")
                ]
            }
            return []
        case .assistant:
            let trimmed = last.text.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty else { return [] }
            let low = trimmed.lowercased()
            if low.contains("следующий шаг") || low.contains("next step") || low.contains("продолж")
                || low.contains("continue") || trimmed.hasSuffix("?") {
                return [
                    QuickReply(id: "next", label: L("Continue", "Продолжить"),
                               prompt: L("Continue and execute the next step.", "Продолжай и выполни следующий шаг."))
                ]
            }
            return []
        default:
            return []
        }
    }

    // MARK: queue & forced send

    /// Queues a message to be sent automatically as soon as the current turn finishes.
    func enqueue(_ text: String) {
        let prompt = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !prompt.isEmpty else { return }
        if !busy { send(prompt); return }
        queuedMessages.append(prompt)
    }

    func removeQueued(at index: Int) {
        guard queuedMessages.indices.contains(index) else { return }
        queuedMessages.remove(at: index)
    }

    /// Interrupts the current turn immediately and sends `text` right now.
    func sendNow(_ text: String) {
        let prompt = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !prompt.isEmpty else { return }
        if !busy { send(prompt); return }
        runGen += 1
        task?.cancel()
        task = nil
        stopStatusPolling()
        runID = nil
        ws.preview.driven = false
        busy = false
        send(prompt)
    }

    /// Force-sends a previously queued message at `index`, cancelling the current turn.
    func sendQueuedNow(at index: Int) {
        guard queuedMessages.indices.contains(index) else { return }
        let prompt = queuedMessages.remove(at: index)
        sendNow(prompt)
    }

    // MARK: sending

    func send(_ text: String) {
        let prompt = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !prompt.isEmpty else { return }
        if busy { enqueue(prompt); return }
        var attached = ws.attachments
        let inline = ws.inline, pictures = ws.pictures
        // "check this code" with nothing attached: the open file goes along (a small, writable one, only to the
        // local model), shown as the usual attachment chip so it is plain what was sent
        if attached.isEmpty, inline.isEmpty, pictures.isEmpty, ws.remoteURL == nil, OpenFileIntent.refers(to: prompt),
           let f = ws.active, f.readOnlyNote == nil, f.text.utf8.count <= 40_000 {
            attached = [f.path]
        }
        if let f = ws.active, f.dirty, attached.contains(f.path) { ws.save() }
        ws.attachments = []; ws.inline = []; ws.pictures = []
        let names = attached + inline.map(\.name) + pictures.map { "🖼 " + $0.name }
        let activeModel = ws.engine?.model
        mutate { s in
            if s.items.isEmpty { s.title = String(prompt.prefix(48)) }
            if let m = activeModel, !m.isEmpty {
                let hasConversation = s.items.contains { $0.kind == .user || $0.kind == .assistant }
                if let prev = s.lastModel, prev != m, hasConversation {
                    if s.items.last?.kind == .modelSwitch {
                        s.items[s.items.count - 1].text = m
                    } else {
                        s.items.append(ChatItem(kind: .modelSwitch, text: m))
                    }
                }
                s.lastModel = m
            }
            s.items.append(ChatItem(kind: .user, text: prompt, attached: names))
        }
        save()                        // persist the request before generation starts (survives a crash)
        let history = plainHistory()
        // what the person is looking at: "check this code" means the open file (and where the cursor is)
        let active: [String: Any]? = ws.active.map { ["file": $0.path, "line": ws.cursor.0] }
        runStartIndex = current?.items.count ?? 0
        runGen += 1
        let myGen = runGen
        let reset = pendingResetContext
        pendingResetContext = false
        liveTPS = nil; liveTokens = 0
        busy = true
        startStatusPolling()
        task = Task {
            await self.run(gen: myGen, history: history, attached: attached, inline: inline,
                           pictures: pictures, active: active, resetContext: reset)
        }
    }

    private func effectiveEffortAndThink() -> (Bool, String?) {
        let supported = ws.engine?.thinking_supported ?? false
        guard supported else { return (false, nil) }
        guard think else { return (false, nil) }
        let levels = ws.remoteURL == nil ? (ws.engine?.efforts ?? []) : []
        if levels.isEmpty { return (true, nil) }
        if let e = effort, levels.contains(e) { return (true, e) }
        return (true, levels.first)
    }

    private func run(gen: Int, history: [[String: String]], attached: [String], inline: [InlineFile], pictures: [Picture],
                     active: [String: Any]? = nil, resetContext: Bool = false) async {
        var wasCancelled = false
        defer {
            if gen == runGen {
                busy = false; liveTPS = nil; liveTokens = 0; stopStatusPolling(); runID = nil; ws.preview.driven = false; save()
                if !wasCancelled, !queuedMessages.isEmpty {
                    let next = queuedMessages.removeFirst()
                    send(next)
                }
            }
        }
        // nil unless this chat ticked libraries or has files of its own: then the request is what it always was
        let knowledge = currentID.flatMap { id in current?.knowledgeChoice.requestField(chatID: id.uuidString) }
        let (effThink, effLevel) = effectiveEffortAndThink()
        do {
            let stream = ws.backend.agent(messages: history, attachments: attached,
                                          inline: inline.map { ["name": $0.name, "text": $0.text] },
                                          images: pictures.map { ["name": $0.name, "data": $0.dataURL] },
                                          think: effThink, autoEdit: autoEdit, web: web,
                                          mode: mode.rawValue, effort: effLevel, active: active,
                                          knowledge: knowledge, chatID: currentID?.uuidString, resetContext: resetContext)
            for try await ev in stream {
                guard gen == runGen else { wasCancelled = true; return }
                apply(ev)
            }
        } catch is CancellationError {
            wasCancelled = true
        } catch {
            if gen == runGen, !Task.isCancelled { mutate { $0.items.append(ChatItem(kind: .error, text: error.localizedDescription)) } }
            else { wasCancelled = true }
        }
    }

    func stop() {
        runGen += 1
        task?.cancel()
        task = nil
        busy = false
        liveTPS = nil; liveTokens = 0
        stopStatusPolling()
        runID = nil
        ws.preview.driven = false
        save()
    }

    /// A short Plan Mode phase label for the composer, purely derived from this run's own items — no new
    /// backend signal for Research/Analysis/Planning (they're the existing activity/reasoning/text events,
    /// relabelled), Execution once a `kind == "plan"` approval in *this* run was answered "Approved". nil
    /// when there's nothing to show yet, or outside Plan mode, or between runs.
    var planPhase: String? {
        guard mode == .plan, busy, let items = current?.items, items.count > runStartIndex else { return nil }
        let thisRun = items[runStartIndex...]
        if thisRun.contains(where: { $0.approval?.isPlanApproval == true && $0.resolved == "Approved" }) {
            return "Execution"
        }
        guard let last = thisRun.last else { return nil }
        if last.approval?.isPlanApproval == true { return "Approval" }
        if last.kind == .activity { return "Research" }
        if last.kind == .assistant { return last.text.isEmpty && !last.reasoning.isEmpty ? "Analysis" : "Planning" }
        return nil
    }

    /// A turn whose reply did not complete — stopped, failed, or cut off by a crash (the last item is the
    /// user's message or an error, with no finished answer after it). Such a turn can be asked again.
    var canRetry: Bool {
        guard !busy, let last = current?.items.last else { return false }
        return last.kind == .user || last.kind == .error
    }

    /// Ask the last user message again: drop the unfinished reply after it and regenerate from the history.
    func retry() {
        guard !busy, let items = current?.items, let i = items.lastIndex(where: { $0.kind == .user }) else { return }
        mutate { s in if i + 1 < s.items.count { s.items.removeSubrange((i + 1)...) } }
        save()
        runStartIndex = current?.items.count ?? 0
        runGen += 1
        let myGen = runGen
        pendingResetContext = false
        liveTPS = nil; liveTokens = 0
        busy = true
        startStatusPolling()
        let history = plainHistory()
        task = Task {
            await self.run(gen: myGen, history: history, attached: [], inline: [],
                           pictures: [], active: nil, resetContext: true)
        }
    }

    /// One web-research step in the person's language: what is being done and on what.
    static func webLine(stage: String, detail: String, read: Int, found: Int, state: String) -> String {
        let d = detail.isEmpty ? "" : ": " + detail
        switch stage {
        case "planning": return L("Planning the web search", "Планирую поиск в интернете") + (detail.isEmpty ? "" : " (\(detail))")
        case "searching": return L("Searching the web", "Ищу в интернете") + d
        case "reading": return L("Reading", "Читаю") + d
        case "checking": return L("Checking what is still missing", "Проверяю, чего не хватает")
        case "done":
            let tail = state == "complete" || state.isEmpty ? "" : " (\(state))"
            return L("Web research: \(read) pages read, \(found) sources found", "Поиск в интернете: прочитано страниц — \(read), найдено источников — \(found)") + tail
        default: return L("Web research", "Поиск в интернете") + d
        }
    }

    /// Deterministic, readable one-line summary for an expanded tool step (never random dict key order).
    static func formatToolStep(name: String, args: [String: String]) -> String {
        func clip(_ s: String, _ limit: Int = 120) -> String {
            let t = s.trimmingCharacters(in: .whitespacesAndNewlines)
            return t.count <= limit ? t : String(t.prefix(limit)) + "…"
        }
        switch name {
        case "read_file":
            guard let p = args["path"], !p.isEmpty else { break }
            let start = args["start"]?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            let end = args["end"]?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            if !start.isEmpty && !end.isEmpty { return "\(name): \(clip(p)) (L\(start)–\(end))" }
            if !start.isEmpty { return "\(name): \(clip(p)) (from L\(start))" }
            if !end.isEmpty { return "\(name): \(clip(p)) (to L\(end))" }
            return "\(name): \(clip(p))"
        case "edit_file", "write_file":
            guard let p = args["path"], !p.isEmpty else { break }
            let ch = args["changes"].map { " (\($0))" } ?? ""
            return "\(name): \(clip(p))\(ch)"
        case "list_dir":
            let p = args["path"] ?? "."
            let pat = args["pattern"].flatMap { $0.isEmpty ? nil : " [\($0)]" } ?? ""
            return "\(name): \(clip(p))\(pat)"
        case "search":
            guard let pat = args["pattern"], !pat.isEmpty else { break }
            let inPath = args["path"].flatMap { $0.isEmpty || $0 == "." ? nil : " in \($0)" } ?? ""
            let gl = args["glob"].flatMap { $0.isEmpty ? nil : " (\($0))" } ?? ""
            return "\(name): \"\(clip(pat, 60))\"\(inPath)\(gl)"
        case "run":
            if let cmd = args["command"], !cmd.isEmpty { return "\(name): \(clip(cmd))" }
        case "web_search", "web_research":
            if let q = args["query"], !q.isEmpty { return "\(name): \(clip(q))" }
        case "web_fetch", "browser_open":
            if let u = args["url"], !u.isEmpty { return "\(name): \(clip(u))" }
        default:
            break
        }
        let preferred = ["path", "command", "query", "url", "pattern", "name"]
        for k in preferred {
            if let v = args[k], !v.isEmpty { return "\(name): \(clip(v))" }
        }
        let rest = args.keys.sorted().compactMap { k -> String? in
            guard let v = args[k], !v.isEmpty else { return nil }
            return "\(k)=\(clip(v, 40))"
        }.joined(separator: ", ")
        return rest.isEmpty ? name : "\(name): \(clip(rest))"
    }

    /// Raw input string shown inside expandable command/tool execution cards (`IN`).
    static func formatToolInput(name: String, args: [String: String]) -> String {
        if name == "run", let cmd = args["command"], !cmd.isEmpty { return cmd }
        if let p = args["path"], !p.isEmpty {
            let extra = args.keys.sorted().filter { $0 != "path" }.compactMap { k -> String? in
                guard let v = args[k], !v.isEmpty else { return nil }
                return "\(k)=\(v)"
            }.joined(separator: ", ")
            return extra.isEmpty ? p : "\(p) (\(extra))"
        }
        return args.keys.sorted().compactMap { k -> String? in
            guard let v = args[k], !v.isEmpty else { return nil }
            return "\(k)=\(v)"
        }.joined(separator: "\n")
    }

    private func apply(_ ev: AgentEvent) {
        if case .browserRequest(let id, let request) = ev { driveBrowser(id: id, request: request); return }
        mutate { s in
            func lastIs(_ k: ChatItem.Kind) -> Bool { s.items.last?.kind == k }
            @discardableResult func applyImage(_ event: AgentEvent) -> Bool {
                for i in s.items.indices.reversed() {
                    guard var state = s.items[i].imageState else { continue }
                    switch state.apply(event) {
                    case .ignored: continue
                    case .remove:
                        s.items.remove(at: i)
                        return true
                    case .updated:
                        s.items[i].imageState = state
                        s.items[i].text = state.prompt
                        s.items[i].imagePath = state.path
                        return true
                    }
                }
                return false
            }
            switch ev {
            case .run(let id): runID = id
            case .delta(let t):
                activeTool = nil; lastActivityKind = "delta"
                if !lastIs(.assistant) { s.items.append(ChatItem(kind: .assistant)) }
                s.items[s.items.count - 1].text += t
            case .reasoning(let t):
                activeTool = nil; lastActivityKind = "reasoning"
                if !lastIs(.assistant) { s.items.append(ChatItem(kind: .assistant)) }
                s.items[s.items.count - 1].reasoning += t
            case .tool(let id, let name, let category, let args):
                activeTool = name; lastActivityKind = "tool"
                liveTPS = nil; liveTokens = 0
                if !lastIs(.activity) { s.items.append(ChatItem(kind: .activity)) }
                let n = s.items.count - 1
                s.items[n].counts.add(category: category)
                let title = Self.formatToolStep(name: name, args: args)
                s.items[n].steps.append(title)
                var list = s.items[n].details ?? []
                list.append(ToolStepDetail(
                    id: id,
                    name: name,
                    title: title,
                    input: Self.formatToolInput(name: name, args: args),
                    output: nil,
                    ok: nil
                ))
                s.items[n].details = list
                if name == "generate_image", !s.items.contains(where: { $0.imageState?.callID == id }) {
                    let prompt = args["prompt"] ?? ""
                    s.items.append(ChatItem(kind: .image, text: prompt,
                                            imageState: ImageCardState(callID: id, prompt: prompt)))
                }
            case .imageProgress(let id, let text):
                activeTool = "image"; lastActivityKind = "image"
                if !applyImage(ev) {
                    s.items.append(ChatItem(kind: .image, imageState: ImageCardState(callID: id, stage: text)))
                }
            case .image(let id, let path, let prompt):
                activeTool = nil; lastActivityKind = nil
                if !applyImage(ev) {
                    var state = ImageCardState(callID: id, prompt: prompt)
                    _ = state.apply(ev)
                    s.items.append(ChatItem(kind: .image, text: prompt, imagePath: path, imageState: state))
                }
            case .approval(let id, let kind, let path, let old, let new, let command, let dangerous):
                activeTool = nil; lastActivityKind = nil
                s.items.append(ChatItem(kind: .approval, approval: ApprovalInfo(id: id, kind: kind, path: path, old: old,
                                                                                new: new, command: command, dangerous: dangerous)))
            case .question(let id, let q, let options):
                activeTool = nil; lastActivityKind = nil
                s.items.append(ChatItem(kind: .question, question: QuestionInfo(id: id, question: q, options: options)))
            case .toolResult(let id, let name, let ok, let summary, let output):
                activeTool = nil; lastActivityKind = nil
                let fullOut = output.isEmpty ? summary : output
                var matched = false
                for i in s.items.indices.reversed() where s.items[i].kind == .activity {
                    guard var list = s.items[i].details else { continue }
                    if let j = list.lastIndex(where: { $0.id == id && !id.isEmpty })
                        ?? list.lastIndex(where: { $0.name == name && $0.ok == nil }) {
                        list[j].ok = ok
                        list[j].output = fullOut
                        s.items[i].details = list
                        matched = true
                        break
                    }
                }
                if !matched, !fullOut.isEmpty, let i = s.items.lastIndex(where: { $0.kind == .activity }) {
                    var list = s.items[i].details ?? []
                    if let j = list.lastIndex(where: { $0.ok == nil }) {
                        list[j].ok = ok
                        list[j].output = fullOut
                        s.items[i].details = list
                    }
                }
                if name == "generate_image", !ok {
                    _ = applyImage(ev)
                }
                if !ok, !lastIs(.error) { s.items.append(ChatItem(kind: .error, text: summary)) }
            case .speed(let tps, let tokens, let final):
                if tps > 0 { liveTPS = tps }
                if tokens > 0 { liveTokens = tokens }
                if final, tps > 0, let i = s.items.lastIndex(where: { $0.kind == .assistant }) {
                    s.items[i].tps = tps
                    if tokens > 0 { s.items[i].tokenCount = tokens }
                }
            case .webProgress(_, let stage, let detail, let read, let found, let state):
                activeTool = stage == "done" ? nil : "web"
                lastActivityKind = stage == "done" ? nil : "web"
                // the activity row says, live, that the web is being searched and what for; the steps keep the trail
                if !lastIs(.activity) { s.items.append(ChatItem(kind: .activity)) }
                let n = s.items.count - 1
                let line = Self.webLine(stage: stage, detail: detail, read: read, found: found, state: state)
                s.items[n].steps.append(line)
                s.items[n].text = stage == "done" ? line : line + "…"
            case .note(let t): ws.say(t)
            case .knowledge(let sources):
                s.items.append(ChatItem(kind: .activity,
                                        text: "Knowledge: \(sources.count) source\(sources.count == 1 ? "" : "s")",
                                        steps: sources))
            case .done, .browserRequest: break
            case .error(let m):
                activeTool = nil; lastActivityKind = nil
                s.items.append(ChatItem(kind: .error, text: m))
            }
        }
        saveThrottled()               // keep the partial answer on disk as it streams in
    }

    // MARK: the assistant drives the Preview page

    /// One request of the assistant's browser tools, run on the Preview tab's own page — shown, so the user watches
    /// the clicks — and answered back to the run. The Preview module is switched on if it was off.
    func driveBrowser(id: String, request: String) {
        guard let run = runID else { return }
        ws.showPreviewTab()
        ws.preview.driven = true
        let req = (try? JSONSerialization.jsonObject(with: Data(request.utf8))) as? [String: Any] ?? [:]
        Task { @MainActor in
            for _ in 0..<40 where ws.preview.web?.window == nil {          // the panel puts the page on screen
                try? await Task.sleep(nanoseconds: 50_000_000)
            }
            ws.preview.agentDriver().enqueue(req) { reply in
                self.ws.guarded("Preview") {
                    try await self.ws.backend.post("/api/agent/answer",
                                                   body: ["run": run, "kind": "browser", "id": id, "result": reply])
                }
            }
        }
    }

    // MARK: answering cards

    func decide(_ item: ChatItem, approve: Bool) {
        guard let a = item.approval, let run = runID else { return }
        mark(item.id, approve ? "Approved" : "Rejected")
        ws.guarded("Answer") { try await self.ws.backend.post("/api/agent/answer",
                                                              body: ["run": run, "kind": "approval", "id": a.id, "approve": approve]) }
        if approve, !a.isCommandLike { Task { try? await Task.sleep(nanoseconds: 700_000_000)
                                        await ws.refreshGit(); reloadOpen(a.path) } }
    }

    func answer(_ item: ChatItem, text: String) {
        guard let q = item.question, let run = runID else { return }
        mark(item.id, text.isEmpty ? "Skipped" : text)
        ws.guarded("Answer") { try await self.ws.backend.post("/api/agent/answer",
                                                              body: ["run": run, "kind": "question", "id": q.id, "text": text]) }
    }

    private func mark(_ id: UUID, _ text: String) {
        mutate { s in if let i = s.items.firstIndex(where: { $0.id == id }) { s.items[i].resolved = text } }
    }

    /// An approved edit changed a file on disk: refresh the open buffer if it has no unsaved work.
    private func reloadOpen(_ path: String?) {
        guard let path, let f = ws.open.first(where: { $0.path == path }), !f.dirty else { return }
        ws.guarded("Reload") {
            let r: FileResponse = try await self.ws.backend.get("/api/file?path=\(self.ws.backend.encoded(path))")
            if let t = r.text { f.text = t; f.saved = t; f.mtime = r.mtime ?? f.mtime; f.spans = r.spans ?? []; f.outline = r.outline ?? [] }
        }
    }
}

// MARK: - views

/// ⋯ on a chat row: rename or delete without knowing about the right-click menu.
struct ChatRowMenu: View {
    @ObservedObject var store: ChatStore
    let id: UUID
    var body: some View {
        Menu {
            Button(L("Rename…", "Переименовать…")) { store.promptRename(id) }
            Button(L("Clear chat", "Очистить чат")) { store.clearChat(id) }
            Button(L("Delete…", "Удалить…")) { store.confirmDelete(id) }
        } label: { Image(systemName: "ellipsis").foregroundColor(.secondary) }
            .menuStyle(.borderlessButton).menuIndicator(.hidden).fixedSize().help("Rename, clear, or delete this chat")
    }
}

/// The editor layout has no chat list: this bar names the current chat and switches, renames or deletes.
struct ChatSwitcher: View {
    @ObservedObject var store: ChatStore
    var body: some View {
        HStack(spacing: 6) {
            Menu {
                Button(L("New chat", "Новый чат")) { store.newChat() }
                Divider()
                ForEach(store.sessions.sorted { $0.updated > $1.updated }.prefix(15)) { s in
                    Button { store.currentID = s.id } label: {
                        if s.id == store.currentID { Label(s.title, systemImage: "checkmark") } else { Text(s.title) }
                    }
                }
                if let id = store.currentID {
                    Divider()
                    Button(L("Rename this chat…", "Переименовать чат…")) { store.promptRename(id) }
                    Button(L("Clear this chat", "Очистить этот чат")) { store.clearChat(id) }
                    Button(L("Delete this chat…", "Удалить чат…")) { store.confirmDelete(id) }
                }
            } label: {
                HStack(spacing: 4) {
                    Text(store.current?.title ?? "Chat").lineLimit(1).font(.callout)
                }.foregroundColor(.secondary)
            }.menuStyle(.borderlessButton).fixedSize()
            Spacer()
            Button { store.newChat() } label: { Image(systemName: "square.and.pencil") }
                .buttonStyle(.plain).help("New chat")
        }.padding(.horizontal, 10).padding(.vertical, 5)
    }
}

private struct EndMaxYKey: PreferenceKey {
    static var defaultValue: CGFloat = 0
    static func reduce(value: inout CGFloat, nextValue: () -> CGFloat) { value = nextValue() }
}

private enum ChatBlock: Identifiable {
    case single(ChatItem)
    case trace([ChatItem])

    var id: UUID {
        switch self {
        case .single(let item): return item.id
        case .trace(let items): return items[0].id
        }
    }
}

struct ChatModuleView: View {
    @ObservedObject var ws: Workspace
    @ObservedObject var store: ChatStore
    var showSwitcher = false
    @State private var viewportHeight: CGFloat = 0
    @State private var atBottom = true
    @State private var dismissedQuestionIDs: Set<UUID> = []

    private var pendingQuestion: ChatItem? {
        store.items.last { $0.kind == .question && $0.resolved == nil && $0.question != nil && !dismissedQuestionIDs.contains($0.id) }
    }

    private func isTraceItem(_ item: ChatItem) -> Bool {
        if item.kind == .activity { return true }
        return item.kind == .assistant
            && item.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            && !item.reasoning.isEmpty
    }

    private func groupBlocks(_ items: [ChatItem]) -> [ChatBlock] {
        var out: [ChatBlock] = []
        var run: [ChatItem] = []
        func flush() {
            if run.count >= 2 {
                out.append(.trace(run))
            } else if let one = run.first {
                out.append(.single(one))
            }
            run.removeAll()
        }
        for item in items {
            if isTraceItem(item) {
                run.append(item)
            } else {
                flush()
                out.append(.single(item))
            }
        }
        flush()
        return out
    }

    private func scrollToBottom(_ proxy: ScrollViewProxy, animated: Bool = false) {
        if animated {
            withAnimation(.easeOut(duration: 0.18)) { proxy.scrollTo("end", anchor: .bottom) }
        } else {
            proxy.scrollTo("end", anchor: .bottom)
        }
    }

    var body: some View {
        VStack(spacing: 0) {
            if showSwitcher { ChatSwitcher(store: store); Divider() }
            ScrollViewReader { proxy in
                ZStack(alignment: .bottomTrailing) {
                    ScrollView {
                        VStack(alignment: .leading, spacing: 10) {
                            if store.items.isEmpty { EmptyChat() }
                            ForEach(groupBlocks(store.items)) { block in
                                switch block {
                                case .single(let item):
                                    ChatItemView(item: item, ws: ws, store: store).id(item.id)
                                case .trace(let group):
                                    AgentTraceGroup(items: group).id(group[0].id)
                                }
                            }
                            if store.busy { LiveStatusRow(ws: ws, store: store) }
                            Color.clear.frame(height: 1).id("end")
                                .background(GeometryReader { g in
                                    Color.clear.preference(key: EndMaxYKey.self, value: g.frame(in: .named("chatScroll")).maxY)
                                })
                        }.padding(12)
                    }
                    .coordinateSpace(name: "chatScroll")
                    .background(GeometryReader { g in
                        Color.clear
                            .onAppear {
                                let h = g.size.height
                                if abs(h - viewportHeight) > 1 { DispatchQueue.main.async { viewportHeight = h } }
                            }
                            .onChange(of: g.size.height) { h in
                                if abs(h - viewportHeight) > 1 { DispatchQueue.main.async { viewportHeight = h } }
                            }
                    })
                    .onPreferenceChange(EndMaxYKey.self) { endY in
                        guard viewportHeight > 0 else { return }
                        let nearBottom = endY <= viewportHeight + 60
                        if nearBottom != atBottom {
                            DispatchQueue.main.async { atBottom = nearBottom }
                        }
                    }
                    .onAppear {
                        DispatchQueue.main.async { scrollToBottom(proxy) }
                    }
                    .onChange(of: store.currentID) { _ in
                        atBottom = true
                        DispatchQueue.main.async { scrollToBottom(proxy) }
                    }
                    .onChange(of: store.items.count) { _ in
                        if atBottom { DispatchQueue.main.async { scrollToBottom(proxy) } }
                    }
                    .onChange(of: store.items.last?.text) { _ in
                        if atBottom { scrollToBottom(proxy) }
                    }
                    .onChange(of: store.items.last?.steps.count) { _ in
                        if atBottom { scrollToBottom(proxy) }
                    }
                    .onChange(of: store.busy) { busy in
                        if atBottom && busy { DispatchQueue.main.async { scrollToBottom(proxy) } }
                    }
                    .onChange(of: store.pendingApproval?.id) { id in
                        if id != nil {
                            atBottom = true
                            DispatchQueue.main.async { scrollToBottom(proxy, animated: true) }
                        }
                    }

                    if !atBottom && !store.items.isEmpty {
                        Button {
                            atBottom = true
                            scrollToBottom(proxy, animated: true)
                        } label: {
                            Image(systemName: "arrow.down")
                                .font(.system(size: 13, weight: .semibold))
                                .foregroundColor(.primary)
                                .frame(width: 32, height: 32)
                                .background(Palette.panel.opacity(0.94), in: Circle())
                                .overlay(Circle().stroke(Palette.hairline, lineWidth: 1))
                                .shadow(color: .black.opacity(0.25), radius: 6, y: 2)
                        }
                        .buttonStyle(.plain)
                        .padding(.trailing, 14)
                        .padding(.bottom, 12)
                        .help(L("Scroll to bottom", "Прокрутить вниз"))
                    }
                }
            }
            if let item = store.pendingApproval, let a = item.approval {
                PendingApprovalBanner(item: item, a: a, store: store)
                    .padding(.horizontal, 10)
                    .padding(.bottom, 6)
            }
            Divider()
            Composer(ws: ws, store: store, draft: $ws.draft)
        }
        .sheet(item: Binding(
            get: { pendingQuestion },
            set: { if $0 == nil, let id = pendingQuestion?.id { dismissedQuestionIDs.insert(id) } }
        )) { item in
            if let q = item.question {
                QuestionDialogSheet(item: item, q: q, store: store) {
                    dismissedQuestionIDs.insert(item.id)
                }
            }
        }
    }
}

private struct EmptyChat: View {
    var body: some View {
        VStack(spacing: 6) {
            Image(systemName: "sparkles").font(.largeTitle).foregroundColor(.accentColor)
            Text("Ask about this project").font(.headline)
            Text("The assistant can search and read files, ask you questions, and edit after your approval.")
                .font(.callout).foregroundColor(.secondary).multilineTextAlignment(.center)
        }.frame(maxWidth: .infinity).padding(.top, 60)
    }
}

struct ChatItemView: View {
    let item: ChatItem
    @ObservedObject var ws: Workspace
    @ObservedObject var store: ChatStore
    @State private var showSteps = false

    private func replyTo(_ text: String) {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        let clipped = trimmed.count > 600 ? String(trimmed.prefix(600)) + "…" : trimmed
        let quoted = clipped.split(separator: "\n", omittingEmptySubsequences: false)
            .map { "> \($0)" }
            .joined(separator: "\n") + "\n\n"
        let current = ws.draft.trimmingCharacters(in: .whitespacesAndNewlines)
        ws.draft = current.isEmpty ? quoted : quoted + ws.draft
        ws.onAsk?()
    }

    var body: some View {
        switch item.kind {
        case .user:
            HStack(alignment: .top, spacing: 6) {
                VStack(alignment: .leading, spacing: 4) {
                    Text(item.text)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .fixedSize(horizontal: false, vertical: true)
                        .textSelection(.enabled)
                    if !item.attached.isEmpty {
                        Label(item.attached.map(PathTools.displayName).joined(separator: ", "), systemImage: "paperclip")
                            .font(.caption).foregroundColor(.secondary)
                    }
                }
                HStack(spacing: 2) {
                    CopyButton(text: item.text)
                    Button { replyTo(item.text) } label: {
                        Image(systemName: "arrowshape.turn.up.left")
                            .font(.system(size: 11))
                            .foregroundColor(.secondary)
                            .frame(minWidth: 24, minHeight: 22)
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .help(L("Reply", "Ответить"))
                }
            }
            .padding(10).frame(maxWidth: .infinity, alignment: .leading)
            .background(Palette.accent.opacity(0.12), in: RoundedRectangle(cornerRadius: 10))
            .overlay(alignment: .leading) { RoundedRectangle(cornerRadius: 1).fill(Palette.accent).frame(width: 3).padding(.vertical, 6) }
            .contentShape(RoundedRectangle(cornerRadius: 10))
            .contextMenu {
                Button { CopyButton.copy(item.text) } label: { Label(L("Copy", "Копировать"), systemImage: "doc.on.doc") }
                Button { replyTo(item.text) } label: { Label(L("Reply", "Ответить"), systemImage: "arrowshape.turn.up.left") }
                Button {
                    ws.draft = item.text
                    ws.onAsk?()
                } label: { Label(L("Put in input", "Вставить в поле ввода"), systemImage: "text.insert") }
            }
        case .assistant:
            VStack(alignment: .leading, spacing: 8) {
                if !item.reasoning.isEmpty {
                    Collapsible(title: "Reasoning") {
                        Text(item.reasoning).font(.callout).foregroundColor(.secondary).textSelection(.enabled)
                    }
                }
                ForEach(Array(Markdown.split(item.text).enumerated()), id: \.offset) { _, block in
                    switch block {
                    case .text(let t): MarkdownText(t)
                    case .code(let lang, let code, let hint): CodeBlock(lang: lang, code: code, hint: hint, ws: ws)
                    }
                }
                if !item.text.isEmpty {
                    HStack(spacing: 8) {
                        CopyButton(text: item.text, labeled: true)
                        Button { replyTo(item.text) } label: {
                            HStack(spacing: 4) {
                                Image(systemName: "arrowshape.turn.up.left").font(.system(size: 11))
                                Text(L("Reply", "Ответить")).font(.caption)
                            }
                            .foregroundColor(.secondary)
                            .padding(.horizontal, 6).padding(.vertical, 3)
                            .frame(minWidth: 24, minHeight: 22)
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        if let tps = item.tps, tps > 0 {
                            Spacer(minLength: 4)
                            let tokStr = (item.tokenCount ?? 0) > 0 ? " · \(item.tokenCount!) tok" : ""
                            Text("\(String(format: "%.1f", tps)) tok/s\(tokStr)")
                                .font(.system(size: 11, design: .monospaced))
                                .foregroundColor(.secondary.opacity(0.7))
                        }
                    }
                    .padding(.top, 2)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .contentShape(Rectangle())
            .contextMenu {
                if !item.text.isEmpty {
                    Button { CopyButton.copy(item.text) } label: { Label(L("Copy", "Копировать"), systemImage: "doc.on.doc") }
                    Button { replyTo(item.text) } label: { Label(L("Reply", "Ответить"), systemImage: "arrowshape.turn.up.left") }
                }
                if !item.reasoning.isEmpty {
                    Button { CopyButton.copy(item.reasoning) } label: { Label(L("Copy reasoning", "Копировать рассуждение"), systemImage: "brain") }
                }
            }
        case .activity:
            VStack(alignment: .leading, spacing: 4) {
                Button { showSteps.toggle() } label: {
                    HStack(spacing: 4) {
                        Text([item.text, item.counts.summary()].filter { !$0.isEmpty }.joined(separator: " · "))
                            .foregroundColor(.secondary)
                        Image(systemName: showSteps ? "chevron.down" : "chevron.right").font(.caption2).foregroundColor(.secondary)
                    }
                    .contentShape(Rectangle())
                }.buttonStyle(.plain)
                if showSteps {
                    ToolStepsList(item: item).padding(.leading, 8).padding(.top, 2)
                }
            }
            .font(.callout)
            .onAppear {
                if item.details?.contains(where: { $0.name == "run" }) == true { showSteps = true }
            }
            .onChange(of: item.details?.count ?? 0) { _ in
                if item.details?.last?.name == "run" { showSteps = true }
            }
        case .approval:
            if let a = item.approval { ApprovalCard(item: item, a: a, store: store) }
        case .question:
            if let q = item.question { QuestionCard(item: item, q: q, store: store) }
        case .error:
            VStack(alignment: .leading, spacing: 6) {
                HStack(alignment: .top, spacing: 6) {
                    Image(systemName: "exclamationmark.triangle").foregroundColor(.red).padding(.top, 2)
                    Text(item.text)
                        .foregroundColor(.red)
                        .font(.callout)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .fixedSize(horizontal: false, vertical: true)
                        .textSelection(.enabled)
                    CopyButton(text: item.text)
                }
                if !store.busy, item.id == store.items.last?.id, item.text.lowercased().contains("continue") {
                    Button { store.send("continue") } label: {
                        HStack(spacing: 5) {
                            Text(L("Continue", "Продолжить"))
                            Image(systemName: "arrow.right")
                        }
                        .font(.caption.weight(.medium))
                        .foregroundColor(Palette.accent)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 5)
                        .background(Palette.accent.opacity(0.14), in: Capsule())
                        .overlay(Capsule().stroke(Palette.accent.opacity(0.4), lineWidth: 1))
                        .contentShape(Capsule())
                    }
                    .buttonStyle(.plain)
                    .padding(.leading, 22)
                    .help(L("Send “continue”", "Отправить «continue»"))
                }
            }
            .contentShape(Rectangle())
            .contextMenu {
                Button { CopyButton.copy(item.text) } label: { Label(L("Copy", "Копировать"), systemImage: "doc.on.doc") }
                Button { replyTo(item.text) } label: { Label(L("Reply", "Ответить"), systemImage: "arrowshape.turn.up.left") }
            }
        case .image:
            GeneratedImage(item: item, ws: ws)
        case .modelSwitch:
            ModelSwitchDivider(model: item.text)
        }
    }

    static func stepIcon(_ step: String) -> String {
        if step.hasPrefix("read_file") { return "doc.text" }
        if step.hasPrefix("edit_file") || step.hasPrefix("write_file") { return "pencil" }
        if step.hasPrefix("search") { return "magnifyingglass" }
        if step.hasPrefix("list_dir") { return "folder" }
        if step.hasPrefix("run") { return "terminal" }
        if step.hasPrefix("web_") || step.hasPrefix("browser_") { return "globe" }
        return "wrench"
    }
}

/// Collapses consecutive `.activity` and reasoning-only items into a single compact expandable tree row.
private struct AgentTraceGroup: View {
    let items: [ChatItem]
    @State private var expanded = false

    private var summaryText: String {
        var counts = ActivityCounts()
        var stepsTotal = 0
        var reasoningCount = 0
        for item in items {
            counts.merge(item.counts)
            stepsTotal += item.steps.count
            if item.kind == .assistant && !item.reasoning.isEmpty { reasoningCount += 1 }
        }
        let c = counts.summary()
        let countLabel = stepsTotal > 0
            ? L("\(stepsTotal) step\(stepsTotal == 1 ? "" : "s")", "Шагов: \(stepsTotal)")
            : L("\(reasoningCount) thought\(reasoningCount == 1 ? "" : "s")", "Рассуждений: \(reasoningCount)")
        return c.isEmpty ? countLabel : "\(countLabel) · \(c)"
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Button {
                withAnimation(.easeOut(duration: 0.14)) { expanded.toggle() }
            } label: {
                HStack(spacing: 6) {
                    Image(systemName: expanded ? "chevron.down" : "chevron.right")
                        .font(.caption2)
                        .foregroundColor(.secondary)
                        .frame(width: 12)
                    Text(summaryText)
                        .font(.callout)
                        .foregroundColor(.secondary)
                        .lineLimit(1)
                        .truncationMode(.tail)
                    Spacer()
                    Text(expanded ? L("Collapse", "Свернуть") : L("Expand", "Развернуть"))
                        .font(.caption2)
                        .foregroundColor(.secondary.opacity(0.8))
                }
                .padding(.horizontal, 8)
                .padding(.vertical, 5)
                .background(Color.primary.opacity(0.04), in: RoundedRectangle(cornerRadius: 7))
                .overlay(RoundedRectangle(cornerRadius: 7).stroke(Palette.hairline, lineWidth: 1))
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)

            if expanded {
                VStack(alignment: .leading, spacing: 8) {
                    ForEach(items) { item in
                        if item.kind == .activity {
                            ToolStepsList(item: item)
                        } else if !item.reasoning.isEmpty {
                            Collapsible(title: L("Reasoning", "Рассуждение")) {
                                Text(item.reasoning)
                                    .font(.callout)
                                    .foregroundColor(.secondary)
                                    .textSelection(.enabled)
                            }
                            .font(.callout)
                        }
                    }
                }
                .padding(.leading, 10)
                .overlay(alignment: .leading) {
                    Rectangle().fill(Palette.hairline).frame(width: 1.5).padding(.leading, 3)
                }
            }
        }
    }
}

/// Renders all steps of a single `.activity` item: `run` commands as `IN`/`OUT` Bash cards,
/// and other tool steps with clickable `OUT` inspection when output is available.
private struct ToolStepsList: View {
    let item: ChatItem

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            if let details = item.details, !details.isEmpty {
                ForEach(details) { detail in
                    if detail.name == "run" {
                        CommandExecutionCard(detail: detail)
                    } else {
                        ToolStepRow(title: detail.title, detail: detail)
                    }
                }
            } else {
                ForEach(Array(item.steps.enumerated()), id: \.offset) { _, s in
                    ToolStepRow(title: s, detail: nil)
                }
            }
        }
    }
}

/// Single non-command step row; clicking it toggles the tool's `OUT` output when available.
private struct ToolStepRow: View {
    let title: String
    let detail: ToolStepDetail?
    @State private var showOut = false

    private var hasOutput: Bool {
        guard let out = detail?.output, !out.isEmpty else { return false }
        return true
    }

    var body: some View {
        let isEdit = title.hasPrefix("edit_file:") || title.hasPrefix("write_file:")
        VStack(alignment: .leading, spacing: 4) {
            HStack(alignment: .top, spacing: 6) {
                Image(systemName: ChatItemView.stepIcon(title))
                    .font(.system(size: 10))
                    .foregroundColor(detail?.ok == false ? .red : (isEdit ? Palette.accent : .secondary))
                    .frame(width: 12, alignment: .center)
                    .padding(.top, 2)
                Text(title)
                    .font(.system(size: 11, design: .monospaced))
                    .foregroundColor(detail?.ok == false ? .red : (isEdit ? Palette.accent : .secondary))
                    .lineLimit(2)
                    .textSelection(.enabled)
                Spacer(minLength: 4)
                if hasOutput {
                    Button {
                        withAnimation(.easeOut(duration: 0.12)) { showOut.toggle() }
                    } label: {
                        HStack(spacing: 2) {
                            Text("OUT").font(.system(size: 9, weight: .semibold, design: .monospaced))
                            Image(systemName: showOut ? "chevron.down" : "chevron.right").font(.system(size: 8))
                        }
                        .foregroundColor(.secondary.opacity(0.8))
                        .padding(.horizontal, 5).padding(.vertical, 1)
                        .background(Color.primary.opacity(0.06), in: RoundedRectangle(cornerRadius: 4))
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                }
            }
            if showOut, let out = detail?.output, !out.isEmpty {
                VStack(alignment: .trailing, spacing: 2) {
                    HStack {
                        Spacer()
                        CopyButton(text: out, labeled: false)
                    }
                    ScrollView {
                        Text(out)
                            .font(.system(size: 11, design: .monospaced))
                            .foregroundColor(.secondary)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .fixedSize(horizontal: false, vertical: true)
                            .textSelection(.enabled)
                            .padding(6)
                    }
                    .frame(maxHeight: 160)
                    .background(Palette.field, in: RoundedRectangle(cornerRadius: 6))
                    .overlay(RoundedRectangle(cornerRadius: 6).stroke(Palette.hairline, lineWidth: 1))
                }
                .padding(.leading, 18)
            }
        }
    }
}

/// Command card (`● Bash` + `IN` / `OUT` sections) showing the exact executed command and its stdout/stderr.
private struct CommandExecutionCard: View {
    let detail: ToolStepDetail
    @State private var expanded = true

    private var dotColor: Color {
        switch detail.ok {
        case .some(true): return .green
        case .some(false): return .red
        case .none: return Palette.accent
        }
    }

    private var oneLinePreview: String {
        detail.input
            .replacingOccurrences(of: "\n", with: " ")
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Circle().fill(dotColor).frame(width: 7, height: 7)
                Text("Bash").font(.system(size: 12, weight: .semibold))
                Text(oneLinePreview)
                    .font(.system(size: 11.5, design: .monospaced))
                    .foregroundColor(.secondary)
                    .lineLimit(1)
                    .truncationMode(.tail)
                Spacer(minLength: 4)
                CopyButton(text: detail.output ?? detail.input)
                Button {
                    withAnimation(.easeOut(duration: 0.12)) { expanded.toggle() }
                } label: {
                    Image(systemName: expanded ? "chevron.down" : "chevron.right")
                        .font(.caption2)
                        .foregroundColor(.secondary)
                        .frame(width: 20, height: 20)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
            }
            if expanded {
                VStack(alignment: .leading, spacing: 0) {
                    HStack(alignment: .top, spacing: 8) {
                        Text("IN")
                            .font(.system(size: 10, weight: .semibold, design: .monospaced))
                            .foregroundColor(.secondary.opacity(0.75))
                            .frame(width: 26, alignment: .leading)
                            .padding(.top, 2)
                        ScrollView {
                            Text(detail.input)
                                .font(.system(size: 11.5, design: .monospaced))
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .fixedSize(horizontal: false, vertical: true)
                                .textSelection(.enabled)
                        }
                        .frame(maxHeight: 120)
                    }
                    .padding(8)

                    Divider()

                    HStack(alignment: .top, spacing: 8) {
                        Text("OUT")
                            .font(.system(size: 10, weight: .semibold, design: .monospaced))
                            .foregroundColor(detail.ok == false ? .red : .secondary.opacity(0.75))
                            .frame(width: 26, alignment: .leading)
                            .padding(.top, 2)
                        ScrollView {
                            Text(detail.output ?? L("Running…", "Выполняется…"))
                                .font(.system(size: 11.5, design: .monospaced))
                                .foregroundColor(detail.ok == false ? .red : .secondary)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .fixedSize(horizontal: false, vertical: true)
                                .textSelection(.enabled)
                        }
                        .frame(maxHeight: 200)
                        if let out = detail.output, !out.isEmpty {
                            CopyButton(text: out)
                        }
                    }
                    .padding(8)
                }
                .background(Palette.field, in: RoundedRectangle(cornerRadius: 8))
                .overlay(RoundedRectangle(cornerRadius: 8).stroke(Palette.hairline, lineWidth: 1))
            }
        }
        .padding(.vertical, 2)
    }
}

struct CopyButton: View {
    let text: String
    var labeled: Bool = false
    @State private var copied = false
    @State private var hovered = false

    static func copy(_ text: String) {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(text, forType: .string)
    }

    var body: some View {
        Button {
            Self.copy(text)
            copied = true
            DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) { copied = false }
        } label: {
            HStack(spacing: 4) {
                Image(systemName: copied ? "checkmark" : "doc.on.doc")
                    .font(.system(size: 11))
                    .foregroundColor(copied ? .green : .secondary)
                if labeled {
                    Text(copied ? L("Copied", "Скопировано") : L("Copy", "Копировать"))
                        .font(.caption)
                        .foregroundColor(copied ? .green : .secondary)
                }
            }
            .padding(.horizontal, labeled ? 6 : 4)
            .padding(.vertical, 3)
            .frame(minWidth: 24, minHeight: 22)
            .background(hovered ? Color.primary.opacity(0.08) : .clear, in: RoundedRectangle(cornerRadius: 5))
            .opacity(copied || hovered ? 1.0 : 0.6)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .onHover { hovered = $0 }
        .help(L("Copy", "Копировать"))
    }
}

/// Live activity row shown while the assistant is working: prefill percentage + bar, thinking, tool name,
/// generating, or waiting for approval — plus elapsed time so it is always clear the model is alive.
private struct LiveStatusRow: View {
    @ObservedObject var ws: Workspace
    @ObservedObject var store: ChatStore

    private var elapsedText: String? {
        let s = store.elapsedSec
        guard s > 0 else { return nil }
        if s < 60 { return L("\(s)s", "\(s)с") }
        return L("\(s / 60)m \(String(format: "%02d", s % 60))s", "\(s / 60)м \(String(format: "%02d", s % 60))с")
    }

    var body: some View {
        let st = store.liveStatus
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 7) {
                ProgressView().controlSize(.small)
                Text(st.text)
                    .font(.system(size: 12, weight: .medium, design: .monospaced))
                    .foregroundColor(st.fraction != nil ? Palette.accent : .secondary)
                    .lineLimit(1)
                if let tps = store.liveTPS, tps > 0 {
                    Text("· \(String(format: "%.1f", tps)) tok/s")
                        .font(.system(size: 11, design: .monospaced))
                        .foregroundColor(Palette.accent.opacity(0.9))
                        .monospacedDigit()
                }
                if let t = elapsedText {
                    Text("· \(t)")
                        .font(.system(size: 11, design: .monospaced))
                        .foregroundColor(.secondary.opacity(0.75))
                        .monospacedDigit()
                }
            }
            if let frac = st.fraction {
                ProgressView(value: frac)
                    .progressViewStyle(.linear)
                    .tint(Palette.accent)
                    .frame(maxWidth: 260)
                    .padding(.leading, 22)
            }
        }
        .padding(.leading, 4)
        .padding(.vertical, 2)
    }
}

/// Subtle wavy divider inserted in the chat transcript when the active model changes:
/// ~~~~~~~~~~~~~~~~~~~~~~~~ Switched to <model> ~~~~~~~~~~~~~~~~~~~~~~~~
private struct ModelSwitchDivider: View {
    let model: String
    var body: some View {
        HStack(spacing: 10) {
            WavyLine()
                .stroke(Color.secondary.opacity(0.35), lineWidth: 1)
                .frame(height: 6)
            Text(L("Switched to \(model)", "Переключено на \(model)"))
                .font(.caption)
                .foregroundColor(.secondary)
                .lineLimit(1)
                .truncationMode(.middle)
                .fixedSize(horizontal: false, vertical: true)
            WavyLine()
                .stroke(Color.secondary.opacity(0.35), lineWidth: 1)
                .frame(height: 6)
        }
        .padding(.vertical, 6)
    }
}

private struct WavyLine: Shape {
    func path(in rect: CGRect) -> Path {
        var p = Path()
        let midY = rect.midY
        let amp: CGFloat = 1.6
        let waveLen: CGFloat = 10
        guard rect.width > 1 else { return p }
        p.move(to: CGPoint(x: 0, y: midY))
        var x: CGFloat = 0
        while x < rect.width {
            let next = min(x + waveLen, rect.width)
            let mid = (x + next) / 2
            let span = next - x
            let k = span / waveLen
            p.addQuadCurve(to: CGPoint(x: mid, y: midY),
                           control: CGPoint(x: x + span * 0.25, y: midY - amp * k))
            p.addQuadCurve(to: CGPoint(x: next, y: midY),
                           control: CGPoint(x: x + span * 0.75, y: midY + amp * k))
            x = next
        }
        return p
    }
}

/// A picture the assistant drew: shown inline, kept in the project under .llm/images, a click opens it.
struct GeneratedImage: View {
    let item: ChatItem
    @ObservedObject var ws: Workspace
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var shimmer = false

    private var url: URL? {
        (item.imageState?.path ?? item.imagePath).map { URL(fileURLWithPath: ws.root).appendingPathComponent($0) }
    }

    private func saveCopy(_ source: URL) {
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.png]
        panel.canCreateDirectories = true
        panel.nameFieldStringValue = source.lastPathComponent
        panel.prompt = "Save"
        guard panel.runModal() == .OK, let destination = panel.url else { return }
        do {
            try Data(contentsOf: source).write(to: destination, options: .atomic)
        } catch {
            let alert = NSAlert()
            alert.alertStyle = .warning
            alert.messageText = "The image could not be saved"
            alert.informativeText = error.localizedDescription
            alert.runModal()
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            if item.imageState?.pending == true {
                ZStack {
                    RoundedRectangle(cornerRadius: 10).fill(Palette.field)
                    GeometryReader { geo in
                        LinearGradient(colors: [.clear, Palette.accent.opacity(0.20), .clear],
                                       startPoint: .leading, endPoint: .trailing)
                            .frame(width: max(90, geo.size.width * 0.42))
                            .offset(x: shimmer ? geo.size.width + 40 : -geo.size.width * 0.55)
                    }
                    .clipShape(RoundedRectangle(cornerRadius: 10))
                    VStack(spacing: 10) {
                        Image(systemName: "photo.badge.plus").font(.system(size: 30, weight: .light))
                            .foregroundColor(Palette.accent)
                        Text(item.imageState?.stage ?? "Creating image…").font(.callout.weight(.medium))
                        if !(item.imageState?.prompt ?? item.text).isEmpty {
                            Text(item.imageState?.prompt ?? item.text).font(.caption).foregroundColor(.secondary).lineLimit(2)
                                .multilineTextAlignment(.center).padding(.horizontal, 24)
                        }
                    }
                }
                .frame(maxWidth: 420).aspectRatio(1, contentMode: .fit)
                .overlay(RoundedRectangle(cornerRadius: 10).stroke(Palette.hairline))
                .onAppear {
                    guard !reduceMotion else { return }
                    withAnimation(.linear(duration: 1.25).repeatForever(autoreverses: false)) { shimmer = true }
                }
            } else if let u = url, let img = NSImage(contentsOf: u) {
                Image(nsImage: img).resizable().scaledToFit()
                    .frame(maxWidth: 420, maxHeight: 420, alignment: .leading)
                    .clipShape(RoundedRectangle(cornerRadius: 8))
                    .overlay(RoundedRectangle(cornerRadius: 8).stroke(Palette.hairline))
                    .onTapGesture { NSWorkspace.shared.open(u) }
                    .help("Open the image")
            } else {
                Label("The image is no longer on disk", systemImage: "photo").foregroundColor(.secondary)
            }
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Text((item.imagePath ?? "") + (item.text.isEmpty ? "" : "  ·  " + item.text))
                    .font(.caption).foregroundColor(.secondary).lineLimit(2).textSelection(.enabled)
                Spacer(minLength: 4)
                if let u = url, FileManager.default.fileExists(atPath: u.path) {
                    Button { saveCopy(u) } label: {
                        Label("Save a copy…", systemImage: "square.and.arrow.down")
                    }
                    .buttonStyle(.borderless)
                    .font(.caption)
                    .help("Save the PNG somewhere else")
                }
            }
        }
    }
}

/// A disclosure whose whole header row is the click target (the stock one reacts to its chevron only).
struct Collapsible<Content: View>: View {
    let title: String
    @ViewBuilder let content: Content
    @State private var open = false
    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Button { withAnimation(.easeOut(duration: 0.12)) { open.toggle() } } label: {
                HStack(spacing: 6) {
                    Image(systemName: open ? "chevron.down" : "chevron.right").font(.caption2).frame(width: 12)
                    Text(title)
                    Spacer()
                }.foregroundColor(.secondary).contentShape(Rectangle())
            }.buttonStyle(.plain)
            if open { content.padding(.leading, 18) }
        }
    }
}

struct MarkdownText: View {
    let text: String
    init(_ t: String) { text = t }
    var body: some View {
        let opts = AttributedString.MarkdownParsingOptions(interpretedSyntax: .inlineOnlyPreservingWhitespace)
        if let a = try? AttributedString(markdown: text, options: opts) {
            Text(a).textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
                .fixedSize(horizontal: false, vertical: true)
        } else {
            Text(text).textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading)
                .fixedSize(horizontal: false, vertical: true)
        }
    }
}

struct CodeBlock: View {
    let lang: String, code: String, hint: String?
    @ObservedObject var ws: Workspace
    @State private var copied = false

    var body: some View {
        VStack(spacing: 0) {
            HStack {
                Text(lang.isEmpty ? "code" : lang).font(.caption).foregroundColor(.secondary)
                if let h = hint { Text("→ \(h)").font(.caption).foregroundColor(.accentColor) }
                Spacer()
                Button(copied ? "Copied" : "Copy") {
                    NSPasteboard.general.clearContents(); NSPasteboard.general.setString(code, forType: .string)
                    copied = true
                    DispatchQueue.main.asyncAfter(deadline: .now() + 1.5) { copied = false }
                }.buttonStyle(.borderless).font(.caption)
                Button("Apply…") { ws.pendingApply = (code, hint) }.buttonStyle(.borderless).font(.caption)
            }.padding(.horizontal, 8).padding(.vertical, 4).background(Color.primary.opacity(0.07))
            ScrollView(.horizontal) {
                Text(code).font(.system(size: 12, design: .monospaced)).textSelection(.enabled).padding(8)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
        .background(Color.primary.opacity(0.04))
        .clipShape(RoundedRectangle(cornerRadius: 8))
        .overlay(RoundedRectangle(cornerRadius: 8).stroke(Color.primary.opacity(0.1)))
    }
}

struct QuestionCard: View {
    let item: ChatItem
    let q: QuestionInfo
    @ObservedObject var store: ChatStore
    @State private var other = ""

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Question").font(.caption).foregroundColor(.secondary)
            Text(q.question).font(.headline).textSelection(.enabled)
            if let r = item.resolved {
                Label(r, systemImage: "checkmark.circle").foregroundColor(.secondary)
            } else {
                ForEach(Array(q.options.enumerated()), id: \.offset) { i, o in
                    Button { store.answer(item, text: o) } label: {
                        HStack { Text(["A", "B", "C", "D"][min(i, 3)]).font(.caption).bold().frame(width: 20, height: 20)
                                .background(Color.primary.opacity(0.08), in: RoundedRectangle(cornerRadius: 4))
                            Text(o); Spacer() }
                            .padding(6).contentShape(Rectangle())
                    }.buttonStyle(.plain)
                }
                HStack {
                    TextField("Other…", text: $other).textFieldStyle(.roundedBorder)
                        .onSubmit { if !other.isEmpty { store.answer(item, text: other) } }
                    Button("Skip") { store.answer(item, text: "") }
                    Button("Continue") { store.answer(item, text: other) }.disabled(other.isEmpty)
                        .keyboardShortcut(.return, modifiers: [])
                }
            }
        }
        .padding(12).background(Color.primary.opacity(0.05), in: RoundedRectangle(cornerRadius: 10))
        .overlay(RoundedRectangle(cornerRadius: 10).stroke(Color.primary.opacity(0.12)))
        .contextMenu {
            Button { CopyButton.copy(q.question) } label: { Label(L("Copy", "Копировать"), systemImage: "doc.on.doc") }
        }
    }
}

/// Modal clarifying-question dialog presented automatically when the assistant calls `ask_user`,
/// so implementation questions in Plan/Auto mode are easy to answer right away (dismissing keeps the inline card).
private struct QuestionDialogSheet: View {
    let item: ChatItem
    let q: QuestionInfo
    @ObservedObject var store: ChatStore
    var onDismiss: () -> Void
    @State private var other = ""

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(spacing: 8) {
                Image(systemName: "questionmark.circle.fill").foregroundColor(Palette.accent)
                Text(L("Clarification needed", "Уточнение перед реализацией")).font(.headline)
                Spacer()
                Button { onDismiss() } label: { Image(systemName: "xmark.circle.fill").foregroundColor(.secondary) }
                    .buttonStyle(.plain)
            }
            Text(q.question).font(.body).fixedSize(horizontal: false, vertical: true)
            if !q.options.isEmpty {
                VStack(alignment: .leading, spacing: 6) {
                    ForEach(Array(q.options.enumerated()), id: \.offset) { i, o in
                        Button { store.answer(item, text: o) } label: {
                            HStack(spacing: 10) {
                                Text(["A", "B", "C", "D"][min(i, 3)])
                                    .font(.caption.bold())
                                    .frame(width: 22, height: 22)
                                    .background(Palette.accent.opacity(0.18), in: RoundedRectangle(cornerRadius: 5))
                                Text(o).multilineTextAlignment(.leading)
                                Spacer()
                            }
                            .padding(8)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .background(Palette.field, in: RoundedRectangle(cornerRadius: 8))
                            .overlay(RoundedRectangle(cornerRadius: 8).stroke(Palette.hairline))
                            .contentShape(Rectangle())
                        }.buttonStyle(.plain)
                    }
                }
            }
            HStack(spacing: 8) {
                TextField(L("Your own answer…", "Свой вариант ответа…"), text: $other)
                    .textFieldStyle(.roundedBorder)
                    .onSubmit { if !other.isEmpty { store.answer(item, text: other) } }
                Button(L("Skip", "Пропустить")) { store.answer(item, text: "") }
                Button(L("Continue", "Продолжить")) { store.answer(item, text: other) }
                    .buttonStyle(.borderedProminent)
                    .tint(Palette.accent)
                    .disabled(other.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                    .keyboardShortcut(.return, modifiers: [])
            }
        }
        .padding(18)
        .frame(width: 480)
    }
}

struct ApprovalCard: View {
    let item: ChatItem
    let a: ApprovalInfo
    @ObservedObject var store: ChatStore

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Image(systemName: a.icon)
                Text(a.title).font(.headline)
                Spacer()
                if let d = a.dangerous { Text("⚠ \(d)").font(.caption).bold().foregroundColor(.red) }
            }
            if a.isCommandLike {
                Text(a.command ?? "").font(.system(size: 12, design: .monospaced)).padding(6)
                    .frame(maxWidth: .infinity, alignment: .leading).background(Color.black.opacity(0.08), in: RoundedRectangle(cornerRadius: 6))
                    .textSelection(.enabled)
            } else if a.isPlanApproval {
                Text(a.new ?? "").font(.system(size: 13)).textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
            } else {
                DiffView(lines: LineDiff.diff(old: a.old ?? "", new: a.new ?? ""))
            }
            if let r = item.resolved {
                let label = a.isPlanApproval ? (r == "Approved" ? L("Proceeding", "Выполняю") : L("Revising", "Пересмотр")) : r
                Label(label, systemImage: r == "Approved" ? "checkmark.circle" : "xmark.circle")
                    .foregroundColor(r == "Approved" ? .green : .secondary)
            } else if a.isPlanApproval {
                HStack {
                    Button(L("Proceed", "Выполнить план")) { store.decide(item, approve: true) }.keyboardShortcut(.return, modifiers: .command)
                    Button(L("Revise", "Пересмотреть")) { store.decide(item, approve: false) }.keyboardShortcut(.escape, modifiers: [])
                }
            } else {
                HStack {
                    Button(a.isCommandLike ? L("Run", "Выполнить") : L("Approve", "Подтвердить")) {
                        store.decide(item, approve: true)
                    }
                    .keyboardShortcut(.return, modifiers: .command)
                    .tint(a.dangerous == nil ? .accentColor : .red)
                    Button(L("Reject", "Отклонить")) { store.decide(item, approve: false) }.keyboardShortcut(.escape, modifiers: [])
                }
            }
        }
        .padding(12).background(Palette.yellow.opacity(0.08), in: RoundedRectangle(cornerRadius: 10))
        .overlay(RoundedRectangle(cornerRadius: 10).stroke(Palette.yellow.opacity(0.35)))
        .contextMenu {
            let copyText = a.isCommandLike ? (a.command ?? a.title) : (a.new ?? a.title)
            Button { CopyButton.copy(copyText) } label: { Label(L("Copy", "Копировать"), systemImage: "doc.on.doc") }
        }
    }
}

/// Sticky approval bar kept directly above the composer so a pending command confirmation in Auto mode
/// is immediately visible and actionable even if the chat is scrolled up.
private struct PendingApprovalBanner: View {
    let item: ChatItem
    let a: ApprovalInfo
    @ObservedObject var store: ChatStore

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 8) {
                Image(systemName: a.icon).foregroundColor(a.dangerous == nil ? Palette.yellow : .red)
                Text(a.title).font(.callout.weight(.semibold))
                if let d = a.dangerous {
                    Text("⚠ \(d)").font(.caption.weight(.semibold)).foregroundColor(.red).lineLimit(1)
                }
                Spacer()
                Button(L("Reject", "Отклонить")) { store.decide(item, approve: false) }
                    .buttonStyle(.bordered)
                Button(a.isCommandLike ? L("Run", "Выполнить") : (a.isPlanApproval ? L("Proceed", "Выполнить план") : L("Approve", "Подтвердить"))) {
                    store.decide(item, approve: true)
                }
                .buttonStyle(.borderedProminent)
                .tint(a.dangerous == nil ? Palette.accent : .red)
            }
            if let cmd = a.command, !cmd.isEmpty {
                Text(cmd)
                    .font(.system(size: 11.5, design: .monospaced))
                    .lineLimit(3)
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(6)
                    .background(Color.black.opacity(0.08), in: RoundedRectangle(cornerRadius: 6))
            } else if let p = a.path, !p.isEmpty {
                Text(p)
                    .font(.system(size: 11.5, design: .monospaced))
                    .lineLimit(1)
                    .foregroundColor(.secondary)
            }
        }
        .padding(10)
        .background(Palette.yellow.opacity(0.12), in: RoundedRectangle(cornerRadius: 10))
        .overlay(RoundedRectangle(cornerRadius: 10).stroke((a.dangerous == nil ? Palette.yellow : Color.red).opacity(0.45)))
    }
}

struct DiffView: View {
    let lines: [DiffLine]
    var body: some View {
        let shown = lines.count > 60 ? Array(lines.filter { $0.kind != .same }.prefix(60)) : lines
        ScrollView([.vertical, .horizontal]) {
            VStack(alignment: .leading, spacing: 0) {
                ForEach(Array(shown.enumerated()), id: \.offset) { _, l in
                    Text("\(l.kind.rawValue) \(l.text)").font(.system(size: 11.5, design: .monospaced))
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(l.kind == .added ? Color.green.opacity(0.18) : l.kind == .removed ? Color.red.opacity(0.18) : .clear)
                }
            }
        }.frame(maxHeight: 200).background(Color.primary.opacity(0.04)).clipShape(RoundedRectangle(cornerRadius: 6))
    }
}

// MARK: - sessions list (the chat-mode sidebar)

enum ChatDestination {
    case chats, knowledge
}

struct SessionsModuleView: View {
    @ObservedObject var ws: Workspace
    @ObservedObject var store: ChatStore
    @Binding var destination: ChatDestination

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            VStack(spacing: 4) {
                navigationRow(L("New chat", "Новый чат"), icon: "square.and.pencil", selected: destination == .chats) {
                    destination = .chats
                    store.newChat()
                }
                if AppHost.enabled(.knowledge) {
                    navigationRow("Knowledge", icon: destination == .knowledge ? "books.vertical.fill" : "books.vertical",
                                  selected: destination == .knowledge) {
                        destination = .knowledge
                    }
                }
            }.padding(6)
            Divider()
            AccentCaption(text: L("Chats", "Чаты"), color: Palette.accent)
                .padding(.horizontal, 10).padding(.top, 10).padding(.bottom, 2)
            List(selection: Binding(get: { store.currentID }, set: {
                store.currentID = $0
                if $0 != nil { destination = .chats }
            })) {
                ForEach(store.sessions.sorted { $0.updated > $1.updated }) { s in
                    HStack {
                        Circle().fill(s.id == store.currentID ? Color.accentColor : Color.clear).frame(width: 6, height: 6)
                        VStack(alignment: .leading) {
                            Text(s.title).lineLimit(1)
                            Text(s.updated, style: .relative).font(.caption2).foregroundColor(.secondary)
                        }
                        Spacer()
                        ChatRowMenu(store: store, id: s.id)
                    }
                    .tag(s.id)
                    .contextMenu {
                        Button(L("Rename…", "Переименовать…")) { store.promptRename(s.id) }
                        Button(L("Clear chat", "Очистить чат")) { store.clearChat(s.id) }
                        Button(L("Delete…", "Удалить…")) { store.confirmDelete(s.id) }
                    }
                }
            }.listStyle(.sidebar).scrollContentBackground(.hidden)
        }.background(Palette.panel)
    }

    private func navigationRow(_ title: String, icon: String, selected: Bool,
                               action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Label(title, systemImage: icon)
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.horizontal, 8).padding(.vertical, 7)
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .background(selected ? Palette.accent.opacity(0.14) : Color.clear,
                    in: RoundedRectangle(cornerRadius: 8))
    }
}
