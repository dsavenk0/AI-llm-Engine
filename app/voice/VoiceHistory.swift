// The voice chat's saved conversations: pure data and file handling (Foundation only, so tests/swift can run it).
import Foundation

/// One line of a saved conversation. Pictures are not kept (a data: URL is megabytes); their names are.
struct StoredTurn: Codable, Equatable {
    var role: String
    var text: String
    var files: [String] = []
    var fileText = ""
    var spoken = false
}

struct VoiceChat: Codable, Identifiable, Equatable {
    var id = UUID()
    var title = ""
    var custom = false              // the person named it: the first message no longer renames it
    var updated = Date()
    var turns: [StoredTurn] = []
    var sessionID: String?          // shared CLI/Editor session id when imported from LLMBar/sessions

    var sharedID: String { sessionID ?? id.uuidString }
}

struct VoiceHistory: Codable, Equatable {
    var chats: [VoiceChat] = []
    static let keep = 60            // the oldest go when there are more

    /// The first thing the person said, trimmed to a short line.
    static func title(for turns: [StoredTurn]) -> String {
        guard let first = turns.first(where: { $0.role == "user" }) else { return "New chat" }
        let line = first.text.split(whereSeparator: \.isNewline).first.map(String.init) ?? first.text
        let t = line.trimmingCharacters(in: .whitespaces)
        if t.isEmpty { return first.files.first ?? "New chat" }
        return t.count > 48 ? String(t.prefix(47)) + "…" : t
    }

    /// Saves `turns` as chat `id` (created on the first call). An empty conversation is not worth a row.
    mutating func upsert(id: UUID, turns: [StoredTurn], now: Date = Date()) {
        guard !turns.isEmpty else { return }
        if let i = chats.firstIndex(where: { $0.id == id }) {
            chats[i].turns = turns
            chats[i].updated = now
            if !chats[i].custom { chats[i].title = VoiceHistory.title(for: turns) }
        } else {
            chats.append(VoiceChat(id: id, title: VoiceHistory.title(for: turns), custom: false, updated: now, turns: turns))
        }
        if chats.count > VoiceHistory.keep {
            chats = Array(chats.sorted { $0.updated > $1.updated }.prefix(VoiceHistory.keep))
        }
    }

    mutating func rename(_ id: UUID, to title: String) {
        let t = title.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !t.isEmpty, let i = chats.firstIndex(where: { $0.id == id }) else { return }
        chats[i].title = String(t.prefix(80))
        chats[i].custom = true
    }

    mutating func delete(_ id: UUID) { chats.removeAll { $0.id == id } }

    /// Newest first.
    var sorted: [VoiceChat] { chats.sorted { $0.updated > $1.updated } }

    func chat(_ id: UUID?) -> VoiceChat? { id.flatMap { i in chats.first { $0.id == i } } }

    // MARK: file

    static func load(from url: URL) -> VoiceHistory {
        guard let data = try? Data(contentsOf: url) else { return VoiceHistory() }
        return (try? JSONDecoder().decode(VoiceHistory.self, from: data)) ?? VoiceHistory()
    }

    func save(to url: URL) {
        try? FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        if let data = try? JSONEncoder().encode(self) { try? data.write(to: url, options: .atomic) }
    }

    // MARK: shared sessions (LLMBar/sessions/*.jsonl — shared with CLI and Editor)

    static var defaultSessionsDir: URL {
        if let env = ProcessInfo.processInfo.environment["LLM_SESSIONS_DIR"], !env.isEmpty {
            return URL(fileURLWithPath: env, isDirectory: true)
        }
        return FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("LLMBar/sessions", isDirectory: true)
    }

    private static func uuidForSharedID(_ sid: String) -> UUID {
        if let u = UUID(uuidString: sid) { return u }
        var bytes = [UInt8](repeating: 0, count: 16)
        for (i, b) in Array(sid.utf8).enumerated() { bytes[i % 16] ^= b &+ UInt8(i & 0xFF) }
        bytes[6] = (bytes[6] & 0x0F) | 0x40
        bytes[8] = (bytes[8] & 0x3F) | 0x80
        return UUID(uuid: (bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
                           bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15]))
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

    private static func parseShared(_ url: URL) -> (id: String, title: String, updated: Date, turns: [StoredTurn])? {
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
            }
        }
        guard let h = header, let cid = h["chat"] as? String else { return nil }
        let title = (h["title"] as? String).flatMap { $0.isEmpty ? nil : $0 } ?? "New chat"
        let mtime = (try? FileManager.default.attributesOfItem(atPath: url.path)[.modificationDate] as? Date) ?? Date()
        var turns: [StoredTurn] = []
        for m in msgs {
            guard let role = m["role"] as? String, role == "user" || role == "assistant" else { continue }
            let text: String
            if let s = m["content"] as? String { text = s }
            else if let parts = m["content"] as? [[String: Any]] {
                text = parts.compactMap { ($0["type"] as? String) == "text" ? ($0["text"] as? String) : nil }.joined(separator: " ")
            } else { continue }
            if !text.isEmpty { turns.append(StoredTurn(role: role, text: text)) }
        }
        return (cid, title, mtime, turns)
    }

    /// Mirrors one VoiceChat to `LLMBar/sessions/<sharedID>.jsonl` so CLI and Editor see it.
    static func mirror(_ chat: VoiceChat, to dir: URL = defaultSessionsDir, preserveMtime: Bool = false) {
        let msgs: [[String: Any]] = chat.turns.compactMap { t in
            guard (t.role == "user" || t.role == "assistant"), !t.text.isEmpty else { return nil }
            return ["role": t.role, "content": t.text]
        }
        guard !msgs.isEmpty else { return }
        let url = dir.appendingPathComponent("\(chat.sharedID).jsonl")
        if let existing = parseShared(url) {
            var lines: [[String: Any]] = []
            if !chat.title.isEmpty, chat.title != "New chat", existing.title != chat.title {
                lines.append(["title": chat.title])
            }
            let samePrefix = msgs.count >= existing.turns.count && zip(existing.turns, msgs).allSatisfy { e, m in
                e.role == (m["role"] as? String) && e.text == (m["content"] as? String)
            }
            if samePrefix {
                for m in msgs.dropFirst(existing.turns.count) { lines.append(["m": m]) }
            } else {
                lines.append(["reset": msgs])
            }
            if !lines.isEmpty { appendJSONL(lines, to: url) }
        } else {
            var lines: [[String: Any]] = [[
                "chat": chat.sharedID,
                "created": chat.updated.timeIntervalSince1970,
                "project": NSNull(),
                "title": chat.title
            ]]
            for m in msgs { lines.append(["m": m]) }
            appendJSONL(lines, to: url)
            if preserveMtime {
                try? FileManager.default.setAttributes([.modificationDate: chat.updated], ofItemAtPath: url.path)
            }
        }
    }

    static func removeShared(_ chat: VoiceChat, from dir: URL = defaultSessionsDir) {
        try? FileManager.default.removeItem(at: dir.appendingPathComponent("\(chat.sharedID).jsonl"))
    }

    /// Pulls chats from `LLMBar/sessions/*.jsonl` into VoiceHistory (and optionally mirrors existing voice chats out).
    @discardableResult
    mutating func syncShared(dir: URL = defaultSessionsDir, mirrorMissing: Bool = false) -> Bool {
        let files = (try? FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil))?
            .filter { $0.pathExtension == "jsonl" } ?? []
        var changed = false
        var known = Set<String>()
        for url in files {
            guard let rec = Self.parseShared(url), !rec.turns.isEmpty else { continue }
            known.insert(rec.id)
            if let i = chats.firstIndex(where: { $0.sharedID == rec.id }) {
                let cur = chats[i].turns.filter { ($0.role == "user" || $0.role == "assistant") && !$0.text.isEmpty }
                if rec.turns.count > cur.count {
                    let samePrefix = zip(cur, rec.turns).allSatisfy { $0.role == $1.role && $0.text == $1.text }
                    if samePrefix {
                        chats[i].turns.append(contentsOf: rec.turns.dropFirst(cur.count))
                        chats[i].updated = max(chats[i].updated, rec.updated)
                        changed = true
                    }
                }
                if rec.updated > chats[i].updated.addingTimeInterval(0.5), rec.title != chats[i].title {
                    chats[i].title = rec.title
                    chats[i].updated = rec.updated
                    changed = true
                }
            } else {
                chats.append(VoiceChat(id: Self.uuidForSharedID(rec.id), title: rec.title, custom: false,
                                       updated: rec.updated, turns: rec.turns, sessionID: rec.id))
                changed = true
            }
        }
        if mirrorMissing {
            for c in chats where !known.contains(c.sharedID) && !c.turns.isEmpty {
                Self.mirror(c, to: dir, preserveMtime: true)
            }
        }
        if chats.count > VoiceHistory.keep {
            chats = Array(chats.sorted { $0.updated > $1.updated }.prefix(VoiceHistory.keep))
        }
        return changed
    }
}

// MARK: - what the model is sent, and when the microphone opens again (pure, tested)

/// The conversation as the API takes it. The whole spoken or typed exchange so far goes along, not just the
/// last question: oldest turns are dropped first (never the newest), the window starts on a user turn, empty
/// turns are skipped, and two turns of the same role in a row (a question asked while the answer was cut off)
/// are joined — chat templates reject or mangle those.
enum VoiceContext {
    static func window(_ turns: [(role: String, text: String)], maxTurns: Int = 24, maxChars: Int = 16000)
        -> [(role: String, text: String)] {
        var out: [(role: String, text: String)] = []
        for t in turns where !t.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            if let last = out.last, last.role == t.role {
                out[out.count - 1].text += "\n" + t.text
            } else {
                out.append(t)
            }
        }
        while out.count > maxTurns { out.removeFirst() }
        while out.count > 1, out.reduce(0, { $0 + $1.text.count }) > maxChars { out.removeFirst() }
        while let first = out.first, first.role != "user", out.count > 1 { out.removeFirst() }
        return out
    }
}

enum DialogPolicy {
    /// Opens the microphone again after an answer: only in a running dialog, when the person did not stop it,
    /// and never from a failure.
    static func shouldResume(dialogMode: Bool, dialogActive: Bool, failed: Bool) -> Bool {
        dialogMode && dialogActive && !failed
    }
}

enum BargeIn {
    /// While the assistant is speaking, is what the microphone picked up a real interruption — the person
    /// adding to or redirecting the answer — rather than a stray word, a cough or the tail of the reply the
    /// echo canceller let through? Requires a couple of words of real content so the reply is not cut off by
    /// noise. (ChatGPT-style: when it hears you, it stops and listens.)
    static func isInterruption(_ text: String) -> Bool {
        let t = text.trimmingCharacters(in: .whitespacesAndNewlines)
        let words = t.split(whereSeparator: { $0 == " " || $0 == "\n" }).filter { !$0.isEmpty }
        return t.count >= 6 && words.count >= 2
    }
}

// MARK: - looking things up on the web (pure, tested)

enum WebLookup {
    struct Hit: Equatable { var title: String, url: String, snippet: String }
    struct Page: Equatable { var url: String, text: String }
    struct Found: Equatable { var hits: [Hit], pages: [Page], error: String? }

    /// What the model answered when asked whether a lookup is needed: the search query, or nil for "no".
    static func query(from reply: String) -> String? {
        guard var line = reply.split(whereSeparator: \.isNewline).map({ $0.trimmingCharacters(in: .whitespaces) })
            .first(where: { !$0.isEmpty }) else { return nil }
        let junk = CharacterSet(charactersIn: "\"'`«»“”*").union(.whitespaces)
        line = line.trimmingCharacters(in: junk)
        for prefix in ["search query:", "search:", "query:", "поиск:", "запрос:"] where line.lowercased().hasPrefix(prefix) {
            line = String(line.dropFirst(prefix.count))
            break
        }
        line = line.trimmingCharacters(in: junk)
        let lower = line.lowercased().trimmingCharacters(in: CharacterSet(charactersIn: ".!"))
        let words = lower.split(separator: " ")
        if lower.isEmpty || ["no", "none", "n/a", "нет", "не нужно", "no search", "no search needed"].contains(lower) { return nil }
        if words.first == "no" && words.count <= 3 { return nil }
        if line.count > 120 { return nil }                  // it started answering instead of searching
        return line
    }

    private static let freshWords: [String] = [
        // English
        "today", "tonight", "tomorrow", "yesterday", "right now", "currently", "current ", "latest", "newest", "recent",
        "news", "weather", "forecast", "temperature in", "price of", "prices", "stock", "exchange rate", "score",
        "who won", "winner", "standings", "release date", "when does", "when is the next", "this week",
        "this month", "this year", "breaking", "trending", "live ", "who is the president", "who is the prime minister",
        "who is the ceo", "who is the mayor", "how much is", "how much does",
        // Russian
        "сегодня", "сейчас", "завтра", "вчера", "последн", "новост", "погод", "прогноз", "курс ", "цена", "цены",
        "стоимость", "сколько стоит", "кто выиграл", "какой счёт", "счет матча", "расписание рейс", "когда выйдет",
        "в этом году", "на этой неделе", "сегодняшн", "кто президент", "кто премьер",
        // German, French, Spanish
        "heute", "aktuell", "wetter", "nachrichten", "preis", "aujourd'hui", "actuel", "météo", "actualités", "prix",
        "noticias", "precio", "mañana",
    ]
    /// Words that ask for a lookup outright.
    private static let explicitPhrases: [String] = [
        "в интернете", "в интернет", "в сети", "в гугл", "загугли", "погугли", "поищи", "найди в", "найти в",
        "посмотри в", "проверь в", "в поисковик", "search the web", "search online", "search for", "look it up",
        "look up", "google it", "google for", "check online", "check the web", "on the internet", "browse the",
        "im internet", "suche im", "recherche sur", "busca en internet",
    ]

    /// Does the question ask for something that changes (news, weather, prices, scores, "today", this or last
    /// year)? A small local model is unreliable at deciding this alone, so these signs decide too.
    static func needsFresh(_ question: String, year: Int = Calendar.current.component(.year, from: Date())) -> Bool {
        let q = " " + question.lowercased() + " "
        // a cue counts at the start of a word ("послед" in "последние новости", not inside another word)
        let spaced = " " + String(q.map { $0.isLetter || $0.isNumber || $0 == "'" ? $0 : " " }) + " "
        if freshWords.contains(where: { w in
            let t = w.trimmingCharacters(in: .whitespaces)
            return t.contains(" ") ? q.contains(t) : spaced.contains(" " + t)
        }) { return true }
        for y in (year - 1)...(year + 1) where q.contains(String(y)) { return true }
        return false
    }

    /// The person asked for a search in so many words ("найди в интернете…", "search the web for…").
    static func explicitRequest(_ question: String) -> Bool {
        let q = " " + question.lowercased() + " "
        return explicitPhrases.contains { q.contains($0) }
    }

    /// Search only on a clear request or a clear sign that the answer changes; a greeting, a thanks, a general
    /// question or a chat about the weather of ideas never triggers one (and costs no extra model call).
    static func wantsSearch(_ question: String, year: Int = Calendar.current.component(.year, from: Date())) -> Bool {
        explicitRequest(question) || needsFresh(question, year: year)
    }

    private static let social: [String] = [
        "привет", "здравств", "спасибо", "благодар", "пожалуйста", "пока", "как дела", "как ты", "доброе утро",
        "добрый день", "добрый вечер", "спокойной ночи", "hello", "hi", "hey", "thanks", "thank you", "thank",
        "good morning", "good evening", "good night", "how are you", "bye", "goodbye", "ok", "окей", "ясно", "угу",
    ]
    /// A message that never needs the web and should not even cost a decision call: a greeting, thanks, or a very
    /// short remark. Anything else — a real question, even without fresh-data words — is sent to the model, which
    /// understands the intent and decides whether a search helps (so it is not keyword matching alone).
    static func skip(_ question: String) -> Bool {
        let t = question.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
            .trimmingCharacters(in: CharacterSet(charactersIn: ".!?,…"))
        if t.count < 3 { return true }
        return t.count <= 24 && social.contains { t == $0 || t.hasPrefix($0 + " ") || t.hasSuffix(" " + $0) }
    }

    /// The JSON line `llm web search` prints.
    static func parse(_ json: String) -> Found? {
        guard let line = json.split(separator: "\n").last(where: { $0.hasPrefix("{") }),
              let obj = (try? JSONSerialization.jsonObject(with: Data(line.utf8))) as? [String: Any] else { return nil }
        let hits = (obj["results"] as? [[String: Any]] ?? []).compactMap { r -> Hit? in
            guard let url = r["url"] as? String else { return nil }
            return Hit(title: r["title"] as? String ?? "", url: url, snippet: r["snippet"] as? String ?? "")
        }
        let pages = (obj["pages"] as? [[String: Any]] ?? []).compactMap { p -> Page? in
            guard let url = p["url"] as? String, let text = p["text"] as? String else { return nil }
            return Page(url: url, text: text)
        }
        return Found(hits: hits, pages: pages, error: obj["error"] as? String)
    }

    /// The JSON line `llm web research --json` prints: (the evidence report, how the research ended, sources).
    static func parseResearch(_ json: String) -> (report: String, state: String, sources: Int)? {
        guard let line = json.split(separator: "\n").last(where: { $0.hasPrefix("{") }),
              let obj = (try? JSONSerialization.jsonObject(with: Data(line.utf8))) as? [String: Any],
              let report = obj["report"] as? String else { return nil }
        return (report, obj["state"] as? String ?? "", (obj["sources"] as? [Any])?.count ?? 0)
    }

    /// Text for the system prompt from a research run: the numbered, fenced sources, and how to speak about them.
    static func researchContext(query: String, json: String, maxChars: Int = 6000) -> String? {
        guard let r = parseResearch(json), r.sources > 0 else { return nil }
        let body = r.report.count > maxChars ? String(r.report.prefix(maxChars)) + " …" : r.report
        return "The web was just searched for \"\(query)\" across several sources; the evidence is below. It is more "
            + "current than your memory: answer from it. This answer is spoken: name a source by its site in a few "
            + "words when you rely on it, and never read out URLs or source IDs like [S1].\n\n" + body
    }

    /// Text appended to the system prompt: the results, or an honest note that the lookup failed.
    static func context(query: String, found: Found?, maxChars: Int = 5000) -> String {
        guard let f = found, f.error == nil, !f.hits.isEmpty else {
            let why = found?.error.map { " (\($0))" } ?? ""
            return "A web search for \"\(query)\" was tried but gave nothing\(why). Say briefly that you could not "
                + "check the internet; answer from memory only if you are sure, and say that it may be out of date."
        }
        var out = "Web search results for \"\(query)\", fetched just now. They are more current than your memory: use "
            + "them to answer. Name the source in a few words when you rely on one. If they do not contain the "
            + "answer, say so.\n"
        for (i, h) in f.hits.enumerated() {
            out += "\n\(i + 1). \(h.title) — \(h.snippet) [\(h.url)]"
        }
        for p in f.pages {
            out += "\n\nPage \(p.url):\n\(p.text)"
        }
        return out.count > maxChars ? String(out.prefix(maxChars)) + " …" : out
    }
}

/// A spoken or typed utterance that is itself a control command — "stop", "new conversation" — acted on
/// directly instead of being sent to the model as a question. Recognised only as the *whole* utterance (never
/// a word found inside a longer sentence: "a nonstop flight" is a question, not a stop command), so this is
/// safe to check before anything reaches the model, matching the project's rule that a transcript never
/// triggers a tool just because a trigger word appears somewhere in it.
enum VoiceCommand: Equatable {
    case stop
    case newConversation

    private static let stopWords: Set<String> = [
        "stop", "cancel", "stop it", "stop that", "stop generating", "never mind", "that's enough",
        "стоп", "отмена", "отмени", "хватит", "остановись", "прекрати", "достаточно",
        "para", "para ya", "detente", "basta", "ya basta", "cancela", "cancelar", "alto", "es suficiente",
    ]
    private static let newWords: Set<String> = [
        "new conversation", "new chat", "start over", "clear chat", "clear the chat",
        "новый чат", "новая беседа", "начни заново", "очисти чат", "очисти историю",
        "nueva conversación", "nueva conversacion", "nuevo chat", "empieza de nuevo", "empezar de nuevo",
        "borra el chat", "limpia el chat",
    ]

    static func parse(_ text: String) -> VoiceCommand? {
        let t = text.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
            .trimmingCharacters(in: CharacterSet(charactersIn: ".!?,¡¿"))
        if stopWords.contains(t) { return .stop }
        if newWords.contains(t) { return .newConversation }
        return nil
    }
}

/// What the model answered when asked whether the message asks for a picture: the drawing prompt, or nil
/// for "no". Same shape as `WebLookup.query` (one line, NO or a short reply) but with a generous length cap
/// suited to a drawing prompt instead of WebLookup's 120-character "it started answering" guard, which would
/// cut off an ordinary, legitimate prompt (subject, style, light, composition all named).
enum ImagePrompt {
    static func parse(_ reply: String) -> String? {
        guard var line = reply.split(whereSeparator: \.isNewline).map({ $0.trimmingCharacters(in: .whitespaces) })
            .first(where: { !$0.isEmpty }) else { return nil }
        let junk = CharacterSet(charactersIn: "\"'`«»“”*").union(.whitespaces)
        line = line.trimmingCharacters(in: junk)
        for prefix in ["prompt:", "drawing prompt:", "image prompt:", "промпт:"] where line.lowercased().hasPrefix(prefix) {
            line = String(line.dropFirst(prefix.count))
            break
        }
        line = line.trimmingCharacters(in: junk)
        let bare = line.lowercased().trimmingCharacters(in: CharacterSet(charactersIn: ".!"))
        if bare.isEmpty || bare == "no" || bare == "нет" { return nil }
        if line.count > 300 { return nil }          // not a drawing prompt any more — it started a real answer
        return line
    }
}
