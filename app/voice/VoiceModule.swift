// The voice module of LLMBar: a quick chat that is a voice assistant by default — press the orb, speak, hear the
// local model answer; or type and attach files. It lives in the same process as the other modules, creates its
// window only when opened, talks to the engine's OpenAI-compatible API on this Mac, and starts the model through
// the same `llm` command everything else uses.
import AppKit
import AVFoundation
import Combine
import NaturalLanguage
import Speech
import SwiftUI
import WidgetKit

// MARK: - configuration (same files and arguments as the other apps)

enum Setup {
    static var llmRoot: String { Paths.shared.root }
    static var home: String { Paths.shared.home }
    static var port: Int { Config.port }
    static var apiKey: String { Config.apiKey }
    /// The model chosen in LLMBar / `./llm use` (a folder or a .gguf file).
    static var selectedModel: String { Config.selectedModel }
    static var transparency: Double { Config.transparency }
    static var base: URL { URL(string: "http://127.0.0.1:\(port)")! }
}

// MARK: - LLMBar's look: graphite-blue glass, cyan / phosphor-mint accents, monospaced labels

/// Light or dark: LLMBar's one "theme" setting (global `lightTheme`, kept by AppTheme). `--theme` overrides it for
/// a snapshot.
func resolveTheme() {
    let a = CommandLine.arguments
    if let i = a.firstIndex(of: "--theme"), i + 1 < a.count {
        lightTheme = a[i + 1] == "light"
    } else {
        lightTheme = AppTheme.isLight
    }
}

enum VHUD {
    static var cyan: Color { lightTheme ? Color(red: 0.0, green: 0.45, blue: 0.62) : Color(red: 0.0, green: 0.90, blue: 1.0) }
    static var phosphor: Color { lightTheme ? Color(red: 0.0, green: 0.56, blue: 0.45) : Color(red: 0.30, green: 0.95, blue: 0.76) }
    static var magenta: Color { lightTheme ? Color(red: 0.82, green: 0.08, blue: 0.40) : Color(red: 1.0, green: 0.18, blue: 0.53) }
    static var yellow: Color { lightTheme ? Color(red: 0.70, green: 0.56, blue: 0.0) : Color(red: 1.0, green: 0.94, blue: 0.0) }
    static var ink: Color { lightTheme ? Color(red: 0.97, green: 0.98, blue: 0.99) : Color(red: 0.02, green: 0.04, blue: 0.06) }
    static var panel: Color { lightTheme ? Color.white : Color(red: 0.04, green: 0.07, blue: 0.11) }
    static var text: Color { lightTheme ? Color(red: 0.05, green: 0.09, blue: 0.13) : Color(red: 0.86, green: 0.95, blue: 0.98) }
    static var dim: Color { lightTheme ? Color(red: 0.36, green: 0.43, blue: 0.48) : Color(red: 0.45, green: 0.58, blue: 0.64) }
    /// Window tint over the glass, which already blurs what is behind: 0.25 (most see-through setting) … 0.60 (densest).
    /// Too low and the desktop reads through the text; too high and the window is just a dark rectangle.
    static var windowShade: Double { 0.25 + (0.85 - Setup.transparency) * (0.35 / 0.70) }
    /// Card backing, denser than the window (0.22 … 0.62).
    static var cardShade: Double { 0.22 + (0.85 - Setup.transparency) * (0.40 / 0.70) + 0.2 }
    static var blue: Color { lightTheme ? Color(red: 0.10, green: 0.30, blue: 0.85) : Color(red: 0.20, green: 0.55, blue: 1.0) }
    static func mono(_ size: CGFloat, _ weight: Font.Weight = .regular) -> Font {
        .system(size: size, weight: weight, design: .monospaced)
    }
}

// MARK: - pure helpers (kept free of UI so they stay easy to reason about)

enum Sentences {
    /// Splits `buffer` into complete sentences and the unfinished rest. A sentence ends at . ! ? … or a newline
    /// that is followed by a space / the end; digits like "3.14" do not end one.
    static func split(_ buffer: String) -> (done: [String], rest: String) {
        var done: [String] = [], current = "", chars = Array(buffer), i = 0
        while i < chars.count {
            let c = chars[i]
            current.append(c)
            let terminal = ".!?…。！？".contains(c) || c == "\n"
            if terminal {
                let next: Character? = i + 1 < chars.count ? chars[i + 1] : nil
                let digitDot = c == "." && i > 0 && chars[i - 1].isNumber && (next?.isNumber ?? false)
                if !digitDot, next == nil || next!.isWhitespace || next! == "\"" || next! == ")" {
                    let t = current.trimmingCharacters(in: .whitespacesAndNewlines)
                    if t.count > 1 { done.append(t) }
                    current = ""
                }
            }
            i += 1
        }
        return (done, current)
    }

    /// Markdown and symbols a voice should not read out.
    static func spoken(_ s: String) -> String {
        var t = s
        for junk in ["**", "__", "`", "#", "*"] { t = t.replacingOccurrences(of: junk, with: "") }
        t = t.replacingOccurrences(of: "\u{2022}", with: "")
        return t.trimmingCharacters(in: .whitespacesAndNewlines)
    }
}

/// A file picked for the next message: its text is inlined, a picture goes along as an image part.
struct VoiceAttachment: Identifiable, Equatable {
    enum Kind { case text, image }
    let id = UUID()
    let name: String
    let kind: Kind
    let payload: String                      // the file's text, or a data: URL
}

/// The model the engine serves (or will serve), and how far its loading into memory has got.
struct LoadedModel: Equatable {
    var name = ""
    var path = ""
    var bytes: Int64 = 0                      // weights on disk — what loading has to bring into RAM
    var running = false                       // the engine answers
    var asleep = false                        // it answers but the weights are unloaded (idle sleep)
}

/// An installed model the engine can run, for the favourites menu.
struct InstalledModel: Identifiable, Equatable {
    let path: String
    let name: String
    let size: Double                          // GB
    var favorite: Bool
    var id: String { path }
}

/// One line of the conversation.
struct Turn: Identifiable, Equatable {
    let id = UUID()
    let role: String                         // "user" | "assistant"
    var text: String
    var files: [String] = []                 // names, for display
    var fileText = ""                        // what the text files said, sent after the message
    var images: [String] = []                // data: URLs
    var spoken = false                       // it was asked by voice (and so answered short, aloud)
    var sources: [String] = []               // an answer's knowledge sources ("manual.pdf, p. 3"), shown above it
}

enum Files {
    static let maxText = 120_000, maxTotal = 300_000, maxImage = 5_000_000, maxImages = 4
    static let imageTypes: [String: String] = ["png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg",
                                               "gif": "image/gif", "webp": "image/webp"]

    /// (attachments, problems): what could be taken from `urls`, and one sentence per file that could not.
    static func read(_ urls: [URL], already: [VoiceAttachment]) -> ([VoiceAttachment], [String]) {
        var out: [VoiceAttachment] = [], problems: [String] = []
        var total = already.filter { $0.kind == .text }.reduce(0) { $0 + $1.payload.utf8.count }
        var images = already.filter { $0.kind == .image }.count
        for url in urls {
            let name = url.lastPathComponent
            guard let data = try? Data(contentsOf: url) else { problems.append("\(name): cannot be read"); continue }
            if let mime = imageTypes[url.pathExtension.lowercased()] {
                if data.count > maxImage { problems.append("\(name): larger than \(maxImage / 1_000_000) MB"); continue }
                if images >= maxImages { problems.append("\(name): at most \(maxImages) pictures"); continue }
                images += 1
                out.append(VoiceAttachment(name: name, kind: .image, payload: "data:\(mime);base64,\(data.base64EncodedString())"))
                continue
            }
            if data.prefix(8192).contains(0) { problems.append("\(name): not a text file"); continue }
            if data.count > maxText { problems.append("\(name): larger than \(maxText / 1000) KB"); continue }
            if total + data.count > maxTotal { problems.append("\(name): the files together would exceed \(maxTotal / 1000) KB"); continue }
            total += data.count
            out.append(VoiceAttachment(name: name, kind: .text, payload: String(decoding: data, as: UTF8.self)))
        }
        return (out, problems)
    }

    /// The text files, as one block that follows the message.
    static func block(_ files: [VoiceAttachment]) -> String {
        files.filter { $0.kind == .text }
            .map { "\n\nFile \($0.name):\n```\n\($0.payload)\n```" }.joined()
    }
}

enum VoiceState: Equatable {
    case idle, starting, listening, thinking, speaking
    case failed(String)
}

// MARK: - the conversation

@MainActor
final class Voice: NSObject, ObservableObject, AVSpeechSynthesizerDelegate {
    @Published var state: VoiceState = .idle
    @Published var level: Double = 0          // 0…1, what the orb moves with
    @Published var heard = ""                 // what is being recognised right now
    @Published var modelLoading = false       // the engine is being started (listening goes on meanwhile)
    @Published var model = LoadedModel()
    @Published var installed: [InstalledModel] = []   // for the star and the switch menu
    @Published var loadFraction: Double?      // 0…1 while the weights are being read into memory
    @Published var loadDetail = ""
    @Published var themeEpoch = 0              // bumped when the app theme changes, so the views re-read the palette
    @Published var history = VoiceHistory()    // saved conversations (the clock button)
    @Published var currentChat = UUID()        // the conversation on screen; saved once it has a message
    private let historyFile = FileManager.default.homeDirectoryForCurrentUser
        .appendingPathComponent("Library/Application Support/LLMBar/voice-chats.json")
    @Published var turns: [Turn] = []
    @Published var draft = ""
    @Published var attachments: [VoiceAttachment] = []
    @Published var attachNote: String?
    @Published var autoListen: Bool {
        didSet { UserDefaults.standard.set(autoListen, forKey: "autoListen") }
    }
    @Published var keepOnTop: Bool {
        didSet { UserDefaults.standard.set(keepOnTop, forKey: "keepOnTop") }
    }
    @Published var speakReplies: Bool {
        didSet { UserDefaults.standard.set(speakReplies, forKey: "speakReplies") }
    }
    /// Off by default: the system recogniser runs live. On: the utterance is also recorded and, when it ends,
    /// transcribed with Whisper (MLX) via `./llm transcribe` — more accurate, a little slower, and it falls back
    /// to the system text if Whisper is not installed or returns nothing. Needs `./llm setup --audio`.
    @Published var whisperASR: Bool {
        didSet { UserDefaults.standard.set(whisperASR, forKey: "whisperASR") }
    }
    /// Dialog mode: after each answer the microphone opens again by itself, so a conversation needs no
    /// button presses. It ends on a long silence, a click on the sphere while nothing is said, or a typed message.
    @Published var dialogMode: Bool {
        didSet { UserDefaults.standard.set(dialogMode, forKey: "dialogMode") }
    }
    @Published private(set) var dialogActive = false      // a spoken exchange is in progress and may continue
    /// Web lookups: when a question needs fresh facts the model asks for a search (only the query leaves this Mac,
    /// to DuckDuckGo) and answers from the results.
    @Published var webMode: Bool {
        didSet { UserDefaults.standard.set(webMode, forKey: "webMode") }
    }
    @Published private(set) var webNote: String?           // the query being looked up, while it is
    /// Knowledge: the libraries this quick chat searches before answering (none ticked: off, nothing runs).
    @Published var knowledge: KnowledgeChoice {
        didSet { UserDefaults.standard.set(knowledge.libraries, forKey: "quickChatKnowledge") }
    }
    /// Pictures: when the question asks for one and the engine has image generation ready (/health "images"),
    /// the model's own prompt is drawn with the same route chat and the editor use — no separate switch, since
    /// unlike web search there is nothing to leave on by mistake: it only ever runs when actually installed.
    @Published private(set) var imageNote: String?         // the drawing prompt being rendered, while it is
    @Published var localeID: String {
        didSet { UserDefaults.standard.set(localeID, forKey: "voiceLocale") }
    }

    private var engine: AVAudioEngine?
    private var recordURL: URL?                 // the utterance recorded for Whisper (when whisperASR is on)
    private var request: SFSpeechAudioBufferRecognitionRequest?
    private var task: SFSpeechRecognitionTask?
    private var lastChange = Date()
    private var silenceTimer: Timer?
    private var ask: Task<Void, Never>?
    private let synth = AVSpeechSynthesizer()
    private let neural = NeuralVoice()          // the optional neural voice (LLMBar settings); system voice otherwise
    private var replyNeural: Bool?              // one voice for a whole reply, decided by its first sentence
    private var pendingUtterances = 0
    private var streamDone = true
    private var modelTask: Task<Bool, Never>?
    private var speakCurrent = false           // the answer being streamed is read aloud
    private var levelTarget: Double = 0

    override init() {
        speakReplies = UserDefaults.standard.object(forKey: "speakReplies") as? Bool ?? true
        whisperASR = UserDefaults.standard.object(forKey: "whisperASR") as? Bool ?? false
        autoListen = UserDefaults.standard.object(forKey: "autoListen") as? Bool ?? true
        dialogMode = UserDefaults.standard.object(forKey: "dialogMode") as? Bool ?? true
        webMode = UserDefaults.standard.object(forKey: "webMode") as? Bool ?? true
        knowledge = KnowledgeChoice(libraries: UserDefaults.standard.array(forKey: "quickChatKnowledge") as? [Int] ?? [])
        let hf = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/LLMBar/voice-chats.json")
        var loaded = VoiceHistory.load(from: hf)
        if loaded.syncShared(mirrorMissing: true) { loaded.save(to: hf) }
        history = loaded
        keepOnTop = UserDefaults.standard.object(forKey: "keepOnTop") as? Bool ?? false
        localeID = UserDefaults.standard.string(forKey: "voiceLocale") ?? ""
        super.init()
        synth.delegate = self
        neural.onFinished = { [weak self] in self?.utteranceDone() }
        neural.onFallback = { [weak self] text in self?.speakSystem(text) }
        neural.onLevel = { [weak self] level in self?.levelTarget = level }
        Timer.scheduledTimer(withTimeInterval: 1.0 / 30, repeats: true) { [weak self] _ in
            MainActor.assumeIsolated { self?.tick() }
        }
    }

    /// The recognition-language choice that means "whatever I speak": Whisper detects the language of each
    /// utterance (Russian, Spanish, English… in one conversation) — the system recogniser hears one language only.
    static let anyLanguage = "auto"

    /// Whisper writes the text when it is switched on, or when "any language" is chosen.
    private var transcribeWithWhisper: Bool { whisperASR || localeID == Voice.anyLanguage }

    private var recognizerLocale: Locale {
        // "any language": the system recogniser only marks where the utterance ends; Whisper writes the words
        Locale(identifier: localeID.isEmpty || localeID == Voice.anyLanguage ? (Locale.preferredLanguages.first ?? "en-US") : localeID)
    }

    /// Eases `level` toward its target so the orb never jumps.
    private func tick() {
        level += (levelTarget - level) * (levelTarget > level ? 0.22 : 0.12)
        if state == .speaking || state == .thinking || state == .idle { levelTarget *= 0.9 }
    }

    // ---- the button

    func toggle() {
        switch state {
        case .listening: finishListening()
        case .speaking, .thinking:
            ask?.cancel(); silence()
            begin()
        case .starting: break
        default: begin()
        }
    }

    /// There is a reply on the way or being read aloud, so the send button is a stop button.
    var replyRunning: Bool {
        state == .speaking || state == .thinking || state == .starting
    }

    /// Stops the reply — the request and the reading of it — and stays silent. Unlike `toggle()` this does not
    /// open the microphone: it is the button next to the field, pressed to cut a long answer short.
    func stopReply() {
        dialogActive = false                       // do not start listening again when the reading breaks off
        ask?.cancel()
        silence()
        stopCapture()                              // a barge-in listener may be open over the reply
        state = .idle
        levelTarget = 0
    }

    /// Listening starts at once — the microphone and the recogniser do not need the model — while the model is
    /// brought up beside it; the question waits for the model only when it has been asked.
    func begin() {
        silence()                                                  // pressing to speak always silences the reply
        neural.start(root: Setup.llmRoot)                          // the neural voice loads while the person talks
        heard = ""
        Task { await startListening() }
        Task { await refreshModel() }                              // the model's name is on screen at once
        Task { await refreshInstalled() }
        Task { _ = await ensureModel() }
    }

    /// Starts an empty conversation; the one that was on screen stays in the history.
    func newConversation() {
        stopEverything()
        saveCurrent()
        currentChat = UUID()
        turns = []; heard = ""; draft = ""; attachments = []; attachNote = nil
        state = .idle
    }

    private func stored() -> [StoredTurn] {
        turns.filter { !$0.text.isEmpty }.map {
            StoredTurn(role: $0.role, text: $0.text, files: $0.files, fileText: $0.fileText, spoken: $0.spoken)
        }
    }

    /// Writes the conversation on screen into the history file (called whenever it changes).
    func saveCurrent() {
        history.upsert(id: currentChat, turns: stored())
        history.save(to: historyFile)
        if let c = history.chat(currentChat) { VoiceHistory.mirror(c) }
    }

    /// Pulls any chats created or continued in CLI / Editor into Voice's list.
    func refreshSharedHistory() {
        if history.syncShared() { history.save(to: historyFile) }
    }

    /// Opens a saved conversation in place of the one on screen.
    func open(_ id: UUID) {
        refreshSharedHistory()
        guard let c = history.chat(id) else { return }
        stopEverything()
        saveCurrent()
        currentChat = id
        turns = c.turns.map { Turn(role: $0.role, text: $0.text, files: $0.files, fileText: $0.fileText, images: [], spoken: $0.spoken) }
        heard = ""; draft = ""; attachments = []; attachNote = nil
        state = .idle
    }

    func rename(_ id: UUID, to title: String) {
        history.rename(id, to: title)
        history.save(to: historyFile)
        if let c = history.chat(id) { VoiceHistory.mirror(c) }
    }

    func delete(_ id: UUID) {
        if let c = history.chat(id) { VoiceHistory.removeShared(c) }
        history.delete(id)
        history.save(to: historyFile)
        if id == currentChat {                          // the open one: an empty conversation takes its place
            stopEverything()
            currentChat = UUID()
            turns = []; heard = ""; state = .idle
        }
    }

    func pick(_ urls: [URL]) {
        let (got, problems) = Files.read(urls, already: attachments)
        attachments += got
        attachNote = problems.isEmpty ? nil : problems.joined(separator: " · ")
    }

    func remove(_ a: VoiceAttachment) { attachments.removeAll { $0 == a } }

    /// A typed message (with its files): the same conversation, answered in full and not read aloud.
    func send() {
        let text = draft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty || !attachments.isEmpty else { return }
        if state == .thinking || state == .starting { return }
        stopEverything()
        var t = Turn(role: "user", text: text.isEmpty ? "(see the attached files)" : text)
        t.files = attachments.map(\.name)
        t.fileText = Files.block(attachments)
        t.images = attachments.filter { $0.kind == .image }.map(\.payload)
        turns.append(t)
        saveCurrent()
        draft = ""; attachments = []; attachNote = nil; heard = ""
        state = .thinking
        ask = Task {
            guard await ensureModel() else { return }
            await respond(spoken: false)
        }
    }

    /// Turns the model on, or off when it is running — what the widget's button asks for. No window involved.
    func toggleModelInBackground() async {
        await refreshModel()
        let on = model.running
        modelLoading = !on
        let watcher = on ? nil : Task { await watchLoading() }
        let root = Setup.llmRoot, args = [on ? "stop" : "start"]
        await Task.detached {
            let p = Process()
            p.executableURL = URL(fileURLWithPath: root + "/llm")
            p.arguments = args
            p.currentDirectoryURL = URL(fileURLWithPath: root)
            p.standardInput = FileHandle.nullDevice
            p.standardOutput = FileHandle.nullDevice
            p.standardError = FileHandle.nullDevice
            try? p.run()
            p.waitUntilExit()
        }.value
        modelLoading = false
        watcher?.cancel()
        await refreshModel()
        WidgetCenter.shared.reloadAllTimelines()
    }

    func stopEverything() {
        dialogActive = false
        silenceTimer?.invalidate()
        ask?.cancel()
        silence()
        neural.shutdown()                          // the neural voice's model leaves memory with the window
        stopCapture()
    }

    /// Stop reading the reply, whichever voice reads it.
    private func silence() {
        synth.stopSpeaking(at: .immediate)
        neural.stop()
        pendingUtterances = 0
        replyNeural = nil
    }

    // ---- the model

    private func health() async -> [String: Any]? {
        var r = URLRequest(url: Setup.base.appendingPathComponent("health"))
        r.timeoutInterval = 1.5
        if !Setup.apiKey.isEmpty { r.setValue("Bearer " + Setup.apiKey, forHTTPHeaderField: "Authorization") }
        guard let (data, resp) = try? await URLSession.shared.data(for: r),
              (resp as? HTTPURLResponse)?.statusCode == 200 else { return nil }
        return (try? JSONSerialization.jsonObject(with: data)) as? [String: Any]
    }

    private func engineAnswers() async -> Bool { await health() != nil }

    /// Weights on disk: the files that have to be read into memory to run the model.
    nonisolated private static func weightBytes(_ path: String) -> Int64 {
        let fm = FileManager.default
        var isDir: ObjCBool = false
        guard fm.fileExists(atPath: path, isDirectory: &isDir) else { return 0 }
        if !isDir.boolValue { return (try? fm.attributesOfItem(atPath: path)[.size] as? Int64) ?? 0 }
        var total: Int64 = 0
        if let e = fm.enumerator(atPath: path) {
            for case let f as String in e where ["safetensors", "gguf", "bin", "npz"].contains((f as NSString).pathExtension) {
                total += (try? fm.attributesOfItem(atPath: path + "/" + f)[.size] as? Int64) ?? 0
            }
        }
        return total
    }

    /// Resident memory of the engine process, in bytes (0 when there is none).
    nonisolated private static func engineResident(home: String) -> Int64 {
        // the file holds the pid and, on a second line, what was started ("engine.server"): the first word is the pid
        guard let text = try? String(contentsOfFile: home + "/.llm/engine.pid", encoding: .utf8),
              let first = text.split(whereSeparator: \.isWhitespace).first, let pid = Int(first) else { return 0 }
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/bin/ps")
        p.arguments = ["-o", "rss=", "-p", String(pid)]
        let pipe = Pipe()
        p.standardOutput = pipe
        p.standardError = FileHandle.nullDevice
        do { try p.run() } catch { return 0 }
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        p.waitUntilExit()
        let kb = Int64(String(decoding: data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)) ?? 0
        return kb * 1024
    }

    /// Which model is selected / loaded, from the engine when it answers and from the config when it does not.
    func refreshModel() async {
        var info = LoadedModel()
        let h = await health()
        info.running = h != nil
        info.asleep = (h?["state"] as? String) == "sleeping"
        info.path = (h?["model_path"] as? String) ?? Setup.selectedModel
        info.name = (h?["model"] as? String) ?? ((info.path as NSString).lastPathComponent)
        let path = info.path
        info.bytes = path.isEmpty ? 0 : await Task.detached { Voice.weightBytes(path) }.value
        if info.name != model.name { WidgetCenter.shared.reloadAllTimelines() }      // the desktop widget names the model
        model = info
    }

    /// `llm <args>`, output returned; never on the main thread.
    nonisolated private static func runLLM(_ args: [String], root: String) -> String {
        let p = Process()
        p.executableURL = URL(fileURLWithPath: root + "/llm")
        p.arguments = args
        p.currentDirectoryURL = URL(fileURLWithPath: root)
        p.standardInput = FileHandle.nullDevice
        let pipe = Pipe()
        p.standardOutput = pipe
        p.standardError = FileHandle.nullDevice
        do { try p.run() } catch { return "" }
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        p.waitUntilExit()
        return String(decoding: data, as: UTF8.self)
    }

    func refreshInstalled() async {
        let root = Setup.llmRoot
        let out = await Task.detached { Voice.runLLM(["models", "--json"], root: root) }.value
        guard let line = out.split(separator: "\n").last(where: { $0.hasPrefix("[") }),
              let arr = (try? JSONSerialization.jsonObject(with: Data(line.utf8))) as? [[String: Any]] else { return }
        installed = arr.compactMap { m in
            guard (m["supported"] as? Bool) != false, let path = m["path"] as? String else { return nil }
            return InstalledModel(path: path, name: m["name"] as? String ?? (path as NSString).lastPathComponent,
                                  size: m["size"] as? Double ?? 0, favorite: m["favorite"] as? Bool ?? false)
        }
    }

    func setFavorite(_ m: InstalledModel, _ on: Bool) {
        if let i = installed.firstIndex(where: { $0.path == m.path }) { installed[i].favorite = on }
        let root = Setup.llmRoot
        Task {
            _ = await Task.detached { Voice.runLLM(["fav", m.path, on ? "--on" : "--off"], root: root) }.value
            await refreshInstalled()
            WidgetCenter.shared.reloadAllTimelines()
        }
    }

    /// Selects another model (`llm use`, which restarts a running engine) and waits until it answers.
    func switchTo(_ m: InstalledModel) {
        guard !modelLoading else { return }
        let root = Setup.llmRoot
        Task {
            modelLoading = true
            model = LoadedModel(name: m.name, path: m.path, bytes: model.bytes, running: false, asleep: false)
            let watcher = Task { await watchLoading() }
            _ = await Task.detached { Voice.runLLM(["use", m.path], root: root) }.value
            for _ in 0..<60 {
                if await engineAnswers() { break }
                try? await Task.sleep(nanoseconds: 1_000_000_000)
            }
            modelLoading = false
            watcher.cancel()
            await refreshModel()
            WidgetCenter.shared.reloadAllTimelines()
        }
    }

    /// While the model is read into memory: how many bytes of it the engine process holds so far.
    private func watchLoading() async {
        let home = Setup.home
        while modelLoading, !Task.isCancelled {
            let rss = await Task.detached { Voice.engineResident(home: home) }.value
            if model.bytes > 0 {
                loadFraction = min(0.98, Double(rss) / (Double(model.bytes) * 1.05))
                loadDetail = String(format: "%.1f / %.1f GB", Double(rss) / 1e9, Double(model.bytes) / 1e9)
            } else {
                loadFraction = nil
                loadDetail = rss > 0 ? String(format: "%.1f GB", Double(rss) / 1e9) : ""
            }
            try? await Task.sleep(nanoseconds: 400_000_000)
        }
        loadFraction = nil
        loadDetail = ""
    }

    /// Starts the model with the `llm` command when nothing answers (it picks the selected model, or the first
    /// one that fits), then waits for it.
    func ensureModel() async -> Bool {
        if let running = modelTask { return await running.value }      // one start at a time, however many ask
        let t = Task { await self.loadModel() }
        modelTask = t
        let ok = await t.value
        modelTask = nil
        return ok
    }

    private func loadModel() async -> Bool {
        await refreshModel()
        if model.running, !model.asleep { return true }
        modelLoading = true
        let watcher = Task { await watchLoading() }
        defer { modelLoading = false; watcher.cancel(); Task { await self.refreshModel() } }
        if model.running {                                          // asleep: the next request wakes it — make that one now
            var r = URLRequest(url: Setup.base.appendingPathComponent("v1/chat/completions"))
            r.httpMethod = "POST"
            r.setValue("application/json", forHTTPHeaderField: "Content-Type")
            if !Setup.apiKey.isEmpty { r.setValue("Bearer " + Setup.apiKey, forHTTPHeaderField: "Authorization") }
            r.setValue("background", forHTTPHeaderField: "X-Priority")    // a warm-up: never ahead of a person
            r.httpBody = try? JSONSerialization.data(withJSONObject: [
                "model": "local", "max_tokens": 1, "temperature": 0,
                "messages": [["role": "user", "content": "."]]] as [String: Any])
            r.timeoutInterval = 600
            _ = try? await URLSession.shared.data(for: r)
            return true
        }
        let root = Setup.llmRoot
        await Task.detached {
            let p = Process()
            p.executableURL = URL(fileURLWithPath: root + "/llm")
            p.arguments = ["start"]
            p.currentDirectoryURL = URL(fileURLWithPath: root)
            p.standardInput = FileHandle.nullDevice
            p.standardOutput = FileHandle.nullDevice
            p.standardError = FileHandle.nullDevice
            try? p.run()
            p.waitUntilExit()
        }.value
        for _ in 0..<8 {
            if await engineAnswers() { return true }
            try? await Task.sleep(nanoseconds: 1_000_000_000)
        }
        stopCapture()
        state = .failed("The model did not start. Open LLMBar and press Start, then try again.")
        return false
    }

    // ---- listening

    private func startListening(bargeIn: Bool = false) async {
        stopCapture()                               // never two capture sessions at once
        vtrace("startListening bargeIn=\(bargeIn) state=\(state)")
        let speechOK: Bool = await withCheckedContinuation { c in
            SFSpeechRecognizer.requestAuthorization { c.resume(returning: $0 == .authorized) }
        }
        guard speechOK else { state = .failed("Speech recognition is not allowed (System Settings → Privacy & Security)"); return }
        let micOK: Bool = await withCheckedContinuation { c in
            AVCaptureDevice.requestAccess(for: .audio) { c.resume(returning: $0) }
        }
        guard micOK else { state = .failed("Microphone access is not allowed (System Settings → Privacy & Security)"); return }
        guard let rec = SFSpeechRecognizer(locale: recognizerLocale), rec.isAvailable else {
            state = .failed("Speech recognition is not available for \(recognizerLocale.identifier)"); return
        }
        let req = SFSpeechAudioBufferRecognitionRequest()
        req.shouldReportPartialResults = true
        if rec.supportsOnDeviceRecognition { req.requiresOnDeviceRecognition = true }
        let engine = AVAudioEngine()
        let input = engine.inputNode
        if bargeIn {
            // Echo cancellation, meant to stop the microphone hearing the reply. Note it can only subtract
            // audio played through *this* engine, and the reply is spoken by AVSpeechSynthesizer on its own
            // path — so the trace records whether it even turned on, and what the mic then heard.
            do { try input.setVoiceProcessingEnabled(true); vtrace("voice processing on") }
            catch { vtrace("voice processing FAILED: \(error.localizedDescription)") }
        }
        let format = input.outputFormat(forBus: 0)
        var recordFile: AVAudioFile? = nil          // captured strongly by the tap; flushed when the tap is removed
        recordURL = nil
        if transcribeWithWhisper, !bargeIn {
            let url = FileManager.default.temporaryDirectory.appendingPathComponent("llmbar-utterance.wav")
            try? FileManager.default.removeItem(at: url)
            recordFile = try? AVAudioFile(forWriting: url, settings: format.settings)
            if recordFile != nil { recordURL = url }
        }
        input.installTap(onBus: 0, bufferSize: 1024, format: format) { [weak self] buf, _ in
            req.append(buf)
            try? recordFile?.write(from: buf)
            guard let ch = buf.floatChannelData?[0] else { return }
            let n = Int(buf.frameLength)
            var sum: Float = 0
            for i in 0..<n { sum += ch[i] * ch[i] }
            let rms = Double((sum / Float(max(n, 1))).squareRoot())
            let v = min(1.0, rms * 9)                                   // speech is ~0.02–0.1 RMS
            DispatchQueue.main.async { MainActor.assumeIsolated { self?.levelTarget = v } }
        }
        do { try engine.start() } catch {
            vtrace("engine start FAILED: \(error.localizedDescription)")
            state = .failed("Cannot use the microphone: \(error.localizedDescription)"); return
        }
        vtrace("listening, tap installed (bargeIn=\(bargeIn))")
        self.engine = engine
        request = req
        if !bargeIn { state = .listening }           // a barge-in listener stays quiet while the state is .speaking
        lastChange = Date()
        task = rec.recognitionTask(with: req) { [weak self] result, error in
            DispatchQueue.main.async {
                MainActor.assumeIsolated {
                    guard let self else { return }
                    if bargeIn {                       // only there to catch the person breaking in over the reply
                        if let e = error { self.vtrace("bargeIn recognizer error: \(e.localizedDescription)") }
                        guard self.state == .speaking, let r = result else {
                            self.vtrace("bargeIn ignored: state=\(self.state) result=\(result != nil)")
                            return
                        }
                        let heard = r.bestTranscription.formattedString
                        let hit = BargeIn.isInterruption(heard)
                        self.vtrace("bargeIn heard \(heard.debugDescription) interruption=\(hit)")
                        if hit { self.onBargeIn() }
                        return
                    }
                    guard self.state == .listening else { return }
                    if let r = result {
                        let text = r.bestTranscription.formattedString
                        if text != self.heard { self.heard = text; self.lastChange = Date() }
                        if r.isFinal { self.finishListening() }
                    } else if error != nil { self.finishListening() }
                }
            }
        }
        silenceTimer?.invalidate()
        if !bargeIn {
            silenceTimer = Timer.scheduledTimer(withTimeInterval: 0.25, repeats: true) { [weak self] _ in
                MainActor.assumeIsolated {
                    guard let self, self.state == .listening else { return }
                    let quiet = Date().timeIntervalSince(self.lastChange)
                    if !self.heard.isEmpty, quiet > 1.4 { self.finishListening() }
                    else if self.heard.isEmpty, quiet > 25 { self.stopCapture(); self.dialogActive = false; self.state = .idle }
                }
            }
        }
    }

    /// The person started talking while the reply was being read: stop reading and open a fresh listen for the
    /// whole new utterance, which is then sent as the next turn (so the answer is supplemented, ChatGPT-style).
    private func onBargeIn() {
        vtrace("onBargeIn — cutting the reply off")
        silence()
        heard = ""
        Task { await startListening() }
    }

    /// A line in the barge-in trace, written only when it has been switched on:
    ///
    ///     defaults write local.llm-engine.llmbar voiceTrace -bool true
    ///
    /// It lands next to the chat history, in ~/Library/Application Support/LLMBar/voice-trace.log, so one
    /// spoken exchange can be read back afterwards. Off by default: nothing is written and no file appears.
    nonisolated func vtrace(_ line: String) {
        guard UserDefaults.standard.bool(forKey: "voiceTrace")
                || ProcessInfo.processInfo.environment["LLMBAR_VOICE_TRACE"] == "1" else { return }
        let url = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/Application Support/LLMBar/voice-trace.log")
        let stamp = ISO8601DateFormatter().string(from: Date())
        guard let data = "\(stamp)  \(line)\n".data(using: .utf8) else { return }
        if let h = try? FileHandle(forWritingTo: url) {
            defer { try? h.close() }
            _ = try? h.seekToEnd()
            try? h.write(contentsOf: data)
        } else {
            try? FileManager.default.createDirectory(at: url.deletingLastPathComponent(),
                                                     withIntermediateDirectories: true)
            try? data.write(to: url)
        }
    }

    private func stopCapture() {
        silenceTimer?.invalidate()
        engine?.stop()
        engine?.inputNode.removeTap(onBus: 0)
        request?.endAudio()
        task?.cancel()
        engine = nil; request = nil; task = nil
        levelTarget = 0
    }

    private func finishListening() {
        guard state == .listening else { return }
        let recorded = recordURL; recordURL = nil
        stopCapture()
        let appleText = heard.trimmingCharacters(in: .whitespacesAndNewlines)
        if transcribeWithWhisper, let recorded {                 // transcribe the recording; fall back to the live text
            state = .thinking
            heard = ""
            Task { await self.commitWithWhisper(recorded, fallback: appleText) }
            return
        }
        commitUtterance(appleText)
    }

    /// Run the recorded utterance through Whisper (`./llm transcribe`); use its text, or the system recogniser's
    /// if Whisper is not installed or produced nothing. Off the main thread, then back on it to send.
    private func commitWithWhisper(_ url: URL, fallback: String) async {
        let root = Setup.llmRoot
        let out = await Task.detached { Voice.runLLM(["transcribe", url.path], root: root) }.value
            .trimmingCharacters(in: .whitespacesAndNewlines)
        try? FileManager.default.removeItem(at: url)
        commitUtterance(out.isEmpty ? fallback : out)
    }

    /// Send a finished user utterance (from the system recogniser or Whisper) as the next turn — or, said
    /// outright as a whole utterance ("stop", "new conversation"), act on it directly and locally instead.
    private func commitUtterance(_ text: String) {
        guard !text.isEmpty else { dialogActive = false; state = .idle; return }   // nothing said: the dialog ends
        if let cmd = VoiceCommand.parse(text) {
            heard = ""
            switch cmd {
            case .stop:
                // shown so the spoken command itself is never silent, then acted on like the Stop button
                turns.append(Turn(role: "user", text: text, spoken: true))
                saveCurrent()
                stopReply()
            case .newConversation:
                newConversation()
            }
            return
        }
        dialogActive = true
        turns.append(Turn(role: "user", text: text, spoken: true))
        saveCurrent()
        heard = ""
        state = .thinking
        ask = Task { await respond(spoken: true) }
    }

    // ---- the answer

    private static let continuing = " This is one continuing conversation: the earlier messages are above, so "
        + "follow-up questions (\"and there?\", \"why?\", \"what about it\") refer to what was just said."
    private static let spokenPrompt = "You are a voice assistant. Answer in the language the user spoke, in one to "
        + "three short sentences, plain spoken text: no markdown, no lists, no emoji, no code blocks." + continuing
    private static let chatPrompt = "You are a helpful assistant in a small quick-chat window. Answer in the "
        + "language of the question, concisely; files the user attaches are included in their message." + continuing

    /// One turn as the API takes it: the text and any files, and pictures as image parts.
    private func apiMessage(_ t: Turn) -> [String: Any] {
        guard t.role == "user" else { return ["role": "assistant", "content": t.text] }
        let text = t.text + t.fileText
        if t.images.isEmpty { return ["role": "user", "content": text] }
        var parts: [[String: Any]] = [["type": "text", "text": text]]
        parts += t.images.map { ["type": "image_url", "image_url": ["url": $0]] }
        return ["role": "user", "content": parts]
    }

    private static var today: String {
        let f = DateFormatter()
        f.locale = Locale(identifier: "en_US_POSIX")
        f.dateFormat = "EEEE, d MMMM yyyy"
        return f.string(from: Date())
    }

    /// One short non-streamed completion (the "is a lookup needed?" decision).
    private func complete(_ messages: [[String: Any]], maxTokens: Int) async -> String? {
        let body: [String: Any] = ["model": "local", "stream": false, "max_tokens": maxTokens, "temperature": 0,
                                   "chat_template_kwargs": ["enable_thinking": false], "messages": messages]
        var req = URLRequest(url: Setup.base.appendingPathComponent("v1/chat/completions"))
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        if !Setup.apiKey.isEmpty { req.setValue("Bearer " + Setup.apiKey, forHTTPHeaderField: "Authorization") }
        req.setValue("interactive", forHTTPHeaderField: "X-Priority")   // a person is listening: first in line
        req.httpBody = try? JSONSerialization.data(withJSONObject: body)
        req.timeoutInterval = 30
        guard let (data, resp) = try? await URLSession.shared.data(for: req),
              (resp as? HTTPURLResponse)?.statusCode == 200,
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let msg = ((obj["choices"] as? [[String: Any]])?.first?["message"]) as? [String: Any] else { return nil }
        return msg["content"] as? String
    }

    /// Does this message call for the internet? A greeting or thanks is skipped outright (no cost); any real
    /// question is sent to the model, which understands the intent and answers NO (it can answer itself) or a
    /// short search query. Clear fresh/explicit wording still searches even if the model gives no query, so a
    /// lookup is never missed. Returns the search text, or nil.
    private func webQuery(_ history: [[String: Any]], question: String) async -> String? {
        guard !WebLookup.skip(question) else { return nil }
        let clearlyNeeds = WebLookup.wantsSearch(question)
        let ask = "Today is \(Voice.today). You read the user's message and reply with exactly one line: NO if it "
            + "can be answered from general knowledge, or a short web search query (at most 8 words) if it asks for "
            + "current, recent, live or very specific facts (news, weather, prices, scores, schedules, releases, who "
            + "holds an office now, anything that changes)."
        let shots: [(String, String)] = [
            ("What's the weather in Paris?", "weather Paris today"), ("What is 12 times 12?", "NO"),
            ("Who won the Champions League final?", "Champions League final winner"),
            ("Write me a poem about autumn.", "NO"), ("Курс доллара сегодня?", "курс доллара сегодня"),
            ("Why is the sky blue?", "NO"), ("Latest iPhone release date", "latest iPhone release date"),
            ("What does the word 'ephemeral' mean?", "NO"),
        ]
        var messages: [[String: Any]] = [["role": "system", "content": ask]]
        for (q, a) in shots { messages += [["role": "user", "content": q], ["role": "assistant", "content": a]] }
        messages += Array(history.suffix(4))
        // a good query when the model gives one — never one copied from the examples above
        if let reply = await complete(messages, maxTokens: 32), let q = WebLookup.query(from: reply),
           !shots.contains(where: { $0.1.caseInsensitiveCompare(q) == .orderedSame }) { return q }
        // the model gave no query (it said NO or nothing): search only when the wording already made it clear,
        // otherwise trust the model's judgement and stay offline
        return clearlyNeeds ? String(question.prefix(120)) : nil
    }

    /// Researches the question on the web (`llm web research`, quick mode: several sources at once, the best pages
    /// read, numbered evidence — Voice's own model then answers from it) and turns it into text for the system
    /// prompt; the plain `llm web search` stays as the fallback when research finds nothing.
    private func webContext(_ query: String) async -> String {
        let root = Setup.llmRoot
        let research = await Task.detached {
            Voice.runLLM(["web", "research", query, "--mode", "quick", "--evidence", "--json"], root: root)
        }.value
        if let ctx = WebLookup.researchContext(query: query, json: research) { return ctx }
        let out = await Task.detached { Voice.runLLM(["web", "search", query, "--n", "4", "--read", "2"], root: root) }.value
        return WebLookup.context(query: query, found: WebLookup.parse(out))
    }

    /// Does this message ask for a picture? Same shape as `webQuery`: NO, or a short, concrete English
    /// drawing prompt (the image model reads English only) — translated from whatever language the user
    /// spoke or typed in. A side classification request, not the engine's own tool-calling: this is the
    /// same choice `webQuery` already made, so a small or non-thinking model stays reliable here too.
    private func imageQuery(_ history: [[String: Any]], question: String) async -> String? {
        let ask = "You read the user's message and reply with exactly one line: NO if it does not ask to draw, "
            + "generate, create or make a picture or image, or a short, concrete drawing prompt in English "
            + "(subject, style, light, composition) if it does — translate the idea into English even when the "
            + "user wrote in another language."
        let shots: [(String, String)] = [
            ("Generate an image of a lighthouse at dusk", "a lighthouse at dusk, dramatic sky, cinematic lighting"),
            ("What's the weather like today?", "NO"),
            ("Нарисуй кота в открытом космосе", "a cat floating in outer space, stars, detailed, digital art"),
            ("Write me a poem about autumn.", "NO"),
        ]
        var messages: [[String: Any]] = [["role": "system", "content": ask]]
        for (q, a) in shots { messages += [["role": "user", "content": q], ["role": "assistant", "content": a]] }
        messages += Array(history.suffix(2))
        guard let reply = await complete(messages, maxTokens: 64), let line = ImagePrompt.parse(reply),
              !shots.contains(where: { $0.1.caseInsensitiveCompare(line) == .orderedSame }) else { return nil }
        return line
    }

    /// Draws the prompt with the engine's own image route (`/v1/images/generations` — it sleeps the text
    /// model first, the same request the editor's assistant and `./llm chat` send) and saves a copy beside
    /// the voice history. A `data:` URL for the turn's `images`, or nil on failure.
    private func generateImage(_ prompt: String) async -> String? {
        var req = URLRequest(url: Setup.base.appendingPathComponent("v1/images/generations"))
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        if !Setup.apiKey.isEmpty { req.setValue("Bearer " + Setup.apiKey, forHTTPHeaderField: "Authorization") }
        req.setValue("interactive", forHTTPHeaderField: "X-Priority")   // a person is listening: first in line
        req.httpBody = try? JSONSerialization.data(withJSONObject: ["prompt": prompt])
        req.timeoutInterval = 1800
        guard let (data, resp) = try? await URLSession.shared.data(for: req),
              (resp as? HTTPURLResponse)?.statusCode == 200,
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let first = (obj["data"] as? [[String: Any]])?.first,
              let b64 = first["b64_json"] as? String, Data(base64Encoded: b64) != nil else { return nil }
        if let png = Data(base64Encoded: b64) {
            let dir = FileManager.default.homeDirectoryForCurrentUser
                .appendingPathComponent("Library/Application Support/LLMBar/voice-images")
            try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            try? png.write(to: dir.appendingPathComponent("img-\(Int(Date().timeIntervalSince1970)).png"))
        }
        return "data:image/png;base64,\(b64)"
    }

    private func respond(spoken: Bool) async {
        state = .thinking
        guard await ensureModel() else { return }                       // still loading: the question waits for it
        var system = (spoken ? Voice.spokenPrompt : Voice.chatPrompt) + " Today is \(Voice.today)."
        var reply = Turn(role: "assistant", text: "", spoken: spoken)
        // the whole conversation so far (newest last), with each turn's files and pictures
        let kept = VoiceContext.window(turns.map { (role: $0.role, text: $0.text + $0.fileText) })
        let history: [[String: Any]] = kept.map { k in
            if let t = turns.last(where: { $0.role == k.role && ($0.text + $0.fileText) == k.text }) { return apiMessage(t) }
            return ["role": k.role, "content": k.text]            // joined turns: text only
        }
        let lastQuestion = turns.last(where: { $0.role == "user" })?.text ?? ""
        let imagesReady = (await health())?["images"] as? Bool ?? false
        if imagesReady, let prompt = await imageQuery(history, question: lastQuestion), !Task.isCancelled {
            imageNote = prompt
            if let url = await generateImage(prompt) {
                reply.images = [url]
                system += "\n\nAn image was just generated for the user's request and is already shown to "
                    + "them. Acknowledge it in one short sentence; never describe steps to make one yourself."
            } else {
                system += "\n\nAn image was requested but generation failed. Say so plainly, in one sentence."
            }
            imageNote = nil
        }
        if webMode, let query = await webQuery(history, question: lastQuestion), !Task.isCancelled {
            webNote = query
            system += "\n\n" + (await webContext(query))
            webNote = nil
        }
        // the ticked libraries, searched for this question (a short `llm knowledge` run; skipped when none ticked)
        if !knowledge.isOff, AppHost.enabled(.knowledge), !lastQuestion.isEmpty,
           let found = await KnowledgeStore.shared.context(lastQuestion, libraries: knowledge.libraries),
           !Task.isCancelled {
            system += "\n\n" + found.text
            reply.sources = found.sources.map(\.label)
        }
        if Task.isCancelled { return }
        turns.append(reply)
        speakCurrent = spoken
        state = .thinking
        let body: [String: Any] = [
            "model": "local", "stream": true, "max_tokens": spoken ? 400 : 1200, "temperature": 0.5,
            "chat_template_kwargs": ["enable_thinking": false],
            "messages": [["role": "system", "content": system]] + history,
        ]
        var req = URLRequest(url: Setup.base.appendingPathComponent("v1/chat/completions"))
        req.httpMethod = "POST"
        req.setValue("application/json", forHTTPHeaderField: "Content-Type")
        if !Setup.apiKey.isEmpty { req.setValue("Bearer " + Setup.apiKey, forHTTPHeaderField: "Authorization") }
        req.setValue("interactive", forHTTPHeaderField: "X-Priority")   // a person is listening: first in line
        req.httpBody = try? JSONSerialization.data(withJSONObject: body)
        req.timeoutInterval = 600
        streamDone = false
        var buffer = "", full = ""
        do {
            let (bytes, resp) = try await URLSession.shared.bytes(for: req)
            guard (resp as? HTTPURLResponse)?.statusCode == 200 else {
                state = .failed("The model answered with an error."); streamDone = true; return
            }
            for try await line in bytes.lines {
                if Task.isCancelled { break }
                guard line.hasPrefix("data:"), !line.contains("[DONE]"),
                      let data = line.dropFirst(5).trimmingCharacters(in: .whitespaces).data(using: .utf8),
                      let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                      let choice = (obj["choices"] as? [[String: Any]])?.first,
                      let piece = (choice["delta"] as? [String: Any])?["content"] as? String else { continue }
                full += piece; buffer += piece
                if let i = turns.firstIndex(where: { $0.id == reply.id }) { turns[i].text = full }
                levelTarget = 0.35
                if spoken {
                    let (done, rest) = Sentences.split(buffer)
                    buffer = rest
                    for s in done { say(s) }
                }
            }
            let tail = Sentences.spoken(buffer)
            if spoken, !tail.isEmpty { say(tail) }
        } catch {
            if !Task.isCancelled { state = .failed("Cannot reach the model: \(error.localizedDescription)") }
            streamDone = true
            return
        }
        streamDone = true
        if full.isEmpty { turns.removeAll { $0.id == reply.id } }
        saveCurrent()
        if pendingUtterances == 0, state != .speaking {
            state = .idle
            resumeDialog()
        }
    }

    /// Dialog mode: the answer is finished (and read out), so listen for the next question without a click.
    private func resumeDialog() {
        var failed = false
        if case .failed = state { failed = true }
        guard DialogPolicy.shouldResume(dialogMode: dialogMode, dialogActive: dialogActive, failed: failed) else { return }
        Task {
            try? await Task.sleep(nanoseconds: 600_000_000)       // the speaker's tail must not be heard as a question
            guard DialogPolicy.shouldResume(dialogMode: dialogMode, dialogActive: dialogActive, failed: false),
                  state == .idle, !modelLoading else { return }
            await startListening()
        }
    }

    private func say(_ sentence: String) {
        let text = Sentences.spoken(sentence)
        guard speakReplies, speakCurrent, !text.isEmpty else { return }
        let lang = NLLanguageRecognizer.dominantLanguage(for: text)?.rawValue
        // the first sentence of a reply picks its voice (a Russian reply stays with the system voice); the rest
        // follows it, so two voices never read over each other
        if pendingUtterances == 0 || replyNeural == nil { replyNeural = neural.takes(lang) }
        pendingUtterances += 1
        enterSpeaking()
        if replyNeural == true, neural.ready {
            neural.speak(text, lang: lang ?? "en")
        } else {
            speakSystem(text, lang: lang)
        }
    }

    /// One sentence by the system voice (already counted in pendingUtterances).
    private func speakSystem(_ text: String, lang: String? = nil) {
        let u = AVSpeechUtterance(string: text)
        let lang = lang ?? NLLanguageRecognizer.dominantLanguage(for: text)?.rawValue
        // the person's chosen voice for this language, else the best installed one (Premium > Enhanced > compact)
        if let lang, let voice = SpeechVoices.voice(for: lang) {
            u.voice = voice
        }
        synth.speak(u)
    }

    private func enterSpeaking() {
        if state != .speaking {
            state = .speaking
            // Barge-in exists only in dialog mode: with it off nothing listens while the reply is read, so
            // talking over it cannot do anything. The trace says which of the two happened.
            if dialogMode { Task { await startListening(bargeIn: true) } }
            else { vtrace("speaking, but dialogMode is off — no barge-in listener") }
        }
    }

    // ---- AVSpeechSynthesizerDelegate: the orb breathes with the words

    nonisolated func speechSynthesizer(_ s: AVSpeechSynthesizer, willSpeakRangeOfSpeechString r: NSRange,
                                       utterance: AVSpeechUtterance) {
        Task { @MainActor in self.levelTarget = Double.random(in: 0.45...0.95) }
    }

    nonisolated func speechSynthesizer(_ s: AVSpeechSynthesizer, didFinish u: AVSpeechUtterance) {
        Task { @MainActor in self.utteranceDone() }
    }

    /// A sentence has been read, by either voice: when it was the last and the reply is complete, listen again.
    private func utteranceDone() {
        pendingUtterances = max(0, pendingUtterances - 1)
        if pendingUtterances == 0, streamDone {
            stopCapture()                           // end the barge-in listener before the dialog listener opens
            state = .idle
            levelTarget = 0
            resumeDialog()
        }
    }
}

// MARK: - the orb: a burst of energy — a white-hot core, dozens of thin curling filaments, a haze behind them

/// The orb's own clock. The wobble used to take `t * speed` with t ≈ 8·10⁸ s since the 2001 reference date, so every
/// small change of `speed` threw the phase far away — the picture jumped between unrelated frames while speaking.
/// The phase is integrated instead: it only ever moves forward, by dt × the current speed.
final class OrbClock {
    var phase = 0.0
    var last: Double?
    // Eased alongside the phase. The state's colours, the rate the filaments move at and how many of them
    // are lit used to change in a single frame when the state did, which reads as a jolt; the phase was the
    // only thing that glided. These settle over about a quarter of a second instead.
    var speed = 0.6
    var shown = 0.55
    var tint = [Double](repeating: 0, count: 9)          // three colours, r/g/b each
    private var started = false

    func advance(to t: Double, speed target: Double, shown shownTarget: Double, tint tintTarget: [Double]) -> Double {
        let dt = last.map { min(0.1, max(0, t - $0)) } ?? 0
        last = t
        phase += dt * speed                               // the eased rate, so the motion itself never steps
        let k = started ? min(1, dt * 4.0) : 1            // the first frame starts at the target, not from black
        started = true
        speed += (target - speed) * k
        shown += (shownTarget - shown) * k
        for i in tint.indices { tint[i] += (tintTarget[i] - tint[i]) * k }
        return phase
    }
}

/// sRGB components of a palette colour, so the orb can cross-fade between states without a second copy of
/// the palette living here.
func orbRGB(_ c: Color) -> [Double] {
    guard let n = NSColor(c).usingColorSpace(.sRGB) else { return [0, 0, 0] }
    return [Double(n.redComponent), Double(n.greenComponent), Double(n.blueComponent)]
}

struct Orb: View {
    @ObservedObject var voice: Voice
    @State private var clock = OrbClock()

    /// (filament, accent, haze) colours for the state.
    private var colors: (Color, Color, Color) {
        switch voice.state {
        case .listening: return (VHUD.cyan, VHUD.phosphor, VHUD.blue)
        case .thinking, .starting: return (VHUD.blue, VHUD.yellow, VHUD.cyan)
        case .speaking: return (VHUD.phosphor, VHUD.magenta, VHUD.cyan)
        case .failed: return (VHUD.magenta, VHUD.magenta.opacity(0.7), VHUD.magenta)
        case .idle: return (VHUD.cyan.opacity(0.85), VHUD.phosphor.opacity(0.8), VHUD.blue)
        }
    }

    /// Smooth pseudo-noise in -1…1, deterministic per (filament, step, time).
    private func wobble(_ i: Int, _ k: Int, _ t: Double, _ speed: Double) -> CGFloat {
        let a = sin(t * speed * 1.3 + Double(i) * 1.7 + Double(k) * 0.9)
        let b = sin(t * speed * 0.7 + Double(i) * 2.9 + Double(k) * 1.4)
        return CGFloat(a * 0.6 + b * 0.4)
    }

    /// A faint flash now and then: the clock is cut into 3.4 s slots, a little over half of them hold one flash at a
    /// pseudo-random moment (so about one every six seconds), and it rises in 70 ms and fades in about 0.5 s.
    /// 0…1; never more than a brightening, so it reads as a spark, not a blink.
    private func flash(at t: Double) -> Double {
        let slot = 3.4
        let k = (t / slot).rounded(.down)
        var strongest = 0.0
        for j in [k - 1, k] {
            guard rnd(Int(j.truncatingRemainder(dividingBy: 100_000)), 31) > 0.42 else { continue }
            let when = j * slot + rnd(Int(j.truncatingRemainder(dividingBy: 100_000)), 37) * (slot - 0.6)
            let d = t - when
            if d < 0 || d > 0.6 { continue }
            let env = d < 0.07 ? d / 0.07 : pow(1 - (d - 0.07) / 0.53, 2)
            strongest = max(strongest, env)
        }
        return strongest
    }

    /// 0…1, fixed per index: lengths, curls and thicknesses differ from filament to filament.
    private func rnd(_ i: Int, _ salt: Double) -> Double {
        let v = sin(Double(i) * 12.9898 + salt * 78.233) * 43758.5453
        return v - v.rounded(.down)
    }

    var body: some View {
        TimelineView(.animation) { timeline in
            Canvas { ctx, size in
                let t = timeline.date.timeIntervalSinceReferenceDate
                let lv = voice.level
                let busy = voice.state == .thinking || voice.state == .starting
                let idle = voice.state == .idle
                let (filTarget, accentTarget, hazeTarget) = colors
                let c = CGPoint(x: size.width / 2, y: size.height / 2)
                let R = min(size.width, size.height) * 0.38
                let speedTarget = busy ? 2.2 : (idle ? 0.6 : 1.0 + lv * 2.0)
                let shownTarget = idle ? 0.55 : (busy ? 0.85 : 0.6 + 0.4 * lv)  // how many of them are lit
                let p = clock.advance(to: t, speed: speedTarget, shown: shownTarget,
                                      tint: orbRGB(filTarget) + orbRGB(accentTarget) + orbRGB(hazeTarget))
                let count = 64                                                  // fixed: the layout never reshuffles
                let shown = clock.shown
                // the eased colours: a change of state glides over about a quarter of a second
                let fil = Color(red: clock.tint[0], green: clock.tint[1], blue: clock.tint[2])
                let accent = Color(red: clock.tint[3], green: clock.tint[4], blue: clock.tint[5])
                let haze = Color(red: clock.tint[6], green: clock.tint[7], blue: clock.tint[8])
                let spark = idle ? 0 : flash(at: t) * 0.45                      // subtle, infrequent
                let steps = 12
                let r0 = R * ((lightTheme ? 0.07 : 0.05) + 0.06 * CGFloat(lv) + (busy ? 0.015 * CGFloat(sin(t * 3)) : 0))

                // the haze: a few big soft blue clouds turning slowly
                ctx.drawLayer { layer in
                    layer.addFilter(.blur(radius: R * 0.32))
                    layer.blendMode = lightTheme ? .normal : .screen
                    for j in 0..<4 {
                        let a = t * (0.12 + 0.05 * Double(j)) + Double(j) * 1.6
                        let off = R * CGFloat(0.22 + 0.12 * lv)
                        let x = c.x + CGFloat(cos(a)) * off, y = c.y + CGFloat(sin(a * 1.2)) * off
                        let r = R * CGFloat(0.50 + 0.08 * sin(a * 2))
                        layer.fill(Path(ellipseIn: CGRect(x: x - r, y: y - r, width: r * 2, height: r * 2)),
                                   with: .color((j % 2 == 0 ? haze : fil).opacity((lightTheme ? 0.10 : 0.16) + 0.22 * lv + 0.18 * spark)))
                    }
                }

                // all filaments in one path for the soft glow, each one again sharp
                var all = Path()
                var sharp: [(Path, Double, CGFloat, Bool)] = []
                for i in 0..<count {
                    // a filament fades in as the level passes its own threshold — no filament ever jumps
                    let lit = max(0, min(1, (shown - rnd(i, 8)) / 0.15 + 0.5))
                    if lit < 0.02 { continue }
                    let flares = rnd(i, 10) > 0.72                              // the few that catch a flash
                    let angle = Double(i) / Double(count) * 2 * .pi + Double(rnd(i, 1)) * 0.5 + p * 0.05 * (rnd(i, 2) - 0.5)
                    let length = R * CGFloat(0.45 + 0.55 * rnd(i, 3)) * CGFloat(0.8 + 0.35 * lv)
                        * CGFloat(0.55 + 0.45 * lit) * CGFloat(1 + (flares ? 0.12 * spark : 0))
                    let curl = CGFloat(rnd(i, 4) - 0.5) * R * 0.5 * CGFloat(0.7 + 0.8 * lv)
                    var line = Path()
                    for k in 0...steps {
                        let f = CGFloat(k) / CGFloat(steps)
                        let dist = r0 + (length - r0) * f
                        let lateral = curl * f * f + wobble(i, k, p, 1) * R * 0.045 * f * CGFloat(0.5 + lv)
                        let ca = CGFloat(cos(angle)), sa = CGFloat(sin(angle))
                        let pt = CGPoint(x: c.x + ca * dist - sa * lateral, y: c.y + sa * dist + ca * lateral)
                        if k == 0 { line.move(to: pt) } else { line.addLine(to: pt) }
                    }
                    all.addPath(line)
                    let flicker = 0.5 + 0.5 * Double((wobble(i, 77, p * 1.5, 1) + 1) / 2)
                    var alpha = flicker * (0.45 + 0.55 * rnd(i, 5)) * lit
                    if flares { alpha = min(1, alpha + 0.5 * spark) }
                    sharp.append((line, alpha, CGFloat(0.5 + 0.9 * rnd(i, 6)) * CGFloat(1 + (flares ? 0.5 * spark : 0)),
                                  rnd(i, 7) > 0.8))
                }
                ctx.drawLayer { layer in
                    layer.addFilter(.blur(radius: 3.5 + 3 * CGFloat(lv)))
                    layer.blendMode = lightTheme ? .normal : .screen
                    layer.stroke(all, with: .color(fil.opacity(lightTheme ? 0.30 : 0.55)), lineWidth: 3)
                }
                ctx.drawLayer { layer in
                    layer.blendMode = lightTheme ? .normal : .screen
                    for (line, alpha, width, tinted) in sharp {
                        layer.stroke(line, with: .color((tinted ? accent : fil).opacity(lightTheme ? min(1, alpha + 0.2) : alpha)),
                                     lineWidth: lightTheme ? width * 1.1 : width)
                    }
                }

                // the white-hot core
                ctx.drawLayer { layer in
                    layer.blendMode = lightTheme ? .normal : .screen
                    var glow = layer
                    glow.addFilter(.blur(radius: r0 * (1.8 + 0.8 * CGFloat(spark))))
                    glow.fill(Path(ellipseIn: CGRect(x: c.x - r0 * 3.2, y: c.y - r0 * 3.2, width: r0 * 6.4, height: r0 * 6.4)),
                              with: .color(fil.opacity(min(1, (lightTheme ? 0.45 : 0.65) + 0.3 * lv + 0.25 * spark))))
                    // dark page: white-hot; light page: a saturated dot with a white heart (white would vanish)
                    layer.fill(Path(ellipseIn: CGRect(x: c.x - r0 * 1.4, y: c.y - r0 * 1.4, width: r0 * 2.8, height: r0 * 2.8)),
                               with: .radialGradient(Gradient(colors: lightTheme
                                    ? [Color.white, fil, fil.opacity(0)]
                                    : [Color.white, Color.white.opacity(0.85), fil.opacity(0)]),
                                                     center: c, startRadius: 0, endRadius: r0 * 1.4))
                }
            }
        }
    }
}

// MARK: - the panel

/// The saved conversations: open, rename, delete (the clock button's popover).
struct HistoryList: View {
    @ObservedObject var voice: Voice
    var close: () -> Void

    private func subtitle(_ c: VoiceChat) -> String {
        let f = RelativeDateTimeFormatter()
        f.unitsStyle = .short
        let n = c.turns.count
        return f.localizedString(for: c.updated, relativeTo: Date()) + " · \(n) message" + (n == 1 ? "" : "s")
    }

    private func rename(_ c: VoiceChat) {
        let a = NSAlert()
        a.messageText = "Rename chat"
        let field = NSTextField(frame: NSRect(x: 0, y: 0, width: 280, height: 24))
        field.stringValue = c.title
        a.accessoryView = field
        a.addButton(withTitle: "Rename")
        a.addButton(withTitle: "Cancel")
        a.window.initialFirstResponder = field
        if a.runModal() == .alertFirstButtonReturn { voice.rename(c.id, to: field.stringValue) }
    }

    /// Deleting cannot be undone, so it asks.
    private func confirmDelete(_ c: VoiceChat) {
        let a = NSAlert()
        a.alertStyle = .warning
        a.messageText = "Delete “\(c.title)”?"
        a.informativeText = "The conversation is removed from the history. This cannot be undone."
        a.addButton(withTitle: "Delete")
        a.addButton(withTitle: "Cancel")
        a.buttons.first?.hasDestructiveAction = true
        if a.runModal() == .alertFirstButtonReturn { voice.delete(c.id) }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                Text("CHATS").font(VHUD.mono(10, .semibold)).tracking(1.4).foregroundColor(VHUD.dim)
                Spacer()
                Button { voice.newConversation(); close() } label: { Label("New", systemImage: "square.and.pencil") }
                    .buttonStyle(.plain).font(.system(size: 12)).foregroundColor(VHUD.cyan)
            }.padding(.horizontal, 12).padding(.vertical, 10)
            Divider()
            let chats = voice.history.sorted
            if chats.isEmpty {
                Text("Nothing saved yet — a conversation appears here after its first message.")
                    .font(.system(size: 12)).foregroundColor(VHUD.dim).padding(14).frame(width: 300, alignment: .leading)
            } else {
                ScrollView {
                    VStack(spacing: 2) {
                        ForEach(chats) { c in
                            HStack(spacing: 8) {
                                Button { voice.open(c.id); close() } label: {
                                    VStack(alignment: .leading, spacing: 2) {
                                        Text(c.title).font(.system(size: 13, weight: .medium)).lineLimit(1)
                                        Text(subtitle(c)).font(VHUD.mono(9.5)).foregroundColor(VHUD.dim)
                                    }
                                    .frame(maxWidth: .infinity, alignment: .leading)
                                    .contentShape(Rectangle())
                                }.buttonStyle(.plain)
                                Menu {
                                    Button("Open") { voice.open(c.id); close() }
                                    Button("Rename…") { rename(c) }
                                    Divider()
                                    Button("Delete…", role: .destructive) { confirmDelete(c) }
                                } label: { Image(systemName: "ellipsis.circle") }
                                    .menuStyle(.borderlessButton).menuIndicator(.hidden).fixedSize().foregroundColor(VHUD.dim)
                            }
                            .padding(.horizontal, 12).padding(.vertical, 7)
                            .background(c.id == voice.currentChat ? VHUD.cyan.opacity(0.12) : Color.clear)
                        }
                    }
                }.frame(width: 300).frame(maxHeight: 360)
            }
        }
        .frame(width: 300)
    }
}

struct VoiceView: View {
    @ObservedObject var voice: Voice
    @State private var dropping = false
    @State private var showHistory = false

    private var label: (String, Color) {
        switch voice.state {
        case .idle: return (voice.turns.isEmpty ? "SPEAK OR TYPE · CLICK THE SPHERE" : "READY", VHUD.dim)
        case .starting: return ("STARTING…", VHUD.yellow)
        case .listening: return (voice.dialogMode && voice.dialogActive ? "LISTENING · DIALOG" : "LISTENING", VHUD.cyan)
        case .thinking: return (voice.imageNote != nil ? "DRAWING" : (voice.webNote != nil ? "SEARCHING THE WEB" : "THINKING"), VHUD.yellow)
        case .speaking: return ("SPEAKING", VHUD.phosphor)
        case .failed: return ("PROBLEM", VHUD.magenta)
        }
    }

    /// A `data:image/…;base64,…` URL (what `Turn.images` and attached pictures already carry) decoded for
    /// display, or nil for anything malformed — never a crash on a turn saved by an older version.
    private static func decodedImage(_ dataURL: String) -> NSImage? {
        guard let comma = dataURL.firstIndex(of: ","),
              let data = Data(base64Encoded: String(dataURL[dataURL.index(after: comma)...])) else { return nil }
        return NSImage(data: data)
    }

    private func card(_ tag: String, _ text: String, _ color: Color, size: CGFloat, files: [String] = [],
                      images: [String] = []) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(spacing: 6) {
                RoundedRectangle(cornerRadius: 1).fill(color).frame(width: 2.5, height: 9)
                Text(tag).font(VHUD.mono(9, .semibold)).tracking(1.6).foregroundColor(color)
            }
            if !files.isEmpty {
                HStack(spacing: 4) {
                    ForEach(files, id: \.self) { f in
                        Label(f, systemImage: "doc.text").font(VHUD.mono(9)).foregroundColor(VHUD.dim).lineLimit(1)
                    }
                }
            }
            if !images.isEmpty {
                HStack(spacing: 6) {
                    ForEach(images, id: \.self) { url in
                        if let img = VoiceView.decodedImage(url) {
                            Image(nsImage: img).resizable().scaledToFit().frame(maxHeight: 220)
                                .clipShape(RoundedRectangle(cornerRadius: 8))
                        }
                    }
                }
            }
            Text(text.isEmpty ? "…" : text).font(.system(size: size)).foregroundColor(VHUD.text)
                .textSelection(.enabled)
                .frame(maxWidth: .infinity, alignment: .leading).fixedSize(horizontal: false, vertical: true)
        }
        .padding(10)
        .background(RoundedRectangle(cornerRadius: 12, style: .continuous).fill(VHUD.panel.opacity(VHUD.cardShade))
            .overlay(RoundedRectangle(cornerRadius: 12, style: .continuous)
                .strokeBorder(LinearGradient(colors: [color.opacity(0.45), color.opacity(0.08)],
                                             startPoint: .topLeading, endPoint: .bottomTrailing), lineWidth: 1)))
    }

    private var header: some View {
        let (_, stateColor) = label
        return HStack(spacing: 9) {
            Button { showHistory.toggle() } label: {
                Image(systemName: "clock.arrow.circlepath").foregroundColor(VHUD.dim)
            }
            .buttonStyle(.plain).help("Chat history — open, rename, delete")
            .popover(isPresented: $showHistory, arrowEdge: .bottom) { HistoryList(voice: voice) { showHistory = false } }
            // filled while the model answers (running), an empty ring while it is off
            ZStack {
                Circle().strokeBorder(stateColor.opacity(0.8), lineWidth: 1.3).opacity(voice.model.running ? 0 : 1)
                Circle().fill(stateColor).shadow(color: stateColor.opacity(0.7), radius: 3).opacity(voice.model.running ? 1 : 0)
            }.frame(width: 8, height: 8)
            Spacer()
            // Live conversation in the header, not buried in the menu: it is the switch that decides whether
            // the microphone listens while the reply is read, so speaking over the reply does nothing when it
            // is off. A setting with that much effect has to be visible.
            Button { voice.dialogMode.toggle() } label: {
                HStack(spacing: 4) {
                    Image(systemName: voice.dialogMode ? "waveform.circle.fill" : "waveform.circle")
                        .font(.system(size: 13))
                    Text("Live").font(VHUD.mono(9, .semibold)).tracking(1.2)
                }
                .foregroundColor(voice.dialogMode ? VHUD.cyan : VHUD.dim)
                .padding(.horizontal, 6).padding(.vertical, 2)
                .background(Capsule().fill(VHUD.cyan.opacity(voice.dialogMode ? 0.14 : 0)))
                .overlay(Capsule().strokeBorder(VHUD.cyan.opacity(voice.dialogMode ? 0.45 : 0.18), lineWidth: 1))
            }
            .buttonStyle(.plain)
            .help(voice.dialogMode
                  ? "Live conversation: it keeps listening after each answer, and you can talk over the reply"
                  : "Live conversation is off: the reply is read out, but nothing listens until you press the mic")
            Menu {
                Toggle("Read voice answers aloud", isOn: $voice.speakReplies)
                Toggle("Dialog mode — keep listening after each answer", isOn: $voice.dialogMode)
                Toggle("Look things up on the web when needed", isOn: $voice.webMode)
                Toggle("Transcribe with Whisper (more accurate, a bit slower; ./llm setup --audio)", isOn: $voice.whisperASR)
                Toggle("Listen when opened", isOn: $voice.autoListen)
                Toggle("Keep on top", isOn: $voice.keepOnTop)
                Picker("Recognition language", selection: $voice.localeID) {
                    Text("System language").tag("")
                    Text("Any language — Whisper detects it").tag(Voice.anyLanguage)
                    Text("English").tag("en-US")
                    Text("Русский").tag("ru-RU")
                    Text("Deutsch").tag("de-DE")
                    Text("Français").tag("fr-FR")
                    Text("Español (España)").tag("es-ES")
                    Text("Español (Latinoamérica)").tag("es-MX")
                    Text("中文").tag("zh-CN")
                    Text("日本語").tag("ja-JP")
                }
                Divider()
                Button("New conversation") { voice.newConversation() }
            } label: { Image(systemName: "ellipsis").foregroundColor(VHUD.dim) }
                .menuStyle(.borderlessButton).menuIndicator(.hidden).fixedSize()
        }
        .padding(.leading, 78).padding(.trailing, 14).padding(.top, 9)       // the system's window buttons sit at the left
    }

    /// Which model answers, and — while it is being read into memory — how far that has got.
    private var modelLine: some View {
        VStack(spacing: 4) {
            HStack(spacing: 6) {
                Image(systemName: "cpu").font(.system(size: 9)).foregroundColor(VHUD.dim)
                Group {
                    Menu {
                        let favs = voice.installed.filter(\.favorite)
                        if !favs.isEmpty {
                            Section("Favourites") {
                                ForEach(favs) { m in
                                    Button { voice.switchTo(m) } label: {
                                        Label(m.name, systemImage: m.path == voice.model.path ? "checkmark" : "star.fill")
                                    }
                                }
                            }
                        }
                        Menu("Choose a model") {
                            ForEach(voice.installed) { m in
                                Button { voice.switchTo(m) } label: {
                                    Text((m.favorite ? "★ " : "") + m.name + String(format: "  ·  %.1f GB", m.size))
                                }
                            }
                        }
                        Menu("Favourites…") {
                            ForEach(voice.installed) { m in
                                Toggle(m.name, isOn: Binding(get: { m.favorite }, set: { voice.setFavorite(m, $0) }))
                            }
                        }
                    } label: {
                        let starred = voice.installed.first { $0.path == voice.model.path }?.favorite == true
                        HStack(spacing: 4) {
                            if starred { Image(systemName: "star.fill").font(.system(size: 9)).foregroundColor(VHUD.yellow) }
                            Text(voice.model.name.isEmpty ? "CHOOSE A MODEL" : voice.model.name)
                                .font(VHUD.mono(9.5, .semibold)).tracking(0.6)
                                .foregroundColor(voice.model.name.isEmpty ? VHUD.magenta : VHUD.text)
                                .lineLimit(1).truncationMode(.middle)
                            Image(systemName: "chevron.up.chevron.down").font(.system(size: 7, weight: .bold))
                                .foregroundColor(VHUD.dim)          // it is a menu: models, favourites
                        }
                        .frame(maxWidth: 230)
                    }
                    .menuStyle(.borderlessButton).menuIndicator(.hidden).fixedSize()
                    .help("Choose another model, or star this one")
                    if voice.model.name.isEmpty {
                        EmptyView()
                    } else
                    if voice.modelLoading {
                        Text(voice.model.running ? "· WAKING" : "· LOADING").foregroundColor(VHUD.yellow)
                    } else if voice.model.running {
                        Text(voice.model.asleep ? "· ASLEEP" : "· READY").foregroundColor(voice.model.asleep ? VHUD.dim : VHUD.phosphor)
                    } else {
                        Text("· NOT RUNNING").foregroundColor(VHUD.dim)
                    }
                    if voice.model.bytes > 0 {
                        Text(String(format: "· %.1f GB", Double(voice.model.bytes) / 1e9)).foregroundColor(VHUD.dim)
                    }
                }
            }
            .font(VHUD.mono(9.5, .semibold)).tracking(0.6)
            if voice.modelLoading {
                VStack(spacing: 3) {
                    if let f = voice.loadFraction {
                        ProgressView(value: f).progressViewStyle(.linear).tint(VHUD.yellow)
                    } else {
                        ProgressView().progressViewStyle(.linear).tint(VHUD.yellow)
                    }
                    Text(voice.loadDetail.isEmpty ? "reading the weights into memory…" : "reading the weights into memory · " + voice.loadDetail)
                        .font(VHUD.mono(9)).foregroundColor(VHUD.dim)
                }
                .padding(.horizontal, 30)
            }
        }
    }

    private var transcript: some View {
        ScrollViewReader { proxy in
            ScrollView {
                VStack(spacing: 8) {
                    ForEach(voice.turns) { t in
                        if t.role == "user" {
                            card(t.spoken ? "YOU · VOICE" : "YOU", t.text, VHUD.cyan, size: 12.5, files: t.files, images: t.images)
                        } else {
                            card("MODEL", t.text, VHUD.phosphor, size: 13, files: t.sources, images: t.images)
                        }
                    }
                    if voice.state == .listening, !voice.heard.isEmpty {
                        card("YOU · LISTENING", voice.heard, VHUD.cyan, size: 12.5)
                    }
                    if case .failed(let message) = voice.state {
                        card("WHAT HAPPENED", message, VHUD.magenta, size: 12.5)
                    }
                    Color.clear.frame(height: 1).id("end")
                }.padding(.horizontal, 14)
            }
            .onChange(of: voice.turns.last?.text) { _ in proxy.scrollTo("end", anchor: .bottom) }
            .onChange(of: voice.turns.count) { _ in proxy.scrollTo("end", anchor: .bottom) }
            .onChange(of: voice.heard) { _ in proxy.scrollTo("end", anchor: .bottom) }
        }
    }

    private var composer: some View {
        let canSend = !voice.draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty || !voice.attachments.isEmpty
        return VStack(alignment: .leading, spacing: 6) {
            if !voice.attachments.isEmpty {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: 6) {
                        ForEach(voice.attachments) { a in
                            HStack(spacing: 4) {
                                Image(systemName: a.kind == .image ? "photo" : "doc.text").font(.system(size: 10))
                                Text(a.name).font(VHUD.mono(10)).lineLimit(1)
                                Button { voice.remove(a) } label: { Image(systemName: "xmark.circle.fill").font(.system(size: 10)) }
                                    .buttonStyle(.plain)
                            }
                            .foregroundColor(VHUD.text)
                            .padding(.horizontal, 7).padding(.vertical, 3)
                            .background(Capsule().fill(VHUD.panel.opacity(VHUD.cardShade)))
                        }
                    }
                }
            }
            if let note = voice.attachNote {
                Text(note).font(VHUD.mono(9.5)).foregroundColor(VHUD.magenta).lineLimit(2)
            }
            HStack(alignment: .bottom, spacing: 10) {
                Button { choose() } label: { Image(systemName: "paperclip").font(.system(size: 15)).frame(width: 26, height: 26) }
                    .buttonStyle(.plain).foregroundColor(VHUD.dim).help("Attach files or pictures")
                if AppHost.enabled(.knowledge) {
                    KnowledgePicker(choice: $voice.knowledge, tint: VHUD.cyan, dim: VHUD.dim)
                        .frame(height: 26)
                }
                TextField("Type a message, or just speak", text: $voice.draft, axis: .vertical)
                    .textFieldStyle(.plain).lineLimit(1...5).font(.system(size: 13)).foregroundColor(VHUD.text)
                    .frame(minHeight: 26)                                   // the same row height as the buttons
                    .onSubmit { voice.send() }
                Button { voice.toggle() } label: {
                    Image(systemName: voice.state == .listening ? "stop.circle.fill" : "mic.fill").font(.system(size: 16))
                        .frame(width: 26, height: 26)
                }
                .buttonStyle(.plain)
                .foregroundColor(voice.state == .listening ? VHUD.magenta : VHUD.cyan)
                .help(voice.state == .listening ? "Stop listening" : voice.replyRunning ? "Speak over the reply" : "Speak")
                // while the reply is being written or read aloud the same button stops it, the way a chat does
                Button { voice.replyRunning ? voice.stopReply() : voice.send() } label: {
                    Image(systemName: voice.replyRunning ? "stop.circle.fill" : "arrow.up.circle.fill")
                        .font(.system(size: 22)).frame(width: 26, height: 26)
                }
                .buttonStyle(.plain)
                .foregroundColor(voice.replyRunning ? VHUD.magenta : (canSend ? VHUD.cyan : VHUD.dim.opacity(0.5)))
                .disabled(!voice.replyRunning && !canSend)
                .help(voice.state == .speaking ? "Stop reading" : voice.replyRunning ? "Stop" : "Send")
            }
        }
        .padding(10)
        .background(RoundedRectangle(cornerRadius: 14, style: .continuous).fill(VHUD.panel.opacity(VHUD.cardShade))
            .overlay(RoundedRectangle(cornerRadius: 14, style: .continuous)
                .strokeBorder(dropping ? VHUD.cyan : VHUD.cyan.opacity(0.25), lineWidth: 1)))
        .padding(.horizontal, 14).padding(.bottom, 14)
    }

    private func choose() {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = true
        panel.canChooseDirectories = false
        panel.message = "Attach files or pictures to the message"
        if panel.runModal() == .OK { voice.pick(panel.urls) }
    }

    var body: some View {
        let _ = voice.themeEpoch
        let (stateText, stateColor) = label
        let talking = voice.turns.isEmpty && voice.heard.isEmpty
        VStack(spacing: 6) {
            header
            Orb(voice: voice)
                .frame(height: talking ? 220 : 86)
                .animation(.easeInOut(duration: 0.25), value: talking)
                .contentShape(Rectangle())
                .onTapGesture { voice.toggle() }
            Text(stateText).font(VHUD.mono(10, .semibold)).tracking(1.8).foregroundColor(stateColor)
            modelLine
            transcript
            composer
        }
        .frame(minWidth: 340, maxWidth: .infinity, minHeight: 480, maxHeight: .infinity)
        .background((lightTheme ? Color.white : VHUD.ink).opacity(VHUD.windowShade))
        .onDrop(of: [.fileURL], isTargeted: $dropping) { providers in
            for p in providers {
                _ = p.loadObject(ofClass: URL.self) { url, _ in
                    if let url { DispatchQueue.main.async { MainActor.assumeIsolated { voice.pick([url]) } } }
                }
            }
            return true
        }
        .preferredColorScheme(lightTheme ? .light : .dark)
    }
}

// MARK: - the window

final class VoiceWindow: NSWindow {
    override var canBecomeKey: Bool { true }
    override func cancelOperation(_ sender: Any?) { close() }                // Esc
}

/// The voice chat as a module of the one app. Creating the object costs nothing; the window (and the microphone) only
/// exist while it is open.
@MainActor
final class VoiceModule: NSObject {
    static let shared = VoiceModule()
    let voice = Voice()
    private var window: VoiceWindow?
    private var observers: [NSObjectProtocol] = []
    private var onTop: AnyCancellable?

    private override init() {
        super.init()
        observers.append(NotificationCenter.default.addObserver(forName: .appThemeChanged, object: nil, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated { self?.themeChanged() }
        })
    }

    var isOpen: Bool { window?.isVisible ?? false }
    func owns(_ w: NSWindow?) -> Bool { w != nil && w === window }

    /// Opens the window; with `listen` it starts listening (and loading the model) at once.
    func show(listen: Bool = true) {
        if window == nil { window = makeWindow() }
        guard let w = window else { return }
        if !w.isVisible, let screen = NSScreen.main {
            let f = screen.visibleFrame
            w.setFrameOrigin(NSPoint(x: f.midX - w.frame.width / 2, y: f.minY + f.height * 0.15))
        }
        // minimised to the Dock, the window would stay there: makeKeyAndOrderFront does not bring it back, so a
        // tap on the widget woke the app with nothing to show for it
        if w.isMiniaturized { w.deminiaturize(nil) }
        w.makeKeyAndOrderFront(nil)
        w.orderFrontRegardless()                     // in front even if macOS has not let the app activate yet
        NSApp.activate(ignoringOtherApps: true)
        if listen, voice.state == .idle || voice.turns.isEmpty { voice.begin() }
    }

    private func themeChanged() {
        resolveTheme()
        window?.appearance = NSAppearance(named: lightTheme ? .aqua : .darkAqua)
        voice.themeEpoch += 1                                                // SwiftUI re-reads the palette
    }

    /// Real title-bar buttons (close, minimise), glass behind the content, resizable.
    private func makeWindow() -> VoiceWindow {
        resolveTheme()
        let host = NSHostingView(rootView: VoiceView(voice: voice))
        let w = VoiceWindow(contentRect: NSRect(x: 0, y: 0, width: 380, height: 640),
                            styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
                            backing: .buffered, defer: false)
        w.title = "LLM Voice"
        w.titleVisibility = .hidden
        w.titlebarAppearsTransparent = true
        w.isMovableByWindowBackground = true
        w.isReleasedWhenClosed = false
        w.minSize = NSSize(width: 340, height: 480)
        w.appearance = NSAppearance(named: lightTheme ? .aqua : .darkAqua)
        var glassed = false
        #if compiler(>=6.2)                          // the macOS 26 SDK (Xcode 26) only — see AppDelegate.installContent
        if #available(macOS 26.0, *) {
            let glass = NSGlassEffectView()          // the system's real glass, as in the panel
            glass.style = .regular                   // not .clear: the page behind must not read through the text
            glass.contentView = host
            w.contentView = glass
            glassed = true
        }
        #endif
        if !glassed {
            let fx = NSVisualEffectView()
            fx.material = .hudWindow
            fx.blendingMode = .behindWindow
            fx.state = .active
            host.frame = fx.bounds
            host.autoresizingMask = [.width, .height]
            fx.addSubview(host)
            w.contentView = fx
        }
        w.isOpaque = false
        w.backgroundColor = .clear
        w.level = voice.keepOnTop ? .floating : .normal
        w.collectionBehavior = [.fullScreenAuxiliary]
        onTop = voice.$keepOnTop.sink { [weak w] on in w?.level = on ? .floating : .normal }
        observers.append(NotificationCenter.default.addObserver(forName: NSWindow.willCloseNotification, object: w, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated {
                self?.voice.stopEverything()
                AppHost.windowsChanged()
            }
        })
        return w
    }

    /// `--module voice --snapshot out.png [--state listening|thinking|speaking|idle|failed] [--level 0.6] [--demo]
    /// [--loading] [--theme light|dark]`: opens the real window without starting the model or the microphone and
    /// saves what the compositor shows of it (the window's own pixels, title-bar buttons included).
    func renderSnapshot(_ args: [String]) {
        func value(_ flag: String) -> String? { args.firstIndex(of: flag).flatMap { $0 + 1 < args.count ? args[$0 + 1] : nil } }
        guard let out = value("--snapshot") else { return }
        resolveTheme()
        voice.autoListen = false
        if args.contains("--demo") {
            var u = Turn(role: "user", text: "Summarise the attached notes in two lines.")
            u.files = ["meeting-notes.md"]
            voice.turns = [
                u,
                Turn(role: "assistant", text: "The team will ship the editor first and the voice app next week. Open items: the desktop widget and the installer."),
                Turn(role: "user", text: "What's the weather like in Lisbon in May?", spoken: true),
                Turn(role: "assistant", text: "Lisbon in May is warm and mostly sunny, around 22 degrees, with only a little rain.", spoken: true),
            ]
        }
        switch value("--state") ?? "idle" {
        case "listening": voice.state = .listening; voice.heard = "And what should I pack?"
        case "thinking": voice.state = .thinking
        case "speaking": voice.state = .speaking
        case "failed": voice.state = .failed("The model did not start. Open LLMBar and press Start, then try again.")
        default: break
        }
        voice.level = Double(value("--level") ?? "0.5") ?? 0.5
        voice.model = LoadedModel(name: "Bonsai-2-27B-CRACK-Ternary-JANG", path: "", bytes: 7_600_000_000,
                                  running: !args.contains("--loading"), asleep: false)
        if args.contains("--loading") {
            voice.modelLoading = true
            voice.loadFraction = 0.46
            voice.loadDetail = "3.6 / 7.6 GB"
        }
        let w = makeWindow()
        window = w
        w.center()
        w.orderFrontRegardless()
        RunLoop.current.run(until: Date().addingTimeInterval(0.9))
        typealias Capture = @convention(c) (CGRect, UInt32, UInt32, UInt32) -> Unmanaged<CGImage>?
        guard let sym = dlsym(UnsafeMutableRawPointer(bitPattern: -2), "CGWindowListCreateImage") else { exit(3) }
        let f = unsafeBitCast(sym, to: Capture.self)
        guard let img = f(CGRect.null, 8, UInt32(w.windowNumber), 1)?.takeRetainedValue(),
              let png = NSBitmapImageRep(cgImage: img).representation(using: .png, properties: [:]) else { exit(4) }
        try? png.write(to: URL(fileURLWithPath: out))
        print("SNAPSHOT \(out) \(img.width)x\(img.height)")
        exit(0)
    }
}
