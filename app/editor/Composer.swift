// The assistant's message box: Enter sends, Shift+Enter breaks the line; files from anywhere (or the
// open one), images (picked, pasted or dropped), and dictation. Attachments are plain values the
// Workspace holds until the message is sent.
import AppKit
import AVFoundation
import Speech
import SwiftUI
import UniformTypeIdentifiers

// MARK: - attachments

struct InlineFile: Identifiable, Hashable {
    let id = UUID()
    let name: String
    let text: String
}

struct Picture: Identifiable {
    let id = UUID()
    let name: String
    let dataURL: String
    let thumb: NSImage
}

enum Attachment {
    case project(String)
    case inline(InlineFile)
    case picture(Picture)
}

struct AttachError: LocalizedError {
    let message: String
    var errorDescription: String? { message }
}

enum Attach {
    static let maxText = 200_000
    static let imageExtensions: Set<String> = ["png", "jpg", "jpeg", "gif", "webp", "heic", "tiff", "bmp"]
    private static let direct: [String: String] = ["png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg",
                                                   "gif": "image/gif", "webp": "image/webp"]

    /// A file the user picked, dropped or pasted: inside the project it is sent by path (the backend
    /// reads it), anywhere else its text travels with the message; images become data URLs.
    static func make(_ url: URL, root: String) throws -> Attachment {
        let ext = url.pathExtension.lowercased()
        if imageExtensions.contains(ext) { return .picture(try picture(url)) }
        let real = url.resolvingSymlinksInPath().path
        if real.hasPrefix(root + "/") {
            let rel = String(real.dropFirst(root.count + 1))
            if !rel.split(separator: "/").contains(".git") { return .project(rel) }
        }
        guard let data = try? Data(contentsOf: url) else { throw AttachError(message: "Cannot read \(url.lastPathComponent)") }
        if data.count > maxText { throw AttachError(message: "\(url.lastPathComponent) is larger than \(maxText / 1000) KB") }
        if data.prefix(8192).contains(0) { throw AttachError(message: "\(url.lastPathComponent) is a binary file") }
        guard let text = String(data: data, encoding: .utf8) else {
            throw AttachError(message: "\(url.lastPathComponent) is not UTF-8 text")
        }
        return .inline(InlineFile(name: url.lastPathComponent, text: text))
    }

    static func picture(_ url: URL) throws -> Picture {
        guard let img = NSImage(contentsOf: url) else { throw AttachError(message: "\(url.lastPathComponent) is not an image") }
        let ext = url.pathExtension.lowercased()
        if let mime = direct[ext], let raw = try? Data(contentsOf: url), raw.count <= 4_000_000 {
            return Picture(name: url.lastPathComponent, dataURL: "data:\(mime);base64,\(raw.base64EncodedString())",
                           thumb: thumbnail(img))
        }
        return try picture(img, name: url.deletingPathExtension().lastPathComponent + ".jpg")
    }

    /// Re-encoded as JPEG no wider than 2048 px: the engine downsizes anyway and the request stays small.
    static func picture(_ img: NSImage, name: String) throws -> Picture {
        let maxSide: CGFloat = 2048
        var size = img.size
        if max(size.width, size.height) > maxSide {
            let k = maxSide / max(size.width, size.height)
            size = NSSize(width: size.width * k, height: size.height * k)
        }
        let target = NSImage(size: size)
        target.lockFocus()
        img.draw(in: NSRect(origin: .zero, size: size), from: .zero, operation: .copy, fraction: 1)
        target.unlockFocus()
        guard let tiff = target.tiffRepresentation, let rep = NSBitmapImageRep(data: tiff),
              let jpeg = rep.representation(using: .jpeg, properties: [.compressionFactor: 0.88]) else {
            throw AttachError(message: "Cannot encode \(name)")
        }
        return Picture(name: name, dataURL: "data:image/jpeg;base64,\(jpeg.base64EncodedString())", thumb: thumbnail(img))
    }

    static func thumbnail(_ img: NSImage) -> NSImage {
        let h: CGFloat = 40
        let w = max(1, img.size.width / max(1, img.size.height) * h)
        let t = NSImage(size: NSSize(width: w, height: h))
        t.lockFocus()
        img.draw(in: NSRect(x: 0, y: 0, width: w, height: h), from: .zero, operation: .copy, fraction: 1)
        t.unlockFocus()
        return t
    }
}

// MARK: - the text box

final class ComposerNSTextView: NSTextView {
    var onSend: (() -> Void)?
    var onImage: ((NSImage) -> Void)?
    var onFiles: (([URL]) -> Void)?
    var onCycleMode: (() -> Void)?
    var onMoveSelection: ((Int) -> Bool)?
    var onAcceptSelection: (() -> Bool)?
    var onDismissPopup: (() -> Bool)?
    var placeholder = ""

    override func keyDown(with e: NSEvent) {
        if !hasMarkedText() {
            let mods = e.modifierFlags.intersection([.shift, .option, .control, .command])
            if e.keyCode == 53, onDismissPopup?() == true { return }         // Escape: close / or @ popup
            if mods.isEmpty && e.keyCode == 125, onMoveSelection?(1) == true { return }   // Down arrow
            if mods.isEmpty && e.keyCode == 126, onMoveSelection?(-1) == true { return }  // Up arrow
            if e.keyCode == 48 {
                if mods == .shift { onCycleMode?(); return }                  // Shift+Tab: next mode
                if mods.isEmpty, onAcceptSelection?() == true { return }      // Tab: accept / or @ selection
            }
            let isReturn = e.keyCode == 36 || e.keyCode == 76
            if isReturn {
                if mods.isEmpty, onAcceptSelection?() == true { return }      // Enter: accept popup item when open
                if mods.isEmpty || mods == .command { onSend?(); return }
                insertNewlineIgnoringFieldEditor(nil)                         // Shift+Enter / Option+Enter: new line
                return
            }
        }
        super.keyDown(with: e)
    }

    override func paste(_ sender: Any?) {
        let pb = NSPasteboard.general
        if let urls = pb.readObjects(forClasses: [NSURL.self], options: [.urlReadingFileURLsOnly: true]) as? [URL], !urls.isEmpty {
            onFiles?(urls); return
        }
        if pb.string(forType: .string) == nil, let img = NSImage(pasteboard: pb) { onImage?(img); return }
        super.paste(sender)
    }

    override func draw(_ dirtyRect: NSRect) {
        super.draw(dirtyRect)
        guard string.isEmpty, !placeholder.isEmpty else { return }
        placeholder.draw(at: NSPoint(x: textContainerInset.width + 5, y: textContainerInset.height),
                         withAttributes: [.font: font ?? NSFont.systemFont(ofSize: 13),
                                          .foregroundColor: NSColor.secondaryLabelColor])
    }

    override func performDragOperation(_ sender: NSDraggingInfo) -> Bool {
        if let urls = sender.draggingPasteboard.readObjects(forClasses: [NSURL.self],
                                                            options: [.urlReadingFileURLsOnly: true]) as? [URL], !urls.isEmpty {
            onFiles?(urls); return true
        }
        return super.performDragOperation(sender)
    }
}

struct ComposerTextView: NSViewRepresentable {
    @Binding var text: String
    var placeholder: String
    var onSend: () -> Void
    var onImage: (NSImage) -> Void
    var onFiles: ([URL]) -> Void
    var onCycleMode: () -> Void = {}
    var onMoveSelection: (Int) -> Bool = { _ in false }
    var onAcceptSelection: () -> Bool = { false }
    var onDismissPopup: () -> Bool = { false }

    func makeCoordinator() -> Coordinator { Coordinator(self) }

    func makeNSView(context: Context) -> NSScrollView {
        let scroll = NSScrollView()
        scroll.hasVerticalScroller = true
        scroll.drawsBackground = false
        scroll.borderType = .noBorder
        let tv = ComposerNSTextView()
        tv.isRichText = false
        tv.allowsUndo = true
        tv.font = .systemFont(ofSize: 13.5)
        tv.drawsBackground = false
        tv.textContainerInset = NSSize(width: 4, height: 6)
        tv.isHorizontallyResizable = false
        tv.isVerticallyResizable = true
        tv.autoresizingMask = [.width]
        tv.textContainer?.widthTracksTextView = true
        tv.isAutomaticQuoteSubstitutionEnabled = false
        tv.isAutomaticDashSubstitutionEnabled = false
        tv.placeholder = placeholder
        tv.registerForDraggedTypes([.fileURL])
        tv.delegate = context.coordinator
        scroll.documentView = tv
        context.coordinator.tv = tv
        wire(tv, context.coordinator)
        return scroll
    }

    func updateNSView(_ scroll: NSScrollView, context: Context) {
        context.coordinator.parent = self
        guard let tv = context.coordinator.tv else { return }
        wire(tv, context.coordinator)
        if tv.string != text { tv.string = text; tv.needsDisplay = true }
    }

    private func wire(_ tv: ComposerNSTextView, _ c: Coordinator) {
        tv.placeholder = placeholder
        tv.onSend = { [weak c] in c?.parent.onSend() }
        tv.onImage = { [weak c] in c?.parent.onImage($0) }
        tv.onFiles = { [weak c] in c?.parent.onFiles($0) }
        tv.onCycleMode = { [weak c] in c?.parent.onCycleMode() }
        tv.onMoveSelection = { [weak c] in c?.parent.onMoveSelection($0) ?? false }
        tv.onAcceptSelection = { [weak c] in c?.parent.onAcceptSelection() ?? false }
        tv.onDismissPopup = { [weak c] in c?.parent.onDismissPopup() ?? false }
    }

    final class Coordinator: NSObject, NSTextViewDelegate {
        var parent: ComposerTextView
        weak var tv: ComposerNSTextView?
        init(_ p: ComposerTextView) { parent = p }
        func textDidChange(_ n: Notification) {
            guard let tv else { return }
            parent.text = tv.string
            tv.needsDisplay = true
        }
    }
}

// MARK: - dictation

/// Speech to text through the system recogniser (on-device when the language supports it). Nothing is
/// started until the microphone button is pressed.
@MainActor
final class Dictation: ObservableObject {
    @Published var listening = false
    @Published var note: String?
    private var engine: AVAudioEngine?
    private var request: SFSpeechAudioBufferRecognitionRequest?
    private var task: SFSpeechRecognitionTask?

    static var localeID: String {
        get { UserDefaults.standard.string(forKey: "dictationLocale") ?? (Locale.preferredLanguages.first ?? "en-US") }
        set { UserDefaults.standard.set(newValue, forKey: "dictationLocale") }
    }

    func toggle(base: String, onText: @escaping (String) -> Void) {
        if listening { stop(); return }
        SFSpeechRecognizer.requestAuthorization { status in
            DispatchQueue.main.async {
                guard status == .authorized else {
                    self.note = "Speech recognition is not allowed (System Settings → Privacy & Security)"; return
                }
                AVCaptureDevice.requestAccess(for: .audio) { ok in
                    DispatchQueue.main.async {
                        if ok { self.start(base: base, onText: onText) }
                        else { self.note = "Microphone access is not allowed (System Settings → Privacy & Security)" }
                    }
                }
            }
        }
    }

    private func start(base: String, onText: @escaping (String) -> Void) {
        let locale = Locale(identifier: Dictation.localeID)
        guard let rec = SFSpeechRecognizer(locale: locale), rec.isAvailable else {
            note = "Speech recognition is not available for \(locale.identifier)"; return
        }
        let req = SFSpeechAudioBufferRecognitionRequest()
        req.shouldReportPartialResults = true
        if rec.supportsOnDeviceRecognition { req.requiresOnDeviceRecognition = true }
        let engine = AVAudioEngine()
        let input = engine.inputNode
        let format = input.outputFormat(forBus: 0)
        input.installTap(onBus: 0, bufferSize: 1024, format: format) { buf, _ in req.append(buf) }
        do { try engine.start() } catch { note = "Cannot use the microphone: \(error.localizedDescription)"; return }
        self.engine = engine
        request = req
        listening = true
        note = nil
        let prefix = base.isEmpty || base.hasSuffix(" ") || base.hasSuffix("\n") ? base : base + " "
        task = rec.recognitionTask(with: req) { [weak self] result, error in
            DispatchQueue.main.async {
                if let r = result { onText(prefix + r.bestTranscription.formattedString) }
                if error != nil || result?.isFinal == true { self?.stop() }
            }
        }
    }

    func stop() {
        engine?.stop()
        engine?.inputNode.removeTap(onBus: 0)
        request?.endAudio()
        task?.cancel()
        engine = nil; request = nil; task = nil
        listening = false
    }
}

// MARK: - the composer

struct Composer: View {
    @ObservedObject var ws: Workspace
    @ObservedObject var store: ChatStore
    @Binding var draft: String
    @StateObject private var dictation = Dictation()
    @State private var acIndex = 0
    @State private var dismissedForDraft: String? = nil

    private var canSend: Bool { !draft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }

    private var activeTrigger: ComposerTrigger? {
        guard dismissedForDraft != draft else { return nil }
        return ComposerAutocomplete.detect(in: draft)
    }

    private var slashMatches: [SlashCommand] {
        guard case .slash(let q) = activeTrigger else { return [] }
        return ComposerAutocomplete.matchCommands(q)
    }

    private var mentionMatches: [String] {
        guard case .mention(let q, _) = activeTrigger else { return [] }
        return ComposerAutocomplete.matchFiles(q, in: ws.allFiles, activePath: ws.activePath, limit: 8)
    }

    private var popupCount: Int {
        switch activeTrigger {
        case .slash: return slashMatches.count
        case .mention: return mentionMatches.count
        case nil: return 0
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            quickRepliesStrip
            queueStrip
            chips
            autocompletePopup
            ComposerTextView(text: $draft,
                             placeholder: L("Message, / for commands, @ for files…",
                                            "Сообщение, / команды, @ файлы…"),
                             onSend: send, onImage: { addImage($0) }, onFiles: { addFiles($0) },
                             onCycleMode: { store.mode = store.mode.next },
                             onMoveSelection: moveAutocomplete,
                             onAcceptSelection: acceptAutocomplete,
                             onDismissPopup: dismissAutocomplete)
                .frame(height: 74)
                .help("Enter — send (or queue while busy) · Shift+Enter — new line · Shift+Tab — next mode")
                .padding(4)
                .background(Palette.field, in: RoundedRectangle(cornerRadius: 10))
                .overlay(RoundedRectangle(cornerRadius: 10).stroke(Palette.hairline))
                .onChange(of: draft) { newVal in
                    acIndex = 0
                    if dismissedForDraft != newVal { dismissedForDraft = nil }
                }
            HStack(spacing: 12) {
                Menu {
                    Button("File from disk…") { pickFiles(images: false) }
                    Button("Image…") { pickFiles(images: true) }
                    Button("Current file" + (ws.activePath.map { " — " + PathTools.displayName($0) } ?? "")) {
                        if let p = ws.activePath { ws.attach(p) }
                    }.disabled(ws.activePath == nil)
                } label: { Label("Attach", systemImage: "paperclip") }
                    .menuStyle(.borderlessButton).fixedSize()
                Button { dictation.toggle(base: draft) { draft = $0 } } label: {
                    Image(systemName: dictation.listening ? "mic.fill" : "mic")
                        .foregroundColor(dictation.listening ? .red : .secondary)
                }.buttonStyle(.plain).help(dictation.listening ? "Stop dictation" : "Dictate (\(Dictation.localeID))")
                Button { store.web.toggle() } label: {
                    Image(systemName: "globe").foregroundColor(store.web ? Palette.accent : .secondary)
                }.buttonStyle(.plain)
                    .help(store.web ? "Web search is on: the assistant may search the internet and read pages (click to turn off)"
                                    : "Let the assistant search the internet and read web pages")
                if AppHost.enabled(.knowledge) {
                    KnowledgePicker(choice: Binding(get: { store.knowledgeChoice }, set: { store.knowledgeChoice = $0 }),
                                    tint: Palette.accent, dim: .secondary,
                                    addToChat: { pickKnowledgeFiles() }, clearChat: { store.clearKnowledgeFiles() })
                }
                Spacer()
                if let phase = store.planPhase {
                    Text(phase).font(.caption).foregroundColor(.secondary)
                        .padding(.horizontal, 8).padding(.vertical, 3)
                        .background(Palette.field, in: Capsule()).overlay(Capsule().stroke(Palette.hairline))
                }
                contextButton
                effortButton
                modeButton
                if store.busy {
                    if canSend {
                        Button(action: send) {
                            Label(L("Queue", "В очередь"), systemImage: "clock.arrow.circlepath")
                        }
                        .buttonStyle(.bordered)
                        .help(L("Send automatically after the current reply finishes (Enter)",
                                "Отправить автоматически после завершения текущего ответа (Enter)"))
                        Button(action: forceSend) {
                            Label(L("Now", "Сейчас"), systemImage: "bolt.fill")
                        }
                        .buttonStyle(.borderedProminent).tint(Palette.send)
                        .help(L("Stop the current reply and send this message immediately",
                                "Прервать текущий ответ и отправить это сообщение немедленно"))
                    }
                    Button("Stop") { store.stop() }.buttonStyle(.bordered)
                } else {
                    if store.canRetry, !canSend {           // a stopped/failed/unfinished turn, nothing typed yet
                        Button { store.retry() } label: { Label("Retry", systemImage: "arrow.clockwise") }
                            .buttonStyle(.bordered).help("Ask the last message again")
                    }
                    Button(action: send) {
                        Label("Send", systemImage: "arrow.up").labelStyle(.titleAndIcon)
                    }
                    .buttonStyle(.borderedProminent).tint(Palette.send).disabled(!canSend)
                }
            }.font(.callout)
            if let n = dictation.note { Text(n).font(.caption).foregroundColor(Palette.yellow) }
        }.padding(10).background(Palette.panel)
    }

    @ViewBuilder
    private var quickRepliesStrip: some View {
        let replies = store.suggestedReplies
        if !replies.isEmpty {
            ScrollView(.horizontal, showsIndicators: false) {
                HStack(spacing: 6) {
                    ForEach(replies) { reply in
                        Button { store.send(reply.prompt) } label: {
                            HStack(spacing: 5) {
                                Text(reply.label)
                                Image(systemName: "arrow.right").font(.system(size: 10, weight: .semibold))
                            }
                            .font(.caption.weight(.medium))
                            .foregroundColor(Palette.accent)
                            .padding(.horizontal, 10)
                            .padding(.vertical, 5)
                            .background(Palette.accent.opacity(0.13), in: Capsule())
                            .overlay(Capsule().stroke(Palette.accent.opacity(0.35), lineWidth: 1))
                            .contentShape(Capsule())
                        }
                        .buttonStyle(.plain)
                        .help(reply.prompt)
                    }
                }
            }
        }
    }

    @ViewBuilder
    private var queueStrip: some View {
        if !store.queuedMessages.isEmpty {
            VStack(alignment: .leading, spacing: 4) {
                ForEach(Array(store.queuedMessages.enumerated()), id: \.offset) { idx, text in
                    HStack(spacing: 6) {
                        Image(systemName: "clock").font(.caption2).foregroundColor(Palette.accent)
                        Text(L("Queued:", "В очереди:")).font(.caption).foregroundColor(.secondary)
                        Text(text).font(.caption).lineLimit(1).truncationMode(.tail)
                        Spacer(minLength: 4)
                        Button { store.sendQueuedNow(at: idx) } label: {
                            Image(systemName: "bolt.fill").font(.caption2)
                        }.buttonStyle(.plain).foregroundColor(Palette.accent)
                            .help(L("Send now (interrupt current reply)", "Отправить сейчас (прервать текущий ответ)"))
                        Button { store.removeQueued(at: idx) } label: {
                            Image(systemName: "xmark.circle.fill").font(.caption)
                        }.buttonStyle(.plain).foregroundColor(.secondary)
                            .help(L("Remove from queue", "Убрать из очереди"))
                    }
                    .padding(.horizontal, 8).padding(.vertical, 4)
                    .background(Palette.field, in: RoundedRectangle(cornerRadius: 6))
                    .overlay(RoundedRectangle(cornerRadius: 6).stroke(Palette.hairline))
                }
            }
        }
    }

    // MARK: the modes control (replaces the Think / Auto / Images checkboxes)

    @State private var showModes = false

    /// A ring for how full the context window is; a click compacts the conversation.
    @ViewBuilder private var contextButton: some View {
        let used = store.contextTokens
        if let f = ContextMeter.fraction(used: used, limit: ws.engine?.context) {
            let color: Color = { switch ContextMeter.level(f) {
                case .ok: return Palette.accent
                case .warn: return Palette.yellow
                case .full: return Palette.magenta } }()
            Button { store.compact() } label: {
                ZStack {
                    Circle().stroke(Color.primary.opacity(0.18), lineWidth: 2.5).frame(width: 17, height: 17)
                    Circle().trim(from: 0, to: max(0.02, f)).stroke(color, style: StrokeStyle(lineWidth: 2.5, lineCap: .round))
                        .rotationEffect(.degrees(-90))
                        .frame(width: 17, height: 17)
                    if store.compacting { ProgressView().controlSize(.mini).scaleEffect(0.6) }
                }
                .frame(width: 24, height: 24)
                .contentShape(Circle())
            }
            .buttonStyle(.plain).disabled(store.busy || store.compacting)
            .help("Context ≈ \(ContextMeter.short(used)) of \(ContextMeter.short(ws.engine?.context ?? 0)) tokens "
                  + "(\(Int((f * 100).rounded())) %). Click to compact the earlier conversation into a short note.")
        }
    }

    private var effortPositions: [String] {
        let levels = ws.remoteURL == nil ? (ws.engine?.efforts ?? []) : []
        let thinking = ws.engine?.thinking_supported ?? false
        return EffortScale.positions(levels: levels, supportsThinking: thinking)
    }

    private func shortEffortLabel(_ pos: String) -> String {
        switch pos {
        case "off": return L("Off", "Выкл")
        case "on": return L("On", "Вкл")
        case "low": return L("Low", "Низк")
        case "medium": return L("Med", "Сред")
        case "high": return L("High", "Выс")
        case "xhigh": return "Max"
        default: return pos.prefix(1).uppercased() + pos.dropFirst()
        }
    }

    @ViewBuilder
    private var effortButton: some View {
        let pos = effortPositions
        if !pos.isEmpty {
            let current = EffortScale.position(think: store.think, effort: store.effort, among: pos)
            let active = current != "off"
            Button {
                let idx = pos.firstIndex(of: current) ?? 0
                let next = pos[(idx + 1) % pos.count]
                let s = EffortScale.setting(for: next)
                store.think = s.think
                store.effort = s.effort
            } label: {
                HStack(spacing: 4) {
                    Image(systemName: "brain").font(.system(size: 11))
                    Text(shortEffortLabel(current)).font(.caption.weight(.medium))
                }
                .foregroundColor(active ? Palette.accent : .secondary)
                .padding(.horizontal, 8).padding(.vertical, 4)
                .background(active ? Palette.accent.opacity(0.14) : Palette.field, in: RoundedRectangle(cornerRadius: 8))
                .overlay(RoundedRectangle(cornerRadius: 8).stroke(active ? Palette.accent.opacity(0.4) : Palette.hairline))
                .contentShape(RoundedRectangle(cornerRadius: 8))
            }
            .buttonStyle(.plain)
            .help(L("Reasoning effort (click to cycle)", "Уровень размышлений / Effort (нажмите для переключения)"))
        }
    }

    private var modeButton: some View {
        Button { showModes.toggle() } label: {
            HStack(spacing: 5) {
                Image(systemName: store.mode.symbol)
                Text(store.mode.short)
            }
            .font(.callout).padding(.horizontal, 9).padding(.vertical, 4)
            .background(Palette.field, in: RoundedRectangle(cornerRadius: 8))
            .overlay(RoundedRectangle(cornerRadius: 8).stroke(Palette.hairline))
        }
        .buttonStyle(.plain)
        .help("Mode and reasoning effort (Shift+Tab switches the mode)")
        .popover(isPresented: $showModes, arrowEdge: .top) { ModesPanel(ws: ws, store: store, shown: $showModes) }
    }

    private var chips: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 6) {
                ForEach(ws.attachments, id: \.self) { p in
                    chip(icon: "doc.text", title: PathTools.displayName(p)) { ws.detach(p) }
                }
                ForEach(ws.inline) { f in chip(icon: "doc.badge.plus", title: f.name) { ws.inline.removeAll { $0.id == f.id } } }
                ForEach(ws.pictures) { p in
                    HStack(spacing: 4) {
                        Image(nsImage: p.thumb).resizable().scaledToFit().frame(height: 22).clipShape(RoundedRectangle(cornerRadius: 3))
                        Text(p.name).font(.caption).lineLimit(1)
                        Button { ws.pictures.removeAll { $0.id == p.id } } label: { Image(systemName: "xmark.circle.fill") }.buttonStyle(.plain)
                    }.padding(.horizontal, 6).padding(.vertical, 3).background(Palette.accent.opacity(0.15), in: Capsule())
                }
            }
        }.frame(height: ws.attachments.isEmpty && ws.inline.isEmpty && ws.pictures.isEmpty ? 0 : 28)
    }

    private func chip(icon: String, title: String, remove: @escaping () -> Void) -> some View {
        HStack(spacing: 4) {
            Image(systemName: icon).font(.caption)
            Text(title).font(.caption).lineLimit(1)
            Button(action: remove) { Image(systemName: "xmark.circle.fill") }.buttonStyle(.plain)
        }.padding(.horizontal, 8).padding(.vertical, 3).background(Palette.accent.opacity(0.15), in: Capsule())
    }

    @ViewBuilder
    private var autocompletePopup: some View {
        if let trigger = activeTrigger {
            switch trigger {
            case .slash:
                let items = slashMatches
                if !items.isEmpty {
                    let selected = min(max(0, acIndex), items.count - 1)
                    VStack(alignment: .leading, spacing: 2) {
                        HStack {
                            Text(L("Commands", "Быстрые команды")).font(.caption2.weight(.semibold)).foregroundColor(.secondary)
                            Spacer()
                            Text("↑↓ · Tab/Enter · Esc").font(.system(size: 10, design: .monospaced)).foregroundColor(.secondary.opacity(0.75))
                        }
                        .padding(.horizontal, 8).padding(.top, 4).padding(.bottom, 2)
                        ScrollView {
                            VStack(alignment: .leading, spacing: 2) {
                                ForEach(Array(items.enumerated()), id: \.element.id) { idx, cmd in
                                    Button { runSlashCommand(cmd) } label: {
                                        HStack(spacing: 8) {
                                            Image(systemName: cmd.icon)
                                                .font(.system(size: 12))
                                                .foregroundColor(idx == selected ? Palette.accent : .secondary)
                                                .frame(width: 18)
                                            Text(cmd.id)
                                                .font(.system(size: 12.5, weight: .semibold, design: .monospaced))
                                                .foregroundColor(.primary)
                                            Text(L(cmd.subtitleEn, cmd.subtitleRu))
                                                .font(.caption)
                                                .foregroundColor(.secondary)
                                                .lineLimit(1)
                                            Spacer()
                                        }
                                        .padding(.horizontal, 8).padding(.vertical, 5)
                                        .frame(maxWidth: .infinity, alignment: .leading)
                                        .background(idx == selected ? Palette.accent.opacity(0.16) : Color.clear,
                                                    in: RoundedRectangle(cornerRadius: 6))
                                        .contentShape(Rectangle())
                                    }
                                    .buttonStyle(.plain)
                                }
                            }
                            .padding(.horizontal, 4).padding(.bottom, 4)
                        }
                        .frame(maxHeight: 200)
                    }
                    .background(Palette.panel, in: RoundedRectangle(cornerRadius: 10))
                    .overlay(RoundedRectangle(cornerRadius: 10).stroke(Palette.hairline))
                }
            case .mention(_, let startOffset):
                let files = mentionMatches
                if !files.isEmpty {
                    let selected = min(max(0, acIndex), files.count - 1)
                    VStack(alignment: .leading, spacing: 2) {
                        HStack {
                            Text(L("Attach project file", "Прикрепить файл проекта")).font(.caption2.weight(.semibold)).foregroundColor(.secondary)
                            Spacer()
                            Text("↑↓ · Tab/Enter · Esc").font(.system(size: 10, design: .monospaced)).foregroundColor(.secondary.opacity(0.75))
                        }
                        .padding(.horizontal, 8).padding(.top, 4).padding(.bottom, 2)
                        ScrollView {
                            VStack(alignment: .leading, spacing: 2) {
                                ForEach(Array(files.enumerated()), id: \.element) { idx, path in
                                    let fileName = (path as NSString).lastPathComponent
                                    let folder = (path as NSString).deletingLastPathComponent
                                    let already = ws.attachments.contains(path)
                                    Button { pickMentionFile(path, startOffset: startOffset) } label: {
                                        HStack(spacing: 8) {
                                            Image(systemName: "doc.text")
                                                .font(.system(size: 12))
                                                .foregroundColor(idx == selected ? Palette.accent : .secondary)
                                                .frame(width: 16)
                                            Text(fileName)
                                                .font(.system(size: 12.5, weight: .medium))
                                                .foregroundColor(.primary)
                                            if !folder.isEmpty {
                                                Text(folder)
                                                    .font(.system(size: 11, design: .monospaced))
                                                    .foregroundColor(.secondary)
                                                    .lineLimit(1)
                                                    .truncationMode(.head)
                                            }
                                            Spacer()
                                            if already {
                                                Image(systemName: "checkmark.circle.fill")
                                                    .font(.caption)
                                                    .foregroundColor(Palette.accent)
                                            }
                                        }
                                        .padding(.horizontal, 8).padding(.vertical, 5)
                                        .frame(maxWidth: .infinity, alignment: .leading)
                                        .background(idx == selected ? Palette.accent.opacity(0.16) : Color.clear,
                                                    in: RoundedRectangle(cornerRadius: 6))
                                        .contentShape(Rectangle())
                                    }
                                    .buttonStyle(.plain)
                                }
                            }
                            .padding(.horizontal, 4).padding(.bottom, 4)
                        }
                        .frame(maxHeight: 200)
                    }
                    .background(Palette.panel, in: RoundedRectangle(cornerRadius: 10))
                    .overlay(RoundedRectangle(cornerRadius: 10).stroke(Palette.hairline))
                }
            }
        }
    }

    private func moveAutocomplete(_ delta: Int) -> Bool {
        let n = popupCount
        guard n > 0 else { return false }
        acIndex = (acIndex + delta + n) % n
        return true
    }

    private func dismissAutocomplete() -> Bool {
        guard popupCount > 0 else { return false }
        dismissedForDraft = draft
        return true
    }

    private func acceptAutocomplete() -> Bool {
        guard let trigger = activeTrigger else { return false }
        switch trigger {
        case .slash:
            let items = slashMatches
            guard !items.isEmpty else { return false }
            let idx = min(max(0, acIndex), items.count - 1)
            runSlashCommand(items[idx])
            return true
        case .mention(_, let startOffset):
            let files = mentionMatches
            guard !files.isEmpty else { return false }
            let idx = min(max(0, acIndex), files.count - 1)
            pickMentionFile(files[idx], startOffset: startOffset)
            return true
        }
    }

    private func pickMentionFile(_ path: String, startOffset: Int) {
        ws.attach(path)
        draft = ComposerAutocomplete.replaceMention(in: draft, startOffset: startOffset, with: path)
        dismissedForDraft = nil
        acIndex = 0
    }

    private func runSlashCommand(_ cmd: SlashCommand) {
        draft = ""
        dismissedForDraft = nil
        acIndex = 0
        switch cmd.id {
        case "/compact":
            store.compact()
        case "/clear":
            if let id = store.currentID { store.clearChat(id) }
        case "/new":
            store.newChat()
        case "/auto":
            store.mode = .auto
            ws.say(L("Mode: Auto", "Режим: Auto"))
        case "/plan":
            store.mode = .plan
            ws.say(L("Mode: Plan", "Режим: Plan"))
        case "/manual":
            store.mode = .manual
            ws.say(L("Mode: Manual", "Режим: Manual"))
        case "/web":
            store.web.toggle()
            ws.say(store.web ? L("Web search enabled", "Поиск в интернете включён")
                             : L("Web search disabled", "Поиск в интернете выключен"))
        case "/effort":
            let pos = effortPositions
            if pos.isEmpty {
                ws.say(L("Current model does not support Effort switching",
                         "Текущая модель не поддерживает переключение Effort"))
            } else {
                let current = EffortScale.position(think: store.think, effort: store.effort, among: pos)
                let idx = pos.firstIndex(of: current) ?? 0
                let next = pos[(idx + 1) % pos.count]
                let s = EffortScale.setting(for: next)
                store.think = s.think; store.effort = s.effort
                ws.say("Effort: \(shortEffortLabel(next))")
            }
        case "/retry":
            if store.canRetry { store.retry() }
            else { ws.say(L("Nothing to retry", "Нечего повторять")) }
        case "/stop":
            store.stop()
        case "/skills":
            store.send("/skills")
        case "/help":
            let list = SlashCommands.all.map(\.id).joined(separator: "  ")
            ws.say(L("Commands: \(list)  ·  Type @ to attach files",
                     "Команды: \(list)  ·  Введите @ для прикрепления файлов"))
        default:
            break
        }
    }

    private func send() {
        guard canSend else { return }
        if dictation.listening { dictation.stop() }
        let trimmed = draft.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if let exact = SlashCommands.all.first(where: { $0.id == trimmed }) {
            runSlashCommand(exact)
            return
        }
        if store.busy {
            store.enqueue(draft)
            draft = ""
            return
        }
        if let bad = ws.unreadableAttachment() {   // a document that cannot be read: do not send, keep the text
            ws.say("Can't read \(bad) — nothing was sent. Remove or fix the file and try again.", bad: true)
            return
        }
        store.send(draft)
        draft = ""
    }

    private func forceSend() {
        guard canSend else { return }
        if dictation.listening { dictation.stop() }
        if let bad = ws.unreadableAttachment() {
            ws.say("Can't read \(bad) — nothing was sent. Remove or fix the file and try again.", bad: true)
            return
        }
        store.sendNow(draft)
        draft = ""
    }

    private func addFiles(_ urls: [URL]) { for u in urls { ws.addAttachment(from: u) } }
    private func addImage(_ img: NSImage) { ws.addPastedImage(img) }

    private func pickFiles(images: Bool) {
        let p = NSOpenPanel()
        p.allowsMultipleSelection = true
        p.canChooseDirectories = false
        p.prompt = "Attach"
        if images { p.allowedContentTypes = [.png, .jpeg, .gif, .webP, .heic, .tiff, .bmp] }
        if p.runModal() == .OK { addFiles(p.urls) }
    }

    /// Documents for this chat's knowledge (PDFs, manuals…): indexed and searched per message, not inlined.
    private func pickKnowledgeFiles() {
        let p = NSOpenPanel()
        p.allowsMultipleSelection = true
        p.canChooseDirectories = true
        p.prompt = "Add to Chat"
        p.message = "Indexed for this chat only; removed from the index when the chat is deleted."
        if p.runModal() == .OK { store.addKnowledgeFiles(p.urls.map(\.path)) }
    }
}

// MARK: - the Modes popover

private struct KeyCap: View {
    let text: String
    var body: some View {
        Text(text).font(.system(size: 11, weight: .medium, design: .rounded))
            .padding(.horizontal, 5).padding(.vertical, 1)
            .background(Palette.field, in: RoundedRectangle(cornerRadius: 4))
            .overlay(RoundedRectangle(cornerRadius: 4).stroke(Palette.hairline))
    }
}

struct ModesPanel: View {
    @ObservedObject var ws: Workspace
    @ObservedObject var store: ChatStore
    @Binding var shown: Bool

    private var positions: [String] {
        let levels = ws.remoteURL == nil ? (ws.engine?.efforts ?? []) : []
        let thinking = ws.engine?.thinking_supported ?? false
        return EffortScale.positions(levels: levels, supportsThinking: thinking)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text("Modes").foregroundColor(.secondary)
                Spacer()
                KeyCap(text: "⇧"); Text("+").foregroundColor(.secondary); KeyCap(text: "tab")
                Text("to switch").foregroundColor(.secondary)
            }.font(.callout).padding(.horizontal, 10).padding(.top, 6).padding(.bottom, 4)

            ForEach(AgentMode.allCases) { m in
                Button { store.mode = m; shown = false } label: {
                    HStack(alignment: .top, spacing: 10) {
                        Image(systemName: m.symbol).frame(width: 22).padding(.top, 2)
                        VStack(alignment: .leading, spacing: 1) {
                            Text(m.title)
                            Text(m.detail).font(.caption).foregroundColor(.secondary)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                        Spacer(minLength: 4)
                        if m == store.mode { Image(systemName: "checkmark").foregroundColor(.primary) }
                    }
                    .padding(.horizontal, 10).padding(.vertical, 7).contentShape(Rectangle())
                    .background(m == store.mode ? Color.primary.opacity(0.10) : Color.clear, in: RoundedRectangle(cornerRadius: 8))
                }.buttonStyle(.plain)
            }

            if !positions.isEmpty {
                Divider().padding(.vertical, 4)
                effortRow
            }
            if ws.engine?.vision_capable == true {
                Divider().padding(.vertical, 4)
                HStack {
                    Image(systemName: "photo").frame(width: 22)
                    Text("Images")
                    Spacer()
                    if ws.visionSwitching { ProgressView().controlSize(.mini) }
                    Toggle("", isOn: Binding(get: { ws.engine?.vision == true }, set: { ws.setVision($0) }))
                        .toggleStyle(.switch).labelsHidden().controlSize(.small).disabled(ws.visionSwitching)
                }
                .padding(.horizontal, 10).padding(.vertical, 4)
                .help("Image input for this model (switching restarts the model, ~10 s)")
            }
        }
        .padding(8).frame(width: 340)
    }

    private func effortLabel(_ p: String) -> String {
        switch p {
        case "off": return L("Off", "Выкл")
        case "on": return L("On", "Вкл")
        case "low": return L("Low", "Низк")
        case "medium": return L("Med", "Сред")
        case "high": return L("High", "Выс")
        case "xhigh": return "Max"
        default: return p.prefix(1).uppercased() + p.dropFirst()
        }
    }

    private var effortRow: some View {
        let pos = positions
        let current = EffortScale.position(think: store.think, effort: store.effort, among: pos)
        return HStack(spacing: 8) {
            Image(systemName: "brain").frame(width: 22)
            Text("Effort")
            Spacer(minLength: 4)
            HStack(spacing: 4) {
                ForEach(pos, id: \.self) { p in
                    let selected = p == current
                    Button {
                        let s = EffortScale.setting(for: p)
                        store.think = s.think; store.effort = s.effort
                    } label: {
                        Text(effortLabel(p))
                            .font(.caption.weight(selected ? .semibold : .regular))
                            .foregroundColor(selected ? .white : .secondary)
                            .padding(.horizontal, 8)
                            .padding(.vertical, 4)
                            .background(selected ? Palette.accent : Color.clear, in: Capsule())
                            .contentShape(Capsule())
                    }.buttonStyle(.plain).help(p == "off" ? "No reasoning" : "Reasoning: \(p)")
                }
            }
            .padding(2)
            .background(Palette.field, in: Capsule())
            .overlay(Capsule().stroke(Palette.hairline))
        }
        .padding(.horizontal, 10).padding(.vertical, 4)
    }
}
