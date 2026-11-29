// Preview: a small browser pane for the page you are editing (an .html file, or a dev server on localhost).
// An optional module — the web view is created only when the tab is first shown, then kept (switching tabs does not
// reload the page). The assistant drives this same page when it checks a web interface (`agentDriver`), so the
// user watches every click; see app/core/PageDriver.swift.
import AppKit
import SwiftUI
import WebKit

@MainActor
final class PreviewModel: ObservableObject {
    @Published var address = ""
    @Published var title = ""
    @Published var canBack = false
    @Published var canForward = false
    @Published var loading = false
    /// Whether the assistant is driving the page right now (the panel says so).
    @Published var driven = false
    private(set) var web: WKWebView?
    private var delegate: PreviewDelegate?
    private(set) var driver: PageDriver?
    private(set) var projectRoot = ""

    /// The page, created once and kept: the tab can come and go without the page reloading.
    func ensureWeb() -> WKWebView {
        if let web { return web }
        let cfg = WKWebViewConfiguration()
        cfg.websiteDataStore = .nonPersistent()               // a preview keeps no cookies or history of its own
        let w = WKWebView(frame: .zero, configuration: cfg)
        let d = PreviewDelegate(self)
        w.navigationDelegate = d
        w.allowsBackForwardNavigationGestures = true
        web = w
        delegate = d
        return w
    }

    /// The assistant's handle on this page: clicks flash on screen, the page keeps the size the user gave it.
    func agentDriver() -> PageDriver {
        if let driver { return driver }
        let d = PageDriver(web: ensureWeb())
        d.flash = true
        web?.uiDelegate = d                                    // dialogs answer themselves while it drives
        driver = d
        return d
    }

    func configure(root: String) { projectRoot = root }

    /// A project file is loaded from disk (with read access to the whole project, so relative CSS/JS/images
    /// resolve); anything else is treated as a web address.
    func load(_ text: String) {
        guard let web else { return }
        let t = text.trimmingCharacters(in: .whitespaces)
        guard !t.isEmpty else { return }
        let local = t.hasPrefix("/") ? t : projectRoot + "/" + t
        if !t.contains("://"), FileManager.default.fileExists(atPath: local) {
            let url = URL(fileURLWithPath: local)
            web.loadFileURL(url, allowingReadAccessTo: URL(fileURLWithPath: projectRoot.isEmpty ? url.deletingLastPathComponent().path : projectRoot))
            address = url.path
            return
        }
        var s = t
        if !s.contains("://") { s = (s.hasPrefix("localhost") || s.hasPrefix("127.") ? "http://" : "https://") + s }
        guard let url = URL(string: s) else { return }
        web.load(URLRequest(url: url))
        address = s
    }

    func reload() { web?.reload() }
    func back() { web?.goBack() }
    func forward() { web?.goForward() }
    func openExternally() {
        guard let u = web?.url else { return }
        NSWorkspace.shared.open(u)
    }
}

struct WebSurface: NSViewRepresentable {
    @ObservedObject var model: PreviewModel

    func makeNSView(context: Context) -> WKWebView { model.ensureWeb() }
    func updateNSView(_ web: WKWebView, context: Context) {}
}

/// The page's navigation: the toolbar state, the "cannot open" page — and, while the assistant drives it, the same
/// events for its PageDriver (the explanation page's own loading is not passed on: it would hide the real error).
@MainActor
final class PreviewDelegate: NSObject, WKNavigationDelegate {
    unowned let model: PreviewModel
    private var explaining = false             // the "Cannot open the page" page is loading
    init(_ m: PreviewModel) { model = m }

    func webView(_ w: WKWebView, didStartProvisionalNavigation n: WKNavigation!) {
        model.loading = true
        if !explaining { model.driver?.navStarted() }
    }
    func webView(_ w: WKWebView, decidePolicyFor navigationResponse: WKNavigationResponse,
                 decisionHandler: @escaping (WKNavigationResponsePolicy) -> Void) {
        if !explaining, navigationResponse.isForMainFrame, let r = navigationResponse.response as? HTTPURLResponse {
            model.driver?.navResponse(r.statusCode)
        }
        decisionHandler(.allow)
    }
    func webView(_ w: WKWebView, didFinish n: WKNavigation!) {
        model.loading = false
        model.title = w.title ?? ""
        model.canBack = w.canGoBack
        model.canForward = w.canGoForward
        if explaining { explaining = false; return }
        if let u = w.url { model.address = u.isFileURL ? u.path : u.absoluteString }
        model.driver?.navFinished()
    }
    func webView(_ w: WKWebView, didFail n: WKNavigation!, withError e: Error) {
        model.loading = false
        if explaining { explaining = false; return }
        model.driver?.navFailed(e.localizedDescription)
    }
    func webView(_ w: WKWebView, didFailProvisionalNavigation n: WKNavigation!, withError e: Error) {
        model.loading = false
        if explaining { explaining = false; return }
        model.driver?.navFailed(e.localizedDescription)
        explaining = true
        let page = "<html><body style=\"font:15px -apple-system;padding:2em;color:#888\"><h3>Cannot open the page</h3>"
            + "<p>\(e.localizedDescription)</p><p>Is the dev server running?</p></body></html>"
        w.loadHTMLString(page, baseURL: nil)
    }
    func webViewWebContentProcessDidTerminate(_ w: WKWebView) { model.driver?.navFailed("the page's web process crashed") }
}

struct PreviewPanel: View {
    @ObservedObject var ws: Workspace
    @ObservedObject var model: PreviewModel
    @State private var field = ""

    init(ws: Workspace) {
        self.ws = ws
        self.model = ws.preview
    }

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 8) {
                Button { model.back() } label: { Image(systemName: "chevron.left") }.disabled(!model.canBack).buttonStyle(.plain)
                Button { model.forward() } label: { Image(systemName: "chevron.right") }.disabled(!model.canForward).buttonStyle(.plain)
                Button { model.reload() } label: { Image(systemName: "arrow.clockwise") }.buttonStyle(.plain)
                TextField("File in the project, or http://localhost:3000", text: $field)
                    .textFieldStyle(.roundedBorder)
                    .onSubmit { model.load(field) }
                Button("Current file") {
                    if let p = ws.activePath { field = p; model.load(p) }
                }.disabled(ws.activePath == nil).help("Show the file that is open in the editor")
                Button { model.openExternally() } label: { Image(systemName: "safari") }.buttonStyle(.plain).help("Open in the browser")
                if model.loading { ProgressView().controlSize(.mini) }
                if model.driven {
                    Label("Assistant", systemImage: "cursorarrow.click.2").font(.caption).foregroundColor(Palette.accent)
                        .help("The assistant is checking this page: its clicks flash here")
                }
            }.padding(.horizontal, 10).padding(.vertical, 5).background(Palette.panel)
            Divider()
            WebSurface(model: model)
        }
        .onAppear {
            model.configure(root: (ws.root as NSString).resolvingSymlinksInPath)
            if field.isEmpty, let p = ws.activePath, p.lowercased().hasSuffix(".html") || p.lowercased().hasSuffix(".htm") {
                field = p
                DispatchQueue.main.async { model.load(p) }
            }
        }
        // a saved file that is the one on show: reload (a dev server does its own hot reload)
        .onChange(of: ws.saveTick) { _ in
            let shown = model.address
            if !shown.isEmpty, shown.hasPrefix("/") || !shown.contains("://") { model.reload() }
        }
        .onChange(of: model.address) { a in if field != a { field = a } }
    }
}
