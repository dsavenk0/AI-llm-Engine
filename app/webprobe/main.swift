// webprobe — a hidden WebKit page a coding agent can drive, to check the web interface it is building.
//
// One WKWebView in a window that is never shown: no Dock icon, no focus taken, nothing on screen. It reads JSON
// requests, one per line on stdin, and answers each with one JSON line on stdout (harness/browse.py runs it):
//
//   {"id": 1, "cmd": "open", "url": "http://localhost:3000", "width": 1280, "height": 800}
//   {"id": 2, "cmd": "snapshot"}                         the page as text + its interactive elements, refs e1, e2…
//   {"id": 3, "cmd": "click", "ref": "e4"}
//   {"id": 4, "cmd": "type", "ref": "e7", "text": "hello", "submit": true}
//   {"id": 5, "cmd": "press", "key": "Escape"}           Enter Tab Escape Arrow* PageUp PageDown Home End Backspace
//   {"id": 6, "cmd": "scroll", "dy": 600}  or  {"cmd": "scroll", "ref": "e9"}
//   {"id": 7, "cmd": "back"}   {"cmd": "reload"}   {"cmd": "resize", "width": 390, "height": 844}
//   {"id": 8, "cmd": "screenshot", "path": "/tmp/x.png", "full": false}
//
// Every answer carries what the page logged since the previous one: console errors and warnings, uncaught
// exceptions, failed requests (`events`). Elements are addressed only by the refs of the latest snapshot — the
// agent never sends code or selectors. Cookies and storage live in memory only and vanish with the process.
import AppKit
import Foundation
import WebKit

setvbuf(stdout, nil, _IOLBF, 0)

func emit(_ obj: [String: Any]) {
    guard let data = try? JSONSerialization.data(withJSONObject: obj),
          let line = String(data: data, encoding: .utf8) else { return }
    FileHandle.standardOutput.write((line + "\n").data(using: .utf8)!)
}

// Injected before any page script: collects what the page reports, for the agent to see.
let collector = """
(() => {
  if (window.__probe) return;
  const q = []; window.__probe = { take: () => q.splice(0, q.length) };
  const push = (kind, text) => { if (q.length < 200) q.push({ kind, text: String(text).slice(0, 500) }); };
  const fmt = a => a.map(x => { try { return typeof x === 'string' ? x : (x instanceof Error ? (x.stack || x.message) : JSON.stringify(x)); } catch (e) { return String(x); } }).join(' ');
  for (const level of ['error', 'warn']) {
    const orig = console[level].bind(console);
    console[level] = (...a) => { push('console.' + level, fmt(a)); orig(...a); };
  }
  window.addEventListener('error', e => {
    if (e.target && e.target !== window && (e.target.src || e.target.href))
      push('resource', 'failed to load ' + (e.target.src || e.target.href));
    else push('exception', (e.message || 'error') + (e.filename ? ' at ' + e.filename + ':' + e.lineno : ''));
  }, true);
  window.addEventListener('unhandledrejection', e => push('exception', 'unhandled rejection: ' + fmt([e.reason])));
  const f = window.fetch;
  if (f) window.fetch = (...a) => f(...a).then(r => { if (!r.ok) push('request', r.status + ' ' + (a[0] && a[0].url || a[0])); return r; },
                                         err => { push('request', 'failed ' + (a[0] && a[0].url || a[0]) + ': ' + err); throw err; });
  const open = XMLHttpRequest.prototype.open, send = XMLHttpRequest.prototype.send;
  XMLHttpRequest.prototype.open = function (m, u, ...r) { this.__u = u; return open.call(this, m, u, ...r); };
  XMLHttpRequest.prototype.send = function (...a) {
    this.addEventListener('loadend', () => { if (this.status === 0 || this.status >= 400) push('request', (this.status || 'failed') + ' ' + this.__u); });
    return send.apply(this, a);
  };
})();
"""

// The page as the agent reads it: visible text and every interactive element, each tagged with a fresh ref.
let snapshotJS = """
(() => {
  const MAX_TEXT = 6000, MAX_EL = 150;
  document.querySelectorAll('[data-probe-ref]').forEach(e => e.removeAttribute('data-probe-ref'));
  const collapse = s => (s || '').replace(/\\s+/g, ' ').trim();
  const visible = el => {
    const r = el.getBoundingClientRect(); if (r.width < 1 || r.height < 1) return false;
    const s = getComputedStyle(el); return s.visibility !== 'hidden' && s.display !== 'none' && Number(s.opacity) > 0.01;
  };
  const roleOf = el => {
    const r = el.getAttribute('role'); if (r) return r;
    const t = el.tagName.toLowerCase(), type = (el.getAttribute('type') || '').toLowerCase();
    if (t === 'a') return 'link'; if (t === 'button' || t === 'summary') return 'button';
    if (t === 'select') return 'combobox'; if (t === 'textarea') return 'textbox';
    if (t === 'input') return ({checkbox: 'checkbox', radio: 'radio', submit: 'button', button: 'button', reset: 'button',
                               range: 'slider', file: 'file'})[type] || 'textbox';
    if (el.isContentEditable) return 'textbox';
    return 'clickable';
  };
  const nameOf = el => {
    const by = el.getAttribute('aria-labelledby');
    if (by) { const s = by.split(/\\s+/).map(i => document.getElementById(i)).filter(Boolean).map(e => e.textContent).join(' '); if (collapse(s)) return collapse(s); }
    const aria = el.getAttribute('aria-label'); if (collapse(aria)) return collapse(aria);
    if (el.labels && el.labels.length) return collapse(Array.from(el.labels).map(l => l.textContent).join(' '));
    const t = el.tagName.toLowerCase();
    if (t === 'input' && ['submit', 'button', 'reset'].includes(el.type)) return collapse(el.value);
    const text = collapse(el.innerText || el.textContent); if (text) return text;
    return collapse(el.getAttribute('title') || el.getAttribute('placeholder') || el.getAttribute('alt') ||
                    (el.querySelector('img[alt]') || {}).alt || el.getAttribute('name') || '');
  };
  const sel = 'a[href],button,input:not([type=hidden]),select,textarea,summary,[role=button],[role=link],[role=checkbox],' +
              '[role=radio],[role=tab],[role=menuitem],[role=switch],[role=option],[role=combobox],[role=textbox],' +
              '[contenteditable=""],[contenteditable=true],[onclick],[tabindex]:not([tabindex="-1"])';
  const out = []; let n = 0, hidden = 0;
  for (const el of document.querySelectorAll(sel)) {
    if (!visible(el)) { hidden++; continue; }
    if (out.length >= MAX_EL) break;
    const ref = 'e' + (++n); el.setAttribute('data-probe-ref', ref);
    const r = el.getBoundingClientRect(), t = el.tagName.toLowerCase();
    const info = { ref, role: roleOf(el), name: nameOf(el).slice(0, 80) };
    if (t === 'input' || t === 'textarea' || t === 'select') {
      if (el.type === 'checkbox' || el.type === 'radio') info.checked = el.checked;
      else if (el.type !== 'password') info.value = String(el.value || '').slice(0, 80);
      if (el.placeholder) info.placeholder = el.placeholder.slice(0, 60);
      if (el.type && !['text', 'textarea', 'select-one'].includes(el.type)) info.type = el.type;
    }
    if (el.disabled || el.getAttribute('aria-disabled') === 'true') info.disabled = true;
    if (el.getAttribute('aria-expanded')) info.expanded = el.getAttribute('aria-expanded') === 'true';
    if (t === 'a') { try { const u = new URL(el.getAttribute('href'), location.href); info.href = u.origin === location.origin ? u.pathname + u.search + u.hash : u.href; } catch (e) {} }
    if (r.bottom < 0 || r.top > innerHeight) info.offscreen = true;
    out.push(info);
  }
  const text = collapse(document.body ? document.body.innerText : '');
  const doc = document.documentElement;
  return JSON.stringify({ url: location.href, title: collapse(document.title).slice(0, 200),
    text: text.slice(0, MAX_TEXT), truncated: text.length > MAX_TEXT, elements: out, hidden,
    scroll: { y: Math.round(scrollY), height: Math.round(doc.scrollHeight), viewport: innerHeight } });
})()
"""

func actionJS(_ body: String) -> String {
    """
    (() => {
      const el = __REF__ ? document.querySelector('[data-probe-ref="' + __REF__ + '"]') : document.activeElement;
      if (__REF__ && !el) return JSON.stringify({ error: 'no element ' + __REF__ + ' on the page now — take a new snapshot' });
      \(body)
    })()
    """
}

let clickBody = """
  el.scrollIntoView({ block: 'center', inline: 'center' });
  if (el.disabled) return JSON.stringify({ error: 'the element is disabled' });
  const r = el.getBoundingClientRect(), x = r.left + r.width / 2, y = r.top + r.height / 2;
  const top = document.elementFromPoint(x, y);
  const covered = top && top !== el && !el.contains(top) && !top.contains(el);
  const opts = { bubbles: true, cancelable: true, view: window, clientX: x, clientY: y, button: 0 };
  el.dispatchEvent(new PointerEvent('pointerdown', opts)); el.dispatchEvent(new MouseEvent('mousedown', opts));
  if (el.focus) el.focus();
  el.dispatchEvent(new PointerEvent('pointerup', opts)); el.dispatchEvent(new MouseEvent('mouseup', opts));
  el.click();
  return JSON.stringify({ ok: true, covered: covered ? (top.tagName.toLowerCase() + (top.id ? '#' + top.id : '')) : null });
"""

let typeBody = """
  el.scrollIntoView({ block: 'center' }); if (el.focus) el.focus();
  const v = __TEXT__;
  if (el.isContentEditable) { el.textContent = v; el.dispatchEvent(new InputEvent('input', { bubbles: true, data: v })); }
  else {
    const proto = el.tagName === 'TEXTAREA' ? HTMLTextAreaElement.prototype : el.tagName === 'SELECT' ? HTMLSelectElement.prototype : HTMLInputElement.prototype;
    const setter = Object.getOwnPropertyDescriptor(proto, 'value').set;
    setter.call(el, v);
    el.dispatchEvent(new InputEvent('input', { bubbles: true, data: v })); el.dispatchEvent(new Event('change', { bubbles: true }));
  }
  if (__SUBMIT__) {
    const k = { key: 'Enter', code: 'Enter', keyCode: 13, which: 13, bubbles: true, cancelable: true };
    const go = el.dispatchEvent(new KeyboardEvent('keydown', k));
    el.dispatchEvent(new KeyboardEvent('keypress', k)); el.dispatchEvent(new KeyboardEvent('keyup', k));
    if (go && el.form) { if (el.form.requestSubmit) el.form.requestSubmit(); else el.form.submit(); }
  }
  return JSON.stringify({ ok: true });
"""

let pressBody = """
  const target = el || document.body;
  const codes = { Enter: 13, Tab: 9, Escape: 27, ArrowDown: 40, ArrowUp: 38, ArrowLeft: 37, ArrowRight: 39,
                  PageDown: 34, PageUp: 33, Home: 36, End: 35, Backspace: 8, Space: 32 };
  const key = __KEY__;
  if (!(key in codes)) return JSON.stringify({ error: 'unsupported key ' + key });
  const k = { key: key === 'Space' ? ' ' : key, code: key, keyCode: codes[key], which: codes[key], bubbles: true, cancelable: true };
  const go = target.dispatchEvent(new KeyboardEvent('keydown', k));
  target.dispatchEvent(new KeyboardEvent('keyup', k));
  if (go && key === 'Enter' && target.form && target.tagName === 'INPUT') { target.form.requestSubmit ? target.form.requestSubmit() : target.form.submit(); }
  if (go && key === 'Enter' && (target.tagName === 'A' || target.tagName === 'BUTTON')) target.click();
  if (go && ['PageDown', 'PageUp', 'Home', 'End', 'Space'].includes(key) && !['INPUT', 'TEXTAREA'].includes(target.tagName)) {
    const d = { PageDown: innerHeight * 0.9, Space: innerHeight * 0.9, PageUp: -innerHeight * 0.9, Home: -1e9, End: 1e9 }[key];
    scrollBy(0, d);
  }
  return JSON.stringify({ ok: true });
"""

func jsString(_ s: String) -> String {
    let data = try! JSONSerialization.data(withJSONObject: [s])
    let arr = String(data: data, encoding: .utf8)!
    return String(arr.dropFirst().dropLast())
}

@MainActor
final class Probe: NSObject, WKNavigationDelegate, WKUIDelegate {
    let window: NSWindow
    let web: WKWebView
    var navigating = false
    var navError: String?
    var status: Int?
    var navWaiters: [() -> Void] = []
    var queue: [[String: Any]] = []
    var busy = false

    override init() {
        let cfg = WKWebViewConfiguration()
        cfg.websiteDataStore = .nonPersistent()
        cfg.userContentController.addUserScript(WKUserScript(source: collector, injectionTime: .atDocumentStart,
                                                             forMainFrameOnly: true))
        cfg.preferences.javaScriptCanOpenWindowsAutomatically = false
        let frame = NSRect(x: 0, y: 0, width: 1280, height: 800)
        web = WKWebView(frame: frame, configuration: cfg)
        web.customUserAgent = nil
        // A window keeps WebKit painting (a view without one is not rendered); it is never ordered on screen.
        window = NSWindow(contentRect: frame, styleMask: [.borderless], backing: .buffered, defer: false)
        window.contentView = web
        window.isReleasedWhenClosed = false
        super.init()
        web.navigationDelegate = self
        web.uiDelegate = self
    }

    // ── navigation tracking ──
    func webView(_ webView: WKWebView, didStartProvisionalNavigation navigation: WKNavigation!) {
        navigating = true; navError = nil; status = nil
    }
    func webView(_ webView: WKWebView, decidePolicyFor navigationResponse: WKNavigationResponse,
                 decisionHandler: @escaping (WKNavigationResponsePolicy) -> Void) {
        if navigationResponse.isForMainFrame, let r = navigationResponse.response as? HTTPURLResponse { status = r.statusCode }
        decisionHandler(.allow)
    }
    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) { finished() }
    func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
        navError = error.localizedDescription; finished()
    }
    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        navError = error.localizedDescription; finished()
    }
    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) { navError = "the page's web process crashed"; finished() }
    // a link that opens a new window opens here instead: one page, always the one the agent sees
    func webView(_ webView: WKWebView, createWebViewWith configuration: WKWebViewConfiguration,
                 for navigationAction: WKNavigationAction, windowFeatures: WKWindowFeatures) -> WKWebView? {
        if navigationAction.targetFrame == nil { webView.load(navigationAction.request) }
        return nil
    }
    // dialogs answer themselves so a page cannot hang the agent: alert ok, confirm yes, prompt empty
    func webView(_ webView: WKWebView, runJavaScriptAlertPanelWithMessage message: String,
                 initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping () -> Void) {
        dialogs.append("alert: " + message); completionHandler()
    }
    func webView(_ webView: WKWebView, runJavaScriptConfirmPanelWithMessage message: String,
                 initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping (Bool) -> Void) {
        dialogs.append("confirm (answered OK): " + message); completionHandler(true)
    }
    func webView(_ webView: WKWebView, runJavaScriptTextInputPanelWithPrompt prompt: String, defaultText: String?,
                 initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping (String?) -> Void) {
        dialogs.append("prompt (answered empty): " + prompt); completionHandler(defaultText ?? "")
    }
    var dialogs: [String] = []

    func finished() {
        navigating = false
        let w = navWaiters; navWaiters = []
        w.forEach { $0() }
    }

    /// Wait until no navigation is in flight (or `timeout`), then a short settle for scripts and layout.
    func settle(_ timeout: Double = 15, _ then: @escaping () -> Void) {
        let deadline = Date().addingTimeInterval(timeout)
        var done = false
        let finish: () -> Void = { [weak self] in
            guard !done, let self else { return }
            done = true
            // a short quiet period: frameworks render after load, a click may start a navigation a tick later
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.35) {
                if self.navigating || self.web.isLoading {
                    if Date() < deadline { self.settle(deadline.timeIntervalSinceNow, then) } else { then() }
                } else { then() }
            }
        }
        if navigating || web.isLoading {
            navWaiters.append(finish)
            DispatchQueue.main.asyncAfter(deadline: .now() + max(0.1, timeout)) { finish() }
        } else { finish() }
    }

    func js(_ source: String, _ done: @escaping (String?, String?) -> Void) {
        web.evaluateJavaScript(source) { value, error in
            if let error { done(nil, error.localizedDescription); return }
            done(value as? String, nil)
        }
    }

    /// What the page reported since the last answer (console, exceptions, failed requests, dialogs).
    func drainEvents(_ done: @escaping ([[String: Any]]) -> Void) {
        js("JSON.stringify(window.__probe ? window.__probe.take() : [])") { [weak self] s, _ in
            var out: [[String: Any]] = []
            if let s, let d = s.data(using: .utf8), let arr = try? JSONSerialization.jsonObject(with: d) as? [[String: Any]] {
                out = arr
            }
            if let self {
                out += self.dialogs.map { ["kind": "dialog", "text": $0] }
                self.dialogs = []
                if let e = self.navError { out.append(["kind": "navigation", "text": e]); self.navError = nil }
            }
            done(out)
        }
    }

    // ── requests ──
    func enqueue(_ req: [String: Any]) {
        queue.append(req)
        pump()
    }

    func pump() {
        guard !busy, !queue.isEmpty else { return }
        busy = true
        let req = queue.removeFirst()
        handle(req) { [weak self] reply in
            var r = reply
            r["id"] = req["id"] ?? NSNull()
            emit(r)
            self?.busy = false
            self?.pump()
        }
    }

    func answer(_ base: [String: Any], _ done: @escaping ([String: Any]) -> Void) {
        drainEvents { [weak self] events in
            var r = base
            r["events"] = events
            r["url"] = self?.web.url?.absoluteString ?? ""
            if let s = self?.status { r["status"] = s }
            done(r)
        }
    }

    func snapshot(_ done: @escaping ([String: Any]) -> Void) {
        js(snapshotJS) { [weak self] s, err in
            guard let self else { return }
            if let err { self.answer(["ok": false, "error": "snapshot failed: \(err)"], done); return }
            guard let s, let d = s.data(using: .utf8),
                  let page = try? JSONSerialization.jsonObject(with: d) as? [String: Any] else {
                self.answer(["ok": false, "error": "the page gave no snapshot"], done); return
            }
            self.answer(["ok": true, "page": page], done)
        }
    }

    /// After `open`: a page that did not load is an error, not an empty success — the reason (connection
    /// refused, unknown host, a port WebKit will not use) or the HTTP status of an error page.
    func opened(_ requested: String, _ done: @escaping ([String: Any]) -> Void) {
        let url = web.url?.absoluteString ?? ""
        if let e = navError {
            navError = nil
            answer(["ok": false, "error": "\(requested) did not load: \(e)"], done); return
        }
        if url.isEmpty || url == "about:blank" {
            answer(["ok": false, "error": "\(requested) did not load (nothing answered; is the server running?)"], done)
            return
        }
        snapshot { snap in
            var r = snap
            if let code = self.status, code >= 400 { r["ok"] = false; r["error"] = "HTTP \(code) for \(url)" }
            done(r)
        }
    }

    func act(_ source: String, _ done: @escaping ([String: Any]) -> Void) {
        js(source) { [weak self] s, err in
            guard let self else { return }
            if let err { self.answer(["ok": false, "error": err], done); return }
            if let s, let d = s.data(using: .utf8), let r = try? JSONSerialization.jsonObject(with: d) as? [String: Any],
               let e = r["error"] as? String {
                self.answer(["ok": false, "error": e], done); return
            }
            var note: [String: Any] = [:]
            if let s, let d = s.data(using: .utf8), let r = try? JSONSerialization.jsonObject(with: d) as? [String: Any],
               let c = r["covered"] as? String { note["covered_by"] = c }
            self.settle { self.snapshot { snap in done(snap.merging(note) { a, _ in a }) } }
        }
    }

    func handle(_ req: [String: Any], _ done: @escaping ([String: Any]) -> Void) {
        let cmd = req["cmd"] as? String ?? ""
        let ref = (req["ref"] as? String).map(jsString) ?? "null"
        switch cmd {
        case "open":
            guard let s = req["url"] as? String, let url = URL(string: s), url.scheme != nil else {
                done(["ok": false, "error": "a full URL is required"]); return
            }
            resize(req)
            navigating = true
            if url.isFileURL { web.loadFileURL(url, allowingReadAccessTo: url.deletingLastPathComponent()) }
            else { web.load(URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 20)) }
            settle(20) { self.opened(s, done) }
        case "snapshot":
            settle(5) { self.snapshot(done) }
        case "click":
            act(actionJS(clickBody).replacingOccurrences(of: "__REF__", with: ref), done)
        case "type":
            let src = actionJS(typeBody).replacingOccurrences(of: "__REF__", with: ref)
                .replacingOccurrences(of: "__TEXT__", with: jsString(req["text"] as? String ?? ""))
                .replacingOccurrences(of: "__SUBMIT__", with: (req["submit"] as? Bool ?? false) ? "true" : "false")
            act(src, done)
        case "press":
            let src = actionJS(pressBody).replacingOccurrences(of: "__REF__", with: ref)
                .replacingOccurrences(of: "__KEY__", with: jsString(req["key"] as? String ?? ""))
            act(src, done)
        case "scroll":
            let src: String
            if req["ref"] != nil {
                src = actionJS("el.scrollIntoView({ block: 'center' }); return JSON.stringify({ ok: true });")
                    .replacingOccurrences(of: "__REF__", with: ref)
            } else {
                let dy = (req["dy"] as? Double) ?? 600
                src = "(() => { scrollBy(0, \(dy)); return JSON.stringify({ ok: true }); })()"
            }
            act(src, done)
        case "back":
            if web.canGoBack { web.goBack() }
            settle(15) { self.snapshot(done) }
        case "reload":
            web.reload()
            settle(20) { self.snapshot(done) }
        case "resize":
            resize(req)
            settle(3) { self.snapshot(done) }
        case "screenshot":
            screenshot(req, done)
        case "quit":
            done(["ok": true])
            DispatchQueue.main.async { exit(0) }
        default:
            done(["ok": false, "error": "unknown command \(cmd)"])
        }
    }

    func resize(_ req: [String: Any]) {
        guard let w = req["width"] as? Double, let h = req["height"] as? Double, w >= 200, h >= 200 else { return }
        let size = NSSize(width: min(w, 3840), height: min(h, 2400))
        window.setContentSize(size)
        web.frame = NSRect(origin: .zero, size: size)
    }

    func screenshot(_ req: [String: Any], _ done: @escaping ([String: Any]) -> Void) {
        guard let path = req["path"] as? String, !path.isEmpty else { done(["ok": false, "error": "a path is required"]); return }
        let full = req["full"] as? Bool ?? false
        let view = web.frame.size
        let capture: (NSSize) -> Void = { [weak self] size in
            guard let self else { return }
            let conf = WKSnapshotConfiguration()
            conf.rect = NSRect(origin: .zero, size: size)
            conf.afterScreenUpdates = true
            self.web.takeSnapshot(with: conf) { image, error in
                if full { self.window.setContentSize(view); self.web.frame = NSRect(origin: .zero, size: view) }
                // one pixel per CSS pixel: a Retina snapshot is 4x the pixels (and the model's tokens) for no gain
                guard let image, let rep = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: Int(size.width),
                                                            pixelsHigh: Int(size.height), bitsPerSample: 8,
                                                            samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
                                                            colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0) else {
                    self.answer(["ok": false, "error": "screenshot failed: \(error?.localizedDescription ?? "no image")"], done)
                    return
                }
                rep.size = size
                NSGraphicsContext.saveGraphicsState()
                NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
                image.draw(in: NSRect(origin: .zero, size: size))
                NSGraphicsContext.restoreGraphicsState()
                guard let png = rep.representation(using: .png, properties: [:]) else {
                    self.answer(["ok": false, "error": "screenshot failed: \(error?.localizedDescription ?? "no image")"], done)
                    return
                }
                do { try png.write(to: URL(fileURLWithPath: path)) } catch {
                    self.answer(["ok": false, "error": "cannot write \(path): \(error.localizedDescription)"], done); return
                }
                self.answer(["ok": true, "path": path, "width": rep.pixelsWide, "height": rep.pixelsHigh], done)
            }
        }
        if full {   // the whole page: the view grows to the document's height (capped), then shrinks back
            js("String(Math.min(Math.max(document.documentElement.scrollHeight, innerHeight), 6000))") { s, _ in
                let h = Double(s ?? "") ?? view.height
                let size = NSSize(width: view.width, height: h)
                self.window.setContentSize(size)
                self.web.frame = NSRect(origin: .zero, size: size)
                self.js("scrollTo(0, 0); ''") { _, _ in
                    DispatchQueue.main.asyncAfter(deadline: .now() + 0.3) { capture(size) }
                }
            }
        } else {
            capture(view)
        }
    }
}

let app = NSApplication.shared
app.setActivationPolicy(.prohibited)          // no Dock icon, no menu bar, never takes focus
let probe = MainActor.assumeIsolated { Probe() }

Thread.detachNewThread {
    while let line = readLine(strippingNewline: true) {
        guard let data = line.data(using: .utf8),
              let req = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            emit(["ok": false, "error": "not a JSON object"]); continue
        }
        DispatchQueue.main.async { MainActor.assumeIsolated { probe.enqueue(req) } }
    }
    DispatchQueue.main.async { exit(0) }        // stdin closed: the agent is gone
}
emit(["ready": true, "version": 1])
app.run()
