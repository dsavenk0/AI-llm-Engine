// webprobe — a hidden WebKit page a coding agent can drive, to check the web interface it is building.
// Built from this file and app/core/PageDriver.swift (which the editor's Preview tab uses too):
//
//   swiftc -o bin/webprobe app/webprobe/main.swift app/core/PageDriver.swift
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
//   {"id": 9, "cmd": "quit"}
//
// Every answer carries what the page logged since the previous one (`events`). Cookies and storage live in
// memory only and vanish with the process.
import AppKit
import Foundation
import WebKit

setvbuf(stdout, nil, _IOLBF, 0)

func emit(_ obj: [String: Any]) {
    guard let data = try? JSONSerialization.data(withJSONObject: obj),
          let line = String(data: data, encoding: .utf8) else { return }
    FileHandle.standardOutput.write((line + "\n").data(using: .utf8)!)
}

@MainActor
func makeDriver() -> (PageDriver, NSWindow) {
    let cfg = WKWebViewConfiguration()
    cfg.websiteDataStore = .nonPersistent()
    cfg.preferences.javaScriptCanOpenWindowsAutomatically = false
    let frame = NSRect(x: 0, y: 0, width: 1280, height: 800)
    let web = WKWebView(frame: frame, configuration: cfg)
    // A window keeps WebKit painting (a view without one is not rendered); it is never ordered on screen.
    let window = NSWindow(contentRect: frame, styleMask: [.borderless], backing: .buffered, defer: false)
    window.contentView = web
    window.isReleasedWhenClosed = false
    let driver = PageDriver(web: web)
    web.navigationDelegate = driver
    web.uiDelegate = driver
    driver.resize = { size in
        window.setContentSize(size)
        web.frame = NSRect(origin: .zero, size: size)
    }
    return (driver, window)
}

let app = NSApplication.shared
app.setActivationPolicy(.prohibited)          // no Dock icon, no menu bar, never takes focus
let (driver, window) = MainActor.assumeIsolated { makeDriver() }

Thread.detachNewThread {
    while let line = readLine(strippingNewline: true) {
        guard let data = line.data(using: .utf8),
              let req = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            emit(["ok": false, "error": "not a JSON object"]); continue
        }
        if req["cmd"] as? String == "quit" {
            emit(["id": req["id"] ?? NSNull(), "ok": true])
            exit(0)
        }
        DispatchQueue.main.async {
            MainActor.assumeIsolated {
                driver.enqueue(req) { reply in
                    var r = reply
                    r["id"] = req["id"] ?? NSNull()
                    emit(r)
                }
            }
        }
    }
    DispatchQueue.main.async { exit(0) }        // stdin closed: the agent is gone
}
emit(["ready": true, "version": 1])
app.run()
