import Cocoa
import WebKit
import Network

// A loopback-only server serves the bundled ES modules. No external service is required.
final class AssetServer {
    let listener: NWListener
    let root: URL
    let queue = DispatchQueue(label: "field.assets")
    init(root: URL) throws {
        self.root = root
        let parameters = NWParameters.tcp
        parameters.requiredLocalEndpoint = .hostPort(host: "127.0.0.1", port: .any)
        listener = try NWListener(using: parameters)
    }
    func start(ready: @escaping (UInt16) -> Void) {
        listener.stateUpdateHandler = { [weak self] state in
            if case .ready = state, let port = self?.listener.port?.rawValue { ready(port) }
        }
        listener.newConnectionHandler = { [weak self] connection in
            guard let self else { return }
            connection.start(queue: self.queue)
            self.receive(connection, data: Data())
        }
        listener.start(queue: queue)
    }
    func receive(_ connection: NWConnection, data: Data) {
        connection.receive(minimumIncompleteLength: 1, maximumLength: 16384) { [weak self] chunk, _, complete, error in
            guard let self else { connection.cancel(); return }
            var bytes = data
            if let chunk { bytes.append(chunk) }
            guard bytes.count < 32768 else { connection.cancel(); return }
            if bytes.range(of: Data("\r\n\r\n".utf8)) == nil {
                if !complete && error == nil { self.receive(connection, data: bytes) }
                else { connection.cancel() }
                return
            }
            let request = String(decoding: bytes, as: UTF8.self)
            let tokens = request.components(separatedBy: "\r\n")[0].split(separator: " ")
            guard tokens.count >= 2, tokens[0] == "GET" else { connection.cancel(); return }
            let path = String(tokens[1]).components(separatedBy: "?")[0]
            let name = path == "/" ? "index.html" : String(path.dropFirst())
            let types = ["index.html":"text/html", "style.css":"text/css", "app.js":"text/javascript", "solver.js":"text/javascript", "benchmark.js":"text/javascript"]
            let body: Data
            let status: String
            let mime: String
            if let type = types[name], let content = try? Data(contentsOf: self.root.appendingPathComponent(name)) {
                body = content; status = "200 OK"; mime = type
            } else { body = Data("Not found".utf8); status = "404 Not Found"; mime = "text/plain" }
            var response = Data("HTTP/1.1 \(status)\r\nContent-Type: \(mime); charset=utf-8\r\nContent-Length: \(body.count)\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n".utf8)
            response.append(body)
            connection.send(content: response, completion: .contentProcessed { _ in connection.cancel() })
        }
    }
}

final class AppDelegate: NSObject, NSApplicationDelegate, WKScriptMessageHandler, WKNavigationDelegate, WKUIDelegate {
    var window: NSWindow!
    var web: WKWebView!
    var server: AssetServer?
    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        let menu = NSMenu()
        let appMenu = NSMenuItem()
        let appSubmenu = NSMenu()
        appSubmenu.addItem(withTitle: "Quit FIELD", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        appMenu.submenu = appSubmenu; menu.addItem(appMenu)
        let edit = NSMenuItem(title: "Edit", action: nil, keyEquivalent: "")
        let editMenu = NSMenu(title: "Edit")
        editMenu.addItem(withTitle: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        editMenu.addItem(withTitle: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a")
        edit.submenu = editMenu; menu.addItem(edit); NSApp.mainMenu = menu
        let configuration = WKWebViewConfiguration()
        configuration.preferences.isElementFullscreenEnabled = true
        configuration.userContentController.add(self, name: "exportData")
        web = WKWebView(frame: .zero, configuration: configuration)
        web.navigationDelegate = self; web.uiDelegate = self
        web.setValue(false, forKey: "drawsBackground")
        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1440, height: 1000), styleMask: [.titled,.closable,.miniaturizable,.resizable], backing: .buffered, defer: false)
        window.title = "FIELD — Computational Labyrinth"
        window.minSize = NSSize(width: 900, height: 650)
        window.backgroundColor = NSColor(calibratedRed: 0.03, green: 0.05, blue: 0.075, alpha: 1)
        window.appearance = NSAppearance(named: .darkAqua)
        window.contentView = web; window.center(); window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
        do {
            server = try AssetServer(root: Bundle.main.resourceURL!.appendingPathComponent("web"))
            server?.start { [weak self] port in
                DispatchQueue.main.async { self?.web.load(URLRequest(url: URL(string: "http://127.0.0.1:\(port)/")!)) }
            }
        } catch {
            let alert = NSAlert(); alert.messageText = "Unable to start FIELD"; alert.informativeText = error.localizedDescription; alert.runModal()
        }
    }
    func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage) {
        guard message.name == "exportData", let text = message.body as? String else { return }
        let panel = NSSavePanel(); panel.nameFieldStringValue = "field-benchmark.json"
        panel.beginSheetModal(for: window) { response in
            if response == .OK, let url = panel.url { do { try text.write(to: url, atomically: true, encoding: .utf8) } catch { let alert = NSAlert(error: error); alert.runModal() } }
        }
    }
    func webView(_ webView: WKWebView, createWebViewWith configuration: WKWebViewConfiguration, for navigationAction: WKNavigationAction, windowFeatures: WKWindowFeatures) -> WKWebView? {
        if let url = navigationAction.request.url, url.scheme == "https" { NSWorkspace.shared.open(url) }
        return nil
    }
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
    func applicationWillTerminate(_ notification: Notification) { server?.listener.cancel() }
}
let app = NSApplication.shared
let delegate = AppDelegate()
app.delegate = delegate
app.run()
