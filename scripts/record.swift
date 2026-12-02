// usage: swift scripts/record.swift <pid> <seconds> <output.mov>
// screen records the graphix window of process <pid> for <seconds> s while pressing the demo keys
// keys are posted as hardware events, so the terminal needs accessibility and screen recording access
import AppKit
import CoreGraphics

let keySpace: CGKeyCode = 49
let keyPlus: CGKeyCode = 24
let keyMinus: CGKeyCode = 27
let maxSubdivisionLevel = 7
// held across many frames so glfwGetKey sees the key down
let keyHoldMicroseconds: useconds_t = 100_000
let activateMicroseconds: useconds_t = 300_000

// seconds after screencapture starts; every press lands inside the trimmed loop, which starts at 1 s
let schedule: [(Double, CGKeyCode)] = [
    (2.0, keySpace),
    (3.0, keyPlus),
    (4.0, keyPlus),
    (5.0, keyPlus),
    (6.0, keyPlus),
    (7.0, keySpace),
    (7.6, keyPlus),
    (8.2, keyPlus),
    (8.8, keyPlus),
    (10.0, keyMinus),
    (10.3, keyMinus),
    (10.6, keyMinus),
    (10.9, keyMinus),
    (11.2, keyMinus),
    (11.5, keyMinus),
    (11.8, keyMinus),
]

// presses and releases one key
func press(_ code: CGKeyCode) {
    CGEvent(keyboardEventSource: nil, virtualKey: code, keyDown: true)?.post(tap: .cghidEventTap)
    usleep(keyHoldMicroseconds)
    CGEvent(keyboardEventSource: nil, virtualKey: code, keyDown: false)?.post(tap: .cghidEventTap)
    usleep(keyHoldMicroseconds)
}

// prints an error and exits
func fail(_ message: String) -> Never {
    FileHandle.standardError.write("error: \(message)\n".data(using: .utf8)!)
    exit(1)
}

let arguments = CommandLine.arguments
guard arguments.count == 4, let pid = Int32(arguments[1]), let seconds = Int(arguments[2]) else {
    FileHandle.standardError.write("usage: swift scripts/record.swift <pid> <seconds> <output.mov>\n".data(using: .utf8)!)
    exit(2)
}
let output = arguments[3]

let windows = CGWindowListCopyWindowInfo([.optionOnScreenOnly], kCGNullWindowID) as? [[String: Any]] ?? []
guard let window = windows.first(where: {
    ($0[kCGWindowOwnerPID as String] as? Int32) == pid && ($0[kCGWindowLayer as String] as? Int) == 0
}), let windowId = window[kCGWindowNumber as String] as? Int else {
    fail("no window found for process \(pid)")
}

guard let app = NSRunningApplication(processIdentifier: pid) else {
    fail("process \(pid) is not running")
}
app.activate()
usleep(activateMicroseconds)

// build every subdivision level before recording so no mesh build stalls a recorded frame
for _ in 0..<maxSubdivisionLevel { press(keyPlus) }
for _ in 0..<maxSubdivisionLevel { press(keyMinus) }

let capture = Process()
capture.executableURL = URL(fileURLWithPath: "/usr/sbin/screencapture")
capture.arguments = ["-x", "-v", "-V\(seconds)", "-l\(windowId)", output]
do {
    try capture.run()
} catch {
    fail("could not start screencapture: \(error)")
}

let start = Date()
for (time, key) in schedule {
    let wait = time - Date().timeIntervalSince(start)
    if wait > 0 { usleep(useconds_t(wait * 1_000_000)) }
    press(key)
}

capture.waitUntilExit()
if capture.terminationStatus != 0 {
    fail("screencapture exited with status \(capture.terminationStatus)")
}
