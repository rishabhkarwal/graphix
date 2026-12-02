// usage: swift scripts/record.swift <model> <pid> <output.mov>
// screen records the graphix window of process <pid> through the demo key cycle and prints its slot and loop lengths in seconds
// keys are posted as hardware events, so the terminal needs accessibility and screen recording access
import AppKit
import CoreGraphics

let keySpace: CGKeyCode = 49
let keyPlus: CGKeyCode = 24
let keyMinus: CGKeyCode = 27
// held across many frames so glfwGetKey sees the key down
let keyHoldMicroseconds: useconds_t = 100_000
// gap after each warm-up press so a slow mesh build cannot swallow the next one
let warmUpGapMicroseconds: useconds_t = 400_000
let activateMicroseconds: useconds_t = 300_000
// seconds after screencapture starts when the first key cycle begins; past the first title fps update while recording
let cycleStartSeconds = 2.0
// seconds recorded past the end of the loop
let tailSeconds = 1.0

// prints an error and exits
func fail(_ message: String) -> Never {
    FileHandle.standardError.write("error: \(message)\n".data(using: .utf8)!)
    exit(1)
}

// returns the value of a #define in a source file
func define(_ name: String, in path: String) -> String {
    guard let source = try? String(contentsOfFile: path, encoding: .utf8) else { fail("could not read \(path)") }
    for line in source.split(separator: "\n") {
        let parts = line.split(separator: " ", omittingEmptySubsequences: true)
        if parts.count >= 3 && parts[0] == "#define" && parts[1] == name { return String(parts[2]) }
    }
    fail("\(name) not found in \(path)")
}

// returns the greatest common divisor of two integers
func gcd(_ a: Int, _ b: Int) -> Int { b == 0 ? abs(a) : gcd(b, a % b) }

// parses a decimal literal such as 0.5f into a reduced fraction
func fraction(_ literal: String) -> (Int, Int) {
    let digits = literal.trimmingCharacters(in: CharacterSet(charactersIn: "fF"))
    let pieces = digits.split(separator: ".", omittingEmptySubsequences: false)
    guard pieces.count <= 2, let whole = Int(pieces[0].isEmpty ? "0" : pieces[0]) else { fail("bad rotation speed \(literal)") }
    var numerator = whole
    var denominator = 1
    if pieces.count == 2 {
        guard let decimals = Int(pieces[1].isEmpty ? "0" : pieces[1]) else { fail("bad rotation speed \(literal)") }
        for _ in pieces[1] { denominator *= 10 }
        numerator = whole * denominator + decimals
    }
    let divisor = gcd(numerator, denominator)
    return (numerator / divisor, denominator / divisor)
}

// returns seconds until every spin is back at its start: 2 pi over the gcd of the speeds in rad/s
func loopSeconds() -> Double {
    let speeds = ["X", "Y", "Z"].map { fraction(define("MODEL_ROTATE_SPEED_\($0)", in: "src/main.c")) }.filter { $0.0 != 0 }
    if speeds.isEmpty { fail("the model does not rotate") }
    var numerator = 0
    var denominator = 1
    for (n, d) in speeds {
        numerator = gcd(numerator, n)
        denominator = denominator / gcd(denominator, d) * d
    }
    return 2 * Double.pi * Double(denominator) / Double(numerator)
}

// returns the highest subdivision level the model reaches, mirroring the cap in mesh_build.c
func topLevel(model: String) -> Int {
    let path = "models/\(model).obj"
    guard let source = try? String(contentsOfFile: path, encoding: .utf8) else { fail("could not read \(path)") }
    var triangles = 0
    for line in source.split(whereSeparator: \.isNewline) where line.hasPrefix("f ") {
        triangles += max(line.split(separator: " ").count - 3, 0)
    }
    guard let maxLevel = Int(define("MAX_SUBDIVISION_LEVEL", in: "src/subdivision.h")),
          let maxTriangles = Int(define("MAX_SUBDIVIDED_TRIANGLES", in: "src/mesh_build.c")) else {
        fail("subdivision caps are not integers")
    }
    var level = 0
    while level < maxLevel && triangles <= maxTriangles / 4 {
        triangles *= 4
        level += 1
    }
    return level
}

// presses and releases one key
func press(_ code: CGKeyCode) {
    CGEvent(keyboardEventSource: nil, virtualKey: code, keyDown: true)?.post(tap: .cghidEventTap)
    usleep(keyHoldMicroseconds)
    CGEvent(keyboardEventSource: nil, virtualKey: code, keyDown: false)?.post(tap: .cghidEventTap)
}

let arguments = CommandLine.arguments
guard arguments.count == 4, let pid = Int32(arguments[2]) else {
    FileHandle.standardError.write("usage: swift scripts/record.swift <model> <pid> <output.mov>\n".data(using: .utf8)!)
    exit(2)
}
let model = arguments[1]
let output = arguments[3]

// one cycle: shaded 0, wireframe 0 to top, shaded top down to 1, then back to shaded 0
// every level gets two equal slots and every slot boundary is one key press
let loop = loopSeconds()
let top = topLevel(model: model)
let cycle: [CGKeyCode] = [keySpace] + Array(repeating: keyPlus, count: top) + [keySpace] + Array(repeating: keyMinus, count: top)
let slot = loop / Double(cycle.count)
// the gif starts half a slot before the first press, so record one slot past the loop
let recordSeconds = Int((cycleStartSeconds + slot + loop + tailSeconds).rounded(.up))

let windows = CGWindowListCopyWindowInfo([.optionOnScreenOnly], kCGNullWindowID) as? [[String: Any]] ?? []
guard let window = windows.first(where: {
    ($0[kCGWindowOwnerPID as String] as? Int32) == pid && ($0[kCGWindowLayer as String] as? Int) == 0
}), let windowId = window[kCGWindowNumber as String] as? Int else {
    fail("no window found for process \(pid)")
}

// moves the pointer to the middle of the wider gap beside the window, so it stays out of the recorded shadow
if let boundsInfo = window[kCGWindowBounds as String] as? NSDictionary,
   let bounds = CGRect(dictionaryRepresentation: boundsInfo as CFDictionary) {
    let display = CGDisplayBounds(CGMainDisplayID())
    let leftGap = bounds.minX - display.minX
    let rightGap = display.maxX - bounds.maxX
    let x = leftGap > rightGap ? display.minX + leftGap / 2 : bounds.maxX + rightGap / 2
    CGWarpMouseCursorPosition(CGPoint(x: x, y: bounds.midY))
} else {
    fail("no bounds for window \(windowId)")
}

guard let app = NSRunningApplication(processIdentifier: pid) else {
    fail("process \(pid) is not running")
}
app.activate()
usleep(activateMicroseconds)

// build every subdivision level before recording so no mesh build stalls a recorded frame
for key in Array(repeating: keyPlus, count: top) + Array(repeating: keyMinus, count: top) {
    press(key)
    usleep(warmUpGapMicroseconds)
}

let capture = Process()
capture.executableURL = URL(fileURLWithPath: "/usr/sbin/screencapture")
capture.arguments = ["-x", "-v", "-V\(recordSeconds)", "-l\(windowId)", output]
do {
    try capture.run()
} catch {
    fail("could not start screencapture: \(error)")
}

// the key cycle repeats with the same period as the spin, so any loop-long window holds exactly one cycle
let start = Date()
var index = 1
while cycleStartSeconds + Double(index) * slot < Double(recordSeconds) {
    let wait = cycleStartSeconds + Double(index) * slot - Date().timeIntervalSince(start)
    if wait > 0 { usleep(useconds_t(wait * 1_000_000)) }
    press(cycle[(index - 1) % cycle.count])
    index += 1
}

capture.waitUntilExit()
if capture.terminationStatus != 0 {
    fail("screencapture exited with status \(capture.terminationStatus)")
}

print(slot, loop)
FileHandle.standardError.write(String(format: "loop %.3f s, top level %d, %d slots of %.3f s\n", loop, top, cycle.count, slot).data(using: .utf8)!)
