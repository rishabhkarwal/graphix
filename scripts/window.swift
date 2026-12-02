// usage: swift scripts/window.swift <frames/>
// frames each <frames/>frame_NNNN.ppm in a real macos window titled with its fps from <frames/>fps.txt and writes <frames/>window_NNNN.png
// the window frame and shadow come from screencapture, so the terminal needs screen recording access
import AppKit

// matches the glfw window: 600 x 600 points, titled, closable, minimisable, not resizable
let contentPoints = NSSize(width: 600, height: 600)
let styleMask: NSWindow.StyleMask = [.titled, .closable, .miniaturizable]
// lets the window server redraw the title before each capture
let settleSeconds = 0.3
// window frames are written at 1x, half the retina capture
let outputScale = 0.5

// prints an error and exits
func fail(_ message: String) -> Never {
    FileHandle.standardError.write("error: \(message)\n".data(using: .utf8)!)
    exit(1)
}

// handles appkit events for settleSeconds so the window can draw and activate
func settle() {
    let until = Date().addingTimeInterval(settleSeconds)
    while let event = NSApplication.shared.nextEvent(matching: .any, until: until, inMode: .default, dequeue: true) {
        NSApplication.shared.sendEvent(event)
    }
}

// one rgba8 image held in memory, rows top-down
struct Bitmap {
    let width: Int
    let height: Int
    var pixels: [UInt8]
}

// draws a cgimage into an rgba8 bitmap
func bitmap(from image: CGImage) -> Bitmap {
    var result = Bitmap(width: image.width, height: image.height, pixels: [UInt8](repeating: 0, count: image.width * image.height * 4))
    result.pixels.withUnsafeMutableBytes { buffer in
        guard let context = CGContext(
            data: buffer.baseAddress, width: image.width, height: image.height, bitsPerComponent: 8,
            bytesPerRow: image.width * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else { fail("could not create a bitmap context") }
        context.draw(image, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))
    }
    return result
}

// reads a binary ppm into an rgb byte array
func readPPM(_ path: String) -> (width: Int, height: Int, rgb: [UInt8]) {
    guard let data = FileManager.default.contents(atPath: path) else { fail("could not read \(path)") }
    let bytes = [UInt8](data)
    var fields: [String] = []
    var index = 0
    while fields.count < 4 && index < bytes.count {
        while index < bytes.count && (bytes[index] == UInt8(ascii: " ") || bytes[index] == UInt8(ascii: "\n")) { index += 1 }
        var field = ""
        while index < bytes.count && bytes[index] != UInt8(ascii: " ") && bytes[index] != UInt8(ascii: "\n") {
            field.append(Character(UnicodeScalar(bytes[index])))
            index += 1
        }
        fields.append(field)
    }
    index += 1
    guard fields.count == 4, fields[0] == "P6", let width = Int(fields[1]), let height = Int(fields[2]), fields[3] == "255",
          bytes.count - index == width * height * 3 else { fail("\(path) is not an 8-bit binary ppm") }
    return (width, height, Array(bytes[index...]))
}

// writes an rgba8 bitmap as a png scaled by outputScale
func writePNG(_ image: Bitmap, to path: String) {
    let width = Int(Double(image.width) * outputScale)
    let height = Int(Double(image.height) * outputScale)
    var pixels = image.pixels
    let source = pixels.withUnsafeMutableBytes { buffer in
        CGContext(
            data: buffer.baseAddress, width: image.width, height: image.height, bitsPerComponent: 8,
            bytesPerRow: image.width * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        )?.makeImage()
    }
    guard let source, let context = CGContext(
        data: nil, width: width, height: height, bitsPerComponent: 8, bytesPerRow: 0,
        space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
    ) else { fail("could not scale \(path)") }
    context.interpolationQuality = .high
    context.draw(source, in: CGRect(x: 0, y: 0, width: width, height: height))
    guard let scaled = context.makeImage(),
          let destination = CGImageDestinationCreateWithURL(URL(fileURLWithPath: path) as CFURL, "public.png" as CFString, 1, nil) else {
        fail("could not create \(path)")
    }
    CGImageDestinationAddImage(destination, scaled, nil)
    if !CGImageDestinationFinalize(destination) { fail("could not write \(path)") }
}

guard CommandLine.arguments.count == 2 else {
    FileHandle.standardError.write("usage: swift scripts/window.swift <frames/>\n".data(using: .utf8)!)
    exit(2)
}
let directory = CommandLine.arguments[1].hasSuffix("/") ? String(CommandLine.arguments[1].dropLast()) : CommandLine.arguments[1]
guard let fpsText = try? String(contentsOfFile: "\(directory)/fps.txt", encoding: .utf8) else { fail("could not read \(directory)/fps.txt") }
let titles = fpsText.split(whereSeparator: \.isNewline).map { "FPS: \($0)" }
if titles.isEmpty { fail("no frames listed in \(directory)/fps.txt") }

// a real window on screen, drawn active so the traffic lights are in colour
let app = NSApplication.shared
app.setActivationPolicy(.regular)
app.finishLaunching()
let window = NSWindow(contentRect: NSRect(origin: .zero, size: contentPoints), styleMask: styleMask, backing: .buffered, defer: false)
window.contentView?.wantsLayer = true
window.contentView?.layer?.backgroundColor = NSColor.black.cgColor
// the frames are 2x, so the window goes on a retina screen
guard let screen = NSScreen.screens.first(where: { $0.backingScaleFactor == 2 }) else { fail("no retina screen to capture the window frame on") }
window.setFrameOrigin(NSPoint(x: screen.visibleFrame.midX - window.frame.width / 2, y: screen.visibleFrame.midY - window.frame.height / 2))
window.makeKeyAndOrderFront(nil)
app.activate(ignoringOtherApps: true)
settle()
if !app.isActive { fail("the window did not become active, so its traffic lights would be grey") }

// captures the window frame with its shadow for one title
func chrome(title: String) -> Bitmap {
    window.title = title
    settle()
    let path = "\(directory)/chrome.png"
    let capture = Process()
    capture.executableURL = URL(fileURLWithPath: "/usr/sbin/screencapture")
    capture.arguments = ["-x", "-l\(window.windowNumber)", path]
    do { try capture.run() } catch { fail("could not start screencapture: \(error)") }
    capture.waitUntilExit()
    guard capture.terminationStatus == 0,
          let source = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil),
          let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
        fail("screencapture could not capture the window frame")
    }
    try? FileManager.default.removeItem(atPath: path)
    return bitmap(from: image)
}

// returns the left edge, width and bottom edge in pixels of the fully opaque window body; the shadow is translucent
func windowBounds(_ image: Bitmap) -> (minX: Int, width: Int, maxY: Int) {
    var minX = image.width, maxX = -1, maxY = -1
    for y in 0..<image.height {
        for x in 0..<image.width where image.pixels[(y * image.width + x) * 4 + 3] == 255 {
            minX = min(minX, x); maxX = max(maxX, x); maxY = max(maxY, y)
        }
    }
    if maxX < 0 { fail("the captured window has no opaque pixels") }
    return (minX, maxX - minX + 1, maxY)
}

var chromes: [String: (image: Bitmap, minX: Int, width: Int, maxY: Int)] = [:]
for (frame, title) in titles.enumerated() {
    if chromes[title] == nil {
        let image = chrome(title: title)
        let bounds = windowBounds(image)
        chromes[title] = (image, bounds.minX, bounds.width, bounds.maxY)
    }
    let captured = chromes[title]!
    var image = captured.image
    let minX = captured.minX
    let ppm = readPPM(String(format: "%@/frame_%04d.ppm", directory, frame))
    if captured.width != ppm.width { fail("window is \(captured.width) px wide but the frame is \(ppm.width) px") }

    // the content sits at the bottom of the window; only plain black content pixels are replaced,
    // so the rounded corners and the window border stay as macos drew them
    let originY = captured.maxY + 1 - ppm.height
    for y in 0..<ppm.height {
        for x in 0..<ppm.width {
            let target = ((originY + y) * image.width + minX + x) * 4
            if image.pixels[target] == 0 && image.pixels[target + 1] == 0 && image.pixels[target + 2] == 0 && image.pixels[target + 3] == 255 {
                let source = (y * ppm.width + x) * 3
                image.pixels[target] = ppm.rgb[source]
                image.pixels[target + 1] = ppm.rgb[source + 1]
                image.pixels[target + 2] = ppm.rgb[source + 2]
            }
        }
    }
    writePNG(image, to: String(format: "%@/window_%04d.png", directory, frame))
}
