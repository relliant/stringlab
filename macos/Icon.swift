import AppKit

// The same simple, five-stroke waveform as the library wordmark.
let folder = URL(fileURLWithPath: CommandLine.arguments[1])
for points in [16, 32, 128, 256, 512] {
    for scale in [1,2] {
        let size = points * scale
        let bitmap = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: size, pixelsHigh: size,
            bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
            colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)!
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: bitmap)
        let transform = NSAffineTransform()
        transform.scale(by: CGFloat(size)/100)
        transform.concat()
        let tile = NSBezierPath(roundedRect: NSRect(x:8,y:8,width:84,height:84), xRadius:20,yRadius:20)
        NSGradient(starting: NSColor(srgbRed:0.82, green:0.15, blue:0.16, alpha:1), ending: NSColor(srgbRed:1, green:0.38, blue:0.30, alpha:1))!.draw(in:tile,angle:90)
        NSColor.white.setFill()
        for (i, height) in [17, 35, 54, 29, 15].enumerated() {
            let h = CGFloat(height)
            NSBezierPath(roundedRect: NSRect(x:22.5+CGFloat(i)*12,y:50-h/2,width:7,height:h), xRadius:3.5,yRadius:3.5).fill()
        }
        NSGraphicsContext.restoreGraphicsState()
        let suffix = scale == 1 ? "" : "@2x"
        try bitmap.representation(using: .png, properties: [:])!.write(to:folder.appendingPathComponent("icon_\(points)x\(points)\(suffix).png"))
    }
}
