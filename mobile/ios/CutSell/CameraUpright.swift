@preconcurrency import AVFoundation

/// 24 Dec 2026 (PO, iPhone 17: "la cámara abre volteada"): the front camera of the iPhone 17 family (square Center
/// Stage sensor) is mounted upright, so its picture is portrait with no rotation; every other camera needs 90°.
/// Apple: developer.apple.com/forums/thread/813548 (portrait = 0 there, 90 on the iPhones before).
enum CameraUpright {
    /// Asked by name, so the app still builds with an SDK that does not know the property.
    static func isMountedUpright(_ device: AVCaptureDevice?) -> Bool {
        guard let device, device.position == .front else { return false }
        let name = "supportedDynamicAspectRatios"
        return device.formats.contains { format in
            format.responds(to: NSSelectorFromString(name)) && ((format.value(forKey: name) as? [Any])?.isEmpty == false)
        }
    }

    static func angle(uprightSensor: Bool) -> CGFloat { uprightSensor ? 0 : 90 }

    static func device(of connection: AVCaptureConnection) -> AVCaptureDevice? {
        connection.inputPorts.lazy.compactMap { ($0.input as? AVCaptureDeviceInput)?.device }.first
    }

    /// Turns what this connection delivers to portrait.
    static func apply(to connection: AVCaptureConnection) {
        let angle = angle(uprightSensor: isMountedUpright(device(of: connection)))
        if connection.isVideoRotationAngleSupported(angle) { connection.videoRotationAngle = angle }
    }
}
