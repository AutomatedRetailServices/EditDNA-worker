import Foundation
import SwiftUI

/// 15 Dec (PO: "a la hora que se acueste el sol y suba el sol"): Home, Selly and All tools go dark from sunset to
/// sunrise. No location permission: the place comes from the iPhone's time zone (a city per common zone, else the
/// zone's offset), and sunrise / sunset from the NOAA sun equations. Checked every minute.
@MainActor
final class SunClock: ObservableObject {
    static let shared = SunClock()
    @Published private(set) var isNight: Bool
    private var timer: Timer?

    private init() {
        isNight = Self.isNight(at: Date(), in: .current)
        timer = Timer.scheduledTimer(withTimeInterval: 60, repeats: true) { _ in
            Task { @MainActor in SunClock.shared.refresh() }
        }
    }

    func refresh() {
        let now = Self.isNight(at: Date(), in: .current)
        if now != isNight { isNight = now }
    }

    /// Night = before today's sunrise or after today's sunset at the place of `zone`.
    nonisolated static func isNight(at date: Date, in zone: TimeZone) -> Bool {
        let place = coordinates(for: zone)
        guard let (rise, set) = sunTimes(on: date, latitude: place.lat, longitude: place.lon, zone: zone) else {
            // polar day / night: by the clock
            var calendar = Calendar(identifier: .gregorian); calendar.timeZone = zone
            let hour = calendar.component(.hour, from: date)
            return hour < 6 || hour >= 19
        }
        return date < rise || date >= set
    }

    /// A city for the common zones of CutSell's sellers; others: the offset's longitude at 30° N.
    nonisolated static func coordinates(for zone: TimeZone) -> (lat: Double, lon: Double) {
        let known: [String: (Double, Double)] = [
            "America/New_York": (40.71, -74.01), "America/Detroit": (42.33, -83.05), "America/Chicago": (41.88, -87.63),
            "America/Denver": (39.74, -104.99), "America/Phoenix": (33.45, -112.07), "America/Los_Angeles": (34.05, -118.24),
            "America/Anchorage": (61.22, -149.90), "Pacific/Honolulu": (21.31, -157.86), "America/Puerto_Rico": (18.47, -66.11),
            "America/Mexico_City": (19.43, -99.13), "America/Tijuana": (32.51, -117.04), "America/Monterrey": (25.69, -100.32),
            "America/Bogota": (4.71, -74.07), "America/Lima": (-12.05, -77.04), "America/Santiago": (-33.45, -70.67),
            "America/Argentina/Buenos_Aires": (-34.60, -58.38), "America/Sao_Paulo": (-23.55, -46.63),
            "America/Caracas": (10.48, -66.90), "America/Santo_Domingo": (18.49, -69.93), "America/Panama": (8.98, -79.52),
            "America/Guatemala": (14.63, -90.51), "America/El_Salvador": (13.69, -89.22), "America/Costa_Rica": (9.93, -84.08),
            "America/Havana": (23.11, -82.37), "America/Guayaquil": (-2.17, -79.92), "America/Montevideo": (-34.90, -56.16),
            "America/Toronto": (43.65, -79.38), "America/Vancouver": (49.28, -123.12), "Europe/Madrid": (40.42, -3.70),
            "Europe/London": (51.51, -0.13),
        ]
        if let place = known[zone.identifier] { return (place.0, place.1) }
        return (30, Double(zone.secondsFromGMT()) / 3600 * 15)
    }

    /// Sunrise and sunset (NOAA, zenith 90.833°) for the local day of `date` in `zone`; nil when the sun never
    /// rises or never sets that day.
    nonisolated static func sunTimes(on date: Date, latitude: Double, longitude: Double, zone: TimeZone) -> (Date, Date)? {
        var calendar = Calendar(identifier: .gregorian); calendar.timeZone = zone
        let midnight = calendar.startOfDay(for: date)
        let day = Double(calendar.ordinality(of: .day, in: .year, for: date) ?? 1)
        let gamma = 2 * Double.pi / 365 * (day - 1)
        let eqTime = 229.18 * (0.000075 + 0.001868 * cos(gamma) - 0.032077 * sin(gamma)
                               - 0.014615 * cos(2 * gamma) - 0.040849 * sin(2 * gamma))
        let decl = 0.006918 - 0.399912 * cos(gamma) + 0.070257 * sin(gamma) - 0.006758 * cos(2 * gamma)
            + 0.000907 * sin(2 * gamma) - 0.002697 * cos(3 * gamma) + 0.00148 * sin(3 * gamma)
        let lat = latitude * .pi / 180
        let cosH = cos(90.833 * .pi / 180) / (cos(lat) * cos(decl)) - tan(lat) * tan(decl)
        guard cosH >= -1, cosH <= 1 else { return nil }
        let ha = acos(cosH) * 180 / .pi
        let offset = Double(zone.secondsFromGMT(for: midnight.addingTimeInterval(12 * 3600))) / 60   // minutes
        let rise = 720 - 4 * (longitude + ha) - eqTime + offset
        let set = 720 - 4 * (longitude - ha) - eqTime + offset
        return (midnight.addingTimeInterval(rise * 60), midnight.addingTimeInterval(set * 60))
    }
}
