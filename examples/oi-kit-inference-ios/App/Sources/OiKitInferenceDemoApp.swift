import SwiftUI

@main
struct OiKitInferenceDemoApp: App {
    @StateObject private var modelStore = ModelStore()

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environmentObject(modelStore)
        }
    }
}
