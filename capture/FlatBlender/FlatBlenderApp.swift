import SwiftUI

@main
struct FlatBlenderApp: App {
    @State private var store = ProjectStore()

    init() {
        SessionExporter.cleanUp()  // a zip left by an export the app didn't see the end of
    }

    var body: some Scene {
        WindowGroup {
            ProjectsView()
                .environment(store)
        }
    }
}
