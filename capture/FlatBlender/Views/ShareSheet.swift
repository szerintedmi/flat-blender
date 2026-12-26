import SwiftUI
import UIKit

/// UIActivityViewController for AirDrop / Save to Files.
struct ShareSheet: UIViewControllerRepresentable {
    let items: [Any]
    /// The share finished or was cancelled (not called while the user can still pick another activity).
    var onDone: () -> Void = {}

    func makeUIViewController(context: Context) -> UIActivityViewController {
        let controller = UIActivityViewController(activityItems: items, applicationActivities: nil)
        controller.completionWithItemsHandler = { activity, completed, _, _ in
            if completed || activity == nil { onDone() }
        }
        return controller
    }

    func updateUIViewController(_ controller: UIActivityViewController, context: Context) {}
}
