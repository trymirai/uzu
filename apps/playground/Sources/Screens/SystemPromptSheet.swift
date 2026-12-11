import SwiftUI

/// Instructions the model follows for the open chat (or the next new one).
struct SystemPromptSheet: View {
    @State var prompt: String
    let onSave: (String) -> Void

    @Environment(\.dismiss) private var dismiss
    @FocusState private var focused: Bool

    var body: some View {
        NavigationStack {
            VStack(alignment: .leading, spacing: 12) {
                TextField("For example: Answer briefly, in plain language.", text: $prompt, axis: .vertical)
                    .font(.body)
                    .lineLimit(4...12)
                    .focused($focused)
                    .padding(16)
                    .background(Color.controlFill, in: .rect(cornerRadius: 20))
                Text("Read before every message in this chat.")
                    .font(.footnote)
                    .foregroundStyle(Color.textMuted)
                    .padding(.horizontal, 4)
                Spacer(minLength: 0)
            }
            .padding(.horizontal, 20)
            .padding(.top, 8)
            .background(Color.surface)
            .navigationTitle("System Prompt")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("Cancel") { dismiss() }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button {
                        onSave(prompt)
                        dismiss()
                    } label: {
                        Label("Save", icon: .check)
                    }
                }
            }
            // Here the keyboard is the point of opening the sheet.
            .onAppear { focused = true }
        }
        .presentationDetents([.medium, .large])
        .presentationDragIndicator(.visible)
    }
}
