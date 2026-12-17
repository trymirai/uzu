import ComposableArchitecture
import SwiftUI

/// Search on its own page: the title and close button stay put, the field sits above the keyboard,
/// which stays up for as long as the sheet is open. Every chat shows until you type, then the chats
/// that match with one line of where. Picking one opens it and closes the sheet.
struct ChatSearchSheet: View {
    let onSelect: (UUID) -> Void

    @Environment(\.dismiss) private var dismiss
    @SharedReader(.conversations) private var conversations
    @State private var query = ""
    @FocusState private var focused: Bool

    private var trimmed: String { query.trimmingCharacters(in: .whitespaces) }

    private var results: [(conversation: Conversation, snippet: AttributedString?)] {
        guard !trimmed.isEmpty else { return conversations.map { ($0, nil) } }
        return conversations.compactMap { conversation in
            if conversation.title.localizedCaseInsensitiveContains(trimmed) {
                return (conversation, nil)
            }
            for message in conversation.messages {
                if let snippet = Self.snippet(of: message.text, around: trimmed) {
                    return (conversation, snippet)
                }
            }
            return nil
        }
    }

    var body: some View {
        NavigationStack {
            Group {
                if results.isEmpty {
                    // A plain view keeps to the space above the field and keyboard, so this sits in
                    // the middle of what's visible.
                    Group {
                        if trimmed.isEmpty {
                            ContentUnavailableView("No chats yet", image: AppIcon.chats.name)
                        } else {
                            ContentUnavailableView.search(text: trimmed)
                        }
                    }
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                } else {
                    List {
                        Section(trimmed.isEmpty ? "All chats" : "Results") {
                            ForEach(results, id: \.conversation.id) { result in
                                row(result.conversation, snippet: result.snippet)
                            }
                        }
                    }
                    .listStyle(.plain)
                    .scrollContentBackground(.hidden)
                    .scrollDismissesKeyboard(.never)
                }
            }
            .safeAreaInset(edge: .bottom) { field }
            .background(Color.surface)
            .navigationTitle("Search")
            #if os(iOS)
                .navigationBarTitleDisplayMode(.inline)
            #endif
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { CloseButton() }
            }
        }
        .defaultFocus($focused, true)
        .onAppear { focused = true }
        // The keyboard belongs to this sheet: if anything takes focus away, give it back.
        .onChange(of: focused) { _, isFocused in
            if !isFocused { focused = true }
        }
    }

    private var field: some View {
        HStack(spacing: 8) {
            Icon(.search, size: 18)
                .foregroundStyle(Color.textMuted)
            TextField("Search chats", text: $query)
                .font(.body)
                .focused($focused)
                .submitLabel(.search)
                .autocorrectionDisabled()
                .onSubmit { focused = true }
            if !query.isEmpty {
                Button { query = "" } label: {
                    Icon(.clear, size: 18)
                        .frame(width: 44, height: 44)
                }
                .foregroundStyle(Color.textMuted)
                .buttonStyle(.plain)
                .accessibilityLabel("Clear search")
            }
        }
        .padding(.leading, 16)
        .padding(.trailing, query.isEmpty ? 16 : 4)
        .frame(height: 48)
        .glassEffect(.regular.interactive(), in: .capsule)
        .padding(.horizontal, 16)
        .padding(.bottom, 8)
    }

    private func row(_ conversation: Conversation, snippet: AttributedString?) -> some View {
        Button {
            onSelect(conversation.id)
            dismiss()
        } label: {
            VStack(alignment: .leading, spacing: 2) {
                Text(highlighted(conversation.title))
                    .font(.body)
                    .foregroundStyle(Color.textPrimary)
                    .lineLimit(1)
                if let snippet {
                    Text(snippet)
                        .font(.subheadline)
                        .foregroundStyle(Color.textMuted)
                        .lineLimit(1)
                }
            }
            .frame(maxWidth: .infinity, minHeight: 44, alignment: .leading)
            .contentShape(.rect)
        }
        .buttonStyle(.plain)
        .listRowBackground(Color.clear)
        .listRowSeparator(.hidden)
        .listRowInsets(EdgeInsets(top: 2, leading: 20, bottom: 2, trailing: 20))
    }

    /// The match in the title, set in semibold.
    private func highlighted(_ text: String) -> AttributedString {
        var string = AttributedString(text)
        if !trimmed.isEmpty, let range = string.range(of: trimmed, options: .caseInsensitive) {
            string[range].font = Font.body.weight(.semibold)
        }
        return string
    }

    /// One line of a message, starting a few words before the match, with the match in the primary
    /// colour. Markdown marks and line breaks are flattened first.
    private static func snippet(of text: String, around query: String) -> AttributedString? {
        let flat = text
            .replacingOccurrences(of: "**", with: "")
            .replacingOccurrences(of: "#", with: "")
            .split(whereSeparator: \.isNewline)
            .joined(separator: " ")
        guard let match = flat.range(of: query, options: .caseInsensitive) else { return nil }
        var start = flat.index(match.lowerBound, offsetBy: -24, limitedBy: flat.startIndex) ?? flat.startIndex
        // Begin on a whole word, never mid-word or on stray punctuation.
        if start != flat.startIndex, let space = flat[start..<match.lowerBound].firstIndex(of: " ") {
            start = flat.index(after: space)
        }
        var line = String(flat[start...]).trimmingCharacters(in: .whitespaces.union(.punctuationCharacters))
        if start != flat.startIndex { line = "…" + line }
        var string = AttributedString(line)
        if let range = string.range(of: query, options: .caseInsensitive) {
            string[range].foregroundColor = Color.textPrimary
        }
        return string
    }
}
