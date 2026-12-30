use shoji::traits::backend::token_layout::{TokenClass, TokenSpan};

struct TokenClassChange {
    position: u32,
    // None if class could not be detected
    class: Option<TokenClass>,
}

#[derive(Default)]
pub(crate) struct TokenClassChanges {
    changes: Vec<TokenClassChange>,
}

impl TokenClassChanges {
    pub fn push(
        &mut self,
        position: u32,
        class: Option<TokenClass>,
    ) {
        if self.changes.last().is_some_and(|change| change.position == position) {
            self.changes.pop();
        }
        let current_class = self.changes.last().and_then(|change| change.class);
        if current_class != class {
            self.changes.push(TokenClassChange {
                position,
                class,
            });
        }
    }

    pub fn spans(
        &self,
        total_length: u32,
    ) -> Vec<TokenSpan> {
        let mut spans = Vec::with_capacity(self.changes.len());

        for (idx, change) in self.changes.iter().enumerate() {
            if change.position >= total_length {
                break;
            }
            let Some(class) = change.class else {
                continue;
            };

            let end = self.changes.get(idx + 1).map_or(total_length, |next| next.position.min(total_length));
            spans.push(TokenSpan {
                range: change.position..end,
                class,
            })
        }

        spans
    }
}

#[cfg(test)]
#[path = "../../../../unit/chat/hanashi/layout/token_class_change.rs"]
mod tests;
