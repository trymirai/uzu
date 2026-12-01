use iocraft::prelude::*;
use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

use crate::interactive::helpers::{SYMBOL_CURSOR, SYMBOL_NEW_LINE};

#[derive(Clone, Debug)]
pub struct InlineImage {
    number: usize,
    pub range: std::ops::Range<usize>,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Default)]
pub struct RenderedText {
    pub original_text: String,
    pub position: usize,
    pub images: Vec<InlineImage>,
}

impl RenderedText {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn segments(
        &self,
        maximal_width: usize,
    ) -> Vec<Vec<MixedTextContent>> {
        let cursor_at_end = self.position == graphemes_length(&self.original_text);
        let mut text = self.original_text.clone();
        if cursor_at_end {
            text.push_str(SYMBOL_CURSOR);
        }
        let cursor_position = self.position;

        let mut lines: Vec<Vec<MixedTextContent>> = vec![];
        let mut current_line: Vec<MixedTextContent> = vec![];
        let mut current_segment = String::new();
        let mut current_width = 0;

        let flush_segment = |line: &mut Vec<MixedTextContent>, segment: &mut String| {
            if !segment.is_empty() {
                line.push(MixedTextContent::new(segment.clone()));
                segment.clear();
            }
        };

        for (grapheme_index, (_, grapheme)) in text.grapheme_indices(true).enumerate() {
            let is_cursor = grapheme_index == cursor_position;
            let width = grapheme.width();

            if grapheme == SYMBOL_NEW_LINE {
                flush_segment(&mut current_line, &mut current_segment);
                if is_cursor {
                    current_line.push(MixedTextContent::new(SYMBOL_CURSOR.to_string()));
                }
                lines.push(current_line.clone());
                current_line.clear();
                current_width = 0;
                continue;
            }

            if current_width + width > maximal_width {
                flush_segment(&mut current_line, &mut current_segment);
                lines.push(current_line.clone());
                current_line.clear();
                current_width = 0;
            }

            if is_cursor {
                flush_segment(&mut current_line, &mut current_segment);
                let mut content = MixedTextContent::new(grapheme.to_string());
                if !cursor_at_end {
                    content.invert = true;
                }
                current_line.push(content);
            } else {
                current_segment.push_str(grapheme);
            }
            current_width += width;
        }

        flush_segment(&mut current_line, &mut current_segment);
        if !current_line.is_empty() {
            lines.push(current_line);
        }

        lines
    }
}

impl RenderedText {
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    pub fn add_character(
        &mut self,
        character: char,
    ) {
        self.insert_text(character.encode_utf8(&mut [0; 4]));
    }

    pub fn insert_text(
        &mut self,
        text: &str,
    ) {
        let at = self.cursor_byte();
        self.original_text.insert_str(at, text);
        for image in &mut self.images {
            if image.range.start >= at {
                image.range.start += text.len();
                image.range.end += text.len();
            }
        }
        self.set_cursor_byte(at + text.len());
    }

    fn cursor_byte(&self) -> usize {
        self.original_text
            .grapheme_indices(true)
            .nth(self.position)
            .map_or(self.original_text.len(), |(index, _)| index)
    }

    fn set_cursor_byte(
        &mut self,
        byte: usize,
    ) {
        self.position = self.original_text.grapheme_indices(true).take_while(|(index, _)| *index < byte).count();
    }

    pub fn insert_image(
        &mut self,
        bytes: Vec<u8>,
    ) {
        let at = self.cursor_byte();
        let mut number = 1;
        while self.images.iter().any(|image| image.number == number) {
            number += 1;
        }
        let label = format!("[Image #{number}]");
        self.insert_text(&label);
        let index = self.images.partition_point(|image| image.range.start < at);
        self.images.insert(
            index,
            InlineImage {
                number,
                range: at..at + label.len(),
                bytes,
            },
        );
    }

    fn snap_cursor(
        &mut self,
        forward: bool,
    ) {
        let at = self.cursor_byte();
        if let Some(image) = self.images.iter().find(|image| image.range.start < at && at < image.range.end) {
            self.set_cursor_byte(if forward {
                image.range.end
            } else {
                image.range.start
            });
        }
    }

    pub fn previous_grapheme(&self) -> Option<&str> {
        self.position.checked_sub(1).and_then(|index| self.original_text.graphemes(true).nth(index))
    }

    pub fn remove_character(&mut self) {
        if self.position == 0 {
            return;
        }

        let end = self.cursor_byte();
        self.move_position_left();
        self.delete_bytes(self.cursor_byte(), end);
    }

    fn delete_bytes(
        &mut self,
        mut start: usize,
        mut end: usize,
    ) {
        self.images.retain_mut(|image| {
            if image.range.end <= start {
                true
            } else if image.range.start >= end {
                image.range.start -= end - start;
                image.range.end -= end - start;
                true
            } else {
                start = start.min(image.range.start);
                end = end.max(image.range.end);
                false
            }
        });
        self.original_text.replace_range(start..end, "");
        self.set_cursor_byte(start);
    }

    pub fn remove_next_character(&mut self) {
        let start = self.cursor_byte();
        self.move_position_right();
        self.delete_bytes(start, self.cursor_byte());
    }

    pub fn move_position_left(&mut self) {
        if self.position > 0 {
            self.position -= 1;
            self.snap_cursor(false);
        }
    }

    pub fn move_position_right(&mut self) {
        if self.position < graphemes_length(&self.original_text) {
            self.position += 1;
            self.snap_cursor(true);
        }
    }

    pub fn move_position_to_start(&mut self) {
        self.position = 0;
    }

    pub fn move_position_to_end(&mut self) {
        self.position = graphemes_length(&self.original_text);
    }

    pub fn move_position_up(
        &mut self,
        maximal_width: usize,
    ) {
        let (row, column) = grapheme_visual_position(&self.original_text, self.position, maximal_width);
        if row == 0 {
            return;
        }
        self.position = grapheme_at_visual_position(&self.original_text, row - 1, column, maximal_width);
        self.snap_cursor(false);
    }

    pub fn move_position_down(
        &mut self,
        maximal_width: usize,
    ) {
        let (row, column) = grapheme_visual_position(&self.original_text, self.position, maximal_width);
        self.position = grapheme_at_visual_position(&self.original_text, row + 1, column, maximal_width);
        self.snap_cursor(true);
    }
}

fn graphemes_length(text: &str) -> usize {
    text.grapheme_indices(true).count()
}

pub fn grapheme_at_visual_position(
    text: &str,
    target_row: usize,
    target_col: usize,
    maximal_width: usize,
) -> usize {
    let mut row = 0usize;
    let mut column = 0usize;
    let mut result = 0;

    for (grapheme_index, grapheme) in text.grapheme_indices(true) {
        let width = grapheme.width();
        if grapheme != SYMBOL_NEW_LINE && column + width > maximal_width {
            row += 1;
            column = 0;
        }

        if row > target_row || (row == target_row && column > target_col) {
            return result;
        }
        result = grapheme_index;

        if grapheme == "\n" {
            row += 1;
            column = 0;
        } else {
            column += width;
        }
    }

    if column + 1 > maximal_width {
        row += 1;
        column = 0;
    }
    if row > target_row || (row == target_row && column > target_col) {
        return result;
    }
    graphemes_length(text)
}

pub fn grapheme_visual_position(
    text: &str,
    position: usize,
    maximal_width: usize,
) -> (usize, usize) {
    let mut row = 0usize;
    let mut column = 0usize;

    for (grapheme_index, grapheme) in text.grapheme_indices(true) {
        let width = grapheme.width();

        if grapheme != "\n" && column + width > maximal_width {
            row += 1;
            column = 0;
        }

        if grapheme_index == position {
            return (row, column);
        }

        if grapheme == "\n" {
            row += 1;
            column = 0;
        } else {
            column += width;
        }
    }

    if column + 1 > maximal_width {
        return (row + 1, 0);
    }
    (row, column)
}
