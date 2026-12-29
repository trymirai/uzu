use std::ops::Range;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenClass {
    Answer,
    Reasoning,
    System,
    ToolCall,
    ToolResult,
    User,
}

#[derive(Debug)]
pub struct TokenSpan {
    pub range: Range<u32>,
    pub class: TokenClass,
}

#[derive(Debug)]
pub struct TokenLayout {
    pub length: usize,
    pub spans: Vec<TokenSpan>,
}
