//! The tokens of a header: comments (kept, they become the docs), preprocessor lines, words and punctuation.

/// One token of a header.
#[derive(Debug, Clone, PartialEq)]
pub enum Token {
    /// A comment's text, its lines joined by single spaces.
    Comment(String),
    /// A preprocessor line after its `#`, as its words.
    Directive(Vec<String>),
    /// An identifier, a number or a string literal.
    Word(String),
    /// One character of punctuation.
    Punct(char),
}

/// The text with every run of white space made one space, trimmed.
fn one_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The tokens of a header text.
///
/// # Errors
/// An unterminated comment or string, or a character no declaration holds.
pub fn tokens(text: &str) -> Result<Vec<Token>, String> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = vec![];
    let mut at = 0;
    let mut line_start = true;
    while at < chars.len() {
        let ch = chars[at];
        let next = chars.get(at + 1).copied();
        if ch == '\n' {
            line_start = true;
            at += 1;
        } else if ch.is_whitespace() {
            at += 1;
        } else if ch == '/' && next == Some('*') {
            let end = find(&chars, at + 2, "*/").ok_or("a comment is not closed")?;
            out.push(Token::Comment(one_line(&collect(&chars[at + 2..end]))));
            at = end + 2;
        } else if ch == '/' && next == Some('/') {
            let end = find(&chars, at, "\n").unwrap_or(chars.len());
            out.push(Token::Comment(one_line(&collect(&chars[at + 2..end]))));
            at = end;
        } else if ch == '#' && line_start {
            let end = find(&chars, at, "\n").unwrap_or(chars.len());
            let line = collect(&chars[at + 1..end]);
            let line = line.split("/*").next().unwrap_or_default();
            out.push(Token::Directive(
                line.split_whitespace().map(String::from).collect(),
            ));
            at = end;
        } else if ch == '"' {
            let end = find(&chars, at + 1, "\"").ok_or("a string is not closed")?;
            out.push(Token::Word(collect(&chars[at..=end])));
            at = end + 1;
        } else if ch.is_alphanumeric() || ch == '_' {
            let end = (at..chars.len())
                .find(|&i| !(chars[i].is_alphanumeric() || chars[i] == '_'))
                .unwrap_or(chars.len());
            out.push(Token::Word(collect(&chars[at..end])));
            at = end;
        } else if "(){}[];,*=-".contains(ch) {
            out.push(Token::Punct(ch));
            at += 1;
        } else {
            let line_start = chars[..at]
                .iter()
                .rposition(|&c| c == '\n')
                .map_or(0, |i| i + 1);
            let line_end = find(&chars, at, "\n").unwrap_or(chars.len());
            let line = collect(&chars[line_start..line_end]);
            return Err(format!(
                "the character {ch:?} is no part of a declaration: {}",
                line.trim()
            ));
        }
        if ch != '\n' && !ch.is_whitespace() {
            line_start = false;
        }
    }
    Ok(out)
}

/// The first place at or after `from` where `what` starts.
fn find(chars: &[char], from: usize, what: &str) -> Option<usize> {
    let what: Vec<char> = what.chars().collect();
    (from..chars.len()).find(|&i| chars[i..].starts_with(&what))
}

/// The characters as a string.
fn collect(chars: &[char]) -> String {
    chars.iter().collect()
}
