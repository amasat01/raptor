//! The declarations of a header's tokens: each statement is one of the forms the crate states, or it is refused by name.
use crate::lex::Token;
use std::collections::{BTreeMap, BTreeSet};

/// One declaration of a header. Every form carries its name and the comment that precedes it (empty for none).
#[derive(Debug)]
pub enum Item {
    /// `typedef struct x x;`: a type only ever used through a pointer.
    Opaque {
        /// The type name.
        name: String,
        /// The comment before it.
        doc: String,
    },
    /// `typedef <fixed-width integer> x;`.
    Alias {
        /// The type name.
        name: String,
        /// The Rust type it stands for.
        ty: String,
        /// The comment before it.
        doc: String,
    },
    /// `typedef struct { ... } x;`.
    Struct {
        /// The type name.
        name: String,
        /// Its members as (name, Rust type), in order.
        members: Vec<(String, String)>,
        /// The comment before it.
        doc: String,
    },
    /// One constant of an anonymous enum or an integer `#define`.
    Const {
        /// The constant's name.
        name: String,
        /// Its Rust type.
        ty: &'static str,
        /// Its value.
        value: i64,
        /// The comment before it.
        doc: String,
    },
    /// A prototype.
    Function {
        /// The function's name.
        name: String,
        /// Its parameters as (name, Rust type), in order.
        params: Vec<(String, String)>,
        /// Its Rust return type, `None` for `void`.
        ret: Option<String>,
        /// The comment before it.
        doc: String,
    },
}

/// What earlier statements declared: type names, constant values and configuration macros.
#[derive(Default)]
pub struct Known {
    /// The type names declared so far.
    types: BTreeSet<String>,
    /// The integer constants declared so far.
    constants: BTreeMap<String, i64>,
    /// The macros a C unit may set when it is compiled.
    configuration: BTreeSet<String>,
}

/// A conditional block the reader is inside.
#[derive(Clone, Copy, PartialEq)]
enum Frame {
    /// The include guard: its body is read.
    Guard,
    /// The C++ linkage block or a configuration section: its body is passed over.
    Passed,
}

/// The Rust keywords a C name may collide with.
const KEYWORDS: [&str; 38] = [
    "as", "break", "const", "continue", "crate", "else", "enum", "extern", "false", "fn", "for",
    "if", "impl", "in", "let", "loop", "match", "mod", "move", "mut", "pub", "ref", "return",
    "static", "struct", "super", "trait", "true", "type", "unsafe", "use", "where", "while",
    "async", "await", "dyn", "box", "yield",
];

/// A C name as a Rust identifier (a keyword is written raw).
fn ident(name: &str) -> String {
    if KEYWORDS.contains(&name) {
        format!("r#{name}")
    } else {
        name.to_string()
    }
}

/// The declarations of one header's tokens; `known` carries the types and constants of the headers read before it.
///
/// # Errors
/// The first directive or statement that is not one of the stated forms, by name.
pub fn items(tokens: &[Token], known: &mut Known) -> Result<Vec<Item>, String> {
    let (mut out, mut frames, mut statement, mut doc) = (vec![], vec![], vec![], vec![]);
    let mut at = 0;
    while at < tokens.len() {
        let passing = frames.contains(&Frame::Passed);
        match &tokens[at] {
            Token::Directive(words) => {
                if !statement.is_empty() {
                    return Err(format!(
                        "a directive inside a statement: #{}",
                        words.join(" ")
                    ));
                }
                doc.clear();
                let next = tokens.get(at + 1);
                if directive(words, next, passing, &mut frames, known, &mut out)? {
                    at += 1;
                }
            }
            _ if passing => {}
            Token::Comment(text) if statement.is_empty() => doc.push(text.clone()),
            Token::Comment(_) => {}
            Token::Punct(';') if depth(&statement) == 0 => {
                out.extend(statement_items(&statement, &doc.join(" "), known)?);
                statement.clear();
                doc.clear();
            }
            token => statement.push(token.clone()),
        }
        at += 1;
    }
    if !statement.is_empty() || !frames.is_empty() {
        return Err("the header ends inside a statement or a conditional block".into());
    }
    Ok(out)
}

/// The brace depth at the end of the tokens.
fn depth(tokens: &[Token]) -> i32 {
    tokens.iter().fold(0, |d, t| match t {
        Token::Punct('{') => d + 1,
        Token::Punct('}') => d - 1,
        _ => d,
    })
}

/// Reads one directive; true when it also consumed the next token (the `#define` of a guard or a configuration default).
fn directive(
    words: &[String],
    next: Option<&Token>,
    passing: bool,
    frames: &mut Vec<Frame>,
    known: &mut Known,
    out: &mut Vec<Item>,
) -> Result<bool, String> {
    let line = format!("#{}", words.join(" "));
    let word = |i: usize| words.get(i).map_or("", String::as_str);
    match word(0) {
        "endif" => frames
            .pop()
            .map(|_| false)
            .ok_or(format!("{line} closes no block")),
        "if" | "ifdef" | "ifndef" if passing => {
            frames.push(Frame::Passed);
            Ok(false)
        }
        "elif" | "else" | "error" | "define" if passing => Ok(false),
        "ifdef" if word(1) == "__cplusplus" => {
            frames.push(Frame::Passed);
            Ok(false)
        }
        "if" => {
            frames.push(Frame::Passed);
            Ok(false)
        }
        "ifndef" => {
            let Some(Token::Directive(define)) = next else {
                return Err(format!("{line} is followed by no #define of its name"));
            };
            if define.first().map(String::as_str) != Some("define") || define.get(1) != words.get(1)
            {
                return Err(format!("{line} is followed by no #define of its name"));
            }
            if define.len() == 2 {
                frames.push(Frame::Guard);
            } else {
                known.configuration.insert(word(1).to_string());
                frames.push(Frame::Passed);
            }
            Ok(true)
        }
        "include" => Ok(false),
        "define" => define(words, known, out).map(|()| false),
        _ => Err(format!("{line} is not a form the declarations hold")),
    }
}

/// Reads `#define NAME value`: an integer is a constant, a value that reads a configuration macro has no declaration.
fn define(words: &[String], known: &mut Known, out: &mut Vec<Item>) -> Result<(), String> {
    let line = format!("#{}", words.join(" "));
    let (Some(name), value) = (words.get(1), &words[2.min(words.len())..]) else {
        return Err(format!("{line} names nothing"));
    };
    if let [number] = value {
        if let Ok(value) = number.parse::<i64>() {
            known.constants.insert(name.clone(), value);
            out.push(Item::Const {
                name: name.clone(),
                ty: "c_int",
                value,
                doc: String::new(),
            });
            return Ok(());
        }
    }
    let reads_configuration = value.iter().any(|w| {
        w.split(|c: char| !(c.is_alphanumeric() || c == '_'))
            .any(|part| known.configuration.contains(part))
    });
    if reads_configuration {
        known.configuration.insert(name.clone());
        return Ok(());
    }
    Err(format!("{line} is a macro that is no integer constant"))
}

/// The words and punctuation of a statement as text, for a refusal.
fn text_of(tokens: &[Token]) -> String {
    let parts: Vec<String> = tokens
        .iter()
        .map(|t| match t {
            Token::Word(w) => w.clone(),
            Token::Punct(c) => c.to_string(),
            Token::Comment(_) | Token::Directive(_) => String::new(),
        })
        .collect();
    parts.join(" ")
}

/// The word at a place of the statement, or "".
fn word_at(tokens: &[Token], at: usize) -> &str {
    match tokens.get(at) {
        Some(Token::Word(w)) => w,
        _ => "",
    }
}

/// The declarations of one statement (its `;` removed).
fn statement_items(tokens: &[Token], doc: &str, known: &mut Known) -> Result<Vec<Item>, String> {
    let doc = doc.to_string();
    match (word_at(tokens, 0), word_at(tokens, 1)) {
        ("typedef", "struct") if tokens.len() == 4 && word_at(tokens, 2) == word_at(tokens, 3) => {
            let name = word_at(tokens, 2).to_string();
            known.types.insert(name.clone());
            Ok(vec![Item::Opaque { name, doc }])
        }
        ("typedef", "struct") => {
            let (Some(Token::Punct('{')), Some(Token::Punct('}')), [Token::Word(name)]) = (
                tokens.get(2),
                tokens.get(tokens.len() - 2),
                &tokens[tokens.len() - 1..],
            ) else {
                return Err(format!(
                    "not a struct of the declared forms: {}",
                    text_of(tokens)
                ));
            };
            let members = members(&tokens[3..tokens.len() - 2], known)?;
            known.types.insert(name.clone());
            Ok(vec![Item::Struct {
                name: name.clone(),
                members,
                doc,
            }])
        }
        ("typedef", base) if tokens.len() == 3 && fixed_width(base).is_some() => {
            let name = word_at(tokens, 2).to_string();
            let ty = fixed_width(base).unwrap_or_default().to_string();
            known.types.insert(name.clone());
            Ok(vec![Item::Alias { name, ty, doc }])
        }
        ("enum", _) => enumeration(tokens, &doc, known),
        ("typedef" | "struct" | "union", _) => Err(format!(
            "not a form the declarations hold: {}",
            text_of(tokens)
        )),
        _ => prototype(tokens, doc, known).map(|f| vec![f]),
    }
}

/// The Rust type of a fixed-width integer or another scalar C type the door uses.
fn fixed_width(c: &str) -> Option<&'static str> {
    Some(match c {
        "int8_t" => "i8",
        "int16_t" => "i16",
        "int32_t" => "i32",
        "int64_t" => "i64",
        "uint8_t" => "u8",
        "uint16_t" => "u16",
        "uint32_t" => "u32",
        "uint64_t" => "u64",
        "size_t" => "usize",
        "double" => "f64",
        "int" => "c_int",
        "char" => "c_char",
        _ => return None,
    })
}

/// The constants of `enum { NAME = integer, ... }`.
fn enumeration(tokens: &[Token], doc: &str, known: &mut Known) -> Result<Vec<Item>, String> {
    let refused = || format!("not an enum of integer constants: {}", text_of(tokens));
    let (Some(Token::Punct('{')), Some(Token::Punct('}'))) = (tokens.get(1), tokens.last()) else {
        return Err(refused());
    };
    let mut out = vec![];
    for entry in tokens[2..tokens.len() - 1].split(|t| *t == Token::Punct(',')) {
        let value = match entry {
            [Token::Word(_), Token::Punct('='), Token::Word(n)] => n.parse::<i64>().ok(),
            [Token::Word(_), Token::Punct('='), Token::Punct('-'), Token::Word(n)] => {
                n.parse::<i64>().ok().map(|v| -v)
            }
            _ => None,
        };
        let (Some(value), Token::Word(name)) = (value, &entry[0]) else {
            return Err(refused());
        };
        known.constants.insert(name.clone(), value);
        let doc = if out.is_empty() {
            doc.to_string()
        } else {
            String::new()
        };
        out.push(Item::Const {
            name: name.clone(),
            ty: "c_int",
            value,
            doc,
        });
    }
    Ok(out)
}

/// The members of a struct body: `type name;` or `type name[N];`, N an integer or a constant declared before.
fn members(tokens: &[Token], known: &Known) -> Result<Vec<(String, String)>, String> {
    let mut out = vec![];
    for member in tokens
        .split(|t| *t == Token::Punct(';'))
        .filter(|m| !m.is_empty())
    {
        let (name, ty, extent) = declarator(member, known)?;
        let ty = match extent {
            None => ty,
            Some(n) => format!("[{ty}; {n}]"),
        };
        out.push((name, ty));
    }
    Ok(out)
}

/// One prototype: `type name(params)`, `(void)` for none.
fn prototype(tokens: &[Token], doc: String, known: &Known) -> Result<Item, String> {
    let refused = || format!("not a form the declarations hold: {}", text_of(tokens));
    let open = tokens
        .iter()
        .position(|t| *t == Token::Punct('('))
        .ok_or_else(refused)?;
    if tokens.last() != Some(&Token::Punct(')')) || open < 2 {
        return Err(refused());
    }
    let (name, ret, extent) = declarator(&tokens[..open], known)?;
    let ret = (ret != "c_void").then_some(ret);
    let inner = &tokens[open + 1..tokens.len() - 1];
    if extent.is_some() || inner.iter().any(|t| matches!(t, Token::Punct('(' | ')'))) {
        return Err(refused());
    }
    let params = if let [Token::Word(void)] = inner {
        if void != "void" {
            return Err(refused());
        }
        vec![]
    } else {
        let mut params = vec![];
        for param in inner.split(|t| *t == Token::Punct(',')) {
            let (name, ty, extent) = declarator(param, known)?;
            // an array parameter is a pointer to its first element
            let ty = if extent.is_some() {
                format!("*mut {ty}")
            } else {
                ty
            };
            params.push((name, ty));
        }
        params
    };
    Ok(Item::Function {
        name,
        params,
        ret,
        doc,
    })
}

/// `[const] base *... name [N]`: the name, the Rust type and the array extent when there is one.
fn declarator(tokens: &[Token], known: &Known) -> Result<(String, String, Option<i64>), String> {
    let refused = || {
        format!(
            "not a declarator of the declared forms: {}",
            text_of(tokens)
        )
    };
    let constant = word_at(tokens, 0) == "const";
    let rest = &tokens[usize::from(constant)..];
    let end = rest
        .iter()
        .position(|t| *t == Token::Punct('['))
        .unwrap_or(rest.len());
    let (Some(Token::Word(base)), Some(name_at)) = (
        rest.first(),
        rest[..end]
            .iter()
            .rposition(|t| matches!(t, Token::Word(_))),
    ) else {
        return Err(refused());
    };
    let stars = &rest[1..name_at];
    let extent = match &rest[name_at + 1..] {
        [] => None,
        [Token::Punct('['), Token::Word(n), Token::Punct(']')] => Some(
            n.parse::<i64>()
                .ok()
                .or_else(|| known.constants.get(n).copied())
                .ok_or_else(refused)?,
        ),
        _ => return Err(refused()),
    };
    if name_at == 0 || stars.iter().any(|t| *t != Token::Punct('*')) {
        return Err(refused());
    }
    let mut ty = match fixed_width(base) {
        Some(t) => t.to_string(),
        None if base == "void" => "c_void".to_string(),
        None if known.types.contains(base) => base.clone(),
        None => {
            return Err(format!(
                "the type {base} is not declared before it is used: {}",
                text_of(tokens)
            ))
        }
    };
    for level in 0..stars.len() {
        let mutability = if level == 0 && constant {
            "const"
        } else {
            "mut"
        };
        ty = format!("*{mutability} {ty}");
    }
    if constant && stars.is_empty() {
        return Err(refused());
    }
    let Token::Word(name) = &rest[name_at] else {
        return Err(refused());
    };
    Ok((ident(name), ty, extent))
}
