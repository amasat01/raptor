//! The compiler of the check language: the manifest's named checks and each kind's constructor program, written as the source of
//! the static programs of `rcore::checks` (`CHECKS` in manifest order, `CTORS` ordered by class name).
use codec::json::J;
use std::collections::HashMap;

/// A string as a quoted Rust literal.
fn q(s: &str) -> String {
    format!("{s:?}")
}

/// The built-in functions of the check language.
const BUILTINS: &[&str] = &[
    "len",
    "isinstance",
    "tt",
    "width_of",
    "rem",
    "int",
    "tuple",
    "cat",
    "opt",
    "head",
    "first_ne_ttype",
    "first_not_node",
    "coalesce",
    "orelse",
    "name_of",
    "bool",
    "trip",
    "first_mismatch",
    "first_not_instance",
    "carry_fault",
    "index_fault",
    "sample_fault",
    "group_fault",
    "reduce_fault",
    "data_read_fault",
    "loop_group_fault",
    "function_fault",
    "call_fault",
    "call_result",
    "axis_fault",
    "axes_fault",
    "store_index_fault",
    "address_of",
    "expected_of",
    "ttype_fault",
    "literal_fault",
];
/// Variable names the language reserves.
const RESERVED: &[&str] = &["_cls", "_t", "_o"];

/// A result that fails with a message.
type R<T> = Result<T, String>;

/// The parser of the check language: a cursor over the characters of one expression. Each rule answers the source of the
/// `Expr` it read.
struct Parser<'a> {
    /// The characters of the text.
    c: Vec<char>,
    /// The cursor position.
    i: usize,
    /// The variable names in scope.
    vars: &'a [String],
    /// The names of the manifest's list constants, in the order of `CONSTS`.
    consts: &'a [String],
    /// The class names in scope.
    classes: &'a [String],
}
impl Parser<'_> {
    /// Skips white space.
    fn ws(&mut self) {
        while self.c.get(self.i) == Some(&' ') {
            self.i += 1
        }
    }
    /// Whether the next token is the word `w`.
    fn at(&self, w: &str) -> bool {
        w.chars()
            .enumerate()
            .all(|(k, ch)| self.c.get(self.i + k) == Some(&ch))
    }
    /// Takes the symbol `w` if it comes next.
    fn sym(&mut self, w: &str) -> bool {
        self.ws();
        if self.at(w) {
            self.i += w.chars().count();
            true
        } else {
            false
        }
    }
    /// Takes the keyword `w` if it comes next.
    fn kw(&mut self, w: &str) -> bool {
        self.ws();
        let n = w.chars().count();
        if self.at(w)
            && !self
                .c
                .get(self.i + n)
                .is_some_and(|x| x.is_alphanumeric() || *x == '_')
        {
            self.i += n;
            true
        } else {
            false
        }
    }
    /// Parses a disjunction.
    fn or(&mut self) -> R<String> {
        let mut l = self.and()?;
        while self.kw("or") {
            l = format!("Expr::Or(&{l}, &{})", self.and()?)
        }
        Ok(l)
    }
    /// Parses a conjunction.
    fn and(&mut self) -> R<String> {
        let mut l = self.not()?;
        while self.kw("and") {
            l = format!("Expr::And(&{l}, &{})", self.not()?)
        }
        Ok(l)
    }
    /// Parses a negation.
    fn not(&mut self) -> R<String> {
        if self.kw("not") {
            Ok(format!("Expr::Not(&{})", self.not()?))
        } else {
            self.cmp()
        }
    }
    /// Parses a comparison.
    fn cmp(&mut self) -> R<String> {
        let l = self.post()?;
        let op = if self.sym("==") {
            "Eq"
        } else if self.sym("!=") {
            "Ne"
        } else if self.sym("<") {
            "Lt"
        } else if self.sym(">") {
            "Gt"
        } else if self.kw("not") {
            if self.kw("in") {
                "NotIn"
            } else {
                return Err("expected `in` after `not`".into());
            }
        } else if self.kw("in") {
            "In"
        } else if self.kw("is") {
            if self.kw("not") {
                "IsNot"
            } else {
                "Is"
            }
        } else {
            return Ok(l);
        };
        Ok(format!("Expr::Cmp(&{l}, Cmp::{op}, &{})", self.post()?))
    }
    /// Parses a postfix chain: attributes, indexes and calls.
    fn post(&mut self) -> R<String> {
        let mut e = self.atom()?;
        loop {
            if self.sym(".") {
                e = format!("Expr::Attr(&{e}, {})", q(&self.name()?))
            } else if self.sym("[") {
                let i = self.or()?;
                if !self.sym("]") {
                    return Err("expected ]".into());
                }
                e = format!("Expr::Index(&{e}, &{i})")
            } else {
                return Ok(e);
            }
        }
    }
    /// Parses a name.
    fn name(&mut self) -> R<String> {
        self.ws();
        let st = self.i;
        while self
            .c
            .get(self.i)
            .is_some_and(|x| x.is_alphanumeric() || *x == '_')
        {
            self.i += 1
        }
        if st == self.i {
            return Err(format!("name expected at {}", self.i));
        }
        Ok(self.c[st..self.i].iter().collect())
    }
    /// Parses call arguments up to `close`; also reports whether a trailing comma was seen.
    fn args(&mut self, close: &str) -> R<(Vec<String>, bool)> {
        let (mut v, mut comma) = (vec![], false);
        loop {
            if self.sym(close) {
                return Ok((v, comma));
            }
            v.push(self.or()?);
            if self.sym(",") {
                comma = true
            } else if self.sym(close) {
                return Ok((v, comma));
            } else {
                return Err(format!("expected , or {close}"));
            }
        }
    }
    /// Parses an atom: a literal, a name, a tuple or a parenthesised expression.
    fn atom(&mut self) -> R<String> {
        self.ws();
        match self.c.get(self.i).copied() {
            Some('(') => {
                self.i += 1;
                let (mut v, comma) = self.args(")")?;
                if v.len() == 1 && !comma {
                    Ok(v.pop().unwrap())
                } else {
                    Ok(format!("Expr::Tuple(&[{}])", v.join(", ")))
                }
            }
            Some('\'') => {
                self.i += 1;
                let st = self.i;
                while self.c.get(self.i).is_some_and(|x| *x != '\'') {
                    self.i += 1
                }
                self.i += 1;
                let text: String = self.c[st..self.i - 1].iter().collect();
                Ok(format!("Expr::Str({})", q(&text)))
            }
            Some(c) if c.is_ascii_digit() => {
                let st = self.i;
                while self.c.get(self.i).is_some_and(|x| x.is_ascii_digit()) {
                    self.i += 1
                }
                self.c[st..self.i]
                    .iter()
                    .collect::<String>()
                    .parse::<i128>()
                    .map(|n| format!("Expr::Int({n})"))
                    .map_err(|_| "bad integer".to_string())
            }
            _ => {
                let n = self.name()?;
                match n.as_str() {
                    "None" => return Ok("Expr::Nil".into()),
                    "True" => return Ok("Expr::True".into()),
                    "False" => return Ok("Expr::False".into()),
                    _ => {}
                }
                if self.sym("(") {
                    if !BUILTINS.contains(&n.as_str()) {
                        return Err(format!("unknown function {n}"));
                    }
                    let args = self.args(")")?.0;
                    return Ok(format!("Expr::Call({}, &[{}])", q(&n), args.join(", ")));
                }
                if let Some(i) = self.vars.iter().position(|v| *v == n) {
                    Ok(format!("Expr::Var({i})"))
                } else if let Some(i) = self.consts.iter().position(|c| *c == n) {
                    Ok(format!("Expr::Const({i})"))
                } else if n == "TensorType" || n == "Node" || self.classes.contains(&n) {
                    Ok(format!("Expr::Class({})", q(&n)))
                } else {
                    Err(format!("unknown name {n}"))
                }
            }
        }
    }
}

/// The names a template or expression may use.
struct Scope<'a> {
    /// The variables in scope.
    vars: Vec<String>,
    /// The names of the manifest's list constants.
    consts: &'a [String],
    /// The class names.
    classes: &'a [String],
}
impl Scope<'_> {
    /// Compiles the expression text `t`.
    fn expr(&self, t: &str) -> R<String> {
        let mut p = Parser {
            c: t.chars().collect(),
            i: 0,
            vars: &self.vars,
            consts: self.consts,
            classes: self.classes,
        };
        let e = p.or()?;
        p.ws();
        if p.i != p.c.len() {
            return Err(format!("trailing text in `{t}`"));
        }
        Ok(e)
    }
    /// Compiles a message template into the source of its pieces.
    fn tmpl(&self, t: &str) -> R<String> {
        let (mut out, mut lit, c, mut i) =
            (vec![], String::new(), t.chars().collect::<Vec<_>>(), 0);
        while i < c.len() {
            if c[i] != '{' {
                lit.push(c[i]);
                i += 1;
                continue;
            }
            let (mut j, mut d) = (i + 1, 1);
            while j < c.len() {
                if c[j] == '{' {
                    d += 1
                }
                if c[j] == '}' {
                    d -= 1;
                    if d == 0 {
                        break;
                    }
                }
                j += 1
            }
            let mut inner: String = c[i + 1..j.min(c.len())].iter().collect();
            let r = inner.ends_with("!r");
            if r {
                inner.truncate(inner.len() - 2)
            }
            if !lit.is_empty() {
                out.push(format!("Piece::Lit({})", q(&std::mem::take(&mut lit))))
            }
            out.push(format!("Piece::Val({}, {r})", self.expr(&inner)?));
            i = j + 1;
        }
        if !lit.is_empty() {
            out.push(format!("Piece::Lit({})", q(&lit)))
        }
        Ok(format!("&[{}]", out.join(", ")))
    }
}

/// The parameter names of a parameter text.
fn names(p: &str) -> Vec<String> {
    p.split(',')
        .map(str::trim)
        .filter(|x| !x.is_empty() && *x != "*")
        .map(|x| {
            x.split('=')
                .next()
                .unwrap()
                .split(':')
                .next()
                .unwrap()
                .trim()
                .to_string()
        })
        .collect()
}

/// The source of the literal a default text writes: None, True, False, an integer, a quoted text or the empty tuple. Any
/// other text is refused by name, since a default the static form cannot hold must not be dropped silently.
fn literal(text: &str) -> String {
    let quoted = |c: char| text.len() >= 2 && text.starts_with(c) && text.ends_with(c);
    match text {
        "None" => "Lit::None".into(),
        "True" => "Lit::Bool(true)".into(),
        "False" => "Lit::Bool(false)".into(),
        "()" => "Lit::Tuple(&[])".into(),
        _ if quoted('\'') || quoted('"') => format!("Lit::Str({})", q(&text[1..text.len() - 1])),
        _ => match text.parse::<i128>() {
            Ok(n) => format!("Lit::Int({n})"),
            Err(_) => panic!(
                "core.json: the parameter default {text} is not a literal a program can hold"
            ),
        },
    }
}

/// The source of the default of each constructor parameter, in order (None: the parameter is required).
fn defaults(p: &str) -> Vec<String> {
    let (mut parts, mut cur, mut depth, mut quote) = (vec![], String::new(), 0i32, None::<char>);
    for ch in p.chars() {
        match quote {
            Some(q) => {
                cur.push(ch);
                if ch == q {
                    quote = None
                }
            }
            None => match ch {
                '\'' | '"' => {
                    quote = Some(ch);
                    cur.push(ch)
                }
                '(' | '[' | '{' => {
                    depth += 1;
                    cur.push(ch)
                }
                ')' | ']' | '}' => {
                    depth -= 1;
                    cur.push(ch)
                }
                ',' if depth == 0 => parts.push(std::mem::take(&mut cur)),
                _ => cur.push(ch),
            },
        }
    }
    parts.push(cur);
    parts
        .iter()
        .map(|x| x.trim())
        .filter(|x| !x.is_empty() && *x != "*")
        .map(|x| {
            let mut depth = 0i32;
            let eq = x.char_indices().find(|&(_, ch)| {
                match ch {
                    '[' | '(' => depth += 1,
                    ']' | ')' => depth -= 1,
                    _ => {}
                }
                ch == '=' && depth == 0
            });
            eq.map_or("None".into(), |(i, _)| {
                format!("Some({})", literal(x[i + 1..].trim()))
            })
        })
        .collect()
}

/// What a program's steps may refer to besides its own variables: the named checks, the constants and the class names.
struct Known<'a> {
    /// Each named check's position and parameter count, by name.
    named: &'a HashMap<String, (usize, usize)>,
    /// The names of the manifest's list constants.
    consts: &'a [String],
    /// The class names of the manifest.
    classes: &'a [String],
}

/// The parameters of a program: their names and the source of their defaults.
struct Params {
    /// The parameter names, in order.
    names: Vec<String>,
    /// The source of each parameter's default, in the same order.
    defaults: Vec<String>,
}

/// The source of a list of texts as a static slice.
fn texts(v: &[String]) -> String {
    format!(
        "&[{}]",
        v.iter().map(|x| q(x)).collect::<Vec<_>>().join(", ")
    )
}

/// Compiles one program from its manifest rows into the source of a `Prog`.
fn prog(
    who: &str,
    given: Params,
    steps: &[J],
    out: &[String],
    slots: Vec<String>,
    from: &[String],
    known: &Known,
) -> R<String> {
    let Params {
        names: params,
        defaults: pdef,
    } = given;
    let mut sc = Scope {
        vars: params.clone(),
        consts: known.consts,
        classes: known.classes,
    };
    sc.vars.extend(RESERVED.iter().map(|s| s.to_string()));
    let mut cs = vec![];
    for st in steps {
        let a = st.arr();
        let t = |i: usize| a.get(i).and_then(J::str).unwrap_or("");
        let w = |e: String| format!("{who}: {e}");
        cs.push(match t(0) {
            "let" => {
                let e = sc.expr(t(2)).map_err(w)?;
                sc.vars.push(t(1).to_string());
                format!("Step::Let({}, {e})", sc.vars.len() - 1)
            }
            "check" => format!(
                "Step::Check({}, {})",
                sc.expr(t(1)).map_err(w)?,
                sc.tmpl(t(2)).map_err(w)?
            ),
            "node" => format!(
                "Step::Node({}, {})",
                sc.expr(t(1)).map_err(w)?,
                sc.expr(t(2)).map_err(w)?
            ),
            "call" => {
                let args = (2..a.len())
                    .map(|i| sc.expr(t(i)))
                    .collect::<R<Vec<_>>>()
                    .map_err(w)?;
                match known.named.get(t(1)) {
                    Some((ix, np)) if *np == args.len() => {
                        format!("Step::Call({ix}, &[{}])", args.join(", "))
                    }
                    _ => return Err(format!("{who}: bad call of check {}", t(1))),
                }
            }
            x => return Err(format!("{who}: unknown step {x}")),
        });
    }
    let outs = out
        .iter()
        .map(|e| sc.expr(e))
        .collect::<R<Vec<_>>>()
        .map_err(|e| format!("{who}: {e}"))?;
    let from: Vec<String> = from
        .iter()
        .map(|t| match t.split_once('=') {
            Some((k, v))
                if !(t.starts_with('@') || t.starts_with("edge") || t.starts_with("op")) =>
            {
                let at = params.iter().position(|p| p == k);
                format!("({at:?}, {})", q(v))
            }
            _ => format!("(None, {})", q(t)),
        })
        .collect();
    Ok(format!(
        "Prog {{ pnames: {}, pdef: &[{}], params: {}, nvars: {}, steps: &[{}], out: &[{}], slots: {}, from: &[{}] }}",
        texts(&params),
        pdef.join(", "),
        params.len(),
        sc.vars.len(),
        cs.join(", "),
        outs.join(", "),
        texts(&slots),
        from.join(", ")
    ))
}

/// Compiles every program of the manifest `m` and writes `CHECKS` (the named checks, in manifest order) and `CTORS` (each
/// class's constructor program, ordered by class name so a context finds one by binary search).
pub fn emit_checks(m: &J, out: &mut String) -> R<()> {
    // the list constants a program may name: the manifest's undotted lists, in its order, which are the first rows of `CONSTS`
    let consts: Vec<String> = m
        .get("consts")
        .map_or(&[][..], J::obj)
        .iter()
        .filter(|(k, v)| matches!(v, J::Arr(_)) && !k.contains('.'))
        .map(|(k, _)| k.to_string())
        .collect();
    let kinds = m.get("kinds").ok_or("no kinds")?.arr();
    let classes: Vec<String> = kinds
        .iter()
        .filter_map(|k| k.get("class").and_then(J::str).map(String::from))
        .collect();
    let chk = m.get("checks").map_or(&[][..], J::obj);
    let named: HashMap<String, (usize, usize)> = chk
        .iter()
        .enumerate()
        .map(|(i, (k, v))| {
            (
                k.to_string(),
                (i, v.get("params").map_or(0, |p| p.arr().len())),
            )
        })
        .collect();
    let Some(&(node_base, _)) = named.get("node_base") else {
        return Err("the manifest declares no `node_base` check".into());
    };
    let known = Known {
        named: &named,
        consts: &consts,
        classes: &classes,
    };
    let mut checks = vec![];
    for (k, v) in chk {
        let params = v.get("params").map_or(vec![], J::strs);
        let required = vec!["None".to_string(); params.len()];
        let source = prog(
            k,
            Params {
                names: params,
                defaults: required,
            },
            v.get("steps").map_or(&[][..], J::arr),
            &[],
            vec![],
            &[],
            &known,
        )?;
        checks.push(format!("    ({}, {source}),\n", q(k)));
    }
    let mut ctors = vec![];
    for k in kinds {
        let Some(c) = k.get("ctor") else { continue };
        let cls = k
            .get("class")
            .and_then(J::str)
            .ok_or("a kind without a class")?
            .to_string();
        let mut slots = vec!["ttype".to_string(), "operands".to_string()];
        slots.extend(k.get("assigns").map_or(vec![], J::strs));
        let from = k.get("from").map_or(vec![], J::strs);
        let source = prog(
            &cls,
            Params {
                names: names(k.get("params").and_then(J::str).unwrap_or("")),
                defaults: defaults(k.get("params").and_then(J::str).unwrap_or("")),
            },
            c.get("steps").map_or(&[][..], J::arr),
            &c.get("out").map_or(vec![], J::strs),
            slots,
            &from,
            &known,
        )?;
        ctors.push((cls, source));
    }
    ctors.sort_by(|a, b| a.0.cmp(&b.0));
    out.push_str(&format!("/// The position in `CHECKS` of `node_base`, the check every constructor's node step runs.\npub const NODE_BASE: usize = {node_base};\n"));
    out.push_str("/// The named checks of the manifest, in its order; `Step::Call` names one by its position.\npub static CHECKS: &[(&str, Prog)] = &[\n");
    out.push_str(&checks.concat());
    out.push_str("];\n/// The constructor program of each class that has one, ordered by class name.\npub static CTORS: &[(&str, Prog)] = &[\n");
    for (cls, source) in ctors {
        out.push_str(&format!("    ({}, {source}),\n", q(&cls)));
    }
    out.push_str("];\n");
    Ok(())
}
