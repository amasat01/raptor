// Generates the class specs (class names, slots, dedup recipes, watch flags, constants) and the derivative rule tables from
// rs/core/data/core.json, the manifest of the core kinds, as static data a context reads without building. The reader is the codec crate's.
use codec::json;
mod compile_checks;
use std::{env, fs, path::Path};
/// A string as a quoted Rust literal.
fn q(s: &str) -> String {
    format!("{:?}", s)
}
/// One class of the manifest: (class, base class, slots, binds, dedup code, watch).
type ClassRow = (
    String,
    String,
    Vec<String>,
    Option<bool>,
    Option<String>,
    Option<u8>,
    Vec<String>,
    Vec<String>,
);

/// One row of the rule table: (min, max or -1, result code, operand index, dtype, shape).
type RuleRow = (i64, i64, u8, i64, String, Vec<i64>);

/// One integer dtype of the table: its name, width, sign and whether it is a plane dtype (never mixes without a cast).
#[derive(Debug)]
pub struct IntegerRow {
    /// The dtype name.
    pub dtype: String,
    /// The width in bits.
    pub bits: u32,
    /// Whether the dtype is signed.
    pub signed: bool,
    /// Whether the arithmetic is `plane` (otherwise `index`).
    pub plane: bool,
}

/// The integer table of the manifest: the rows in order and the two widths of the address type.
#[derive(Debug)]
pub struct IntegerTable {
    /// One row per integer dtype.
    pub rows: Vec<IntegerRow>,
    /// The default width of the address type.
    pub address_bits: u32,
    /// The only other width the address type may take.
    pub wide_bits: u32,
}

/// A width of the table: 32 or 64 bits, anything else is refused by name.
fn width(what: &str, v: Option<&json::J>) -> Result<u32, String> {
    match v {
        Some(json::J::Num(n)) if *n == 32.0 || *n == 64.0 => Ok(*n as u32),
        Some(json::J::Num(n)) => Err(format!("integers: {what} is {n}, the widths are 32 and 64")),
        _ => Err(format!("integers: {what} is missing or not a number")),
    }
}

/// The names of the list constant `name` of the manifest.
fn const_names(m: &json::J, name: &str) -> Result<Vec<String>, String> {
    let list = m.get("consts").and_then(|c| c.get(name));
    list.map(|l| l.strs())
        .ok_or_else(|| format!("integers: the manifest has no list {name}"))
}

/// Reads the `integers` block and checks it against the vocabulary: every row names a dtype of `ir.DTYPES` once, every
/// integer dtype (`UPDATE_BIT_DTYPES`) has a row, widths are 32 or 64.
pub fn read_integers(m: &json::J) -> Result<IntegerTable, String> {
    let block = m
        .get("integers")
        .ok_or("the manifest has no integers block")?;
    let vocabulary = const_names(m, "ir.DTYPES")?;
    let mut rows: Vec<IntegerRow> = vec![];
    for r in block.get("dtypes").map(|d| d.arr()).unwrap_or_default() {
        let dtype = r
            .get("dtype")
            .and_then(|d| d.str())
            .ok_or("integers: a row has no dtype")?;
        if !vocabulary.iter().any(|v| v == dtype) {
            return Err(format!("integers: row {dtype} names no dtype of ir.DTYPES"));
        }
        if rows.iter().any(|x| x.dtype == dtype) {
            return Err(format!("integers: dtype {dtype} has a row twice"));
        }
        let arithmetic = r.get("arithmetic").and_then(|a| a.str());
        if !matches!(arithmetic, Some("index" | "plane")) {
            return Err(format!(
                "integers: row {dtype} has arithmetic {arithmetic:?}, not index or plane"
            ));
        }
        let Some(json::J::Bool(signed)) = r.get("signed") else {
            return Err(format!(
                "integers: row {dtype} does not state signed as true or false"
            ));
        };
        let signed = *signed;
        let bits = width(&format!("row {dtype} bits"), r.get("bits"))?;
        rows.push(IntegerRow {
            dtype: dtype.into(),
            bits,
            signed,
            plane: arithmetic == Some("plane"),
        });
    }
    for dtype in const_names(m, "UPDATE_BIT_DTYPES")? {
        if !rows.iter().any(|r| r.dtype == dtype) {
            return Err(format!("integers: integer dtype {dtype} has no row"));
        }
    }
    let address = block.get("address").ok_or("integers: no address row")?;
    Ok(IntegerTable {
        rows,
        address_bits: width("address bits", address.get("bits"))?,
        wide_bits: width("address wide_bits", address.get("wide_bits"))?,
    })
}

/// Writes the table as the rows of `rcore::integers`.
fn emit_integers(t: &IntegerTable, out: &mut String) {
    out.push_str("/// The integer rows of the manifest, in its order.\npub static INTEGERS: &[Integer] = &[\n");
    for r in &t.rows {
        let kind = if r.plane { "Plane" } else { "Index" };
        out.push_str(&format!(
            "    Integer {{ dtype: {}, bits: {}, signed: {}, arithmetic: Arithmetic::{kind} }},\n",
            q(&r.dtype),
            r.bits,
            r.signed
        ));
    }
    out.push_str(&format!(
        "];\n/// The default width of the address type.\npub const ADDRESS_BITS: u32 = {};\n/// The only other width of the address type.\npub const WIDE_ADDRESS_BITS: u32 = {};\n",
        t.address_bits, t.wide_bits
    ));
}

/// Writes the constants of the manifest that are plain lists and strings (the ones without a group prefix), then the lists
/// derived from the integer table: `INTEGER_BITS` (name, width pairs) and `INTEGER_SIGNED` (the signed names) and `INT_PLANE_DTYPES` (the names that never mix without a cast).
fn emit_constants(m: &json::J, t: &IntegerTable, out: &mut String) {
    for (k, v) in m.get("consts").unwrap().obj() {
        if k.contains('.') {
            continue;
        } // "group.NAME": a fact held once for both languages, emitted below as a typed constant
        if let json::J::Arr(a) = v {
            let items: Vec<String> = a.iter().map(|x| q(x.str().unwrap())).collect();
            out.push_str(&format!("    ({}, &[{}]),\n", q(k), items.join(", ")));
        }
    }
    let pairs: Vec<String> = t
        .rows
        .iter()
        .flat_map(|r| [q(&r.dtype), q(&r.bits.to_string())])
        .collect();
    out.push_str(&format!(
        "    (\"INTEGER_BITS\", &[{}]),\n",
        pairs.join(", ")
    ));
    let signed: Vec<String> = t
        .rows
        .iter()
        .filter(|r| r.signed)
        .map(|r| q(&r.dtype))
        .collect();
    out.push_str(&format!(
        "    (\"INTEGER_SIGNED\", &[{}]),\n",
        signed.join(", ")
    ));
    let planes: Vec<String> = t
        .rows
        .iter()
        .filter(|r| r.plane)
        .map(|r| q(&r.dtype))
        .collect();
    out.push_str(&format!(
        "    (\"INT_PLANE_DTYPES\", &[{}]),\n",
        planes.join(", ")
    ));
    out.push_str("];\n/// The string constants of the manifest, by name.\npub static STR_CONSTS: &[(&str, &str)] = &[\n");
    for (k, v) in m.get("consts").unwrap().obj() {
        if let json::J::Str(x) = v {
            if !k.contains('.') {
                out.push_str(&format!("    ({}, {}),\n", q(k), q(x)))
            }
        }
    }
    out.push_str("];\n");
}

/// Writes the facts of the manifest (names with a group prefix) as typed constants and the table that lists them.
fn emit_facts(m: &json::J, out: &mut String) {
    // the facts: an integer, a string or a list of strings, as a typed constant of `facts` (the name after the group)
    out.push_str(
        "/// A fact of the manifest: an integer, a string or a list of strings.\npub enum Fact {\n    /// An integer fact, and its decimal text.\n    I(i64, &'static str),\n    /// A string fact.\n    S(&'static str),\n    /// A list fact.\n    L(&'static [&'static str]),\n}\n/// The facts of the manifest as typed constants, named after the part past the group.\npub mod facts {\n",
    );
    let mut rows = String::new();
    for (k, v) in m.get("consts").unwrap().obj() {
        let Some((_, name)) = k.split_once('.') else {
            continue;
        };
        let kind = match v {
            json::J::Num(_) => "I",
            json::J::Str(_) => "S",
            _ => "L",
        };
        rows.push_str(&format!(
            "    ({}, {}),\n",
            q(k),
            match v {
                json::J::Num(n) =>
                    format!("Fact::I(facts::{name}, {})", q(&(*n as i64).to_string())),
                _ if kind == "L" => format!("Fact::L(&facts::{name})"),
                _ => format!("Fact::{kind}(facts::{name})"),
            }
        ));
        match v {
            json::J::Num(n) => out.push_str(&format!(
                "    /// The fact {k}.\n    pub const {name}: i64 = {};\n",
                *n as i64
            )),
            json::J::Str(s) => out.push_str(&format!(
                "    /// The fact {k}.\n    pub const {name}: &str = {};\n",
                q(s)
            )),
            json::J::Arr(a) => out.push_str(&format!(
                "    /// The fact {k}.\n    pub const {name}: [&str; {}] = [{}];\n",
                a.len(),
                a.iter()
                    .map(|x| q(x.str().unwrap()))
                    .collect::<Vec<_>>()
                    .join(", ")
            )),
            _ => panic!("fact {k}"),
        }
    }
    out.push_str("}\n");
    out.push_str(&format!("/// the facts as compiled, by \"group.NAME\" (what the binding reports to the drift test)\npub static FACT_ROWS: &[(&str, Fact)] = &[\n{rows}];\n"));
}

/// Reads the text of one dedup item of the manifest (`f:name`, `r:name`, `k`, ...) as the source of an `Item`.
fn item(x: &str) -> String {
    if x == "k" {
        return "Item::K".into();
    }
    let p: Vec<&str> = x.splitn(3, ':').collect();
    match p[0] {
        "f" => format!("Item::Field({})", q(p[1])),
        "r" => format!("Item::ReprOf({})", q(p[1])),
        "s" => format!("Item::Lit({})", q(p[1])),
        "names" => format!("Item::Names({})", q(p[1])),
        "skeys" => format!("Item::SinkKeys({})", q(p[1])),
        "body" => "Item::Body".to_string(),
        "skey" => format!("Item::Structure({})", q(p[1])),
        "litif" => format!("Item::LitIfSet({}, {})", q(p[1]), q(p[2])),
        "fieldif" => format!("Item::FieldIfSet({}, {})", q(p[1]), q(p[2])),
        "fx" => format!(
            "Item::FieldUnless({}, &[{}])",
            q(p[1]),
            p[2].split(',').map(q).collect::<Vec<_>>().join(", ")
        ),
        _ => panic!("dedup item {x}"),
    }
}

/// Reads every class of the manifest, with the binding, dedup recipe and watch flag a subclass takes from its base class.
fn read_classes(kinds: &[json::J]) -> Vec<ClassRow> {
    // (class, base class, slots, binds, dedup code, watch)
    let mut cl: Vec<ClassRow> = vec![];
    for k in kinds {
        let name = k.get("class").unwrap().str().unwrap().to_string();
        let base = match k.get("refines").and_then(|r| r.str()) {
            Some(r) => kinds
                .iter()
                .find(|x| x.get("name").unwrap().str() == Some(r))
                .unwrap()
                .get("class")
                .unwrap()
                .str()
                .unwrap()
                .to_string(),
            None => String::new(),
        };
        let slots = k.get("slots").map(|s| s.strs()).unwrap_or_default();
        let binds = k.get("binding").and_then(|b| b.str()).map(|b| b == "slot");
        let dedup = k.get("dedup").map(|d| {
            let w = d.strs();
            match w[0].as_str() {
                "none" => "Dedup::None".to_string(),
                "py" => "Dedup::Py".to_string(),
                "one" => format!("Dedup::One({})", item(&w[1])),
                "tup" => format!(
                    "Dedup::Tup(&[{}])",
                    w[1..]
                        .iter()
                        .map(|x| item(x))
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
                _ => panic!("dedup mode"),
            }
        });
        let watch = k.get("watch").and_then(|w| w.str()).map(|_| 1);
        let feathers = k.get("feathers").map(|f| f.strs()).unwrap_or_default();
        let state = k.get("state").map(|f| f.strs()).unwrap_or_default();
        cl.push((name, base, slots, binds, dedup, watch, feathers, state));
    }
    for i in 0..cl.len() {
        let base = cl[i].1.clone();
        if base.is_empty() {
            continue;
        }
        let b = cl.iter().find(|c| c.0 == base).unwrap().clone();
        if cl[i].3.is_none() {
            cl[i].3 = b.3
        }
        if cl[i].4.is_none() {
            cl[i].4 = b.4.clone()
        }
        if cl[i].5.is_none() {
            cl[i].5 = b.5
        }
    }
    cl
}

/// Reads the operand-count and result-type rule of one kind of the manifest.
fn rule_of(k: &json::J) -> RuleRow {
    let (mut lo, mut hi) = (0i64, -1i64);
    if let Some(o) = k.get("operands") {
        lo = o.get("min").map(|x| x.int()).unwrap_or(0);
        hi = match o.get("max") {
            Some(m) => {
                if m.str() == Some("many") {
                    -1
                } else {
                    m.int()
                }
            }
            None => -1,
        };
    }
    let (mut code, mut idx, mut dt, mut sh) = (0u8, 0i64, String::new(), vec![]);
    if let Some(r) = k.get("result") {
        let a = r.arr();
        match a[0].str().unwrap() {
            "carried" => {}
            "same_as" => {
                code = 1;
                idx = a[1].int()
            }
            "scalar_of" => {
                code = 2;
                idx = a[1].int()
            }
            "fixed" => {
                code = 3;
                dt = a[1].str().unwrap().to_string();
                sh = a[2].arr().iter().map(|x| x.int()).collect()
            }
            w => panic!("result rule {w}"),
        }
    }
    (lo, hi, code, idx, dt, sh)
}

/// Writes the table of rules, one row per kind of the manifest.
fn emit_rules(kinds: &[json::J], out: &mut String) {
    out.push_str(
        "/// The operand-count and result-type rule of each kind: (min, max or -1, result code, operand index, dtype, shape).\n#[allow(clippy::type_complexity)] // a generated table of rows, one tuple per class\n",
    );
    out.push_str("pub static RULES: &[(u32, i32, u8, u32, &str, &[i64])] = &[\n");
    for k in kinds {
        let (lo, hi, code, idx, dt, sh) = rule_of(k);
        out.push_str(&format!(
            "    ({lo}, {hi}, {code}, {idx}, {}, &[{}]),\n",
            q(&dt),
            sh.iter()
                .map(|x| x.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    out.push_str("];\n");
}

/// Writes the table of class specs.
fn emit_classes(cl: &[ClassRow], out: &mut String) {
    out.push_str("/// The node classes of the manifest, in its order.\npub static CLASSES: &[ClassSpec] = &[\n");
    for (n, b, s, bind, d, wt, f, st) in cl {
        out.push_str(&format!("    ClassSpec {{ name: {}, base: {}, slots: &[{}], binds: {}, dedup: {}, watch: {}, feathers: &[{}], state: &[{}] }},\n", q(n), q(b),
            s.iter().map(|x| q(x)).collect::<Vec<_>>().join(", "), bind.unwrap_or(false), d.clone().unwrap_or("Dedup::Py".into()), wt.unwrap_or(0), f.iter().map(|x| q(x)).collect::<Vec<_>>().join(", "), st.iter().map(|x| q(x)).collect::<Vec<_>>().join(", ")));
    }
    out.push_str("];\n");
}

/// Writes `CONTRACT`, the manifest's `contract`: the number of the IR's meaning (kinds, dtypes, fields, rules) and of the dump
/// that carries it. Refuses a value that is not a whole number from 1 to `u32::MAX`.
fn emit_contract(m: &json::J, out: &mut String) {
    let contract = match m.get("contract") {
        Some(json::J::Num(n)) if n.fract() == 0.0 && *n >= 1.0 && *n <= f64::from(u32::MAX) => {
            *n as u32
        }
        other => panic!("core.json: `contract` must be a whole number from 1, got {other:?}"),
    };
    out.push_str(&format!(
        "/// The IR contract: the number of the meaning of the kinds, dtypes, fields and rules, and of the dump that carries them.\npub const CONTRACT: u32 = {contract};\n"
    ));
}

/// A JSON value as the source of a `codec::json::J` constant expression, every text and list borrowed.
fn json_source(v: &json::J) -> String {
    match v {
        json::J::Null => "J::Null".into(),
        json::J::Bool(b) => format!("J::Bool({b})"),
        json::J::Num(n) => format!("J::Num({n:?})"),
        json::J::Str(s) => format!("J::Str(Cow::Borrowed({}))", q(s)),
        json::J::Arr(a) => {
            let items: Vec<String> = a.iter().map(json_source).collect();
            format!("J::Arr(Cow::Borrowed(&[{}]))", items.join(", "))
        }
        json::J::Obj(o) => {
            let members: Vec<String> = o
                .iter()
                .map(|(k, x)| format!("(Cow::Borrowed({}), {})", q(k), json_source(x)))
                .collect();
            format!("J::Obj(Cow::Borrowed(&[{}]))", members.join(", "))
        }
    }
}

/// Writes `RULE_TABLES`, the manifest's `rules` section (the derivative templates, defs and modes) as a static document.
fn emit_rule_tables(m: &json::J, out: &mut String) {
    let rules = m.get("rules").unwrap_or(&json::J::Null);
    out.push_str(&format!(
        "/// The manifest's `rules` section: the derivative templates, the defs and the modes, as written in core.json.\n#[allow(clippy::approx_constant)] // the numbers are the manifest's, written as it states them\npub static RULE_TABLES: J = {};\n",
        json_source(rules)
    ));
}

/// Writes the generated specs file into the build output directory.
fn main() {
    // an absolute path: a reader of this line need not know which folder the script ran in
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/core.json");
    println!("cargo:rerun-if-changed={}", manifest.display());
    let m = json::parse(&fs::read_to_string(&manifest).unwrap()).unwrap();
    let mut out = String::from("/// The list constants of the manifest, by name.\npub static CONSTS: &[(&str, &[&str])] = &[\n");
    let integers = read_integers(&m).unwrap_or_else(|e| panic!("{e}"));
    emit_constants(&m, &integers, &mut out);
    emit_facts(&m, &mut out);
    emit_contract(&m, &mut out);
    let kinds = m.get("kinds").unwrap().arr();
    let cl = read_classes(kinds);
    emit_rules(kinds, &mut out);
    emit_classes(&cl, &mut out);
    emit_rule_tables(&m, &mut out);
    let dir = env::var("OUT_DIR").unwrap();
    fs::write(Path::new(&dir).join("specs.rs"), out).unwrap();
    let mut programs = String::new();
    compile_checks::emit_checks(&m, &mut programs).unwrap_or_else(|e| panic!("core.json: {e}"));
    fs::write(Path::new(&dir).join("checks.rs"), programs).unwrap();
    let mut rows = String::new();
    emit_integers(&integers, &mut rows);
    fs::write(Path::new(&dir).join("integers.rs"), rows).unwrap();
}
