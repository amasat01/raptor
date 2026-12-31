//! The reading form of a node graph: the graph the roots reach as lines a person reads, in the IR's own words or in a front end's
//! words table. It is not stable across releases and is never parsed; the dump (`rx_dump`) is the record. A value is named `%k`
//! after its line k of the dump; loop bodies are the library's `body_nodes`, a break sits where `exit_form` puts it, and a
//! function's body is `function_body`. Owns the C door `rx_reading`.
use crate::door::{guard, put};
use crate::dump::{positions, refs};
use crate::record::{Ctx, Fault};
use crate::value::{text_val, Val};
use codec::json::{parse, J};
use std::collections::{HashMap, HashSet};
use std::ffi::{c_char, c_int};

/// The classes with a form of their own.
pub const FORMED: &[&str] = &[
    "Leaf",
    "Const",
    "Op",
    "At",
    "Select",
    "Dispatch",
    "Assign",
    "Update",
    "ReduceSamples",
    "SampleSum",
    "Loop",
    "LoopIndex",
    "LoopCarry",
    "LoopValue",
    "TapeRead",
    "Group",
    "Barrier",
    "GroupRank",
    "GroupSize",
    "GroupReduce",
    "GroupScan",
    "Param",
    "Function",
    "Call",
];

/// The classes that print in the generic form `%k = <Class>[.<kind>](<operands>, field=value, ...)`.
pub const GENERIC: &[&str] = &[
    "RoleConst",
    "SampleIndex",
    "SamplePosition",
    "AxisExtent",
    "Sample",
    "TapeWrite",
    "Finish",
    "LoopCount",
    "Scratch",
];

/// The base classes the table refines and no node is made of; met anyway, one prints in the generic form.
pub const BASES: &[&str] = &["Node", "Sink"];

/// The word categories of a words table.
const CATEGORIES: [&str; 5] = ["role", "tag", "dtype", "call", "keyword"];

/// The categories in which two keys never print one word: two types never print alike.
const ONE_WORD_EACH: [&str; 2] = ["dtype", "tag"];

/// The call keys the reading reads for the nodes of a class: the one table the words check and the renderer share.
enum Calls {
    /// The class prints no call: no key of it is read.
    Never,
    /// The key is the class name.
    Bare,
    /// The key is `Class.<value>`, the value of the field `slot`: a value of the core list `list` (for Op also a kind a wing
    /// declared), except the values `written` gives a written form of their own.
    By {
        /// The discriminating field.
        slot: &'static str,
        /// The core list of its values.
        list: &'static str,
        /// Whether a value has a written form, so no word.
        written: fn(&str) -> bool,
    },
}

/// The classes with a form of their own that print a call: their key is the class name.
const BARE_CALLS: [&str; 6] = [
    "Select",
    "Dispatch",
    "Group",
    "Barrier",
    "GroupRank",
    "GroupSize",
];

/// The op kinds written by a form named after them rather than an operator: integer division, cast, component.
const WRITTEN_BY_NAME: [&str; 3] = ["div", "cast", "component"];

/// The classes whose lines print a role word, with the core list of their roles (none: the role their class fixes).
const ROLE_WORDED: [(&str, Option<&str>); 4] = [
    ("Leaf", Some("LEAF_ROLES")),
    ("Update", Some("UPDATE_ROLES")),
    ("Assign", None),
    ("SampleSum", None),
];

/// The role keys the reading reads: the roles of the classes of `ROLE_WORDED`.
fn roles_read(c: &Ctx) -> Vec<String> {
    let mut roles: Vec<String> = vec![];
    for (class, list) in ROLE_WORDED {
        let held: Vec<String> = match list {
            Some(list) => crate::consts::names(list)
                .unwrap_or_default()
                .iter()
                .map(|r| r.to_string())
                .collect(),
            None => c.table.find(class).map_or(vec![], |i| {
                c.table.classes[i]
                    .fixed
                    .iter()
                    .filter_map(|(k, v)| match v {
                        Val::Str(role) if k == "role" => Some(role.clone()),
                        _ => None,
                    })
                    .collect()
            }),
        };
        for role in held {
            if !roles.contains(&role) {
                roles.push(role);
            }
        }
    }
    roles
}

/// The keyword keys the reading reads, with the field each one names in the group form.
const GROUP_KEYWORDS: [(&str, &str); 2] = [("count", "Group.count"), ("axes", "Group.axes")];

/// The call keys read for the class `class`; a kind a wing declares as an op is read as `Op.<kind>`, never by its class.
fn calls(c: &Ctx, class: usize) -> Calls {
    let k = &c.table.classes[class];
    let by = |slot, list, written| Calls::By {
        slot,
        list,
        written,
    };
    match k.name.as_str() {
        _ if k.decl.is_some() && c.table.is_a(class, "Op") => Calls::Never,
        "Op" => by("kind", "OP_KINDS", |kind| {
            INFIX.iter().chain(&PREFIX).any(|w| w.0 == kind) || WRITTEN_BY_NAME.contains(&kind)
        }),
        "GroupReduce" => by("op", "GROUP_REDUCE_OPS", |_| false),
        "GroupScan" => by("op", "GROUP_SCAN_OPS", |_| false),
        "SampleSum" | "ReduceSamples" => by("op", "CELL_OPS", |_| false),
        "Update" => by("op", "UPDATE_OPS", |op| AUGMENTED.iter().any(|a| a.0 == op)),
        name if BASES.contains(&name) => Calls::Never,
        name if FORMED.contains(&name) && !BARE_CALLS.contains(&name) => Calls::Never,
        _ => Calls::Bare,
    }
}

/// The op kinds written between their two operands.
const INFIX: [(&str, &str); 16] = [
    ("add", "+"),
    ("sub", "-"),
    ("mul", "*"),
    ("pow", "**"),
    ("mv", "@"),
    ("mm", "@"),
    ("gt", ">"),
    ("ge", ">="),
    ("lt", "<"),
    ("le", "<="),
    ("eq", "=="),
    ("ne", "!="),
    ("band", "&"),
    ("bor", "|"),
    ("bxor", "^"),
    ("floordiv", "//"),
];

/// The op kinds written between their two operands unless the words table gives their call a word, which they took before
/// they had an operator of their own.
const INFIX_UNLESS_WORDED: [(&str, &str); 3] = [("shl", "<<"), ("shr", ">>"), ("mod", "%")];

/// The op kinds written before their one operand.
const PREFIX: [(&str, &str); 2] = [("neg", "-"), ("invert", "~")];

/// The update ops written as an assignment operator.
const AUGMENTED: [(&str, &str); 5] = [
    ("store", "="),
    ("add", "+="),
    ("and", "&="),
    ("or", "|="),
    ("xor", "^="),
];

/// The default of a field a form shows only as an option: the text of the value, or one of the two markers below.
type Default = (&'static str, &'static str);

/// A field shown as an option whatever its value.
const ALWAYS: &str = "<always>";

/// A field shown as an option unless it equals the node's `name`.
const NAME: &str = "<name>";

/// The fields a form shows in its own line, and the defaults of the fields it shows only as `; field=value` when off them. A
/// field on neither list is an option whatever its value.
fn form_fields(class: &str) -> Option<(&'static [&'static str], &'static [Default])> {
    Some(match class {
        "Leaf" => (
            &["kind", "role", "name"],
            &[
                ("quantity", "None"),
                ("wire_index", "0"),
                ("sorted", "False"),
                ("axes", "()"),
            ],
        ),
        "Const" => (&["literal"], &[]),
        "Op" | "LoopValue" => (&["kind", "literal"], &[]),
        "Select" | "Dispatch" | "Barrier" | "GroupRank" | "GroupSize" => (&[], &[]),
        "At" => (&["kind", "literal"], &[("edge", "'clamp'")]),
        "Assign" => (&["kind", "role", "name"], &[("axes", "()")]),
        "Update" => (
            &["kind", "role", "name", "op"],
            &[
                ("conflict", "'unique'"),
                ("summation", "'auto'"),
                ("order", "'any'"),
                ("returns_old", "False"),
                ("reduced", "None"),
                ("axes", "()"),
                ("edge", ALWAYS),
            ],
        ),
        "SampleSum" => (
            &["kind", "role", "name", "op"],
            &[("columns", "1"), ("contract", "'auto'"), ("cell", NAME)],
        ),
        "ReduceSamples" => (
            &["op", "kept", "grid"],
            &[("contract", "'auto'"), ("key", ALWAYS), ("count", ALWAYS)],
        ),
        "Loop" => (
            &[
                "index",
                "carries",
                "nexts",
                "start",
                "stop",
                "step",
                "trip",
                "carry_count",
                "body_sinks",
                "exit_cond",
                "exit_values",
            ],
            &[
                ("count", "None"),
                ("count_tail", "False"),
                ("dynamic", "None"),
            ],
        ),
        "LoopIndex" => (&["depth", "name", "bounds"], &[]),
        "LoopCarry" => (&["depth", "slot", "name"], &[]),
        "Group" => (
            &[
                "membership",
                "count",
                "keys",
                "max_size",
                "axes",
                "body_sinks",
            ],
            &[("grid", "()"), ("scratch", "()")],
        ),
        "GroupReduce" => (&["op"], &[("order", "'tree'")]),
        "GroupScan" => (&["op"], &[("inclusive", "True")]),
        "Function" => (
            &["name", "params", "body"],
            &[
                ("scope", "'sample'"),
                ("natives", "()"),
                ("jvp", "None"),
                ("vjp", "()"),
            ],
        ),
        "Call" => (&["function"], &[]),
        "Param" => (&["name"], &[("access", "'read'")]),
        "TapeRead" => (&["kind", "literal", "slot"], &[]),
        _ => return None,
    })
}

/// A words table: for each category, the word each key prints as.
#[derive(Default)]
struct Words {
    /// The words of each category, by key.
    by_category: HashMap<&'static str, HashMap<String, String>>,
}

impl Words {
    /// The word of `key` in `category`, if the table gives one.
    fn get(&self, category: &str, key: &str) -> Option<&str> {
        self.by_category.get(category)?.get(key).map(String::as_str)
    }

    /// The word of `key` in `category`, or the key itself.
    fn or_key<'a>(&'a self, category: &str, key: &'a str) -> &'a str {
        self.get(category, key).unwrap_or(key)
    }
}

/// The words table of `text` (empty: the IR's own words), refused by name when it is outside the words contract.
fn words_of(c: &Ctx, text: &str) -> Result<Words, Fault> {
    let mut words = Words::default();
    if text.is_empty() {
        return Ok(words);
    }
    let refused = |why: String| Fault::Refused(format!("words: {why}"));
    let table = parse(text).map_err(|_| refused("not a JSON object".into()))?;
    let J::Obj(categories) = &table else {
        return Err(refused("not a JSON object".into()));
    };
    for (category, entries) in categories.iter() {
        let Some(&name) = CATEGORIES.iter().find(|&&c| c == category) else {
            return Err(refused(format!("unknown category {category:?}")));
        };
        let J::Obj(entries) = entries else {
            return Err(refused(format!("{name:?} is not an object")));
        };
        let held = words.by_category.entry(name).or_default();
        for (key, word) in entries.iter() {
            if let Some(why) = unread_key(c, name, key) {
                return Err(refused(format!("{name:?} has no key {key:?}: {why}")));
            }
            let Some(word) = word.str().filter(|w| !w.is_empty()) else {
                return Err(refused(format!(
                    "{name:?} key {key:?} is not a non-empty text"
                )));
            };
            if ONE_WORD_EACH.contains(&name) {
                if let Some((other, _)) = held.iter().find(|(_, w)| *w == word) {
                    return Err(refused(format!(
                        "{name:?} prints {word:?} for {other:?} and {key:?}"
                    )));
                }
            }
            held.insert(key.to_string(), word.to_string());
        }
    }
    Ok(words)
}

/// Why `key` is no key of `category` the reading reads, or nothing when it is one: a role of `roles_read`,
/// a core dtype, any tag, a call key of the table `calls`, a keyword of `GROUP_KEYWORDS`.
fn unread_key(c: &Ctx, category: &str, key: &str) -> Option<String> {
    let listed =
        |list: &str, word: &str| crate::consts::names(list).is_some_and(|l| l.contains(&word));
    match category {
        "role" => {
            let read = roles_read(c);
            (!read.iter().any(|r| r == key)).then(|| {
                let read: Vec<String> = read.iter().map(|r| format!("{r:?}")).collect();
                format!("the role keys read are {}", read.join(", "))
            })
        }
        "dtype" => {
            (!listed("ir.DTYPES", key)).then(|| "the dtype keys read are the core dtypes".into())
        }
        "keyword" => (!GROUP_KEYWORDS.iter().any(|k| k.1 == key)).then(|| {
            let read: Vec<String> = GROUP_KEYWORDS
                .iter()
                .map(|k| format!("{:?}", k.1))
                .collect();
            format!("the keyword keys read are {}", read.join(", "))
        }),
        "call" => {
            let (class, value) = key
                .split_once('.')
                .map_or((key, None), |(k, v)| (k, Some(v)));
            let Some(index) = c.table.find(class) else {
                return Some(format!("no class {class:?}"));
            };
            match (calls(c, index), value) {
                (Calls::Never, _) => Some(format!("the reading prints no call for {class}")),
                (Calls::Bare, None) => None,
                (Calls::Bare, Some(_)) => Some(format!("{class} is read as {class:?} alone")),
                (Calls::By { slot, .. }, None) => {
                    Some(format!("{class} is read as \"{class}.<{slot}>\""))
                }
                (
                    Calls::By {
                        slot,
                        list,
                        written,
                    },
                    Some(value),
                ) => {
                    if !listed(list, value) && !(class == "Op" && declared_op_kind(c, value)) {
                        Some(format!("{value:?} is no {class} {slot}"))
                    } else if written(value) {
                        Some(format!(
                            "{class} {slot} {value:?} has a written form of its own"
                        ))
                    } else {
                        None
                    }
                }
            }
        }
        _ => None,
    }
}

/// The keys of a words table the reading reads, by category: every key the words check accepts, tags aside (any tag is a
/// key). Enumerated through the check itself, so the two cannot differ.
pub fn words_keys(c: &Ctx) -> Vec<(&'static str, String)> {
    let names = |list: &str| crate::consts::names(list).unwrap_or_default();
    let mut values: Vec<String> = [
        "OP_KINDS",
        "GROUP_REDUCE_OPS",
        "GROUP_SCAN_OPS",
        "CELL_OPS",
        "UPDATE_OPS",
    ]
    .iter()
    .flat_map(|l| names(l))
    .map(str::to_string)
    .collect();
    values.extend(
        c.table
            .classes
            .iter()
            .filter_map(|k| k.decl.as_ref().map(|d| d.name.clone())),
    );
    let mut candidates: Vec<(&'static str, String)> = vec![];
    candidates.extend(roles_read(c).into_iter().map(|r| ("role", r)));
    candidates.extend(names("ir.DTYPES").iter().map(|d| ("dtype", d.to_string())));
    for k in &c.table.classes {
        candidates.push(("call", k.name.clone()));
        candidates.extend(values.iter().map(|v| ("call", format!("{}.{v}", k.name))));
        candidates.extend(
            k.slots
                .iter()
                .map(|f| ("keyword", format!("{}.{f}", k.name))),
        );
    }
    let mut keys: Vec<(&'static str, String)> = vec![];
    for (category, key) in candidates {
        if unread_key(c, category, &key).is_none() && !keys.contains(&(category, key.clone())) {
            keys.push((category, key));
        }
    }
    keys
}

/// Whether a wing declared the op kind `kind` into this context.
fn declared_op_kind(c: &Ctx, kind: &str) -> bool {
    c.table
        .kind(kind)
        .is_some_and(|i| c.table.classes[i].decl.is_some() && c.table.is_a(i, "Op"))
}

/// The block a node's line is printed in, when not the kernel's own.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Block {
    /// The body of the loop node.
    Loop(u32),
    /// The body of the function node.
    Function(u32),
    /// The body of the group node.
    Group(u32),
}

/// Who a printed name stands for: an array (every leaf and store target of that name) or one node.
#[derive(Clone, PartialEq, Eq)]
enum Entity {
    /// The array of that name.
    Array(String),
    /// One node.
    Node(u32),
}

/// One reading being written: the graph, its blocks and names, and the lines so far.
struct Reading<'a> {
    /// The context.
    c: &'a Ctx,
    /// The words the text prints.
    words: &'a Words,
    /// The reached nodes in dump order.
    order: Vec<u32>,
    /// The dump line of each node, by handle.
    line: Vec<u32>,
    /// The nodes that use each node (as an operand or as a body sink).
    users: HashMap<u32, Vec<u32>>,
    /// The block of each node not in the kernel's own.
    block: HashMap<u32, Block>,
    /// The body of each loop, in the library's order.
    loop_bodies: HashMap<u32, Vec<u32>>,
    /// The body of each function, in post-order.
    function_bodies: HashMap<u32, Vec<u32>>,
    /// The printed name of each named node.
    names: HashMap<u32, String>,
    /// The ops written inside the one store line that uses them.
    folded: HashSet<u32>,
    /// The lines so far, each with its store's role word (empty for none).
    lines: Vec<(String, String)>,
    /// The last type printed at each depth of the block being written.
    last_type: HashMap<usize, String>,
}

/// The name of the class of `h`.
fn class_of(c: &Ctx, h: u32) -> &str {
    &c.table.classes[c.nodes[h as usize].class].name
}

/// The value of the field `name` of `h`, or None when its class has no such slot.
fn field(c: &Ctx, h: u32, name: &str) -> Val {
    c.field(h, name).unwrap_or(Val::None)
}

/// The text of a field holding a name.
fn name_field(c: &Ctx, h: u32) -> String {
    match field(c, h, "name") {
        Val::Str(s) => s,
        other => text_val(&other),
    }
}

/// The nodes a field holds.
fn held(c: &Ctx, h: u32, name: &str) -> Vec<u32> {
    let mut out = vec![];
    refs(&field(c, h, name), &mut out);
    out
}

/// An integer field.
fn int_field(c: &Ctx, h: u32, name: &str) -> i128 {
    match field(c, h, name) {
        Val::Int(i) => i,
        _ => 0,
    }
}

/// The indices of a component's literal as written inside brackets: one integer, or a tuple of integers (one per axis);
/// None for any other literal, which keeps the generic form.
fn component_indices(lit: &Val) -> Option<String> {
    let at: Vec<String> = match lit {
        Val::Int(k) => vec![k.to_string()],
        Val::Tuple(t) if !t.is_empty() => t
            .iter()
            .map(|k| match k {
                Val::Int(k) => Some(k.to_string()),
                _ => None,
            })
            .collect::<Option<_>>()?,
        _ => return None,
    };
    Some(at.join(", "))
}

/// A literal's text: negative numbers in parentheses.
fn literal(v: &Val) -> String {
    let text = text_val(v);
    if matches!(v, Val::Int(_) | Val::Float(_)) && text.starts_with('-') {
        format!("({text})")
    } else {
        text
    }
}

impl<'a> Reading<'a> {
    /// The blocks, names and folds of the graph the roots reach.
    fn new(c: &'a Ctx, roots: &[u32], words: &'a Words) -> Result<Self, Fault> {
        let (seen, line) = positions(c, roots)?;
        let order: Vec<u32> = (0..seen.len() as u32)
            .filter(|&h| seen[h as usize])
            .collect();
        let mut r = Reading {
            c,
            words,
            order,
            line,
            users: HashMap::new(),
            block: HashMap::new(),
            loop_bodies: HashMap::new(),
            function_bodies: HashMap::new(),
            names: HashMap::new(),
            folded: HashSet::new(),
            lines: vec![],
            last_type: HashMap::new(),
        };
        for &h in &r.order {
            for &o in &c.nodes[h as usize].ops {
                r.users.entry(o).or_default().push(h);
            }
            for o in held(c, h, "body_sinks") {
                r.users.entry(o).or_default().push(h);
            }
        }
        r.place_blocks()?;
        r.name_entities();
        r.fold_stores();
        Ok(r)
    }

    /// The class name of `h`.
    fn class(&self, h: u32) -> &str {
        class_of(self.c, h)
    }

    /// Every node's block: function bodies, then loop bodies (the innermost wins), then group bodies.
    fn place_blocks(&mut self) -> Result<(), Fault> {
        let c = self.c;
        for &h in &self.order {
            if class_of(c, h) == "Function" {
                let body = held(c, h, "body");
                let params = held(c, h, "params");
                let nodes = body
                    .first()
                    .map_or(vec![], |&b| c.function_body(b, &params));
                for &k in &nodes {
                    self.block.insert(k, Block::Function(h));
                }
                self.function_bodies.insert(h, nodes);
            }
        }
        for &h in &self.order {
            if class_of(c, h) == "Loop" {
                self.loop_bodies.insert(h, c.body_nodes(h)?);
            }
        }
        for (&lp, body) in &self.loop_bodies {
            for &k in body {
                let inner = match self.block.get(&k) {
                    Some(Block::Loop(other)) => self.loop_bodies[other].len() > body.len(),
                    _ => true,
                };
                if inner {
                    self.block.insert(k, Block::Loop(lp));
                }
            }
        }
        let groups: Vec<u32> = self
            .order
            .iter()
            .copied()
            .filter(|&h| class_of(c, h) == "Group")
            .collect();
        for g in groups {
            let mut inside: HashSet<u32> = held(c, g, "body_sinks").into_iter().collect();
            loop {
                let before = inside.len();
                for &k in &self.order {
                    let outside = inside.contains(&k)
                        || self.block.contains_key(&k)
                        || ["Leaf", "Const"].contains(&class_of(c, k))
                        || k == g;
                    let used_inside = self
                        .users
                        .get(&k)
                        .is_some_and(|us| !us.is_empty() && us.iter().all(|u| inside.contains(u)));
                    if !outside && used_inside {
                        inside.insert(k);
                    }
                }
                if inside.len() == before {
                    break;
                }
            }
            for k in inside {
                self.block.entry(k).or_insert(Block::Group(g));
            }
        }
        Ok(())
    }

    /// The function whose body or parameters hold `h`, the scope of its names.
    fn scope_of(&self, h: u32) -> Option<u32> {
        if self.class(h) == "Param" {
            return self
                .function_bodies
                .keys()
                .copied()
                .find(|&f| held(self.c, f, "params").contains(&h));
        }
        match self.block.get(&h) {
            Some(Block::Function(f)) => Some(*f),
            _ => None,
        }
    }

    /// Rule N: leaves and store targets name arrays; loop indices, carries, functions and parameters take their own name unless
    /// another entity holds it in their scope, then the smallest free `name_<i>` that is no name anywhere in the reading.
    fn name_entities(&mut self) {
        let c = self.c;
        let named = [
            "Leaf",
            "Assign",
            "Update",
            "SampleSum",
            "LoopIndex",
            "LoopCarry",
            "Function",
            "Param",
        ];
        let everywhere: HashSet<String> = self
            .order
            .iter()
            .filter(|&&h| named.contains(&class_of(c, h)))
            .map(|&h| name_field(c, h))
            .collect();
        let mut taken: HashMap<(Option<u32>, String), Entity> = HashMap::new();
        for &h in &self.order {
            if ["Assign", "Update", "SampleSum"].contains(&class_of(c, h)) {
                let name = name_field(c, h);
                taken.insert((None, name.clone()), Entity::Array(name));
            }
        }
        for &h in &self.order {
            let entity = match class_of(c, h) {
                "Leaf" => Entity::Array(name_field(c, h)),
                "LoopIndex" | "LoopCarry" | "Function" | "Param" => Entity::Node(h),
                _ => continue,
            };
            let base = name_field(c, h);
            let scope = if class_of(c, h) == "Function" {
                None
            } else {
                self.scope_of(h)
            };
            let free = |name: &str| {
                taken
                    .get(&(scope, name.to_string()))
                    .is_none_or(|e| *e == entity)
            };
            let name = if free(&base) {
                base
            } else {
                (1..)
                    .map(|i| format!("{base}_{i}"))
                    .find(|n| !taken.contains_key(&(scope, n.clone())) && !everywhere.contains(n))
                    .unwrap_or_default()
            };
            taken.insert((scope, name.clone()), entity);
            self.names.insert(h, name);
        }
    }

    /// Rule S: an op used only by one assignment in the same block is written in that assignment's line.
    fn fold_stores(&mut self) {
        for &h in &self.order {
            if self.class(h) != "Assign" {
                continue;
            }
            let Some(&v) = self.c.nodes[h as usize].ops.first() else {
                continue;
            };
            let only_user = self.users.get(&v).is_some_and(|us| us.as_slice() == [h]);
            if self.class(v) == "Op" && only_user && self.block.get(&v) == self.block.get(&h) {
                self.folded.insert(v);
            }
        }
    }

    /// The type of `h` in words: `<dtype>[shape] (<tag>)`.
    fn type_text(&self, h: u32) -> String {
        let n = &self.c.nodes[h as usize];
        let mut out = self.words.or_key("dtype", &n.dtype).to_string();
        if !n.shape.is_empty() {
            let dims: Vec<String> = n.shape.iter().map(i64::to_string).collect();
            out += &format!("[{}]", dims.join(","));
        }
        if let Some(tag) = &n.tag {
            out += &format!(" ({})", self.words.or_key("tag", tag));
        }
        out
    }

    /// How `h` is named where it is used: its name, its literal, its folded expression or `%k`.
    fn reference(&self, h: u32) -> String {
        if let Some(name) = self.names.get(&h) {
            return name.clone();
        }
        if self.class(h) == "Const" {
            return literal(&field(self.c, h, "literal"));
        }
        if self.folded.contains(&h) {
            return self.expression(h);
        }
        format!("%{}", self.line[h as usize])
    }

    /// The references of `hs`, joined by commas.
    fn references(&self, hs: &[u32]) -> String {
        hs.iter()
            .map(|&h| self.reference(h))
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// A field value: nodes by their references, tuples and lists element by element, any other value as the dump writes it.
    fn value(&self, v: &Val) -> String {
        match v {
            Val::Node(h) => self.reference(*h),
            Val::Tuple(t) if t.len() == 1 => format!("({},)", self.value(&t[0])),
            Val::Tuple(t) => format!(
                "({})",
                t.iter()
                    .map(|x| self.value(x))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            Val::List(t) => format!(
                "[{}]",
                t.iter()
                    .map(|x| self.value(x))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            other => text_val(other),
        }
    }

    /// The fields of `h` its form does not show and that are off their defaults, as `; field=value, ...`.
    fn options(&self, h: u32) -> String {
        let Some((shown, defaults)) = form_fields(self.class(h)) else {
            return String::new();
        };
        let n = &self.c.nodes[h as usize];
        let slots = &self.c.table.classes[n.class].slots;
        let mut out = vec![];
        for (slot, v) in slots.iter().zip(&n.fields) {
            if slot.starts_with('_') || shown.contains(&slot.as_str()) {
                continue;
            }
            let default = defaults
                .iter()
                .find(|d| d.0 == slot)
                .map_or(ALWAYS, |d| d.1);
            let at_default = match default {
                ALWAYS => false,
                NAME => *v == field(self.c, h, "name"),
                text => text_val(v) == text,
            };
            if !at_default {
                out.push(format!("{slot}={}", self.value(v)));
            }
        }
        if out.is_empty() {
            String::new()
        } else {
            format!("; {}", out.join(", "))
        }
    }

    /// The call key of `h` by the table `calls`, and the field its value comes from: `Op.<kind>` for an op kind a wing
    /// declared, `Class.<value>` for a discriminated class, else the class name.
    fn call_key(&self, h: u32) -> (String, Option<&'static str>) {
        let c = self.c;
        let class = self.class(h);
        let index = c.nodes[h as usize].class;
        if let Some(decl) = &c.table.classes[index].decl {
            if c.table.is_a(index, "Op") {
                return (format!("Op.{}", decl.name), None);
            }
        }
        match calls(c, index) {
            Calls::By { slot, .. } => match field(c, h, slot) {
                Val::Str(value) => (format!("{class}.{value}"), Some(slot)),
                _ => (class.to_string(), None),
            },
            _ => (class.to_string(), None),
        }
    }

    /// The callee of `h`: the word of its call key, or the key itself.
    fn callee(&self, h: u32) -> String {
        let (key, _) = self.call_key(h);
        self.words.get("call", &key).map_or(key, str::to_string)
    }

    /// Rule X: `<Class>[.<kind>](<operands>, field=value, ...)`, None and `_` fields omitted; the callee is the word of the
    /// call key, else the key, whose discriminating field is not repeated; a class without one shows its `kind` in the callee
    /// unless a word replaces the class name.
    fn generic(&self, h: u32) -> String {
        let n = &self.c.nodes[h as usize];
        let class = self.class(h);
        let (key, slot) = self.call_key(h);
        let word = self.words.get("call", &key);
        let slots = &self.c.table.classes[n.class].slots;
        let kind = match slots.iter().position(|s| s == "kind").map(|i| &n.fields[i]) {
            Some(Val::Str(kind)) if slot.is_none() && word.is_none() && key == class => Some(kind),
            _ => None,
        };
        let skipped = slot.or(kind.as_ref().map(|_| "kind"));
        let callee = match (word, kind) {
            (Some(word), _) => word.to_string(),
            (None, Some(kind)) => format!("{class}.{kind}"),
            (None, None) => key,
        };
        let mut args: Vec<String> = n.ops.iter().map(|&o| self.reference(o)).collect();
        for (slot, v) in slots.iter().zip(&n.fields) {
            if Some(slot.as_str()) != skipped && !slot.starts_with('_') && *v != Val::None {
                args.push(format!("{slot}={}", self.value(v)));
            }
        }
        format!("{callee}({})", args.join(", "))
    }

    /// The right side of the line of the value `h`.
    fn expression(&self, h: u32) -> String {
        let c = self.c;
        let ops = &c.nodes[h as usize].ops;
        match self.class(h) {
            "Op" => self.op_expression(h),
            "Select" => format!("{}({})", self.callee(h), self.references(ops)),
            "Dispatch" => format!(
                "{}({}, [{}])",
                self.callee(h),
                self.reference(ops[0]),
                self.references(&ops[1..])
            ),
            "At" => format!(
                "{}.at({}){}",
                self.reference(ops[0]),
                self.references(&ops[1..]),
                self.options(h)
            ),
            "LoopValue" => {
                let carries = held(c, ops[0], "carries");
                let carry = carries
                    .get(int_field(c, h, "literal") as usize)
                    .map_or(String::new(), |&k| self.reference(k));
                format!("%{}.{carry}", self.line[ops[0] as usize])
            }
            "TapeRead" => {
                let carries = held(c, ops[0], "carries");
                let carry = carries
                    .get(int_field(c, h, "slot") as usize)
                    .map_or(String::new(), |&k| self.reference(k));
                let lit = match field(c, h, "literal") {
                    Val::None => String::new(),
                    v => format!("; literal={}", text_val(&v)),
                };
                let at = ops.get(1).map_or(String::new(), |&i| self.reference(i));
                format!("%{}.tape.{carry}[{at}]{lit}", self.line[ops[0] as usize])
            }
            "GroupReduce" | "GroupScan" => format!(
                "{}({}){}",
                self.callee(h),
                self.references(ops),
                self.options(h)
            ),
            "GroupRank" | "GroupSize" => self.callee(h),
            "ReduceSamples" => self.reduction(h),
            "Call" => match c.called_function(h) {
                Some(f) => format!("{}({})", self.reference(f), self.references(ops)),
                None => self.generic(h),
            },
            _ => self.generic(h),
        }
    }

    /// The right side of an op: infix, prefix, a cast, a division by its rounding, a call by its word, or generic.
    fn op_expression(&self, h: u32) -> String {
        let c = self.c;
        let ops = &c.nodes[h as usize].ops;
        let kind = match field(c, h, "kind") {
            Val::Str(k) => k,
            _ => return self.generic(h),
        };
        let no_literal = field(c, h, "literal") == Val::None;
        let integer = rcore::integers::of(&c.nodes[h as usize].dtype).is_some();
        if kind == "div" && ops.len() == 2 {
            let (a, b) = (self.reference(ops[0]), self.reference(ops[1]));
            return if integer {
                format!("div({a}, {b}, rounding_mode='trunc')")
            } else {
                format!("{a} / {b}")
            };
        }
        if let Some((_, sign)) = INFIX
            .iter()
            .find(|i| i.0 == kind)
            .filter(|_| ops.len() == 2 && no_literal)
        {
            return format!(
                "{} {sign} {}",
                self.reference(ops[0]),
                self.reference(ops[1])
            );
        }
        if let Some((_, sign)) = PREFIX
            .iter()
            .find(|p| p.0 == kind)
            .filter(|_| ops.len() == 1)
        {
            return format!("{sign}{}", self.reference(ops[0]));
        }
        if kind == "cast" && ops.len() == 1 {
            let target = match field(c, h, "literal") {
                Val::Str(d) => self.words.or_key("dtype", &d).to_string(),
                v => text_val(&v),
            };
            return format!("astype({}, {target})", self.reference(ops[0]));
        }
        if let Some(word) = self
            .words
            .get("call", &self.call_key(h).0)
            .filter(|_| no_literal)
        {
            return format!("{word}({})", self.references(ops));
        }
        if let Some((_, sign)) = INFIX_UNLESS_WORDED
            .iter()
            .find(|i| i.0 == kind)
            .filter(|_| ops.len() == 2 && no_literal)
        {
            return format!(
                "{} {sign} {}",
                self.reference(ops[0]),
                self.reference(ops[1])
            );
        }
        match component_indices(&field(c, h, "literal")) {
            Some(at) if kind == "component" && ops.len() == 1 => {
                format!("{}[{at}]", self.reference(ops[0]))
            }
            _ => self.generic(h),
        }
    }

    /// A reduction over samples: `<call>(x, over=<grid axes not kept>)`, then its options.
    fn reduction(&self, h: u32) -> String {
        let c = self.c;
        let axis_names = |v: Val| -> Vec<Val> {
            match v {
                Val::Tuple(t) | Val::List(t) => t
                    .into_iter()
                    .filter_map(|p| match p {
                        Val::Tuple(mut pair) if !pair.is_empty() => Some(pair.remove(0)),
                        _ => None,
                    })
                    .collect(),
                _ => vec![],
            }
        };
        let kept = axis_names(field(c, h, "kept"));
        let over: Vec<Val> = axis_names(field(c, h, "grid"))
            .into_iter()
            .filter(|a| !kept.contains(a))
            .collect();
        let over = if over.len() == 1 {
            text_val(&over[0])
        } else {
            text_val(&Val::Tuple(over))
        };
        let value = self.reference(c.nodes[h as usize].ops[0]);
        format!(
            "{}({value}, over={over}){}",
            self.callee(h),
            self.options(h)
        )
    }

    /// Writes a line at `depth`.
    fn push(&mut self, depth: usize, text: String, note: String) {
        self.lines
            .push((format!("{}{text}", "    ".repeat(depth)), note));
    }

    /// Rule V: `target[: <type>] = text`, the type printed when it differs from the block's previous typed line.
    fn typed(&mut self, depth: usize, target: String, typed: u32, text: String, note: String) {
        let ttype = self.type_text(typed);
        let shown = if self.last_type.get(&depth) == Some(&ttype) {
            String::new()
        } else {
            format!(": {ttype}")
        };
        self.last_type.insert(depth, ttype);
        self.push(depth, format!("{target}{shown} = {text}"), note);
    }

    /// Opens a block at `depth`: its first typed line prints its type.
    fn open(&mut self, depth: usize) {
        self.last_type.remove(&depth);
    }

    /// The role word of a store.
    fn role_word(&self, h: u32) -> String {
        let role = match field(self.c, h, "role") {
            Val::Str(r) => r,
            other => text_val(&other),
        };
        self.words.or_key("role", &role).to_string()
    }

    /// The lines of the nodes `members` in order, at `depth`.
    fn lines_of(&mut self, members: &[u32], depth: usize) {
        for &h in members {
            self.node_line(h, depth);
        }
    }

    /// The line (or block) of node `h` at `depth`.
    fn node_line(&mut self, h: u32, depth: usize) {
        if ["Leaf", "Const", "LoopIndex", "LoopCarry", "Param"].contains(&self.class(h))
            || self.folded.contains(&h)
        {
            return;
        }
        let c = self.c;
        let ops = c.nodes[h as usize].ops.clone();
        match self.class(h) {
            "Assign" => {
                let v = ops[0];
                let typed = if self.folded.contains(&v) { v } else { h };
                let text = format!("{}{}", self.reference(v), self.options(h));
                self.typed(depth, name_field(c, h), typed, text, self.role_word(h));
            }
            "SampleSum" => {
                let text = format!(
                    "{}({}){}",
                    self.callee(h),
                    self.reference(ops[0]),
                    self.options(h)
                );
                self.typed(depth, name_field(c, h), h, text, self.role_word(h));
            }
            "Update" => self.update_line(h, depth),
            "Loop" => self.loop_lines(h, depth),
            "Group" => self.group_lines(h, depth),
            "Function" => self.function_lines(h, depth),
            "Barrier" => {
                let text = format!("{}()", self.callee(h));
                self.push(depth, text, String::new());
            }
            _ => {
                let text = self.expression(h);
                self.typed(
                    depth,
                    format!("%{}", self.line[h as usize]),
                    h,
                    text,
                    String::new(),
                );
            }
        }
    }

    /// An update: `name[<indices>] <op> <value>[; options]`, or the generic line for an op with no assignment operator.
    fn update_line(&mut self, h: u32, depth: usize) {
        let c = self.c;
        let ops = &c.nodes[h as usize].ops;
        let op = match field(c, h, "op") {
            Val::Str(o) => o,
            _ => String::new(),
        };
        match AUGMENTED.iter().find(|a| a.0 == op) {
            Some((_, sign)) => {
                let place = if ops.len() > 1 {
                    format!("[{}]", self.references(&ops[1..]))
                } else {
                    String::new()
                };
                let text = format!(
                    "{}{place} {sign} {}{}",
                    name_field(c, h),
                    self.reference(ops[0]),
                    self.options(h)
                );
                self.push(depth, text, self.role_word(h));
            }
            None => {
                let text = self.generic(h);
                self.typed(
                    depth,
                    format!("%{}", self.line[h as usize]),
                    h,
                    text,
                    String::new(),
                );
            }
        }
    }

    /// Rule L: the loop line, its body in the library's order with the break where `exit_form` puts it, and the carry update.
    fn loop_lines(&mut self, h: u32, depth: usize) {
        let c = self.c;
        let carries = held(c, h, "carries");
        let nexts = held(c, h, "nexts");
        let inits = &c.nodes[h as usize].ops;
        let index = held(c, h, "index")
            .first()
            .map_or(String::new(), |&i| self.reference(i));
        let (start, stop, step) = (
            int_field(c, h, "start"),
            int_field(c, h, "stop"),
            int_field(c, h, "step"),
        );
        let range = if step == 1 {
            format!("range({start}, {stop})")
        } else {
            format!("range({start}, {stop}, {step})")
        };
        let with: Vec<String> = carries
            .iter()
            .zip(inits)
            .map(|(&k, &i)| format!("{} = {}", self.reference(k), self.reference(i)))
            .collect();
        let with = if with.is_empty() {
            String::new()
        } else {
            format!(" with {}", with.join(", "))
        };
        let head = format!(
            "%{} = for {index} in {range}{with}{}:",
            self.line[h as usize],
            self.options(h)
        );
        self.push(depth, head, String::new());
        self.open(depth + 1);
        let body: Vec<u32> = self.loop_bodies[&h]
            .iter()
            .copied()
            .filter(|k| self.block.get(k) == Some(&Block::Loop(h)))
            .collect();
        let update = if carries.is_empty() {
            None
        } else {
            let names: Vec<String> = carries.iter().map(|&k| self.reference(k)).collect();
            Some(format!(
                "{} = {}",
                names.join(", "),
                self.references(&nexts)
            ))
        };
        let form = c.exit_form(h).unwrap_or(Val::None);
        let condition = held(c, h, "exit_cond");
        let values = held(c, h, "exit_values");
        match (form, condition.first()) {
            (Val::Str(place), Some(&cond)) if place == "head" || place == "middle" => {
                let mut cone = HashSet::new();
                let mut stack: Vec<u32> = std::iter::once(cond)
                    .chain(values.iter().copied())
                    .collect();
                while let Some(k) = stack.pop() {
                    if body.contains(&k) && cone.insert(k) {
                        stack.extend(&c.nodes[k as usize].ops);
                    }
                }
                let (before, after): (Vec<u32>, Vec<u32>) =
                    body.iter().partition(|k| cone.contains(k));
                self.lines_of(&before, depth + 1);
                self.push(
                    depth + 1,
                    format!("if {}:", self.reference(cond)),
                    String::new(),
                );
                let moved: Vec<(u32, u32)> = carries
                    .iter()
                    .copied()
                    .zip(values.iter().copied())
                    .filter(|(k, v)| k != v)
                    .collect();
                if !moved.is_empty() {
                    let targets: Vec<String> =
                        moved.iter().map(|&(k, _)| self.reference(k)).collect();
                    let sources: Vec<u32> = moved.iter().map(|&(_, v)| v).collect();
                    self.push(
                        depth + 2,
                        format!("{} = {}", targets.join(", "), self.references(&sources)),
                        String::new(),
                    );
                }
                self.push(depth + 2, "break".into(), String::new());
                self.lines_of(&after, depth + 1);
                if let Some(update) = update {
                    self.push(depth + 1, update, String::new());
                }
            }
            (form, condition) => {
                self.lines_of(&body, depth + 1);
                if let Some(update) = update {
                    self.push(depth + 1, update, String::new());
                }
                if let (Val::Str(_), Some(&cond)) = (form, condition) {
                    self.push(
                        depth + 1,
                        format!("if {}: break", self.reference(cond)),
                        String::new(),
                    );
                }
            }
        }
    }

    /// Rule G: `with <Group>(<membership>)[; options] as g:` and the group's body.
    fn group_lines(&mut self, h: u32, depth: usize) {
        let c = self.c;
        let keyword = |field: &str| {
            GROUP_KEYWORDS
                .iter()
                .find(|k| k.0 == field)
                .and_then(|k| self.words.get("keyword", k.1))
                .unwrap_or(field)
                .to_string()
        };
        let how = match field(c, h, "membership") {
            Val::Str(m) if m == "count" => {
                format!("{}={}", keyword("count"), text_val(&field(c, h, "count")))
            }
            Val::Str(m) if m == "key" => format!(
                "key={}, keys={}, max_size={}",
                c.nodes[h as usize]
                    .ops
                    .first()
                    .map_or("None".into(), |&k| self.reference(k)),
                text_val(&field(c, h, "keys")),
                text_val(&field(c, h, "max_size"))
            ),
            _ => format!("{}={}", keyword("axes"), self.value(&field(c, h, "axes"))),
        };
        let head = format!("with {}({how}){} as g:", self.callee(h), self.options(h));
        self.push(depth, head, String::new());
        self.open(depth + 1);
        let body: Vec<u32> = self
            .order
            .iter()
            .copied()
            .filter(|k| self.block.get(k) == Some(&Block::Group(h)))
            .collect();
        self.lines_of(&body, depth + 1);
    }

    /// Rule F: `def <name>(<params>)[; options]:`, the body, then `return <expression>`.
    fn function_lines(&mut self, h: u32, depth: usize) {
        let c = self.c;
        let params = held(c, h, "params");
        let head = format!(
            "def {}({}){}:",
            self.reference(h),
            self.references(&params),
            self.options(h)
        );
        self.push(depth, head, String::new());
        self.open(depth + 1);
        let root = held(c, h, "body").first().copied();
        let body: Vec<u32> = self.function_bodies[&h]
            .iter()
            .copied()
            .filter(|&k| Some(k) != root && self.block.get(&k) == Some(&Block::Function(h)))
            .collect();
        self.lines_of(&body, depth + 1);
        if let Some(root) = root {
            let value = if self.names.contains_key(&root) || self.class(root) == "Const" {
                self.reference(root)
            } else {
                self.expression(root)
            };
            self.push(depth + 1, format!("return {value}"), String::new());
        }
    }

    /// Rule I: one line per array read, in dump order: `name: <role or tag word> <type>[; options]`.
    fn input_lines(&mut self) {
        let c = self.c;
        let mut shown = HashSet::new();
        for &h in &self.order.clone() {
            if self.class(h) != "Leaf" || !shown.insert(self.names[&h].clone()) {
                continue;
            }
            let n = &c.nodes[h as usize];
            let tag_word = n.tag.as_deref().and_then(|t| self.words.get("tag", t));
            let word = tag_word.map_or_else(|| self.role_word(h), str::to_string);
            let mut ttype = self.words.or_key("dtype", &n.dtype).to_string();
            if !n.shape.is_empty() {
                let dims: Vec<String> = n.shape.iter().map(i64::to_string).collect();
                ttype += &format!("[{}]", dims.join(","));
            }
            if let (Some(tag), None) = (&n.tag, tag_word) {
                ttype += &format!(" ({tag})");
            }
            let text = format!("{}: {word} {ttype}{}", self.names[&h], self.options(h));
            self.push(1, text, String::new());
        }
    }

    /// The whole text: the inputs, then the kernel's own block, each store's role word in a column after the widest line.
    fn text(mut self) -> String {
        self.input_lines();
        self.open(1);
        for h in self.order.clone() {
            if !self.block.contains_key(&h) {
                self.node_line(h, 1);
            }
        }
        let width = self.lines.iter().map(|(l, _)| l.len()).max().unwrap_or(0) + 3;
        let mut out = String::new();
        for (line, note) in &self.lines {
            if note.is_empty() {
                out += line;
            } else {
                out += &format!("{line:width$}# {note}");
            }
            out.push('\n');
        }
        out
    }
}

/// The reading form of the graph the roots reach, in the words of `words` (empty: the IR's own words).
pub fn reading(c: &Ctx, roots: &[u32], words: &str) -> Result<String, Fault> {
    let words = words_of(c, words)?;
    Ok(Reading::new(c, roots, &words)?.text())
}

/// A door function over raw pointers.
///
/// # Safety
/// Every pointer must be valid for the length given beside it, as the header states.
#[no_mangle]
pub unsafe extern "C" fn rx_reading(
    ctx: *mut Ctx,
    roots: *const u32,
    n: usize,
    words: *const c_char,
    nwords: usize,
    buf: *mut c_char,
    cap: usize,
    len: *mut usize,
) -> c_int {
    guard(ctx, |c| {
        let roots = crate::door::slice(roots, n, "roots")?;
        let words = if nwords == 0 {
            ""
        } else if words.is_null() {
            return Err(Fault::BadArg("words is NULL".into()));
        } else {
            let bytes = unsafe { std::slice::from_raw_parts(words.cast::<u8>(), nwords) };
            std::str::from_utf8(bytes).map_err(|_| Fault::BadArg("words is not UTF-8".into()))?
        };
        let text = reading(c, roots, words)?;
        put(buf, cap, len, &text)
    })
}
