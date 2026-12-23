//! The reading form of a graph: the recorded texts of the probed kernels in a fixture's words and in the IR's own words, the
//! words contract, and the rules that keep two programs from printing one text.
#![allow(clippy::unwrap_used, clippy::expect_used)] // test code: a panic is the failure
use raptor_ir::door::{RX_OK, RX_REFUSED, RX_TRUNC};
use raptor_ir::dump::{rx_dump, rx_load};
use raptor_ir::reading::{reading, rx_reading, words_keys, BASES, FORMED, GENERIC};
use raptor_ir::record::{Ctx, Fault};
use raptor_ir::value::Val;
use std::collections::BTreeSet;
use std::ffi::c_char;
use std::path::PathBuf;

/// The probed kernels whose exact form and reading are recorded under tests/data/reading.
const KERNELS: [&str; 31] = [
    "break",
    "chain",
    "chain2",
    "chol",
    "dispatch",
    "elementwise",
    "f32",
    "group",
    "group_key",
    "head_break",
    "if",
    "jvp",
    "loop",
    "middle_break",
    "negpow",
    "nested_break",
    "nested_choice",
    "param",
    "random",
    "scatter",
    "shadow",
    "sum",
    "sum_over",
    "table",
    "tail_break",
    "two_calls",
    "two_calls_jvp",
    "vjp",
    "vjp_loop",
    "where",
    "words",
];

/// A file of the recorded data.
fn data(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/reading")
        .join(name);
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The words table of a front end, as the fixture records it.
fn words() -> String {
    data("words.json")
}

/// A fresh context holding the exact form `text`, and its roots.
fn load(text: &str) -> (Box<Ctx>, Vec<u32>) {
    let mut c = Box::new(Ctx::new().unwrap());
    let mut roots = vec![0u32; 1024];
    let mut n = 0;
    let status = unsafe {
        rx_load(
            &mut *c,
            text.as_ptr().cast(),
            text.len(),
            roots.as_mut_ptr(),
            roots.len(),
            &mut n,
        )
    };
    assert_eq!(status, RX_OK, "{}", c.err.to_string_lossy());
    roots.truncate(n);
    (c, roots)
}

/// The exact form of the graph the roots reach.
fn dump(c: &mut Ctx, roots: &[u32]) -> String {
    let mut buf = vec![0 as c_char; 1 << 20];
    let mut len = 0;
    let status = unsafe {
        rx_dump(
            c,
            roots.as_ptr(),
            roots.len(),
            buf.as_mut_ptr(),
            buf.len(),
            &mut len,
        )
    };
    assert_eq!(status, RX_OK);
    String::from_utf8(buf[..len].iter().map(|&b| b as u8).collect()).unwrap()
}

/// The reading of a recorded kernel in `words`.
fn read_kernel(kernel: &str, words: &str) -> String {
    let (c, roots) = load(&data(&format!("{kernel}.dump")));
    reading(&c, &roots, words).unwrap_or_else(|e| panic!("{kernel}: {e:?}"))
}

/// The refusal sentence of a words table over the `head_break` kernel.
fn refusal(words: &str) -> String {
    let (c, roots) = load(&data("head_break.dump"));
    match reading(&c, &roots, words) {
        Err(Fault::Refused(why)) => why,
        other => panic!("{words}: not refused: {other:?}"),
    }
}

/// Oracle: the recorded readings, each checked line by line against the specification's grammar when it was recorded.
#[test]
fn the_reading_of_each_probed_kernel_in_a_front_ends_words_is_its_recorded_text() {
    for kernel in KERNELS {
        assert_eq!(
            read_kernel(kernel, &words()),
            data(&format!("{kernel}.txt")),
            "{kernel}"
        );
    }
}

/// Oracle: the recorded readings in the IR's own words, what a C or C++ consumer reads.
#[test]
fn the_reading_of_each_probed_kernel_in_the_irs_own_words_is_its_recorded_text() {
    for kernel in KERNELS {
        assert_eq!(
            read_kernel(kernel, ""),
            data(&format!("{kernel}.ir.txt")),
            "{kernel}"
        );
    }
}

/// Oracle: the core manifest's class list: every class has a form, is on the generic list, or is a base no node is made of;
/// a class on none of the three is found, and no list names a class the manifest lacks.
#[test]
fn every_core_class_is_a_form_or_on_the_generic_list_both_ways() {
    let c = Ctx::new().unwrap();
    let core: BTreeSet<&str> = c.table.classes.iter().map(|k| k.name.as_str()).collect();
    let listed: BTreeSet<&str> = FORMED.iter().chain(GENERIC).chain(BASES).copied().collect();
    let uncovered = |classes: &BTreeSet<&str>| -> Vec<String> {
        classes.difference(&listed).map(|s| s.to_string()).collect()
    };
    assert_eq!(uncovered(&core), Vec::<String>::new());
    assert_eq!(
        listed.difference(&core).count(),
        0,
        "a list names a class the manifest lacks"
    );
    assert_eq!(
        FORMED.len() + GENERIC.len() + BASES.len(),
        listed.len(),
        "a class is on two lists"
    );
    let mut planted = core.clone();
    planted.insert("PlantedKind");
    assert_eq!(uncovered(&planted), ["PlantedKind"]);
}

/// Oracle: the exact form itself: every `%k` of a reading is line k of the exact form, a value of the type the line states.
#[test]
fn every_value_name_of_a_reading_is_its_line_of_the_exact_form() {
    for kernel in KERNELS {
        let text = data(&format!("{kernel}.dump"));
        let (mut c, roots) = load(&text);
        assert_eq!(
            dump(&mut c, &roots),
            text,
            "{kernel}: the loaded graph is the recorded one"
        );
        let lines: Vec<&str> = text.lines().filter(|l| l.starts_with("n|")).collect();
        for line in read_kernel(kernel, "").lines() {
            let line = line.trim_start();
            let Some(rest) = line.strip_prefix('%') else {
                continue;
            };
            let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
            let k: usize = digits.parse().unwrap();
            let parts: Vec<&str> = lines[k].split('|').collect();
            assert!(
                !["Leaf", "Const"].contains(&parts[1]),
                "{kernel}: %{k} is a {}",
                parts[1]
            );
            if let Some(typed) = rest[digits.len()..].strip_prefix(": ") {
                let dtype = typed.split([' ', '[']).next().unwrap();
                assert_eq!(
                    dtype, parts[2],
                    "{kernel}: %{k} is typed {} in the exact form",
                    parts[2]
                );
            }
        }
    }
}

/// Oracle: the words contract of the specification: each table outside it is refused by a sentence naming what is wrong.
#[test]
fn a_words_table_outside_the_contract_is_refused_by_name() {
    let cases = [
        ("[]", "words: not a JSON object"),
        (r#"{"colour": {}}"#, "words: unknown category \"colour\""),
        (
            r#"{"call": {"Op.sellect": "where"}}"#,
            "words: \"call\" has no key \"Op.sellect\": \"sellect\" is no Op kind",
        ),
        (
            r#"{"keyword": {"Grop.count": "lanes"}}"#,
            "words: \"keyword\" has no key \"Grop.count\": the keyword keys read are \"Group.count\", \"Group.axes\"",
        ),
        (
            r#"{"role": {"plane_on": "array"}}"#,
            "words: \"role\" has no key \"plane_on\": the role keys read are \"plane_in\", \"wide_in\", \"lookup\", \"terminated\", \"uniform\", \"nsamples\", \"mutable\", \"scratch\", \"plane_out\"",
        ),
        (
            r#"{"dtype": {"bf16": "bfloat16"}}"#,
            "words: \"dtype\" has no key \"bf16\": the dtype keys read are the core dtypes",
        ),
        (
            r#"{"dtype": {"i32": "int32", "int32": "int32"}}"#,
            "words: \"dtype\" prints \"int32\" for \"i32\" and \"int32\"",
        ),
        (
            r#"{"tag": {"index": "Index", "key": "Index"}}"#,
            "words: \"tag\" prints \"Index\" for \"index\" and \"key\"",
        ),
        (
            r#"{"call": {"Select": ""}}"#,
            "words: \"call\" key \"Select\" is not a non-empty text",
        ),
        (
            r#"{"call": ["Select"]}"#,
            "words: \"call\" is not an object",
        ),
    ];
    for (table, want) in cases {
        assert_eq!(refusal(table), want, "{table}");
    }
    let (c, roots) = load(&data("head_break.dump"));
    assert!(reading(&c, &roots, &words()).is_ok());
    assert!(reading(
        &c,
        &roots,
        r#"{"call": {"SampleSum.sum": "front.sum", "ReduceSamples.sum": "front.sum"}}"#
    )
    .is_ok());
}

/// Oracle: the C door's text protocol: the needed size on a short buffer, the text on a long one, a refusal with its sentence.
#[test]
fn the_door_answers_the_reading_by_the_text_protocol() {
    let (mut c, roots) = load(&data("head_break.dump"));
    let want = read_kernel("head_break", "");
    let mut len = 0;
    let status = unsafe {
        rx_reading(
            &mut *c,
            roots.as_ptr(),
            roots.len(),
            std::ptr::null(),
            0,
            std::ptr::null_mut(),
            0,
            &mut len,
        )
    };
    assert_eq!((status, len), (RX_TRUNC, want.len()));
    let mut buf = vec![0 as c_char; len + 1];
    let status = unsafe {
        rx_reading(
            &mut *c,
            roots.as_ptr(),
            roots.len(),
            std::ptr::null(),
            0,
            buf.as_mut_ptr(),
            buf.len(),
            &mut len,
        )
    };
    assert_eq!(status, RX_OK);
    assert_eq!(
        String::from_utf8(buf[..len].iter().map(|&b| b as u8).collect()).unwrap(),
        want
    );
    let table = "[]";
    let status = unsafe {
        rx_reading(
            &mut *c,
            roots.as_ptr(),
            roots.len(),
            table.as_ptr().cast(),
            table.len(),
            buf.as_mut_ptr(),
            buf.len(),
            &mut len,
        )
    };
    assert_eq!(status, RX_REFUSED);
    assert_eq!(c.err.to_string_lossy(), "words: not a JSON object");
}

/// Oracle: the grammar's generic form and the words contract: a kind a wing declares has no form of its own and prints by its
/// call key, its class, or the word a table gives that key.
#[test]
fn a_declared_dialect_kind_prints_in_the_generic_form() {
    let mut c = Ctx::new().unwrap();
    let manifest = r#"{"name":"w1","contract":3,"kinds":[{"name":"zz_twice","family":"expr","operands":{"min":1,"max":1},"result":["same_as",0]}]}"#;
    c.declare_dialect(manifest, r#"("w1",)"#).unwrap();
    let x = c.make("Leaf", "f64", &[], None, &[], "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'x'), ('quantity', None), ('wire_index', 0), ('sorted', False))").unwrap();
    let kind = c.table.kind("zz_twice").unwrap();
    let class = c.table.classes[kind].name.clone();
    let twice = c.make(&class, "f64", &[], None, &[x], "()").unwrap();
    let y = c
        .new_node("Assign", "(('name', 'y'), ('value', #0))", &[twice])
        .unwrap();
    let text = reading(&c, &[y], "").unwrap();
    assert!(text.contains(&format!("= {class}(x)")), "{text}");
    let worded = reading(&c, &[y], &format!(r#"{{"call": {{"{class}": "twice"}}}}"#)).unwrap();
    assert!(worded.contains("= twice(x)"), "{worded}");
}

/// Oracle: the integer floor division of the C writers floors, as Python's `//` does; integer `div` truncates.
#[test]
fn floor_division_reads_as_the_floor_operator_and_integer_division_states_truncation() {
    let text = read_kernel("words", "");
    let sum_over = read_kernel("sum_over", "");
    assert!(text.contains(" // "), "{text}");
    assert!(sum_over.contains("rounding_mode='trunc'"), "{sum_over}");
}

/// Oracle: the specification's rule N over the attack's kernels: a carry named like an array, a nested loop's index and carry,
/// and a carry beside the array of its name each print a name of their own.
#[test]
fn no_printed_name_stands_for_two_entities() {
    let shadow = read_kernel("shadow", &words());
    assert!(
        shadow.contains("with x_1 = x:") && shadow.contains("%3: float64 = x_1 + x"),
        "{shadow}"
    );
    let nested = read_kernel("nested_break", &words());
    assert!(
        nested.contains(" i_1 ") && nested.contains("s_1"),
        "{nested}"
    );
    let vjp = read_kernel("vjp_loop", &words());
    assert!(vjp.contains("bar_x_1") && vjp.contains("bar_x"), "{vjp}");
}

/// The head-break kernel with its break moved to the middle: the exit value is the carry times 1.2 (line 5), neither the carry
/// nor its next value.
fn middle_break_by_hand() -> String {
    let text = data("head_break.dump");
    let moved = text.replace("('exit_values', (#3,))", "('exit_values', (#5,))");
    assert_ne!(moved, text);
    moved
}

/// Oracle: the library's `exit_form`: a head break is tested before the rest of the body, a tail break after the carry
/// update, and a middle break moves the carries to its values before it leaves.
#[test]
fn a_break_is_placed_where_the_loops_exit_form_puts_it() {
    let head = read_kernel("head_break", "");
    let at = |text: &str, line: &str| {
        text.lines()
            .position(|l| l.trim().starts_with(line))
            .unwrap_or_else(|| panic!("{line}: {text}"))
    };
    assert!(at(&head, "if %6:") < at(&head, "%8"), "{head}");
    assert!(at(&head, "break") < at(&head, "s = %8"), "{head}");
    let tail = read_kernel("tail_break", "");
    let update = tail
        .lines()
        .position(|l| l.trim_start().starts_with("s = "))
        .unwrap();
    let test = tail
        .lines()
        .position(|l| l.trim_start().starts_with("if ") && l.ends_with(": break"))
        .unwrap();
    assert_eq!(test, update + 1, "{tail}");
    let (c, roots) = load(&middle_break_by_hand());
    assert_eq!(c.exit_form(9).unwrap(), Val::Str("middle".into()));
    let middle = reading(&c, &roots, "").unwrap();
    let lines: Vec<&str> = middle.lines().map(str::trim).collect();
    let cond = lines.iter().position(|l| *l == "if %6:").unwrap();
    assert_eq!(
        &lines[cond..cond + 3],
        ["if %6:", "s = %5", "break"],
        "{middle}"
    );
}

/// Oracle: the library's `body_nodes` and `function_body`: the value lines printed inside a loop are exactly the body's nodes
/// that print a line and lie in no inner block.
#[test]
fn every_node_is_printed_in_the_block_the_library_gives_it() {
    for kernel in [
        "nested_break",
        "vjp_loop",
        "loop",
        "two_calls",
        "head_break",
        "tail_break",
    ] {
        let (c, roots) = load(&data(&format!("{kernel}.dump")));
        let text = reading(&c, &roots, "").unwrap();
        let lines: Vec<&str> = text.lines().collect();
        for (i, line) in lines.iter().enumerate() {
            let Some(rest) = line.trim_start().strip_prefix('%') else {
                continue;
            };
            if !rest.contains(" = for ") {
                continue;
            }
            let lp: u32 = rest
                .chars()
                .take_while(char::is_ascii_digit)
                .collect::<String>()
                .parse()
                .unwrap();
            let depth = line.len() - line.trim_start().len();
            let inner: Vec<u32> = lines[i + 1..]
                .iter()
                .take_while(|l| l.len() - l.trim_start().len() > depth)
                .filter(|l| l.len() - l.trim_start().len() == depth + 4)
                .filter_map(|l| l.trim_start().strip_prefix('%'))
                .map(|r| {
                    r.chars()
                        .take_while(char::is_ascii_digit)
                        .collect::<String>()
                        .parse()
                        .unwrap()
                })
                .collect();
            let body = c.body_nodes(lp).unwrap();
            let class = |k: u32| c.table.classes[c.nodes[k as usize].class].name.as_str();
            let nested: Vec<u32> = body
                .iter()
                .filter(|&&k| class(k) == "Loop")
                .flat_map(|&k| c.body_nodes(k).unwrap())
                .collect();
            let mut want: Vec<u32> = body
                .iter()
                .copied()
                .filter(|&k| {
                    !["Leaf", "Const", "LoopIndex", "LoopCarry", "Param"].contains(&class(k))
                })
                .filter(|k| !nested.contains(k))
                .collect();
            let mut got = inner.clone();
            want.sort_unstable();
            got.sort_unstable();
            assert_eq!(
                got, want,
                "{kernel}: the lines of %{lp} are its body's nodes"
            );
        }
    }
}

/// Oracle: two programs written by hand: `(-2.0) ** x` and `-(2.0 ** x)` differ in value, so their readings differ.
#[test]
fn a_negative_base_and_a_negated_power_read_differently() {
    let program = |negative_base: bool| {
        let mut c = Ctx::new().unwrap();
        let x = c.make("Leaf", "f64", &[], None, &[], "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'x'), ('quantity', None), ('wire_index', 0), ('sorted', False))").unwrap();
        let base = c
            .make(
                "Const",
                "f64",
                &[],
                None,
                &[],
                if negative_base {
                    "(('literal', -2.0),)"
                } else {
                    "(('literal', 2.0),)"
                },
            )
            .unwrap();
        let mut v = c.make_op("pow", &[base, x], &Val::None).unwrap();
        if !negative_base {
            v = c.make_op("neg", &[v], &Val::None).unwrap();
        }
        let y = c
            .new_node("Assign", "(('name', 'y'), ('value', #0))", &[v])
            .unwrap();
        reading(&c, &[y], "").unwrap()
    };
    let (negative_base, negated) = (program(true), program(false));
    assert_ne!(negative_base, negated);
    assert!(negative_base.contains("(-2.0) ** x"), "{negative_base}");
    assert!(
        negated.contains("2.0 ** x") && negated.contains("= -%"),
        "{negated}"
    );
}

/// Oracle: the specification's rule G for the group forms no probed kernel holds: a scan, the rank, the size and a barrier.
#[test]
fn a_groups_scan_rank_size_and_barrier_print_their_forms() {
    let mut c = Ctx::new().unwrap();
    let x = c.make("Leaf", "f64", &[], None, &[], "(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'x'), ('quantity', None), ('wire_index', 0), ('sorted', False))").unwrap();
    let scan = c
        .new_node("GroupScan", "(('op', 'sum'), ('value', #0))", &[x])
        .unwrap();
    let index = "TensorType(shape=(), dtype='i32', tag=None)";
    let rank = c
        .new_node("GroupRank", &format!("(('ttype', {index}),)"), &[])
        .unwrap();
    let size = c
        .new_node("GroupSize", &format!("(('ttype', {index}),)"), &[])
        .unwrap();
    let barrier = c.new_node("Barrier", "()", &[]).unwrap();
    let stores: Vec<u32> = [("s", scan), ("r", rank), ("n", size)]
        .iter()
        .map(|&(name, v)| {
            c.new_node(
                "Assign",
                &format!("(('name', '{name}'), ('value', #0))"),
                &[v],
            )
            .unwrap()
        })
        .collect();
    let body = "(#0, #1, #2, #3)";
    let group = c
        .new_node(
            "Group",
            &format!("(('membership', 'count'), ('body_sinks', {body}), ('count', 4))"),
            &[stores[0], barrier, stores[1], stores[2]],
        )
        .unwrap();
    let text = reading(&c, &[group], "").unwrap();
    let want = [
        "    with Group(count=4) as g:",
        "        %1: f64 = GroupScan.sum(x)",
        "        %2: i32 = GroupRank",
        "        %3 = GroupSize",
        "        Barrier()",
        "        s: f64 = %1                  # mutable",
        "        r: i32 = %2                  # mutable",
        "        n = %3                       # mutable",
    ];
    let got: Vec<&str> = text
        .lines()
        .filter(|l| !l.contains(": plane_in "))
        .map(str::trim_end)
        .collect();
    assert_eq!(got, want, "{text}");
    let worded = reading(
        &c,
        &[group],
        r#"{"call": {"GroupScan.sum": "g.cumsum", "GroupRank": "g.rank", "Barrier": "g.barrier"}}"#,
    )
    .unwrap();
    assert!(
        worded.contains("g.cumsum(x)")
            && worded.contains("g.barrier()")
            && worded.contains("= g.rank"),
        "{worded}"
    );
}

/// The reading in `words` of a kernel storing `y` from inputs read as `(name, dtype, shape)`, the stored value made by
/// `value` from their nodes.
fn kernel_of(
    words: &str,
    inputs: &[(&str, &str, &[i64])],
    value: impl FnOnce(&mut Ctx, &[u32]) -> u32,
) -> String {
    let mut c = Ctx::new().unwrap();
    let leaves: Vec<u32> = inputs
        .iter()
        .enumerate()
        .map(|(i, &(name, dtype, shape))| {
            let params = format!("(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', '{name}'), ('quantity', None), ('wire_index', {i}), ('sorted', False))");
            c.make("Leaf", dtype, shape, None, &[], &params).unwrap()
        })
        .collect();
    let v = value(&mut c, &leaves);
    let y = c
        .new_node("Assign", "(('name', 'y'), ('value', #0))", &[v])
        .unwrap();
    reading(&c, &[y], words).unwrap()
}

/// The lines of a reading after its input lines, the role column cut.
fn body(text: &str) -> Vec<String> {
    text.lines()
        .filter(|l| !l.contains(": plane_in "))
        .map(|l| l.split('#').next().unwrap().trim_end().to_string())
        .collect()
}

/// An integer op of two inputs `a` and `b`, stored in `y`, read in `words`.
fn integer_pair_in(words: &str, kind: &str) -> Vec<String> {
    let pair: [(&str, &str, &[i64]); 2] = [("a", "int32", &[]), ("b", "int32", &[])];
    body(&kernel_of(words, &pair, |c, x| {
        c.make_op(kind, x, &Val::None).unwrap()
    }))
}

/// An integer op of two inputs `a` and `b`, stored in `y`, read in the IR's own words.
fn integer_pair(kind: &str) -> Vec<String> {
    integer_pair_in("", kind)
}

/// Oracle: array code's indexing: the component of a vector at its literal reads as an index of the vector.
#[test]
fn a_component_reads_as_an_index_of_its_operand() {
    let z: [(&str, &str, &[i64]); 1] = [("z", "f64", &[3])];
    let text = body(&kernel_of("", &z, |c, x| {
        c.make_op("component", x, &Val::Int(2)).unwrap()
    }));
    assert_eq!(text, ["    y: f64 = z[2]"]);
}

/// Oracle: Python's `<<` on integers.
#[test]
fn a_left_shift_reads_as_the_shift_operator() {
    assert_eq!(integer_pair("shl"), ["    y: int32 = a << b"]);
    let worded = integer_pair_in(r#"{"call": {"Op.shl": "lshift"}}"#, "shl");
    assert_eq!(
        worded,
        ["    y: int32 = lshift(a, b)"],
        "a word the table gives still renames the op"
    );
}

/// Oracle: Python's `>>` on integers.
#[test]
fn a_right_shift_reads_as_the_shift_operator() {
    assert_eq!(integer_pair("shr"), ["    y: int32 = a >> b"]);
}

/// Oracle: the floor remainder of the C writers (sign of the divisor, the remainder of their floor division) is Python's `%`.
#[test]
fn an_integer_remainder_reads_as_the_remainder_operator() {
    assert_eq!(integer_pair("mod"), ["    y: int32 = a % b"]);
}

/// Oracle: the specification's precedence rule: every operand of an infix form is a name, `%k` or a literal, so
/// `(a % b) + (c << d) * (a >> b)` and `z[0] + w * z[1]` read one operator per line, whatever the operators bind.
#[test]
fn mixed_operators_read_one_operator_per_line() {
    let integers: [(&str, &str, &[i64]); 4] = [
        ("a", "int32", &[]),
        ("b", "int32", &[]),
        ("c", "int32", &[]),
        ("d", "int32", &[]),
    ];
    let text = body(&kernel_of("", &integers, |c, x| {
        let rem = c.make_op("mod", &[x[0], x[1]], &Val::None).unwrap();
        let shifted = c.make_op("shl", &[x[2], x[3]], &Val::None).unwrap();
        let back = c.make_op("shr", &[x[0], x[1]], &Val::None).unwrap();
        let product = c.make_op("mul", &[shifted, back], &Val::None).unwrap();
        c.make_op("add", &[rem, product], &Val::None).unwrap()
    }));
    let want = [
        "    %4: int32 = a % b",
        "    %5 = c << d",
        "    %6 = a >> b",
        "    %7 = %5 * %6",
        "    y = %4 + %7",
    ];
    assert_eq!(text, want);
    let floats: [(&str, &str, &[i64]); 2] = [("z", "f64", &[2]), ("w", "f64", &[])];
    let text = body(&kernel_of("", &floats, |c, x| {
        let first = c.make_op("component", &[x[0]], &Val::Int(0)).unwrap();
        let second = c.make_op("component", &[x[0]], &Val::Int(1)).unwrap();
        let product = c.make_op("mul", &[x[1], second], &Val::None).unwrap();
        c.make_op("add", &[first, product], &Val::None).unwrap()
    }));
    assert_eq!(
        text,
        [
            "    %2: f64 = z[0]",
            "    %3 = z[1]",
            "    %4 = w * %3",
            "    y = %2 + %4"
        ]
    );
}

/// The literal of a component at the integer indices `at`.
fn indices(at: &[i128]) -> Val {
    Val::Tuple(at.iter().map(|&k| Val::Int(k)).collect())
}

/// Oracle: array code's indexing: a component of a matrix at a pair of indices reads `m[i, j]`.
#[test]
fn a_component_at_two_indices_reads_as_an_index_pair() {
    let m: [(&str, &str, &[i64]); 1] = [("m", "f64", &[2, 3])];
    let text = body(&kernel_of("", &m, |c, x| {
        c.make_op("component", x, &indices(&[1, 2])).unwrap()
    }));
    assert_eq!(text, ["    y: f64 = m[1, 2]"]);
}

/// Oracle: array code's indexing: a component of a rank-3 value at three indices reads `t[i, j, k]`.
#[test]
fn a_component_at_three_indices_reads_as_an_index_triple() {
    let t: [(&str, &str, &[i64]); 1] = [("t", "f64", &[2, 2, 2])];
    let text = body(&kernel_of("", &t, |c, x| {
        c.make_op("component", x, &indices(&[0, 1, 1])).unwrap()
    }));
    assert_eq!(text, ["    y: f64 = t[0, 1, 1]"]);
}

/// Oracle: the specification's precedence rule: an index form is an operand like any `%k`, so `m[0, 0] + w * m[1, 1]`
/// reads one operator per line.
#[test]
fn index_pairs_mixed_with_operators_read_one_operator_per_line() {
    let inputs: [(&str, &str, &[i64]); 2] = [("m", "f64", &[2, 2]), ("w", "f64", &[])];
    let text = body(&kernel_of("", &inputs, |c, x| {
        let first = c.make_op("component", &[x[0]], &indices(&[0, 0])).unwrap();
        let last = c.make_op("component", &[x[0]], &indices(&[1, 1])).unwrap();
        let product = c.make_op("mul", &[x[1], last], &Val::None).unwrap();
        c.make_op("add", &[first, product], &Val::None).unwrap()
    }));
    assert_eq!(
        text,
        [
            "    %2: f64 = m[0, 0]",
            "    %3 = m[1, 1]",
            "    %4 = w * %3",
            "    y = %2 + %4"
        ]
    );
}

/// Oracle: section 3 of the specification, an entry is used or refused: a keyword the group form does not print is refused,
/// with the keys that are read.
#[test]
fn a_keyword_word_the_reading_never_prints_is_refused() {
    let want = "words: \"keyword\" has no key \"RoleConst.label\": the keyword keys read are \"Group.count\", \"Group.axes\"";
    assert_eq!(refusal(r#"{"keyword": {"RoleConst.label": "name"}}"#), want);
}

/// Oracle: section 3 and rule X of the specification: an op kind with a written form, a store's assignment operator and a
/// class that prints no call take no call word, and each is refused saying why.
#[test]
fn a_call_word_the_reading_never_prints_is_refused() {
    let cases = [
        ("Op.add", "Op kind \"add\" has a written form of its own"),
        ("Op.neg", "Op kind \"neg\" has a written form of its own"),
        ("Op.cast", "Op kind \"cast\" has a written form of its own"),
        (
            "Op.component",
            "Op kind \"component\" has a written form of its own",
        ),
        (
            "Update.add",
            "Update op \"add\" has a written form of its own",
        ),
        ("Leaf", "the reading prints no call for Leaf"),
        ("Function", "the reading prints no call for Function"),
        ("Op", "Op is read as \"Op.<kind>\""),
        ("Select.where", "Select is read as \"Select\" alone"),
    ];
    for (key, why) in cases {
        let table = format!(r#"{{"call": {{"{key}": "w"}}}}"#);
        assert_eq!(
            refusal(&table),
            format!("words: \"call\" has no key \"{key}\": {why}"),
            "{key}"
        );
    }
}

/// Oracle: section 3 of the specification, an entry is used or refused: every key the words check accepts (`words_keys`, the
/// table the check and the renderer share) is printed by its own marker word on a recorded kernel. The probed kernels hold
/// most keys; `every_key.dump` holds one node, made by its constructor, for each key they do not.
#[test]
fn every_key_the_check_accepts_is_printed_on_a_kernel_that_holds_it() {
    let keys = words_keys(&Ctx::new().unwrap());
    let marker = |i: usize| format!("Q{i}Q");
    let mut categories: Vec<String> = vec![];
    for category in ["role", "dtype", "call", "keyword"] {
        let entries: Vec<String> = keys
            .iter()
            .enumerate()
            .filter(|(_, k)| k.0 == category)
            .map(|(i, k)| format!("{:?}: {:?}", k.1, marker(i)))
            .collect();
        categories.push(format!("{category:?}: {{{}}}", entries.join(", ")));
    }
    let table = format!("{{{}}}", categories.join(", "));
    let mut printed = BTreeSet::new();
    for kernel in KERNELS.iter().chain(&["every_key"]) {
        let text = read_kernel(kernel, &table);
        printed.extend((0..keys.len()).filter(|&i| text.contains(&marker(i))));
    }
    let unprinted: Vec<String> = (0..keys.len())
        .filter(|i| !printed.contains(i))
        .map(|i| format!("{} {}", keys[i].0, keys[i].1))
        .collect();
    assert_eq!(unprinted, Vec::<String>::new());
    assert!(keys.len() > 100, "{} keys", keys.len());
}
