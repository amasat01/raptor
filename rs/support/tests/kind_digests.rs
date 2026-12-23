//! One pinned walk digest per kind the core declares: the smallest valid graph holding a node of the kind, walked to its digest.
//! Reference: rs/core/data/core.json for the kinds, tests/data/kind_digests.json for the digests of this build. Kinds that cannot
//! stand alone (a leaf, a loop's index, a group's scratch, a parameter) are walked in their smallest host, so kinds that share a
//! host share a digest. A kind without an entry fails, and so does an entry for a kind the core no longer declares, so a kind
//! cannot arrive or leave unpinned.
use codec::json;
use raptor_ir::build::LoopParts;
use raptor_ir::record::Ctx;
use raptor_support::functions::{call, declare, param, Declaration};
use raptor_support::groups::{
    apply, barrier, commit, group, plane_in, plane_in_shaped, rank, read, reduce, scan, scratch,
    size, store, whole, Membership,
};

/// The core's declaration of its kinds.
const CORE: &str = include_str!("../../core/data/core.json");

/// The digests recorded from this build, by kind.
const PINNED: &str = include_str!("data/kind_digests.json");

/// A node of `class` with the operands and the constructor fields as the record door states them.
fn node(c: &mut Ctx, class: &str, dtype: &str, ops: &[u32], fields: &str) -> u32 {
    c.make(class, dtype, &[], None, ops, fields).unwrap()
}

/// A loop over a fresh index with one carry that starts at `x` and takes `next(carry, index)`; with `breaks` it also leaves
/// early, yielding the carry, when the carry passes `x`.
fn counted_loop(
    c: &mut Ctx,
    x: u32,
    breaks: bool,
    next: impl FnOnce(&mut Ctx, u32, u32) -> u32,
) -> u32 {
    let index = node(
        c,
        "LoopIndex",
        "i32",
        &[],
        "(('depth', 0), ('name', 'i'), ('bounds', None))",
    );
    let carry = node(
        c,
        "LoopCarry",
        "f64",
        &[],
        "(('depth', 0), ('slot', 0), ('name', 'c'))",
    );
    let next = next(c, carry, index);
    let exit_cond = breaks.then(|| apply(c, "gt", &[carry, x]).unwrap());
    let parts = LoopParts {
        index,
        carries: &[carry],
        inits: &[x],
        nexts: &[next],
        range: (0, 4, 1),
        body_sinks: &[],
        exit_cond,
        exit_values: if breaks { &[carry] } else { &[] },
        count: None,
        count_tail: false,
        dynamic: None,
    };
    c.build_loop(&parts).unwrap()
}

/// The sinks of the smallest graph holding a node of the class `class`: the node itself when it is a sink, else the output
/// that commits it.
fn smallest_graph(c: &mut Ctx, class: &str) -> Vec<u32> {
    let x = plane_in(c, "x", "f64").unwrap();
    let sample = node(c, "SampleIndex", "i32", &[], "()");
    let out = |c: &mut Ctx, value| vec![commit(c, "y", value).unwrap()];
    match class {
        "Node" => {
            let bare = node(c, "Node", "f64", &[], "()");
            out(c, bare)
        }
        "Leaf" => out(c, x),
        "Const" => {
            let one = node(c, "Const", "f64", &[], "(('literal', 1),)");
            out(c, one)
        }
        "RoleConst" => {
            let n = node(
                c,
                "RoleConst",
                "f64",
                &[],
                "(('literal', 1), ('label', 'n'))",
            );
            out(c, n)
        }
        "SampleIndex" => out(c, sample),
        "SamplePosition" => {
            let at = node(c, "SamplePosition", "f64", &[], "()");
            out(c, at)
        }
        "AxisExtent" => {
            let wide = plane_in_shaped(c, "w", "f64", &[4]).unwrap();
            let extent = node(c, "AxisExtent", "i32", &[wide], "(('axis', 0),)");
            out(c, extent)
        }
        "Op" => {
            let negated = apply(c, "neg", &[x]).unwrap();
            out(c, negated)
        }
        "At" => {
            let wide = plane_in_shaped(c, "w", "f64", &[4]).unwrap();
            let element = node(c, "At", "f64", &[wide, sample], "()");
            out(c, element)
        }
        "Sample" => {
            let table = plane_in_shaped(c, "w", "f64", &[4]).unwrap();
            let place = node(c, "SamplePosition", "f64", &[], "()");
            let value = node(c, "Sample", "f64", &[table, place], "()");
            out(c, value)
        }
        "Select" => {
            let flag = node(c, "Const", "bool", &[], "(('literal', True),)");
            let chosen = node(c, "Select", "f64", &[flag, x, x], "()");
            out(c, chosen)
        }
        "Dispatch" => {
            let selector = whole(c, "i32", 0).unwrap();
            let chosen = node(c, "Dispatch", "f64", &[selector, x, x], "()");
            out(c, chosen)
        }
        "Sink" => vec![node(
            c,
            "Sink",
            "f64",
            &[x],
            "(('kind', 'assign'), ('role', 'mutable'), ('name', 'z'))",
        )],
        "Assign" => out(c, x),
        "Update" => vec![node(
            c,
            "Update",
            "f64",
            &[x, sample],
            "(('name', 'acc'), ('op', 'add'), ('reduced', None))",
        )],
        "ReduceSamples" => {
            let total = node(
                c,
                "ReduceSamples",
                "f64",
                &[x],
                "(('op', 'sum'), ('key', None), ('count', None), ('contract', 'auto'), ('kept', ()))",
            );
            out(c, total)
        }
        "SampleSum" => vec![node(
            c,
            "SampleSum",
            "f64",
            &[x],
            "(('name', 's'), ('op', 'sum'), ('cell', 's'), ('columns', 1))",
        )],
        "TapeWrite" => {
            let flag = node(c, "Const", "bool", &[], "(('literal', True),)");
            vec![c
                .make(
                    "TapeWrite",
                    "f64",
                    &[4],
                    None,
                    &[sample, flag, x],
                    "(('name', 't'), ('width', 1))",
                )
                .unwrap()]
        }
        "Finish" => {
            let flag = node(c, "Const", "bool", &[], "(('literal', True),)");
            vec![node(c, "Finish", "bool", &[flag], "(('name', 'f'),)")]
        }
        // The loop's own parts are legal only inside a loop, so each stands in the smallest loop that holds it.
        "LoopIndex" | "LoopCarry" | "Loop" => {
            let summed = counted_loop(c, x, false, |c, carry, index| {
                let step = apply(c, "add", &[carry, index]).unwrap();
                apply(c, "add", &[step, x]).unwrap()
            });
            out(c, summed)
        }
        "LoopValue" => {
            let lp = counted_loop(c, x, false, |c, carry, _| {
                apply(c, "add", &[carry, x]).unwrap()
            });
            let value = node(c, "LoopValue", "f64", &[lp], "(('literal', 0),)");
            out(c, value)
        }
        "LoopCount" => {
            let lp = counted_loop(c, x, true, |c, carry, _| {
                apply(c, "add", &[carry, x]).unwrap()
            });
            let count = node(c, "LoopCount", "i32", &[lp], "()");
            out(c, count)
        }
        "TapeRead" => {
            let lp = counted_loop(c, x, false, |c, carry, _| {
                apply(c, "add", &[carry, x]).unwrap()
            });
            let row = whole(c, "i32", 0).unwrap();
            let value = node(
                c,
                "TapeRead",
                "f64",
                &[lp, row],
                "(('literal', 0), ('slot', 0))",
            );
            out(c, value)
        }
        "Scratch" | "Group" | "GroupRank" | "GroupSize" | "GroupReduce" | "GroupScan"
        | "Barrier" => group_graph(c, class, x),
        "Param" | "Function" | "Call" => {
            let (p, q) = (param(c, "p", "f64").unwrap(), param(c, "q", "f64").unwrap());
            let body = apply(c, "add", &[p, q]).unwrap();
            let function = declare(
                c,
                &Declaration {
                    name: "total",
                    params: &[p, q],
                    returns: "f64",
                    body: Some(body),
                    ..Default::default()
                },
            )
            .unwrap();
            let value = call(c, function, &[x, x]).unwrap();
            out(c, value)
        }
        other => panic!("no smallest graph is written for the kind {other}"),
    }
}

/// The group of four lanes that holds the group member `class`: the scratch it stores into and reads back, the rank, the size,
/// the reduce and the scan, and the barrier between the two phases.
fn group_graph(c: &mut Ctx, class: &str, x: u32) -> Vec<u32> {
    let t = scratch(c, "t", "f64", 4).unwrap();
    let place = rank(c).unwrap();
    let fill = store(c, "t", 4, x, place).unwrap();
    let phase = barrier(c).unwrap();
    let own = read(c, t, place, "clamp").unwrap();
    let held = match class {
        "GroupSize" => size(c).unwrap(),
        "GroupReduce" => reduce(c, "sum", "tree", own).unwrap(),
        "GroupScan" => scan(c, "sum", true, own).unwrap(),
        _ => own,
    };
    let out = commit(c, "y", held).unwrap();
    let body: Vec<u32> = if class == "Barrier" || class == "Group" || class == "Scratch" {
        vec![fill, phase, out]
    } else {
        vec![fill, out]
    };
    vec![group(c, &Membership::count(4), &[t], &body).unwrap()]
}

/// The digest of the walk rooted at `sinks`.
fn digest(c: &mut Ctx, sinks: &[u32]) -> String {
    let w = c.canonical(sinks, &Default::default(), None, &[]).unwrap();
    c.walks[w].digest.clone()
}

#[test]
fn every_kind_of_the_core_walks_to_its_pinned_digest_and_no_pin_is_stale() {
    let declared = json::parse(CORE).unwrap();
    let kinds: Vec<(String, String)> = declared
        .get("kinds")
        .unwrap()
        .arr()
        .iter()
        .map(|k| {
            let field = |name: &str| k.get(name).unwrap().str().unwrap().to_string();
            (field("name"), field("class"))
        })
        .collect();
    let pinned = json::parse(PINNED).unwrap();
    let mut failures = Vec::new();
    for (name, class) in &kinds {
        let mut c = Ctx::new().unwrap();
        let sinks = smallest_graph(&mut c, class);
        let got = digest(&mut c, &sinks);
        match pinned.get(name).and_then(json::J::str) {
            Some(want) if want == got => {}
            Some(want) => failures.push(format!("{name}: pinned {want}, walked {got}")),
            None => failures.push(format!("{name}: no pinned digest (walked {got})")),
        }
    }
    for (name, _) in pinned.obj() {
        if !kinds.iter().any(|(declared, _)| declared == name) {
            failures.push(format!(
                "{name}: pinned, but the core declares no such kind"
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Two equal effects of every kind of the sink family are never taken for one: the walk holds both, or refuses the pair by name
/// (a kernel finishes through one mask and holds one group).
#[test]
fn equal_effects_of_every_sink_kind_are_never_walked_as_one() {
    let declared = json::parse(CORE).unwrap();
    let mut failures = Vec::new();
    for k in declared.get("kinds").unwrap().arr() {
        if k.get("family").and_then(json::J::str) != Some("sink") {
            continue;
        }
        let class = k.get("class").unwrap().str().unwrap();
        let mut c = Ctx::new().unwrap();
        let (first, second) = (smallest_graph(&mut c, class), smallest_graph(&mut c, class));
        let one = digest(&mut c, &first);
        let both = c.canonical(&[first, second].concat(), &Default::default(), None, &[]);
        if both.is_ok_and(|w| c.walks[w].digest == one) {
            failures.push(format!("{class}: two equal effects walk as one"));
        }
        if !c.table.is_effect(c.table.find(class).unwrap()) {
            failures.push(format!(
                "{class}: the family says sink, the table says no effect"
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
