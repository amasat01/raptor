//! Each door answer, read back through the safe forms, equals the analysis it forms called directly on the same kernel: the
//! kernels of the recorded oracle files and small hand-made ones, each loaded into two fresh contexts where the entry makes
//! nodes (the door in one, the analysis in the other, so both start from the same handles).
use codec::json::{parse, J};
use raptor_door::decl::{
    rw_plain_blocks, rx_ctx_free, rx_ctx_new, rx_last_error, rx_load, rx_make, RX_ABSENT,
    RX_BADARG, RX_OK, RX_TRUNC,
};
use raptor_door::records::{self, FusionRow};
use raptor_door::safe::{self, ChainMember, RxCtxPtr};
use raptor_ir::record::Ctx;
use raptor_wings::blocks::{plain_blocks, BlockLimits, LinalgForm};
use raptor_wings::boxing::choose_box;
use raptor_wings::chain::{cuts, Member};
use raptor_wings::contraction::recognize;
use raptor_wings::cost::{dispatch_costs, step_fp64_ops};
use raptor_wings::declare::rw_declare_kinds;
use raptor_wings::gemm::gemm_plan;
use raptor_wings::stages::{names_under, stages, StageFacts};
use raptor_wings::working_set::working_set_bytes;
use std::collections::HashSet;
use std::ffi::{CStr, CString};

/// The oracle files whose cases hold a kernel's dump and its sinks (by dump position), with or without staged planes.
const ORACLES: [(&str, &str); 4] = [
    ("contraction", include_str!("data/contraction_oracle.json")),
    ("gemm", include_str!("data/gemm_oracle.json")),
    ("working_set", include_str!("data/working_set_oracle.json")),
    ("cost", include_str!("data/cost_oracle.json")),
];

/// A recorded kernel: its name, dump, sinks (dump positions) and staged planes.
struct Kernel {
    /// The oracle and case.
    name: String,
    /// The dump text.
    dump: String,
    /// The sinks, as positions of the dump's roots; every root when the case states none.
    sinks: Option<Vec<usize>>,
    /// The planes the case declares staged.
    staged: Vec<String>,
}

/// Every recorded kernel of the oracle files.
fn kernels() -> Vec<Kernel> {
    let mut out = vec![];
    for (oracle, text) in ORACLES {
        let all = parse(text).unwrap();
        let cases: Vec<(String, J)> = match all.get("cases").unwrap() {
            J::Obj(named) => named
                .iter()
                .map(|(k, v)| (k.to_string(), v.clone()))
                .collect(),
            J::Arr(list) => list
                .iter()
                .map(|c| {
                    (
                        c.get("name").and_then(J::str).unwrap().to_string(),
                        c.clone(),
                    )
                })
                .collect(),
            other => panic!("{oracle}: cases {other:?}"),
        };
        for (name, case) in cases {
            out.push(Kernel {
                name: format!("{oracle}/{name}"),
                dump: case.get("dump").and_then(J::str).unwrap().to_string(),
                sinks: case.get("sinks").map(|s| {
                    s.arr()
                        .iter()
                        .map(|p| usize::try_from(p.int()).unwrap())
                        .collect()
                }),
                staged: case.get("staged").map(J::strs).unwrap_or_default(),
            });
        }
    }
    out
}

/// A fresh context with the wing kinds declared.
fn fresh() -> *mut Ctx {
    let c = unsafe { rx_ctx_new() }.cast::<Ctx>();
    assert_eq!(unsafe { rw_declare_kinds(c.cast()) }, RX_OK);
    c
}

/// The context's last refusal.
fn why(c: *mut Ctx) -> String {
    unsafe { CStr::from_ptr(rx_last_error(c.cast_const().cast())) }
        .to_string_lossy()
        .into_owned()
}

/// The kernel loaded into a fresh context: the context and its sinks.
fn load(kernel: &Kernel) -> (*mut Ctx, Vec<u32>) {
    let c = fresh();
    let mut roots = vec![0u32; 8192];
    let mut n = 0;
    let status = unsafe {
        rx_load(
            c.cast(),
            kernel.dump.as_ptr().cast(),
            kernel.dump.len(),
            roots.as_mut_ptr(),
            roots.len(),
            &raw mut n,
        )
    };
    assert_eq!(status, RX_OK, "{}: {}", kernel.name, why(c));
    roots.truncate(n);
    let sinks = match &kernel.sinks {
        Some(at) => at.iter().map(|&p| roots[p]).collect(),
        // the case states no sinks: they are the sinks among the roots no node reads
        None => {
            let ctx = unsafe { &*c };
            let read: HashSet<u32> = roots
                .iter()
                .flat_map(|&r| ctx.nodes[r as usize].ops.clone())
                .collect();
            roots
                .into_iter()
                .filter(|&r| {
                    !read.contains(&r) && ctx.table.is_a(ctx.nodes[r as usize].class, "Sink")
                })
                .collect()
        }
    };
    (c, sinks)
}

/// The canonical walk of the sinks.
fn walk_of(c: *mut Ctx, sinks: &[u32]) -> u32 {
    let walk = unsafe { &mut *c }
        .canonical(sinks, &Default::default(), None, &[])
        .unwrap();
    u32::try_from(walk).unwrap()
}

/// The safe handle of a context.
fn door(c: *mut Ctx) -> RxCtxPtr {
    unsafe { RxCtxPtr::new(c.cast()) }
}

/// The staged planes as the analysis takes them and as the safe form takes them.
fn staged(kernel: &Kernel) -> (Vec<String>, Vec<&str>) {
    let names = kernel.staged.clone();
    let refs = kernel.staged.iter().map(String::as_str).collect();
    (names, refs)
}

#[test]
fn the_node_count_is_the_length_of_the_context() {
    for kernel in kernels().iter().take(3) {
        let (c, _) = load(kernel);
        let want = unsafe { &*c }.nodes.len();
        assert_eq!(safe::node_count(door(c)), Ok(want), "{}", kernel.name);
        unsafe { rx_ctx_free(c.cast()) };
    }
}

#[test]
fn the_names_under_the_sinks_are_the_analysis_names() {
    let mut seen = 0;
    for kernel in kernels() {
        let (c, sinks) = load(&kernel);
        let want = names_under(unsafe { &*c }, &sinks).unwrap();
        assert_eq!(
            safe::names_under(door(c), &sinks),
            Ok(want),
            "{}",
            kernel.name
        );
        seen += 1;
        unsafe { rx_ctx_free(c.cast()) };
    }
    assert!(seen >= 2);
}

#[test]
fn the_scatter_plan_names_the_four_scatter_planes() {
    let c = fresh();
    for target in ["acc", "out_0"] {
        let want = raptor_wings::scatter::names(target).to_vec();
        assert_eq!(safe::scatter_plan(door(c), target), Ok(want));
    }
    unsafe { rx_ctx_free(c.cast()) };
}

#[test]
fn the_step_operations_are_the_analysis_count() {
    let (mut seen, mut stepped) = (0, 0);
    for kernel in kernels() {
        let (c, sinks) = load(&kernel);
        let walk = walk_of(c, &sinks);
        let want = step_fp64_ops(unsafe { &*c }, walk).unwrap();
        assert_eq!(
            safe::step_fp64_ops(door(c), walk),
            Ok(want),
            "{}",
            kernel.name
        );
        seen += 1;
        stepped += usize::from(want.is_some());
        unsafe { rx_ctx_free(c.cast()) };
    }
    assert!(
        seen >= 2 && stepped >= 2,
        "{seen} kernels, {stepped} with a step"
    );
}

#[test]
fn the_working_set_is_the_analysis_figure() {
    let (mut seen, mut nonzero, mut refused) = (0, 0, 0);
    for kernel in kernels() {
        let (c, sinks) = load(&kernel);
        let walk = walk_of(c, &sinks);
        let order = unsafe { &*c }.walk(walk).unwrap().order.clone();
        let settings = [
            (Some(16), "auto"),
            (Some(4), "rolled"),
            (Some(16), "static"),
            (None, "auto"),
        ];
        for (fold_min, form) in settings {
            let want = working_set_bytes(unsafe { &*c }, &order, fold_min, form)
                .map_err(|fault| format!("{fault:?}"));
            let got = safe::working_set_bytes(door(c), walk, fold_min, form)
                .map_err(|e| format!("Refused({:?})", e.reason));
            assert_eq!(got, want, "{} {form}", kernel.name);
            nonzero += usize::from(want.is_ok_and(|bytes| bytes > 0));
            refused += usize::from(got.is_err());
        }
        seen += 1;
        unsafe { rx_ctx_free(c.cast()) };
    }
    assert!(
        seen >= 2 && nonzero >= 2 && refused >= 1,
        "{seen} kernels, {nonzero} figures above zero, {refused} refused"
    );
}

#[test]
fn the_dispatch_costs_are_the_analysis_costs() {
    let (mut seen, mut groups) = (0, 0);
    for kernel in kernels() {
        let (c, sinks) = load(&kernel);
        let walk = walk_of(c, &sinks);
        let order = unsafe { &*c }.walk(walk).unwrap().order.clone();
        let want: Vec<records::GroupCost> = dispatch_costs(unsafe { &*c }, &order)
            .unwrap()
            .iter()
            .map(Into::into)
            .collect();
        groups += want.len();
        assert_eq!(
            safe::dispatch_costs(door(c), walk),
            Ok(want),
            "{}",
            kernel.name
        );
        seen += 1;
        unsafe { rx_ctx_free(c.cast()) };
    }
    assert!(seen >= 2 && groups >= 2, "{seen} kernels, {groups} groups");
}

#[test]
fn the_contraction_and_its_product_are_the_analysis_answers() {
    let (mut found, mut planned) = (0, 0);
    for kernel in kernels() {
        let (c, sinks) = load(&kernel);
        let (names, refs) = staged(&kernel);
        let direct = recognize(unsafe { &mut *c }, &sinks, &names).unwrap();
        let want = direct.as_ref().map(records::Contraction::from);
        let plan = direct.as_ref().and_then(gemm_plan);
        let want_plan = plan.as_ref().map(records::GemmPlan::from);
        found += usize::from(want.is_some());
        planned += usize::from(want_plan.is_some());
        assert_eq!(
            safe::contraction(door(c), &sinks, &refs),
            Ok(want),
            "{}",
            kernel.name
        );
        assert_eq!(
            safe::gemm_plan(door(c), &sinks, &refs),
            Ok(want_plan),
            "{}",
            kernel.name
        );
        unsafe { rx_ctx_free(c.cast()) };
    }
    assert!(
        found >= 2 && planned >= 2,
        "{found} contractions, {planned} products"
    );
}

#[test]
fn the_box_is_the_analysis_box() {
    let (mut seen, mut boxed) = (0, 0);
    for kernel in kernels() {
        let (c, sinks) = load(&kernel);
        for (group, lanes) in [(1, 16), (4, 8)] {
            let want = choose_box(unsafe { &*c }, &sinks, group, lanes)
                .unwrap()
                .as_ref()
                .map(records::ChosenBox::from);
            boxed += usize::from(want.is_some());
            assert_eq!(
                safe::choose_box(door(c), &sinks, group, lanes),
                Ok(want),
                "{}",
                kernel.name
            );
        }
        seen += 1;
        unsafe { rx_ctx_free(c.cast()) };
    }
    assert!(seen >= 2, "{seen} kernels, {boxed} boxed");
}

/// Makes a node through the door.
fn make(c: *mut Ctx, class: &str, dtype: &str, ops: &[u32], fields: &str) -> u32 {
    let (class, dtype, f) = (
        CString::new(class).unwrap(),
        CString::new(dtype).unwrap(),
        CString::new(fields).unwrap(),
    );
    let mut out = 0;
    let status = unsafe {
        rx_make(
            c.cast(),
            class.as_ptr(),
            dtype.as_ptr(),
            std::ptr::null(),
            0,
            std::ptr::null(),
            ops.as_ptr(),
            ops.len(),
            f.as_ptr(),
            f.as_bytes().len(),
            &raw mut out,
        )
    };
    assert_eq!(status, RX_OK, "{}", why(c));
    out
}

/// A read of the scalar input plane `name`.
fn read(c: *mut Ctx, name: &str) -> u32 {
    let fields = format!(
        "((\"kind\", \"vocab_read\"), (\"role\", \"plane_in\"), (\"name\", \"{name}\"), (\"quantity\", None), (\"wire_index\", 0), (\"sorted\", False))"
    );
    make(c, "Leaf", "f64", &[], &fields)
}

/// A kernel that writes the block sum over all lanes of `u * r` (or `u` alone) to the plane `out`: its one sink.
fn block_kernel(c: *mut Ctx, product: bool) -> u32 {
    let u = read(c, "u");
    let payload = if product {
        let r = read(c, "r");
        make(
            c,
            "Op",
            "f64",
            &[u, r],
            "((\"kind\", \"mul\"), (\"literal\", None))",
        )
    } else {
        u
    };
    let key = make(c, "Const", "i32", &[], "((\"literal\", 0),)");
    let count = make(c, "Const", "i32", &[], "((\"literal\", 1),)");
    let block = make(
        c,
        "BlockSum",
        "f64",
        &[payload, key, count],
        "((\"contract\", \"auto\"), (\"kept\", ((\"key\", None),)))",
    );
    make(
        c,
        "BlockSumWrite",
        "f64",
        &[block],
        "((\"name\", \"out\"),)",
    )
}

#[test]
fn the_plain_blocks_are_the_analysis_sinks() {
    let limits = BlockLimits {
        rolled_fold_min: 16,
        team_max_dim: 4096,
    };
    let (mut seen, mut changed_seen) = (0, 0);
    for product in [true, false] {
        for (form, word) in [(LinalgForm::Thread, "thread"), (LinalgForm::Team, "team")] {
            let (direct, through) = (fresh(), fresh());
            let (sink, same) = (
                block_kernel(direct, product),
                block_kernel(through, product),
            );
            assert_eq!(sink, same);
            let want = plain_blocks(unsafe { &mut *direct }, &[sink], form, &limits).unwrap();
            let word = CString::new(word).unwrap();
            let (mut buf, mut count, mut changed) = ([0u32; 16], 0usize, -1);
            let status = unsafe {
                rw_plain_blocks(
                    through.cast(),
                    &raw const sink,
                    1,
                    word.as_ptr(),
                    limits.rolled_fold_min,
                    limits.team_max_dim,
                    buf.as_mut_ptr(),
                    buf.len(),
                    &raw mut count,
                    &raw mut changed,
                )
            };
            assert_eq!(status, RX_OK, "{}", why(through));
            assert_eq!(changed != 0, want.is_some());
            assert_eq!(&buf[..count], want.as_deref().unwrap_or(&[sink]));
            assert_eq!(
                unsafe { &*through }.nodes.len(),
                unsafe { &*direct }.nodes.len()
            );
            seen += 1;
            changed_seen += usize::from(want.is_some());
            unsafe { rx_ctx_free(direct.cast()) };
            unsafe { rx_ctx_free(through.cast()) };
        }
    }
    assert!(
        seen >= 2 && changed_seen >= 2,
        "{seen} kernels, {changed_seen} changed"
    );
    let c = fresh();
    let sink = block_kernel(c, true);
    let (mut count, mut changed) = (0usize, 0);
    let status = unsafe {
        rw_plain_blocks(
            c.cast(),
            &raw const sink,
            1,
            c"sideways".as_ptr(),
            16,
            4096,
            std::ptr::null_mut(),
            0,
            &raw mut count,
            &raw mut changed,
        )
    };
    assert_eq!(status, RX_BADARG, "a form outside the three words");
    unsafe { rx_ctx_free(c.cast()) };
}

/// The two kernels of a chain, y = exp(x) and z = exp(y) * x + exp(x) * exp(y): their sinks.
fn chain_kernels(c: *mut Ctx) -> [u32; 2] {
    let assign = |value: u32, name: &str| {
        let fields =
            format!("((\"kind\", \"assign\"), (\"name\", \"{name}\"), (\"role\", \"mutable\"))");
        make(c, "Assign", "f64", &[value], &fields)
    };
    let exp = |value: u32| {
        make(
            c,
            "Op",
            "f64",
            &[value],
            "((\"kind\", \"exp\"), (\"literal\", None))",
        )
    };
    let first = assign(exp(read(c, "x")), "y");
    let (y, x) = (exp(read(c, "y")), read(c, "x"));
    let binary = |kind: &str, a: u32, b: u32| {
        make(
            c,
            "Op",
            "f64",
            &[a, b],
            &format!("((\"kind\", \"{kind}\"), (\"literal\", None))"),
        )
    };
    let second = assign(
        binary("add", binary("mul", y, x), binary("mul", exp(x), y)),
        "z",
    );
    [first, second]
}

#[test]
fn the_chain_cuts_are_the_analysis_cuts() {
    let mut seen = 0;
    for file in [1, 1000] {
        let row = FusionRow {
            regs_base: 64,
            regs_file: file,
            launch_us: None,
            plane_us_per_byte: None,
            local_over_plane: None,
        };
        let (direct, through) = (fresh(), fresh());
        let [a, b] = chain_kernels(direct);
        assert_eq!(chain_kernels(through), [a, b]);
        let members = [
            Member {
                name: "first",
                sinks: &[a],
            },
            Member {
                name: "second",
                sinks: &[b],
            },
        ];
        let want = cuts(
            unsafe { &mut *direct },
            &members,
            &(&row).into(),
            (false, 1024),
        )
        .unwrap();
        let given = [
            ChainMember {
                name: "first",
                sinks: &[a],
            },
            ChainMember {
                name: "second",
                sinks: &[b],
            },
        ];
        let got = safe::chain_cuts(door(through), &given, &row, false, 1024);
        assert_eq!(got, Ok(want), "register file {file}");
        assert_eq!(
            safe::node_count(door(through)),
            Ok(unsafe { &*direct }.nodes.len()),
            "the door composes the members once, as the analysis does"
        );
        seen += 1;
        unsafe { rx_ctx_free(direct.cast()) };
        unsafe { rx_ctx_free(through.cast()) };
    }
    assert_eq!(seen, 2, "both rows are compared");
}

#[test]
fn an_answer_that_is_none_is_absent_and_a_short_buffer_is_truncated() {
    let c = fresh();
    let fields = "((\"kind\", \"assign\"), (\"name\", \"y\"), (\"role\", \"mutable\"))";
    let x = make(c, "Assign", "f64", &[read(c, "x")], fields);
    let mut len = 0usize;
    let status = unsafe {
        raptor_door::decl::rw_gemm_plan(
            c.cast(),
            &raw const x,
            1,
            c"".as_ptr(),
            std::ptr::null_mut(),
            0,
            &raw mut len,
        )
    };
    assert_eq!(status, RX_ABSENT, "a plain write commits no contraction");
    let walk = walk_of(c, &[x]);
    let status = unsafe {
        raptor_door::decl::rw_dispatch_costs(c.cast(), walk, std::ptr::null_mut(), 0, &raw mut len)
    };
    assert_eq!(
        (status, len),
        (RX_TRUNC, 2),
        "the empty list `[]` needs two bytes"
    );
    let status = unsafe {
        raptor_door::decl::rw_names_under(
            c.cast(),
            &raw const x,
            1,
            std::ptr::null_mut(),
            0,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    assert_eq!(status, RX_BADARG, "no length cell");
    let status = unsafe {
        raptor_door::decl::rw_choose_box(
            c.cast(),
            std::ptr::null(),
            1,
            1,
            16,
            std::ptr::null_mut(),
            0,
            &raw mut len,
        )
    };
    assert_eq!(status, RX_BADARG, "a null sink list with one sink");
    unsafe { rx_ctx_free(c.cast()) };
}

/// The facts of a build with teams and no warps.
fn stage_facts() -> records::StageFacts {
    records::StageFacts {
        routed: false,
        serial: false,
        team: records::TeamLimits {
            form: records::LinalgForm::Auto,
            max_dim: 32,
            team_max_dim: 4096,
            copy_threads: 256,
            team_threads: 128,
            team_threads_large: 256,
            forced: 0,
            warp_threads: None,
            warp_eigh: vec![],
        },
        scatter: (256, 32),
        in_place: true,
        active_set: false,
        winners: vec![],
        companions: vec![],
        index_width: 32,
    }
}

/// A kernel that stores `x / sum(x)` to the mutable `out`: its one sink.
fn normalised(c: *mut Ctx) -> u32 {
    let x = read(c, "x");
    let sum = make(
        c,
        "ReduceSamples",
        "f64",
        &[x],
        "((\"op\", \"sum\"), (\"key\", None), (\"count\", None), (\"contract\", \"auto\"), (\"kept\", ()))",
    );
    let div = make(
        c,
        "Op",
        "f64",
        &[x, sum],
        "((\"kind\", \"div\"), (\"literal\", None))",
    );
    make(
        c,
        "Assign",
        "f64",
        &[div],
        "((\"kind\", \"assign\"), (\"role\", \"mutable\"), (\"name\", \"out\"))",
    )
}

/// A kernel that stores `exp(x)` to the mutable `out`: its one sink.
fn plain(c: *mut Ctx) -> u32 {
    let x = read(c, "x");
    let exp = make(
        c,
        "Op",
        "f64",
        &[x],
        "((\"kind\", \"exp\"), (\"literal\", None))",
    );
    make(
        c,
        "Assign",
        "f64",
        &[exp],
        "((\"kind\", \"assign\"), (\"role\", \"mutable\"), (\"name\", \"out\"))",
    )
}

/// A maker of a one-sink kernel in a context.
type MakeKernel = fn(*mut Ctx) -> u32;

#[test]
fn the_stages_are_the_analysis_stages() {
    let facts = stage_facts();
    let kernels: [(&str, MakeKernel); 3] = [
        ("normalised", normalised),
        ("block", |c| block_kernel(c, true)),
        ("plain", plain),
    ];
    let mut forms = vec![];
    for (name, kernel) in kernels {
        let (direct, through) = (fresh(), fresh());
        let sink = kernel(direct);
        assert_eq!(kernel(through), sink);
        let want = stages(
            unsafe { &mut *direct },
            &[sink],
            &StageFacts::try_from(&facts).unwrap(),
        )
        .unwrap();
        let want = records::Stages::from(&want);
        let got = safe::stages(door(through), &[sink], &facts);
        assert_eq!(got, Ok(want.clone()), "{name}");
        forms.push(match want {
            records::Stages::Cut(cut) => format!(
                "cut {} team {}",
                cut.stages.len(),
                cut.stages.iter().filter(|s| s.team.is_some()).count()
            ),
            other => format!("{other:?}"),
        });
        unsafe { rx_ctx_free(direct.cast()) };
        unsafe { rx_ctx_free(through.cast()) };
    }
    assert_eq!(
        forms,
        ["cut 2 team 0", "cut 3 team 2", "Whole"],
        "the fixtures cover a cut, a team stage and a whole kernel"
    );
}

/// Oracle: the record written by hand: facts that do not state the index width, or state one no index dtype has, are refused
/// by name; the split is not made.
#[test]
fn facts_without_an_index_width_of_an_index_dtype_are_refused_by_name() {
    let text = records::to_text(&stage_facts()).unwrap();
    let without = text.replace(",\"index_width\":32", "");
    assert_ne!(without, text);
    let refusal = records::from_text::<records::StageFacts>(&without).unwrap_err();
    assert!(
        refusal.contains("lacks the member \"index_width\""),
        "{refusal}"
    );
    let c = fresh();
    let sink = plain(c);
    let facts = records::StageFacts {
        index_width: 48,
        ..stage_facts()
    };
    let refusal = format!("{:?}", safe::stages(door(c), &[sink], &facts).unwrap_err());
    assert!(
        refusal.contains("StageFacts.index_width: index width 48"),
        "{refusal}"
    );
    unsafe { rx_ctx_free(c.cast()) };
}
