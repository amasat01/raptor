# The IR as text

A program in the IR is a graph of nodes. When you write a backend, or open a bug report that holds a dump, you meet that graph
as text. There are two texts, and they have different jobs.

| text | call | for | stable? |
|---|---|---|---|
| the **dump** | `rx_dump` | tools: it is compared, stored and loaded back with `rx_load` | yes: its grammar is fixed for each IR contract, and its first line names the contract |
| the **reading form** | `rx_reading` | people: you read it, you never parse it | no: it may change in any release |

The dump is the record. If you need to compare two programs, compare their dumps or their digests. If you need to understand
one, read the reading form.

## One kernel, both ways

A kernel that computes `y = x * x + 1.0`. Here is its dump:

```text
raptor.ir.dump/3
n|Leaf|f64|()|None|()|(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'x'), ('quantity', None), ('wire_index', 0), ('sorted', False), ('axes', ()))
n|Op|f64|()|None|(#0, #0)|(('kind', 'mul'), ('literal', None))
n|Const|f64|()|None|()|(('literal', 1.0),)
n|Op|f64|()|None|(#1, #2)|(('kind', 'add'), ('literal', None))
n|Assign|f64|()|None|(#3,)|(('kind', 'assign'), ('role', 'mutable'), ('name', 'y'), ('axes', ()))
root|#4
```

*From `elementwise.dump`.*

Each `n|` line is one node: its class, dtype, shape, tag, operands and fields. An operand `#1` is the node on the line with
number 1, counting the first `n|` line as 0. The `root|` line says which node the graph is read from.

Here is the same graph as the reading form, in the IR's own words, and again with a front end's words:

::::{grid} 2
:gutter: 2

:::{grid-item}
```text
    x: plane_in f64
    %1: f64 = x * x
    y = %1 + 1.0      # mutable
```

*From `elementwise.ir.txt`.*

:::

:::{grid-item}
```text
    x: array float64
    %1: float64 = x * x
    y = %1 + 1.0          # Mutable
```

*From `elementwise.txt`.*

:::
::::

A value you see as `%k` is line k of the dump. The `%1` above is the `mul` node, the line numbered 1. So you can always go from a
line of the reading form to the exact node, and from a node to its line.

## How to read a line

- **Inputs come first**, one line for each array: `name: role type`. The role is `plane_in`, `uniform` and so on in the IR's
  words. The type is the dtype, with the shape in brackets when it is not a single value: `f64[3]`.
- **A value line** is `%k: type = expression`. The type is shown on the first line, and again only when it differs from the
  type of the previous typed line, so a run of values of one type shows it once.
- **A store line** names the array it writes, `name = expression`, and ends with a comment naming the role of the store. An
  operation used by one store only is written inside that line, as `1.0` and `x * x` are above.
- **A constant** is never a line of its own. Its literal stands where it is used, and a negative one is in parentheses.
- **A name** is the array's own name. When two things in one scope would share a name, the later one gets `_1`, `_2`, and so on.

A derivative shows how plain this stays. This is a forward derivative of a small kernel, with its inputs first and the tangent
inputs named `dot_...`:

```text
    v: plane_in f64[3]
    cd: uniform f64
    dot_cd: uniform f64
    dot_v: plane_in f64[3]
    %2: f64 = Op.dot(v, v)
    %3 = Op.sqrt(%2)
    %4 = -cd
    %5 = %4 * %3
    %9 = dot_cd * (-1.0)
    %10 = Op.dot(dot_v, v)
    %11 = Op.dot(v, dot_v)
    %12 = %10 + %11
    %14 = 0.5 / %3
    %15 = %12 * %14
    %16 = %9 * %3
    %17 = %4 * %15
    %18 = %16 + %17
    %19: f64[3] = %18 * v
    %20 = %5 * dot_v
    dot_a = %19 + %20        # mutable
```

*From `jvp.ir.txt`.*

## A loop with an early exit

A loop is `for index in range(start, stop) with carry = init:`. The lines inside are indented one block. The carry is updated
by one assignment, and a `break` sits where the loop exits:

```text
raptor.ir.dump/3
n|Leaf|f64|()|None|()|(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'x'), ('quantity', None), ('wire_index', 0), ('sorted', False), ('axes', ()))
n|Leaf|f64|()|None|()|(('kind', 'uniform'), ('role', 'uniform'), ('name', 'lim'), ('quantity', None), ('wire_index', 0), ('sorted', False), ('axes', ()))
n|LoopIndex|i32|()|None|()|(('depth', 0), ('name', '_k'), ('bounds', (0, 7)))
n|LoopCarry|f64|()|None|()|(('depth', 0), ('slot', 0), ('name', 's'))
n|Const|f64|()|None|()|(('literal', 1.2),)
n|Op|f64|()|None|(#3, #4)|(('kind', 'mul'), ('literal', None))
n|Op|bool|()|None|(#5, #1)|(('kind', 'gt'), ('literal', None))
n|Loop|f64|()|None|(#0, #4, #1)|(('index', #2), ('carries', (#3,)), ('nexts', (#5,)), ('start', 0), ('stop', 8), ('step', 1), ('trip', 8), ('carry_count', 1), ('body_sinks', ()), ('_body_key', None), ('exit_cond', #6), ('exit_values', (#5,)), ('count', None), ('count_tail', False), ('dynamic', None), ('_free_end', 3))
n|LoopValue|f64|()|None|(#7,)|(('kind', 'loop_value'), ('literal', 0))
n|Assign|f64|()|None|(#8,)|(('kind', 'assign'), ('role', 'mutable'), ('name', 'y'), ('axes', ()))
root|#9
```

*From `break.dump`.*

```text
    x: plane_in f64
    lim: uniform f64
    %7 = for _k in range(0, 8) with s = x:
        %5: f64 = s * 1.2
        %6: bool = %5 > lim
        s = %5
        if %6: break
    %8: f64 = %7.s
    y = %8                                   # mutable
```

*From `break.ir.txt`.*

After the loop, `%7.s` reads the value the carry `s` had when the loop ended. A loop that stops at its head or in its middle
prints `if condition:` and `break` on lines of their own, with the nodes the condition needs before them.

## A group with a reduction

A group is a set of lanes that work together. Its body is indented under a `with` line, and a reduction inside it is a call:

```text
raptor.ir.dump/3
n|Leaf|f64|()|None|()|(('kind', 'vocab_read'), ('role', 'plane_in'), ('name', 'x'), ('quantity', None), ('wire_index', 0), ('sorted', False), ('axes', ()))
n|GroupReduce|f64|()|None|(#0,)|(('op', 'sum'), ('order', 'tree'))
n|Assign|f64|()|None|(#1,)|(('kind', 'assign'), ('role', 'mutable'), ('name', 'y'), ('axes', ()))
n|Group|bool|()|None|()|(('membership', 'count'), ('count', 8), ('grid', ()), ('axes', ()), ('max_size', None), ('keys', None), ('scratch', ()), ('body_sinks', (#2,)))
root|#3
```

*From `group.dump`.*

```text
    x: plane_in f64
    with Group(count=8) as g:
        %1: f64 = GroupReduce.sum(x)
        y = %1                         # mutable
```

*From `group.ir.txt`.*

The dump carries the group's membership, its count and the sinks of its body. The reading form shows the count as `count=8`.

## A kind with no form

Some kinds have no reading form of their own. The classes with a form are listed in `FORMED` in `rs/ir/src/reading.rs`, and the
ones that print generically in `GENERIC`. A kind that has no form is never given an invented name. It prints as its class
and its fields:

```text
    x: plane_in f64
    n_samples: nsamples i32
    %1: i32 = SampleIndex()
    %2 = RoleConst(literal=4, label='sample_a_stride')
    %3 = div(%1, %2, rounding_mode='trunc')
    %6 = div(n_samples, 4, rounding_mode='trunc')
    %7: f64 = ReduceSamples.sum(x, over='b'); key=%3, count=%6
    %9 = %7 * 2.0
    %10: i32 = SampleIndex()
    %11 = RoleConst(literal=4, label='sample_a_stride')
    %12 = div(%10, %11, rounding_mode='trunc')
    t[%12] = %9; edge='unchecked', axes=(('a', 2),)              # plane_out
```

*From `sum_over.ir.txt`.*

`SampleIndex()` and `RoleConst(literal=4, label='sample_a_stride')` are in the generic form: the class, then the operands, then
`field=value`, leaving out fields that are `None`. A name you can match against the dump is worth more than a name that looks
friendly and is wrong. A front end can supply a word for a kind, and then that word is used; until it does, you read the class.

## Calling it from C

```c
int rx_reading(rx_ctx* ctx, const rx_node* roots, size_t n,
               const char* words, size_t nwords,
               char* buf, size_t cap, size_t* len);
```

`roots` are the sinks to start from. `words` is a JSON object of word tables, or an empty text to use the IR's own words. The
text follows the buffer protocol of the other calls: `*len` is the length needed, and nothing is copied and `RX_TRUNC` is
returned when `cap` is smaller than `*len + 1`. A table that breaks the contract below gives `RX_REFUSED`, and
`rx_last_error` names the key.

## The words table

A table has up to five categories. Each is optional, and every word is a non-empty text:

| category | a key is | one word for several keys? |
|---|---|---|
| `role` | a role of a leaf, sink or update | yes (`mutable` and `plane_out` can both read `Mutable`) |
| `dtype` | a dtype name | no: two types never print alike |
| `tag` | a tag text | no |
| `call` | `Class`, or `Class.value` for the classes told apart by one field: an `Op` kind, the `op` of a reduction or scan, a sum | yes |
| `keyword` | `Class.field` | yes |

A table is refused, naming the key, when it is not a JSON object, has an unknown category, has a key the category does not
accept, or gives one word to two dtypes or two tags. A call key with no word prints the key itself as the callee, as in
`Op.chol(a)`.

A front end's table, such as the one behind the second text of the first example:

```text
{
  "role": {"plane_in": "array", "wide_in": "array", "lookup": "Table", "uniform": "Param", "mutable": "Mutable", "plane_out": "Mutable"},
  "tag": {"index": "Index"},
  "dtype": {"f64": "float64", "f32": "float32", "i32": "index32", "i64": "index64", "int32": "int32", "uint32": "uint32", "uint64": "uint64", "bool": "bool"},
  "call": {"Select": "where", "Dispatch": "dispatch", "Group": "front.group", "GroupReduce.sum": "g.sum", "SampleSum.sum": "front.sum", "ReduceSamples.sum": "front.sum", "Op.sum": "sum", "Op.dot": "dot", "Op.sqrt": "sqrt", "Op.exp": "exp", "Op.sin": "sin", "Op.cos": "cos", "Op.vec": "vec", "Op.norm": "norm", "Op.min": "minimum", "Op.round": "round", "Op.remainder": "remainder", "Op.fma": "fma", "Op.cho_solve": "cho_solve"},
  "keyword": {"Group.count": "lanes", "Group.axes": "over"}
}
```

*From `words.json`.*

## From a front end

A front end shows this text through an attribute on its own kernels, with its own words table already applied. The attribute is
the reading form; the exact text is a separate call, and the two are never mixed.
