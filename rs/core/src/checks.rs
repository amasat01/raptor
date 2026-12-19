//! The constructor checks of the manifest (core.json `checks` and each kind's `ctor`), compiled from the check language when the
//! crate is built: plain static programs a context runs without building them. The language and its compiler are in build.rs.
use crate::keytext::Val;

/// A comparison operator of the check language.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Cmp {
    /// Equal.
    Eq,
    /// Not equal.
    Ne,
    /// Less than.
    Lt,
    /// Greater than.
    Gt,
    /// Membership.
    In,
    /// Non-membership.
    NotIn,
    /// Identity (both None, or equal and not None).
    Is,
    /// Negated identity.
    IsNot,
}

/// An expression of the check language.
#[derive(Debug)]
pub enum Expr {
    /// A program variable, by slot.
    Var(usize),
    /// A list constant of the manifest, by its position in `CONSTS`.
    Const(usize),
    /// A class, by name.
    Class(&'static str),
    /// An integer literal.
    Int(i128),
    /// A text literal.
    Str(&'static str),
    /// The value None.
    Nil,
    /// The flag true.
    True,
    /// The flag false.
    False,
    /// A tuple of expressions.
    Tuple(&'static [Expr]),
    /// An attribute of a value.
    Attr(&'static Expr, &'static str),
    /// An element of a sequence.
    Index(&'static Expr, &'static Expr),
    /// Negation.
    Not(&'static Expr),
    /// Conjunction.
    And(&'static Expr, &'static Expr),
    /// Disjunction.
    Or(&'static Expr, &'static Expr),
    /// A comparison.
    Cmp(&'static Expr, Cmp, &'static Expr),
    /// A call of a built-in function.
    Call(&'static str, &'static [Expr]),
}

/// A piece of a check's message: literal text or a value to print.
#[derive(Debug)]
pub enum Piece {
    /// Literal text.
    Lit(&'static str),
    /// A value to print, and whether it prints as text.
    Val(Expr, bool),
}

/// One statement of a program.
#[derive(Debug)]
pub enum Step {
    /// Binds a variable to the value of an expression.
    Let(usize, Expr),
    /// Refuses with the message pieces when the condition holds.
    Check(Expr, &'static [Piece]),
    /// Asserts that the first node equals the second.
    Node(Expr, Expr),
    /// Calls the named check at this position of `CHECKS` with arguments.
    Call(usize, &'static [Expr]),
}

/// The default of a constructor parameter: the literal forms a parameter text writes.
#[derive(Debug)]
pub enum Lit {
    /// None.
    None,
    /// A flag.
    Bool(bool),
    /// An integer.
    Int(i128),
    /// A text.
    Str(&'static str),
    /// A tuple of literals.
    Tuple(&'static [Lit]),
}

impl Lit {
    /// The value the literal writes.
    #[must_use]
    pub fn value(&self) -> Val {
        match self {
            Lit::None => Val::None,
            Lit::Bool(b) => Val::Bool(*b),
            Lit::Int(n) => Val::Int(*n),
            Lit::Str(s) => Val::Str((*s).to_string()),
            Lit::Tuple(items) => Val::Tuple(items.iter().map(Lit::value).collect()),
        }
    }
}

/// A compiled program: parameters, statements, outputs and the slots it assigns.
#[derive(Debug)]
pub struct Prog {
    /// The parameter names.
    pub pnames: &'static [&'static str],
    /// The default of each parameter, if any.
    pub pdef: &'static [Option<Lit>],
    /// The number of parameters.
    pub params: usize,
    /// The number of variables, parameters included.
    pub nvars: usize,
    /// The statements, in order.
    pub steps: &'static [Step],
    /// The output expressions.
    pub out: &'static [Expr],
    /// The slot each output is assigned to.
    pub slots: &'static [&'static str],
    /// The slot each parameter is read from: an output position, or None, with a name.
    pub from: &'static [(Option<usize>, &'static str)],
}

/// The constructor program of the class named `class`, if it has one.
#[must_use]
pub fn ctor_of(class: &str) -> Option<&'static Prog> {
    CTORS
        .binary_search_by(|(name, _)| (*name).cmp(class))
        .ok()
        .map(|at| &CTORS[at].1)
}

include!(concat!(env!("OUT_DIR"), "/checks.rs"));
