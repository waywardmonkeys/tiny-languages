//! Declarative Logo parser powered by `arbeto`.

use crate::ast::{
    BinOp, ColorSpec, Expr, ExprKind, LogoProgram, MathOp, PrintArg, ProcDef, RelOp, Stmt, StmtKind,
};
use arbeto::{Grammar, SyntaxNode};
use std::fmt;
use std::ops::Range;
use std::sync::OnceLock;

mod generated {
    include!(concat!(env!("OUT_DIR"), "/parser.rs"));
}

/// The Logo grammar source, compiled once and cached for the process.
pub const GRAMMAR_SOURCE: &str = include_str!("tiny_logo.arbeto");

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError {
    pub message: String,
    pub range: Range<usize>,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "parse error at bytes {}..{}: {}",
            self.range.start, self.range.end, self.message
        )
    }
}

impl std::error::Error for ParseError {}

/// Return the compiled `arbeto` Logo grammar.
pub fn compiled_grammar() -> &'static Grammar<'static> {
    static GRAMMAR: OnceLock<Grammar<'static>> = OnceLock::new();
    GRAMMAR.get_or_init(|| {
        Grammar::compile(GRAMMAR_SOURCE)
            .expect("tiny_logo.arbeto should compile and validate cleanly")
    })
}

/// Parse Logo source into a `LogoProgram`.
pub fn parse_program(source: &str) -> Result<LogoProgram, ParseError> {
    let parsed = generated::parse(source, 0)
        .or_else(|_| compiled_grammar().parser().parse("program", source, 0))
        .map_err(from_grammar_error)?;
    let root = parsed.matched().expect("matched program root");

    let mut procs = Vec::new();
    let mut stmts = Vec::new();
    for item in root.children().filter(|c| c.is_rule("top-item")) {
        match item.element().alternative_name {
            Some("proc_def") => {
                let def = req_rule(item, "proc-def");
                procs.push(lower_proc_def(def)?);
            }
            Some("stmt") => {
                let st = req_rule(item, "stmt");
                stmts.push(lower_stmt(st)?);
            }
            _ => unreachable!("grammar guarantees valid alternative"),
        }
    }
    Ok(LogoProgram { procs, stmts })
}

fn from_grammar_error(err: arbeto::ParseError<'_>) -> ParseError {
    let parts: Vec<String> = err.expected.iter().map(ToString::to_string).collect();
    let expected = format!("expected {}", parts.join(", "));
    ParseError {
        message: expected,
        range: err.span.start..err.span.end,
    }
}

fn req_binding<'t, 'g, 's>(node: SyntaxNode<'t, 'g, 's>, binding: &str) -> SyntaxNode<'t, 'g, 's> {
    node.child_by_binding(binding)
        .expect("grammar guarantees required binding")
}

fn req_rule<'t, 'g, 's>(node: SyntaxNode<'t, 'g, 's>, rule: &str) -> SyntaxNode<'t, 'g, 's> {
    node.child_by_rule(rule)
        .expect("grammar guarantees required rule")
}

fn norm(name: &str) -> String {
    name.to_ascii_uppercase()
}

fn lower_proc_def(node: SyntaxNode<'_, '_, '_>) -> Result<ProcDef, ParseError> {
    let name_node = req_binding(node, "name");
    let mut params = Vec::new();
    for p in node.children_by_binding("params") {
        let pn = req_binding(p, "name");
        params.push(norm(pn.text()));
    }
    let body = node
        .children_by_binding("body")
        .map(lower_stmt)
        .collect::<Result<Vec<_>, _>>()?;
    Ok(ProcDef {
        name: norm(name_node.text()),
        params,
        body,
        range: node.span().start..node.span().end,
    })
}

fn lower_block(node: SyntaxNode<'_, '_, '_>) -> Result<Vec<Stmt>, ParseError> {
    node.children_by_binding("body").map(lower_stmt).collect()
}

fn lower_stmt(node: SyntaxNode<'_, '_, '_>) -> Result<Stmt, ParseError> {
    let range = node.span().start..node.span().end;
    let kind = match node.element().alternative_name {
        Some("repeat") => {
            let r = req_rule(node, "repeat-stmt");
            let count = lower_expr(req_binding(r, "count"))?;
            let body = lower_block(req_binding(r, "body"))?;
            StmtKind::Repeat { count, body }
        }
        Some("ifelse") => {
            let s = req_rule(node, "ifelse-stmt");
            let cond = lower_expr(req_binding(s, "cond"))?;
            let then_body = lower_block(req_binding(s, "then_block"))?;
            let else_body = lower_block(req_binding(s, "else_block"))?;
            StmtKind::IfElse {
                cond,
                then_body,
                else_body,
            }
        }
        Some("if") => {
            let s = req_rule(node, "if-stmt");
            let cond = lower_expr(req_binding(s, "cond"))?;
            let then_body = lower_block(req_binding(s, "then_block"))?;
            StmtKind::If { cond, then_body }
        }
        Some("make") => {
            let s = req_rule(node, "make-stmt");
            let var = req_binding(s, "var");
            let name = norm(var.text().trim_start_matches('"'));
            let value = lower_expr(req_binding(s, "value"))?;
            StmtKind::Make { name, value }
        }
        Some("setxy") => {
            let s = req_rule(node, "setxy-stmt");
            let x = lower_expr(req_binding(s, "x"))?;
            let y = lower_expr(req_binding(s, "y"))?;
            StmtKind::SetXY(x, y)
        }
        Some("arc") => {
            let s = req_rule(node, "arc-stmt");
            let angle = lower_expr(req_binding(s, "angle"))?;
            let radius = lower_expr(req_binding(s, "radius"))?;
            StmtKind::Arc { angle, radius }
        }
        Some("setpencolor") => {
            let s = req_rule(node, "setpencolor-stmt");
            let c = req_binding(s, "color");
            let spec = match c.element().alternative_name {
                Some("rgb") => {
                    let rgb = req_rule(c, "rgb-list");
                    let r = lower_expr(req_binding(rgb, "r"))?;
                    let g = lower_expr(req_binding(rgb, "g"))?;
                    let b = lower_expr(req_binding(rgb, "b"))?;
                    ColorSpec::Rgb(r, g, b)
                }
                Some("named") => {
                    let qw = req_rule(c, "quoted-word");
                    ColorSpec::Named(qw.text().trim_start_matches('"').to_ascii_lowercase())
                }
                Some("index") => {
                    let e = req_rule(c, "expr");
                    ColorSpec::Index(lower_expr(e)?)
                }
                _ => unreachable!("grammar guarantees valid alternative"),
            };
            StmtKind::SetPenColor(spec)
        }
        Some("unary") => {
            let s = req_rule(node, "unary-cmd");
            let op = req_binding(s, "op");
            let arg = lower_expr(req_binding(s, "arg"))?;
            match op.element().alternative_name {
                Some("fd") => StmtKind::Forward(arg),
                Some("bk") => StmtKind::Back(arg),
                Some("rt") => StmtKind::Right(arg),
                Some("lt") => StmtKind::Left(arg),
                Some("setx") => StmtKind::SetX(arg),
                Some("sety") => StmtKind::SetY(arg),
                Some("seth") => StmtKind::SetHeading(arg),
                Some("setpensize") => StmtKind::SetPenSize(arg),
                _ => unreachable!("grammar guarantees valid alternative"),
            }
        }
        Some("nullary") => {
            let s = req_rule(node, "nullary-cmd");
            match s.element().alternative_name {
                Some("pu") => StmtKind::PenUp,
                Some("pd") => StmtKind::PenDown,
                Some("home") => StmtKind::Home,
                Some("cs") => StmtKind::ClearScreen,
                Some("clean") => StmtKind::Clean,
                Some("ht") => StmtKind::HideTurtle,
                Some("st") => StmtKind::ShowTurtle,
                _ => unreachable!("grammar guarantees valid alternative"),
            }
        }
        Some("print") => {
            let s = req_rule(node, "print-stmt");
            let a = req_binding(s, "arg");
            let arg = match a.element().alternative_name {
                Some("word") => {
                    let qw = req_rule(a, "quoted-word");
                    PrintArg::Text(qw.text().trim_start_matches('"').to_string())
                }
                Some("list") => {
                    let sl = req_rule(a, "string-list");
                    let raw = sl.text();
                    let inner = raw[1..raw.len() - 1].trim();
                    PrintArg::Text(inner.to_string())
                }
                Some("expr") => {
                    let e = req_rule(a, "expr");
                    PrintArg::Expr(lower_expr(e)?)
                }
                _ => unreachable!("grammar guarantees valid alternative"),
            };
            StmtKind::Print(arg)
        }
        Some("output") => {
            let s = req_rule(node, "output-stmt");
            let value = lower_expr(req_binding(s, "value"))?;
            StmtKind::Output(value)
        }
        Some("stop") => StmtKind::Stop,
        Some("call") => {
            let s = req_rule(node, "proc-call-stmt");
            let callee = req_binding(s, "callee");
            let mut args = Vec::new();
            for a in s.children_by_binding("args") {
                let e = req_rule(a, "expr");
                args.push(lower_expr(e)?);
            }
            StmtKind::Call {
                callee: norm(callee.text()),
                args,
            }
        }
        _ => unreachable!("grammar guarantees valid alternative"),
    };
    Ok(Stmt { kind, range })
}

fn lower_expr(node: SyntaxNode<'_, '_, '_>) -> Result<Expr, ParseError> {
    let range = node.span().start..node.span().end;
    let lhs = lower_arith(req_binding(node, "lhs"))?;
    let Some(op_node) = node.child_by_binding("op") else {
        return Ok(lhs);
    };
    let op = match op_node.element().alternative_name {
        Some("eq") => RelOp::Eq,
        Some("ne") => RelOp::Ne,
        Some("lt") => RelOp::Lt,
        Some("le") => RelOp::Le,
        Some("gt") => RelOp::Gt,
        Some("ge") => RelOp::Ge,
        _ => unreachable!("grammar guarantees valid alternative"),
    };
    let rhs = lower_arith(req_binding(node, "rhs"))?;
    Ok(Expr {
        kind: ExprKind::Rel {
            op,
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
        },
        range,
    })
}

fn lower_arith(node: SyntaxNode<'_, '_, '_>) -> Result<Expr, ParseError> {
    let range = node.span().start..node.span().end;
    match node.element().alternative_name {
        Some("add") | Some("sub") => {
            let op = if node.element().alternative_name == Some("add") {
                BinOp::Add
            } else {
                BinOp::Sub
            };
            let lhs = lower_arith(req_binding(node, "lhs"))?;
            let rhs = lower_term(req_binding(node, "rhs"))?;
            Ok(Expr {
                kind: ExprKind::Binary {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                range,
            })
        }
        Some("unary") => {
            let u = req_rule(node, "unary-expr");
            let inner = lower_term(req_binding(u, "value"))?;
            match u.element().alternative_name {
                Some("neg") => Ok(Expr {
                    kind: ExprKind::Neg(Box::new(inner)),
                    range,
                }),
                Some("pos") => Ok(inner),
                _ => unreachable!("grammar guarantees valid alternative"),
            }
        }
        Some("term") => {
            let t = req_rule(node, "term");
            lower_term(t)
        }
        _ => unreachable!("grammar guarantees valid alternative"),
    }
}

fn lower_term(node: SyntaxNode<'_, '_, '_>) -> Result<Expr, ParseError> {
    let range = node.span().start..node.span().end;
    match node.element().alternative_name {
        Some("mul") | Some("div") => {
            let op = if node.element().alternative_name == Some("mul") {
                BinOp::Mul
            } else {
                BinOp::Div
            };
            let lhs = lower_term(req_binding(node, "lhs"))?;
            let rhs = lower_factor(req_binding(node, "rhs"))?;
            Ok(Expr {
                kind: ExprKind::Binary {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                range,
            })
        }
        Some("factor") => {
            let f = req_rule(node, "factor");
            lower_factor(f)
        }
        _ => unreachable!("grammar guarantees valid alternative"),
    }
}

fn lower_factor(node: SyntaxNode<'_, '_, '_>) -> Result<Expr, ParseError> {
    let range = node.span().start..node.span().end;
    match node.element().alternative_name {
        Some("paren") => {
            let mut inner = lower_expr(req_binding(node, "inner"))?;
            inner.range = range;
            Ok(inner)
        }
        Some("math_fn") => {
            let mf = req_rule(node, "math-fn");
            let fn_kw = req_binding(mf, "fn_name");
            let arg = lower_factor(req_binding(mf, "arg"))?;
            if fn_kw.element().alternative_name == Some("minus") {
                return Ok(Expr {
                    kind: ExprKind::Neg(Box::new(arg)),
                    range,
                });
            }
            let op = match fn_kw.element().alternative_name {
                Some("sin") => MathOp::Sin,
                Some("cos") => MathOp::Cos,
                Some("sqrt") => MathOp::Sqrt,
                Some("abs") => MathOp::Abs,
                Some("int") => MathOp::Int,
                Some("round") => MathOp::Round,
                Some("random") => MathOp::Random,
                _ => unreachable!("grammar guarantees valid alternative"),
            };
            Ok(Expr {
                kind: ExprKind::Math {
                    op,
                    arg: Box::new(arg),
                },
                range,
            })
        }
        Some("repcount") => Ok(Expr {
            kind: ExprKind::Repcount,
            range,
        }),
        Some("xcor") => Ok(Expr {
            kind: ExprKind::XCor,
            range,
        }),
        Some("ycor") => Ok(Expr {
            kind: ExprKind::YCor,
            range,
        }),
        Some("heading") => Ok(Expr {
            kind: ExprKind::Heading,
            range,
        }),
        Some("var") => {
            let v = req_rule(node, "var-ref");
            Ok(Expr {
                kind: ExprKind::Var(norm(v.text().trim_start_matches(':'))),
                range,
            })
        }
        Some("number") => {
            let n = req_rule(node, "number");
            let val: f64 = n
                .text()
                .parse()
                .expect("grammar guarantees valid f64 literal");
            Ok(Expr {
                kind: ExprKind::Number(val),
                range,
            })
        }
        _ => unreachable!("grammar guarantees valid alternative"),
    }
}

#[test]
fn generated_program_matches_the_interpreted_tree() {
    let source = include_str!("../examples/spirograph.logo");
    let actual = generated::parse(source, 17).unwrap();
    let expected = compiled_grammar()
        .parser()
        .parse("program", source, 17)
        .unwrap();
    assert_eq!(actual.root(), expected.root());
}

#[test]
fn nested_expressions_stay_within_the_generated_parser_budget() {
    // Exercise the generated path directly. The interpreter fallback in
    // parse_program would hide a work-limit error on either input.
    let source = format!("PRINT (((({}1))))", "1+".repeat(99));
    let actual = generated::parse(&source, 17).unwrap();
    let expected = compiled_grammar()
        .parser()
        .parse("program", &source, 17)
        .unwrap();
    assert_eq!(actual.root(), expected.root());

    assert!(matches!(
        generated::parse("PRINT (((((((?)))))))", 17),
        Err(arbeto::ReduceError::NoMatch { .. })
    ));
}

#[test]
fn missing_operands_preserve_logos_minus_spacing_rule() {
    for source in ["PRINT 1-", "PRINT 1+2*", "PRINT 3<="] {
        let end = source.len();
        assert_eq!(
            parse_program(source).unwrap_err().range,
            end..end,
            "{source}"
        );
    }
    assert!(parse_program("SETXY 0 -300").is_ok());
    assert!(parse_program("PRINT 1 - 2").is_ok());
}
