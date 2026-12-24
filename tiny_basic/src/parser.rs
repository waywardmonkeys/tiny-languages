//! Declarative grammar-driven parser for Dennis Allison's Tiny BASIC and
//! Li-Chen Wang's Palo Alto Tiny BASIC, powered by `arbeto`.

use crate::ast::{
    BasicProgram, BinOp, Expr, ExprKind, InputItem, LValue, Line, PrintElem, RelOp, Stmt,
};
use arbeto::{Grammar, Span, SyntaxNode};
use std::collections::BTreeMap;
use std::fmt;
use std::ops::Range;
use std::sync::OnceLock;

mod generated {
    include!(concat!(env!("OUT_DIR"), "/parser.rs"));
}

/// The Tiny BASIC grammar source, compiled once and cached for the process.
pub const GRAMMAR_SOURCE: &str = include_str!("tiny_basic.arbeto");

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

/// Return the compiled `arbeto` Tiny BASIC grammar (ready to inspect
/// or extend with dialect layers).
pub fn compiled_grammar() -> &'static Grammar<'static> {
    static GRAMMAR: OnceLock<Grammar<'static>> = OnceLock::new();
    GRAMMAR.get_or_init(|| {
        Grammar::compile(GRAMMAR_SOURCE)
            .expect("grammar source should compile and validate cleanly")
    })
}

/// Parse a whole multi-line Tiny BASIC program (lines sorted by line number;
/// duplicate line numbers overwrite earlier ones, and bare line numbers delete
/// earlier ones, just like classic BASIC).
pub fn parse_program(source: &str) -> Result<BasicProgram, ParseError> {
    let mut parser = generated::Parser::default();
    let mut by_num: BTreeMap<u16, Line> = BTreeMap::new();
    let mut offset = 0usize;

    for raw_line in source.split_inclusive('\n') {
        let line_len = raw_line.len();
        let trimmed = raw_line.trim_end_matches(['\r', '\n']);
        let leading = trimmed.len() - trimmed.trim_start().len();
        let content = trimmed.trim();
        if !content.is_empty() {
            let line_start = offset + leading;
            let line_slice = &trimmed[leading..];
            let parsed = parser
                .parse(line_slice, line_start)
                .or_else(|_| {
                    compiled_grammar()
                        .parser()
                        .parse("line", line_slice, line_start)
                })
                .map_err(from_grammar_error)?;
            let line = parsed.matched().expect("matched root node");
            let number_node = req_binding(line, "number");
            let number = parse_line_number_node(number_node)?;

            if let Some(body_node) = line.child_by_binding("body") {
                let stmts = lower_stmt_list(body_node)?;
                by_num.insert(
                    number,
                    Line {
                        number,
                        stmts,
                        range: line_start..(offset + trimmed.len()),
                    },
                );
            } else {
                // Bare line number deletes the line
                by_num.remove(&number);
            }
        }
        offset += line_len;
    }

    Ok(BasicProgram {
        lines: by_num.into_values().collect(),
    })
}

/// Parse one or more unnumbered immediate statements (for the REPL).
pub fn parse_statements(source: &str) -> Result<Vec<Stmt>, ParseError> {
    let grammar = compiled_grammar();
    let parsed = grammar
        .parser()
        .parse("stmt-list", source, 0)
        .map_err(from_grammar_error)?;
    lower_stmt_list(parsed.matched().expect("matched root node"))
}

/// Parse a single unnumbered immediate statement (for the REPL).
pub fn parse_statement(source: &str) -> Result<Stmt, ParseError> {
    let grammar = compiled_grammar();
    let parsed = grammar
        .parser()
        .parse("statement", source, 0)
        .map_err(from_grammar_error)?;
    lower_statement(parsed.matched().expect("matched root node"))
}

fn from_grammar_error(err: arbeto::ParseError<'_>) -> ParseError {
    let parts: Vec<String> = err.expected.iter().map(ToString::to_string).collect();
    let expected = format!("expected {}", parts.join(", "));
    ParseError {
        message: expected,
        range: err.span.start..err.span.end,
    }
}

fn err_at(span: Span, msg: impl Into<String>) -> ParseError {
    ParseError {
        message: msg.into(),
        range: span.start..span.end,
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

fn parse_line_number_node(node: SyntaxNode<'_, '_, '_>) -> Result<u16, ParseError> {
    let n: u16 = node.text().parse().map_err(|_| {
        err_at(
            node.span(),
            format!("line number '{}' out of range (1..=32767)", node.text()),
        )
    })?;
    if n == 0 || n > 32767 {
        return Err(err_at(
            node.span(),
            format!("line number {n} out of range (1..=32767)"),
        ));
    }
    Ok(n)
}

fn parse_var_node(node: SyntaxNode<'_, '_, '_>) -> Result<u8, ParseError> {
    let b = node.text().as_bytes()[0];
    debug_assert!(node.text().len() == 1 && b.is_ascii_alphabetic());
    Ok(b.to_ascii_uppercase() - b'A')
}

fn parse_string_node(node: SyntaxNode<'_, '_, '_>) -> Result<String, ParseError> {
    debug_assert!(node.text().len() >= 2);
    Ok(node.text()[1..node.text().len() - 1].to_string())
}

fn lower_lvalue(node: SyntaxNode<'_, '_, '_>) -> Result<LValue, ParseError> {
    match node.element().alternative_name {
        Some("var") => {
            let v = req_rule(node, "var");
            Ok(LValue::Var(parse_var_node(v)?))
        }
        Some("array") => {
            let arr = req_rule(node, "array-access");
            let idx = lower_expr(req_binding(arr, "index"))?;
            Ok(LValue::Array(idx))
        }
        _ => unreachable!("grammar guarantees valid alternative"),
    }
}

fn lower_stmt_list(node: SyntaxNode<'_, '_, '_>) -> Result<Vec<Stmt>, ParseError> {
    let mut stmts = Vec::new();
    let first = req_binding(node, "first");
    stmts.push(lower_statement(first)?);
    for tail in node.children().filter(|c| c.is_rule("stmt-tail")) {
        let s = req_binding(tail, "stmt");
        stmts.push(lower_statement(s)?);
    }
    Ok(stmts)
}

fn lower_print_item(item: SyntaxNode<'_, '_, '_>) -> Result<PrintElem, ParseError> {
    match item.element().alternative_name {
        Some("width") => {
            let w_node = req_rule(item, "width-item");
            let expr = lower_expr(req_binding(w_node, "width"))?;
            Ok(PrintElem::Width(expr))
        }
        Some("string") => {
            let s_node = req_rule(item, "string-literal");
            Ok(PrintElem::Str(parse_string_node(s_node)?))
        }
        Some("expr") => {
            let e_node = req_rule(item, "expr");
            Ok(PrintElem::Expr(lower_expr(e_node)?))
        }
        _ => unreachable!("grammar guarantees valid alternative"),
    }
}

fn lower_statement(node: SyntaxNode<'_, '_, '_>) -> Result<Stmt, ParseError> {
    match node.element().alternative_name {
        Some("rem") => {
            let rem_stmt = req_rule(node, "rem-stmt");
            let text = rem_stmt
                .child_by_rule("rem-rest")
                .map(|n| n.text().trim().to_string())
                .unwrap_or_default();
            Ok(Stmt::Rem(text))
        }
        Some("print") => {
            let print_stmt = req_rule(node, "print-stmt");
            let mut items = Vec::new();
            let mut newline = true;
            if let Some(body) = print_stmt.child_by_rule("print-body") {
                let first = req_binding(body, "first");
                let mut width_active = first.element().alternative_name == Some("width");
                let mut prev_kind = first.element().alternative_name;
                items.push(lower_print_item(first)?);

                for tail in body.children().filter(|c| c.is_rule("print-tail")) {
                    let sep = req_binding(tail, "sep");
                    let next_item = req_binding(tail, "item");
                    let next_kind = next_item.element().alternative_name;
                    // In PATB, strings print verbatim with `,`; emit a single space between
                    // unformatted comma-separated numeric values (e.g. `PRINT 1, 2` or
                    // `PRINT 'ok', A`), while `#n` width specs control exact alignment.
                    if sep.element().alternative_name == Some("comma")
                        && prev_kind != Some("width")
                        && next_kind != Some("width")
                        && !width_active
                        && (prev_kind == Some("expr") || next_kind == Some("expr"))
                    {
                        items.push(PrintElem::Tab);
                    }
                    if next_kind == Some("width") {
                        width_active = true;
                    }
                    prev_kind = next_kind;
                    items.push(lower_print_item(next_item)?);
                }

                if let Some(trailing) = body.child_by_binding("trailing") {
                    if trailing.element().alternative_name == Some("comma")
                        && prev_kind == Some("expr")
                    {
                        items.push(PrintElem::Tab);
                    }
                    newline = false;
                }
            }
            Ok(Stmt::Print { items, newline })
        }
        Some("if") => {
            let if_stmt = req_rule(node, "if-stmt");
            let cond = lower_expr(req_binding(if_stmt, "cond"))?;
            let then_body = req_binding(if_stmt, "then_body");
            let then_stmts = lower_stmt_list(then_body)?;
            Ok(Stmt::If { cond, then_stmts })
        }
        Some("for") => {
            let for_stmt = req_rule(node, "for-stmt");
            let var = parse_var_node(req_rule(for_stmt, "var"))?;
            let start = lower_expr(req_binding(for_stmt, "start"))?;
            let limit = lower_expr(req_binding(for_stmt, "limit"))?;
            let step = if let Some(step_node) = for_stmt.child_by_binding("step") {
                Some(lower_expr(req_binding(step_node, "value"))?)
            } else {
                None
            };
            Ok(Stmt::For {
                var,
                start,
                limit,
                step,
            })
        }
        Some("next") => {
            let next_stmt = req_rule(node, "next-stmt");
            let var = parse_var_node(req_rule(next_stmt, "var"))?;
            Ok(Stmt::Next(var))
        }
        Some("goto") => {
            let goto_stmt = req_rule(node, "goto-stmt");
            let target = lower_expr(req_binding(goto_stmt, "target"))?;
            Ok(Stmt::Goto(target))
        }
        Some("gosub") => {
            let gosub_stmt = req_rule(node, "gosub-stmt");
            let target = lower_expr(req_binding(gosub_stmt, "target"))?;
            Ok(Stmt::Gosub(target))
        }
        Some("return") => Ok(Stmt::Return),
        Some("input") => {
            let input_stmt = req_rule(node, "input-stmt");
            let mut items = Vec::new();
            let first = req_binding(input_stmt, "first");
            items.push(lower_input_item(first)?);
            for tail in input_stmt.children().filter(|c| c.is_rule("input-tail")) {
                let it = req_binding(tail, "item");
                items.push(lower_input_item(it)?);
            }
            Ok(Stmt::Input(items))
        }
        Some("let") => {
            let let_stmt = req_rule(node, "let-stmt");
            Ok(Stmt::Let(lower_assigns(let_stmt)?))
        }
        Some("implicit_let") => {
            let let_stmt = req_rule(node, "implicit-let-stmt");
            Ok(Stmt::Let(lower_assigns(let_stmt)?))
        }
        Some("end") => Ok(Stmt::End),
        Some("stop") => Ok(Stmt::Stop),
        _ => unreachable!("grammar guarantees valid alternative"),
    }
}

fn lower_input_item(node: SyntaxNode<'_, '_, '_>) -> Result<InputItem, ParseError> {
    match node.element().alternative_name {
        Some("prompt") => {
            let s = req_rule(node, "string-literal");
            Ok(InputItem::Prompt(parse_string_node(s)?))
        }
        Some("target") => {
            let lv = req_rule(node, "lvalue");
            Ok(InputItem::Target(lower_lvalue(lv)?))
        }
        _ => unreachable!("grammar guarantees valid alternative"),
    }
}

fn lower_assign(node: SyntaxNode<'_, '_, '_>) -> Result<(LValue, Expr), ParseError> {
    let target = lower_lvalue(req_binding(node, "target"))?;
    let expr = lower_expr(req_binding(node, "value"))?;
    Ok((target, expr))
}

fn lower_assigns(node: SyntaxNode<'_, '_, '_>) -> Result<Vec<(LValue, Expr)>, ParseError> {
    let mut out = Vec::new();
    let first = req_binding(node, "first");
    out.push(lower_assign(first)?);
    for tail in node.children().filter(|c| c.is_rule("assign-tail")) {
        let a = req_binding(tail, "assign");
        out.push(lower_assign(a)?);
    }
    Ok(out)
}

fn lower_expr(node: SyntaxNode<'_, '_, '_>) -> Result<Expr, ParseError> {
    let lhs = lower_arith(req_binding(node, "lhs"))?;
    let Some(op_node) = node.child_by_binding("op") else {
        return Ok(lhs);
    };
    let op = match op_node.element().alternative_name {
        Some("eq") => RelOp::Eq,
        Some("ne" | "ne_rev" | "ne_hash") => RelOp::Ne,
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
        range: node.span().start..node.span().end,
    })
}

fn lower_arith(node: SyntaxNode<'_, '_, '_>) -> Result<Expr, ParseError> {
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
                range: node.span().start..node.span().end,
            })
        }
        Some("unary") => {
            let u = req_rule(node, "unary-expr");
            let val_node = req_binding(u, "value");
            match u.element().alternative_name {
                Some("neg") => {
                    // Preserve Tiny BASIC's literal `-32768` (i16::MIN) handling
                    if let Some(num_node) = unwrap_sole_number(val_node)
                        && num_node.text() == "32768"
                    {
                        return Ok(Expr {
                            kind: ExprKind::Number(i16::MIN),
                            range: node.span().start..node.span().end,
                        });
                    }
                    let inner = lower_term(val_node)?;
                    Ok(Expr {
                        kind: ExprKind::Neg(Box::new(inner)),
                        range: node.span().start..node.span().end,
                    })
                }
                Some("pos") => lower_term(val_node),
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

/// If a `term` node is a bare single `number` factor (e.g., `-32768`), return it.
fn unwrap_sole_number<'t, 'g, 's>(
    term_node: SyntaxNode<'t, 'g, 's>,
) -> Option<SyntaxNode<'t, 'g, 's>> {
    if term_node.element().alternative_name != Some("factor") {
        return None;
    }
    let factor = term_node.child_by_rule("factor")?;
    if factor.element().alternative_name != Some("number") {
        return None;
    }
    factor.child_by_rule("number")
}

fn lower_term(node: SyntaxNode<'_, '_, '_>) -> Result<Expr, ParseError> {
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
                range: node.span().start..node.span().end,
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
    match node.element().alternative_name {
        Some("paren") => {
            let mut inner = lower_expr(req_binding(node, "inner"))?;
            inner.range = node.span().start..node.span().end;
            Ok(inner)
        }
        Some("array") => {
            let arr = req_rule(node, "array-access");
            let idx = lower_expr(req_binding(arr, "index"))?;
            Ok(Expr {
                kind: ExprKind::Array(Box::new(idx)),
                range: node.span().start..node.span().end,
            })
        }
        Some("rnd") => {
            let call = req_rule(node, "rnd-call");
            let arg = lower_expr(req_binding(call, "arg"))?;
            Ok(Expr {
                kind: ExprKind::Rnd(Box::new(arg)),
                range: node.span().start..node.span().end,
            })
        }
        Some("abs") => {
            let call = req_rule(node, "abs-call");
            let arg = lower_expr(req_binding(call, "arg"))?;
            Ok(Expr {
                kind: ExprKind::Abs(Box::new(arg)),
                range: node.span().start..node.span().end,
            })
        }
        Some("size") => Ok(Expr {
            kind: ExprKind::Size,
            range: node.span().start..node.span().end,
        }),
        Some("number") => {
            let num_node = req_rule(node, "number");
            let val: i32 = num_node.text().parse().map_err(|_| {
                err_at(
                    num_node.span(),
                    format!("integer literal '{}' out of range", num_node.text()),
                )
            })?;
            if val > i32::from(i16::MAX) {
                return Err(err_at(
                    num_node.span(),
                    format!("integer literal {val} exceeds 16-bit signed max (32767)"),
                ));
            }
            Ok(Expr {
                kind: ExprKind::Number(val as i16),
                range: node.span().start..node.span().end,
            })
        }
        Some("var") => {
            let v_node = req_rule(node, "var");
            let var = parse_var_node(v_node)?;
            Ok(Expr {
                kind: ExprKind::Var(var),
                range: node.span().start..node.span().end,
            })
        }
        _ => unreachable!("grammar guarantees valid alternative"),
    }
}

#[test]
fn generated_lines_keep_absolute_spans_when_reusing_the_parser() {
    let mut generated = generated::Parser::default();
    let mut reference = compiled_grammar().parser();
    let mut offset = 17;
    for line in include_str!("../examples/fibonacci.bas").lines() {
        let actual = generated.parse(line, offset).unwrap();
        let expected = reference.parse("line", line, offset).unwrap();
        assert_eq!(actual.root(), expected.root());
        offset += line.len() + 1;
    }
}

#[test]
fn nested_expressions_stay_within_the_generated_parser_budget() {
    // Exercise the generated path directly. The interpreter fallback in
    // parse_program would hide a work-limit error on either input.
    let source = format!("10 PRINT (((({}1))))", "1+".repeat(99));
    let actual = generated::parse(&source, 17).unwrap();
    let expected = compiled_grammar()
        .parser()
        .parse("line", &source, 17)
        .unwrap();
    assert_eq!(actual.root(), expected.root());

    assert!(matches!(
        generated::parse("10 PRINT (((((((?)))))))", 17),
        Err(arbeto::ReduceError::NoMatch { .. })
    ));
}

#[test]
fn missing_operands_keep_their_absolute_position() {
    for suffix in ["1-", "1+2*", "3<="] {
        let source = format!("10 REM λ\r\n  20 PRINT {suffix}");
        let end = source.len();
        let error = parse_program(&source).unwrap_err();
        assert_eq!(error.range, end..end, "{source}");
    }
    let source = "10 PRINT 1- ?";
    let error = parse_program(source).unwrap_err();
    assert_eq!(&source[error.range], "?");
    let input = "PRINT 1-";
    assert_eq!(
        parse_statements(input).unwrap_err().range,
        input.len()..input.len()
    );
}

#[test]
fn an_empty_print_and_a_line_deletion_are_still_valid() {
    let program = parse_program("10 PRINT 1\n20 PRINT : PRINT\n10  \n").unwrap();
    assert_eq!(program.lines.len(), 1);
    assert_eq!(program.lines[0].number, 20);
    assert_eq!(program.lines[0].stmts.len(), 2);
}
