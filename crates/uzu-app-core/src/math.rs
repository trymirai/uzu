use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase", rename_all_fields = "camelCase")]
pub enum MathNode {
    Text {
        value: String,
    },
    Fraction {
        numerator: Vec<MathNode>,
        denominator: Vec<MathNode>,
    },
    Sqrt {
        radicand: Vec<MathNode>,
    },
    Superscript {
        base: Vec<MathNode>,
        exponent: Vec<MathNode>,
    },
    Subscript {
        base: Vec<MathNode>,
        subscript: Vec<MathNode>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MathExpression {
    pub raw_latex: String,
    pub display_mode: bool,
    pub nodes: Vec<MathNode>,
    pub readable_text: String,
}

pub fn parse_math(
    latex: &str,
    display_mode: bool,
) -> MathExpression {
    let nodes = parse_sequence(latex.trim(), &mut 0);
    let readable_text = nodes_to_readable(&nodes);
    MathExpression {
        raw_latex: latex.trim().to_string(),
        display_mode,
        nodes,
        readable_text,
    }
}

fn parse_sequence(
    input: &str,
    pos: &mut usize,
) -> Vec<MathNode> {
    let mut nodes = Vec::new();
    while *pos < input.len() {
        let rest = &input[*pos..];
        let Some(ch) = rest.chars().next() else {
            break;
        };
        if ch == '}' {
            break;
        }
        if ch == '^' {
            *pos += 1;
            let exponent = parse_group_or_atom(input, pos);
            let base = nodes.pop().map(|node| vec![node]).unwrap_or_default();
            nodes.push(MathNode::Superscript {
                base,
                exponent,
            });
            continue;
        }
        if ch == '_' {
            *pos += 1;
            let subscript = parse_group_or_atom(input, pos);
            let base = nodes.pop().map(|node| vec![node]).unwrap_or_default();
            nodes.push(MathNode::Subscript {
                base,
                subscript,
            });
            continue;
        }
        if ch == '{' {
            let group = parse_braced(input, pos);
            nodes.extend(group);
            continue;
        }
        if ch == '\\' {
            nodes.push(parse_command(input, pos));
            continue;
        }
        let len = ch.len_utf8();
        *pos += len;
        push_text(&mut nodes, ch.to_string());
    }
    nodes
}

fn parse_group_or_atom(
    input: &str,
    pos: &mut usize,
) -> Vec<MathNode> {
    skip_ws(input, pos);
    if input[*pos..].starts_with('{') {
        return parse_braced(input, pos);
    }
    if input[*pos..].starts_with('\\') {
        return vec![parse_command(input, pos)];
    }
    if let Some(ch) = input[*pos..].chars().next() {
        *pos += ch.len_utf8();
        return vec![MathNode::Text {
            value: ch.to_string(),
        }];
    }
    Vec::new()
}

fn parse_braced(
    input: &str,
    pos: &mut usize,
) -> Vec<MathNode> {
    skip_ws(input, pos);
    if !input[*pos..].starts_with('{') {
        return parse_group_or_atom(input, pos);
    }
    *pos += 1;
    let inner = parse_sequence(input, pos);
    if input[*pos..].starts_with('}') {
        *pos += 1;
    }
    inner
}

fn parse_command(
    input: &str,
    pos: &mut usize,
) -> MathNode {
    *pos += 1;
    let start = *pos;
    while *pos < input.len() {
        let Some(ch) = input[*pos..].chars().next() else {
            break;
        };
        if !ch.is_ascii_alphabetic() {
            break;
        }
        *pos += ch.len_utf8();
    }
    let name = &input[start..*pos];
    if name.is_empty()
        && let Some(ch) = input[*pos..].chars().next()
    {
        *pos += ch.len_utf8();
        return MathNode::Text {
            value: ch.to_string(),
        };
    }
    match name {
        "frac" => {
            let numerator = parse_braced(input, pos);
            let denominator = parse_braced(input, pos);
            MathNode::Fraction {
                numerator,
                denominator,
            }
        },
        "sqrt" => {
            let radicand = parse_braced(input, pos);
            MathNode::Sqrt {
                radicand,
            }
        },
        _ => MathNode::Text {
            value: latex_symbol_unicode(name).to_string(),
        },
    }
}

fn skip_ws(
    input: &str,
    pos: &mut usize,
) {
    while *pos < input.len() {
        let Some(ch) = input[*pos..].chars().next() else {
            break;
        };
        if !ch.is_whitespace() {
            break;
        }
        *pos += ch.len_utf8();
    }
}

fn push_text(
    nodes: &mut Vec<MathNode>,
    piece: String,
) {
    if let Some(MathNode::Text {
        value,
    }) = nodes.last_mut()
    {
        value.push_str(&piece);
    } else {
        nodes.push(MathNode::Text {
            value: piece,
        });
    }
}

fn latex_symbol_unicode(name: &str) -> &str {
    match name {
        "alpha" => "α",
        "beta" => "β",
        "gamma" => "γ",
        "delta" => "δ",
        "epsilon" | "varepsilon" => "ε",
        "theta" => "θ",
        "lambda" => "λ",
        "mu" => "μ",
        "pi" => "π",
        "sigma" => "σ",
        "tau" => "τ",
        "phi" | "varphi" => "φ",
        "omega" => "ω",
        "Sigma" => "∑",
        "Pi" => "∏",
        "Delta" => "Δ",
        "Omega" => "Ω",
        "sum" => "∑",
        "prod" => "∏",
        "int" => "∫",
        "infty" => "∞",
        "times" => "×",
        "cdot" => "·",
        "div" => "÷",
        "pm" => "±",
        "leq" | "le" => "≤",
        "geq" | "ge" => "≥",
        "neq" | "ne" => "≠",
        "approx" => "≈",
        "rightarrow" | "to" => "→",
        "leftarrow" => "←",
        "Rightarrow" => "⇒",
        "leftrightarrow" => "↔",
        "partial" => "∂",
        "nabla" => "∇",
        "in" => "∈",
        "forall" => "∀",
        "exists" => "∃",
        "quad" => "  ",
        "qquad" => "    ",
        other => other,
    }
}

pub fn nodes_to_readable(nodes: &[MathNode]) -> String {
    let mut out = String::new();
    for node in nodes {
        match node {
            MathNode::Text {
                value,
            } => out.push_str(value),
            MathNode::Fraction {
                numerator,
                denominator,
            } => {
                out.push('(');
                out.push_str(&nodes_to_readable(numerator));
                out.push_str(")/(");
                out.push_str(&nodes_to_readable(denominator));
                out.push(')');
            },
            MathNode::Sqrt {
                radicand,
            } => {
                out.push_str("√(");
                out.push_str(&nodes_to_readable(radicand));
                out.push(')');
            },
            MathNode::Superscript {
                base,
                exponent,
            } => {
                out.push_str(&nodes_to_readable(base));
                out.push('^');
                out.push_str(&nodes_to_readable(exponent));
            },
            MathNode::Subscript {
                base,
                subscript,
            } => {
                out.push_str(&nodes_to_readable(base));
                out.push('_');
                out.push_str(&nodes_to_readable(subscript));
            },
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use crate::math::{MathNode, parse_math};

    #[test]
    fn parses_fractions_roots_scripts_and_symbols() {
        let expr = parse_math(r"\frac{\alpha^2 + \sqrt{x_i}}{\pi}", true);
        assert!(expr.display_mode);
        assert_eq!(expr.readable_text, "(α^2 + √(x_i))/(π)");
        assert!(matches!(expr.nodes[0], MathNode::Fraction { .. }));
    }
}
