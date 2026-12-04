use std::f32::consts::PI;

#[cfg(windows)]
use uzu_app_core::cat::CatPathCmd;
#[cfg(windows)]
use windows::Win32::Graphics::Direct2D::{
    Common::{
        D2D1_BEZIER_SEGMENT, D2D1_FIGURE_BEGIN_FILLED, D2D1_FIGURE_BEGIN_HOLLOW, D2D1_FIGURE_END_CLOSED,
        D2D1_FIGURE_END_OPEN, D2D1_FILL_MODE_WINDING,
    },
    ID2D1Factory1, ID2D1PathGeometry1,
};
#[cfg(windows)]
use windows_numerics::Vector2;

#[cfg(windows)]
use crate::error::WindowsAppResult;

#[derive(Debug, Clone, PartialEq)]
pub enum SvgCommand {
    MoveTo {
        x: f32,
        y: f32,
    },
    LineTo {
        x: f32,
        y: f32,
    },
    CubicTo {
        c1x: f32,
        c1y: f32,
        c2x: f32,
        c2y: f32,
        x: f32,
        y: f32,
    },
    Close,
}

#[derive(Debug, Clone, Default)]
pub struct ParsedSvgPath {
    pub commands: Vec<SvgCommand>,
}

pub fn parse_svg_path(d: &str) -> ParsedSvgPath {
    let tokens = tokenize_svg_path(d);
    let mut commands = Vec::new();
    let mut idx = 0usize;
    let mut cmd = 'M';
    let mut cx = 0.0_f32;
    let mut cy = 0.0_f32;
    let mut sx = 0.0_f32;
    let mut sy = 0.0_f32;
    let mut last_cubic_ctrl: Option<[f32; 2]> = None;
    let mut last_quad_ctrl: Option<[f32; 2]> = None;

    let is_num = |i: usize| tokens.get(i).and_then(|s| s.parse::<f32>().ok()).is_some();

    while idx < tokens.len() {
        let tok = &tokens[idx];
        if tok.len() == 1
            && let Some(ch) = tok.chars().next()
            && ch.is_ascii_alphabetic()
        {
            cmd = ch;
            idx += 1;
            if cmd == 'Z' || cmd == 'z' {
                commands.push(SvgCommand::Close);
                cx = sx;
                cy = sy;
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
                continue;
            }
        }

        match cmd {
            'M' | 'm' => {
                let Some(nx) = parse_f32(&tokens, &mut idx) else {
                    break;
                };
                let Some(ny) = parse_f32(&tokens, &mut idx) else {
                    break;
                };
                let rel = cmd == 'm';
                cx = if rel {
                    cx + nx
                } else {
                    nx
                };
                cy = if rel {
                    cy + ny
                } else {
                    ny
                };
                sx = cx;
                sy = cy;
                commands.push(SvgCommand::MoveTo {
                    x: cx,
                    y: cy,
                });
                cmd = if rel {
                    'l'
                } else {
                    'L'
                };
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
            },
            'L' | 'l' => {
                while is_num(idx) {
                    let Some(nx) = parse_f32(&tokens, &mut idx) else {
                        break;
                    };
                    let Some(ny) = parse_f32(&tokens, &mut idx) else {
                        break;
                    };
                    let rel = cmd == 'l';
                    cx = if rel {
                        cx + nx
                    } else {
                        nx
                    };
                    cy = if rel {
                        cy + ny
                    } else {
                        ny
                    };
                    commands.push(SvgCommand::LineTo {
                        x: cx,
                        y: cy,
                    });
                    last_cubic_ctrl = None;
                    last_quad_ctrl = None;
                }
            },
            'H' | 'h' => {
                while is_num(idx) {
                    let Some(nx) = parse_f32(&tokens, &mut idx) else {
                        break;
                    };
                    cx = if cmd == 'h' {
                        cx + nx
                    } else {
                        nx
                    };
                    commands.push(SvgCommand::LineTo {
                        x: cx,
                        y: cy,
                    });
                    last_cubic_ctrl = None;
                    last_quad_ctrl = None;
                }
            },
            'V' | 'v' => {
                while is_num(idx) {
                    let Some(ny) = parse_f32(&tokens, &mut idx) else {
                        break;
                    };
                    cy = if cmd == 'v' {
                        cy + ny
                    } else {
                        ny
                    };
                    commands.push(SvgCommand::LineTo {
                        x: cx,
                        y: cy,
                    });
                    last_cubic_ctrl = None;
                    last_quad_ctrl = None;
                }
            },
            'C' | 'c' => {
                while is_num(idx) {
                    let (Some(x1), Some(y1), Some(x2), Some(y2), Some(x), Some(y)) = (
                        parse_f32(&tokens, &mut idx),
                        parse_f32(&tokens, &mut idx),
                        parse_f32(&tokens, &mut idx),
                        parse_f32(&tokens, &mut idx),
                        parse_f32(&tokens, &mut idx),
                        parse_f32(&tokens, &mut idx),
                    ) else {
                        break;
                    };
                    let rel = cmd == 'c';
                    let c1x = if rel {
                        cx + x1
                    } else {
                        x1
                    };
                    let c1y = if rel {
                        cy + y1
                    } else {
                        y1
                    };
                    let c2x = if rel {
                        cx + x2
                    } else {
                        x2
                    };
                    let c2y = if rel {
                        cy + y2
                    } else {
                        y2
                    };
                    let ex = if rel {
                        cx + x
                    } else {
                        x
                    };
                    let ey = if rel {
                        cy + y
                    } else {
                        y
                    };
                    commands.push(SvgCommand::CubicTo {
                        c1x,
                        c1y,
                        c2x,
                        c2y,
                        x: ex,
                        y: ey,
                    });
                    last_cubic_ctrl = Some([c2x, c2y]);
                    last_quad_ctrl = None;
                    cx = ex;
                    cy = ey;
                }
            },
            'S' | 's' => {
                while is_num(idx) {
                    let (Some(x2), Some(y2), Some(x), Some(y)) = (
                        parse_f32(&tokens, &mut idx),
                        parse_f32(&tokens, &mut idx),
                        parse_f32(&tokens, &mut idx),
                        parse_f32(&tokens, &mut idx),
                    ) else {
                        break;
                    };
                    let rel = cmd == 's';
                    let [c1x, c1y] = match last_cubic_ctrl {
                        Some([px, py]) => [2.0 * cx - px, 2.0 * cy - py],
                        None => [cx, cy],
                    };
                    let c2x = if rel {
                        cx + x2
                    } else {
                        x2
                    };
                    let c2y = if rel {
                        cy + y2
                    } else {
                        y2
                    };
                    let ex = if rel {
                        cx + x
                    } else {
                        x
                    };
                    let ey = if rel {
                        cy + y
                    } else {
                        y
                    };
                    commands.push(SvgCommand::CubicTo {
                        c1x,
                        c1y,
                        c2x,
                        c2y,
                        x: ex,
                        y: ey,
                    });
                    last_cubic_ctrl = Some([c2x, c2y]);
                    last_quad_ctrl = None;
                    cx = ex;
                    cy = ey;
                }
            },
            'Q' | 'q' => {
                while is_num(idx) {
                    let (Some(x1), Some(y1), Some(x), Some(y)) = (
                        parse_f32(&tokens, &mut idx),
                        parse_f32(&tokens, &mut idx),
                        parse_f32(&tokens, &mut idx),
                        parse_f32(&tokens, &mut idx),
                    ) else {
                        break;
                    };
                    let rel = cmd == 'q';
                    let qx = if rel {
                        cx + x1
                    } else {
                        x1
                    };
                    let qy = if rel {
                        cy + y1
                    } else {
                        y1
                    };
                    let ex = if rel {
                        cx + x
                    } else {
                        x
                    };
                    let ey = if rel {
                        cy + y
                    } else {
                        y
                    };
                    push_quad_as_cubic(&mut commands, cx, cy, qx, qy, ex, ey);
                    last_quad_ctrl = Some([qx, qy]);
                    last_cubic_ctrl = None;
                    cx = ex;
                    cy = ey;
                }
            },
            'T' | 't' => {
                while is_num(idx) {
                    let (Some(x), Some(y)) = (parse_f32(&tokens, &mut idx), parse_f32(&tokens, &mut idx)) else {
                        break;
                    };
                    let rel = cmd == 't';
                    let [qx, qy] = match last_quad_ctrl {
                        Some([px, py]) => [2.0 * cx - px, 2.0 * cy - py],
                        None => [cx, cy],
                    };
                    let ex = if rel {
                        cx + x
                    } else {
                        x
                    };
                    let ey = if rel {
                        cy + y
                    } else {
                        y
                    };
                    push_quad_as_cubic(&mut commands, cx, cy, qx, qy, ex, ey);
                    last_quad_ctrl = Some([qx, qy]);
                    last_cubic_ctrl = None;
                    cx = ex;
                    cy = ey;
                }
            },
            'A' | 'a' => {
                while is_num(idx) {
                    let (Some(rx), Some(ry), Some(rot), Some(la), Some(sw), Some(x), Some(y)) = (
                        parse_f32(&tokens, &mut idx),
                        parse_f32(&tokens, &mut idx),
                        parse_f32(&tokens, &mut idx),
                        parse_f32(&tokens, &mut idx),
                        parse_f32(&tokens, &mut idx),
                        parse_f32(&tokens, &mut idx),
                        parse_f32(&tokens, &mut idx),
                    ) else {
                        break;
                    };
                    let rel = cmd == 'a';
                    let ex = if rel {
                        cx + x
                    } else {
                        x
                    };
                    let ey = if rel {
                        cy + y
                    } else {
                        y
                    };
                    push_arc_as_cubics(&mut commands, [cx, cy], [ex, ey], rx, ry, rot, la != 0.0, sw != 0.0);
                    cx = ex;
                    cy = ey;
                    last_cubic_ctrl = None;
                    last_quad_ctrl = None;
                }
            },
            _ => idx += 1,
        }
    }

    ParsedSvgPath {
        commands,
    }
}

fn push_quad_as_cubic(
    out: &mut Vec<SvgCommand>,
    x0: f32,
    y0: f32,
    qx: f32,
    qy: f32,
    x: f32,
    y: f32,
) {
    let c1x = x0 + (2.0 / 3.0) * (qx - x0);
    let c1y = y0 + (2.0 / 3.0) * (qy - y0);
    let c2x = x + (2.0 / 3.0) * (qx - x);
    let c2y = y + (2.0 / 3.0) * (qy - y);
    out.push(SvgCommand::CubicTo {
        c1x,
        c1y,
        c2x,
        c2y,
        x,
        y,
    });
}

pub fn push_arc_as_cubics(
    out: &mut Vec<SvgCommand>,
    p0: [f32; 2],
    p1: [f32; 2],
    raw_rx: f32,
    raw_ry: f32,
    angle_deg: f32,
    large_arc: bool,
    sweep: bool,
) {
    if (p0[0] - p1[0]).abs() < 1e-6 && (p0[1] - p1[1]).abs() < 1e-6 {
        return;
    }
    let mut rx = raw_rx.abs() as f64;
    let mut ry = raw_ry.abs() as f64;
    if rx < 1e-5 || ry < 1e-5 {
        out.push(SvgCommand::LineTo {
            x: p1[0],
            y: p1[1],
        });
        return;
    }

    let phi = (angle_deg as f64) * std::f64::consts::PI / 180.0;
    let cos_phi = phi.cos();
    let sin_phi = phi.sin();
    let dx2 = ((p0[0] - p1[0]) as f64) / 2.0;
    let dy2 = ((p0[1] - p1[1]) as f64) / 2.0;
    let x1p = cos_phi * dx2 + sin_phi * dy2;
    let y1p = -sin_phi * dx2 + cos_phi * dy2;

    let lambda = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry);
    if lambda > 1.0 {
        let s = lambda.sqrt();
        rx *= s;
        ry *= s;
    }

    let rx_sq = rx * rx;
    let ry_sq = ry * ry;
    let x1p_sq = x1p * x1p;
    let y1p_sq = y1p * y1p;
    let denom = rx_sq * y1p_sq + ry_sq * x1p_sq;
    let num = (rx_sq * ry_sq - denom).max(0.0);
    let sign = if large_arc == sweep {
        -1.0
    } else {
        1.0
    };
    let factor = (num / denom.max(1e-12)).sqrt() * sign;
    let cxp = factor * (rx * y1p) / ry;
    let cyp = factor * -(ry * x1p) / rx;
    let cx = cos_phi * cxp - sin_phi * cyp + ((p0[0] + p1[0]) as f64) / 2.0;
    let cy = sin_phi * cxp + cos_phi * cyp + ((p0[1] + p1[1]) as f64) / 2.0;

    let vector_angle = |ux: f64, uy: f64, vx: f64, vy: f64| -> f64 {
        let dot = ux * vx + uy * vy;
        let len = (ux.hypot(uy) * vx.hypot(vy)).max(1e-12);
        let angle = (dot / len).clamp(-1.0, 1.0).acos();
        if ux * vy - uy * vx < 0.0 {
            -angle
        } else {
            angle
        }
    };

    let ux = (x1p - cxp) / rx;
    let uy = (y1p - cyp) / ry;
    let vx = (-x1p - cxp) / rx;
    let vy = (-y1p - cyp) / ry;
    let theta1 = vector_angle(1.0, 0.0, ux, uy);
    let mut d_theta = vector_angle(ux, uy, vx, vy);
    if !sweep && d_theta > 0.0 {
        d_theta -= 2.0 * (PI as f64);
    }
    if sweep && d_theta < 0.0 {
        d_theta += 2.0 * (PI as f64);
    }

    let segments = (d_theta.abs() / (std::f64::consts::FRAC_PI_2)).ceil().max(1.0) as usize;
    let delta = d_theta / (segments as f64);
    let t = (4.0 / 3.0) * (delta / 4.0).tan();

    let mut a0 = theta1;
    for _ in 0..segments {
        let a1 = a0 + delta;
        let (sin0, cos0) = a0.sin_cos();
        let (sin1, cos1) = a1.sin_cos();
        let c1p = [rx * (cos0 - t * sin0), ry * (sin0 + t * cos0)];
        let c2p = [rx * (cos1 + t * sin1), ry * (sin1 - t * cos1)];
        let ep = [rx * cos1, ry * sin1];

        let map_pt = |pt: [f64; 2]| -> [f32; 2] {
            [(cos_phi * pt[0] - sin_phi * pt[1] + cx) as f32, (sin_phi * pt[0] + cos_phi * pt[1] + cy) as f32]
        };
        let c1 = map_pt(c1p);
        let c2 = map_pt(c2p);
        let end = map_pt(ep);
        out.push(SvgCommand::CubicTo {
            c1x: c1[0],
            c1y: c1[1],
            c2x: c2[0],
            c2y: c2[1],
            x: end[0],
            y: end[1],
        });
        a0 = a1;
    }
}

fn parse_f32(
    tokens: &[String],
    idx: &mut usize,
) -> Option<f32> {
    let raw = tokens.get(*idx)?;
    let value = raw.parse::<f32>().ok()?;
    *idx += 1;
    Some(value)
}

fn tokenize_svg_path(d: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    let flush = |cur: &mut String, out: &mut Vec<String>| {
        if !cur.is_empty() {
            out.push(std::mem::take(cur));
        }
    };
    for ch in d.chars() {
        if ch.is_ascii_alphabetic() && ch != 'e' && ch != 'E' {
            flush(&mut current, &mut out);
            out.push(ch.to_string());
        } else if ch == ',' || ch.is_whitespace() {
            flush(&mut current, &mut out);
        } else if ch == '-' && !current.is_empty() && !current.ends_with(['e', 'E']) {
            flush(&mut current, &mut out);
            current.push(ch);
        } else if ch == '.' && current.contains('.') {
            flush(&mut current, &mut out);
            current.push_str("0.");
        } else {
            current.push(ch);
        }
    }
    flush(&mut current, &mut out);
    out
}

#[cfg(windows)]
pub fn build_d2d_path(
    factory: &ID2D1Factory1,
    commands: &[SvgCommand],
    filled: bool,
) -> WindowsAppResult<ID2D1PathGeometry1> {
    unsafe {
        let geometry = factory.CreatePathGeometry()?;
        let sink = geometry.Open()?;
        sink.SetFillMode(D2D1_FILL_MODE_WINDING);
        let mut figure_open = false;
        let begin_kind = if filled {
            D2D1_FIGURE_BEGIN_FILLED
        } else {
            D2D1_FIGURE_BEGIN_HOLLOW
        };

        for cmd in commands {
            match cmd {
                SvgCommand::MoveTo {
                    x,
                    y,
                } => {
                    if figure_open {
                        sink.EndFigure(D2D1_FIGURE_END_OPEN);
                    }
                    sink.BeginFigure(
                        Vector2 {
                            X: *x,
                            Y: *y,
                        },
                        begin_kind,
                    );
                    figure_open = true;
                },
                SvgCommand::LineTo {
                    x,
                    y,
                } => {
                    if !figure_open {
                        sink.BeginFigure(
                            Vector2 {
                                X: 0.0,
                                Y: 0.0,
                            },
                            begin_kind,
                        );
                        figure_open = true;
                    }
                    sink.AddLine(Vector2 {
                        X: *x,
                        Y: *y,
                    });
                },
                SvgCommand::CubicTo {
                    c1x,
                    c1y,
                    c2x,
                    c2y,
                    x,
                    y,
                } => {
                    if !figure_open {
                        sink.BeginFigure(
                            Vector2 {
                                X: 0.0,
                                Y: 0.0,
                            },
                            begin_kind,
                        );
                        figure_open = true;
                    }
                    sink.AddBezier(&D2D1_BEZIER_SEGMENT {
                        point1: Vector2 {
                            X: *c1x,
                            Y: *c1y,
                        },
                        point2: Vector2 {
                            X: *c2x,
                            Y: *c2y,
                        },
                        point3: Vector2 {
                            X: *x,
                            Y: *y,
                        },
                    });
                },
                SvgCommand::Close => {
                    if figure_open {
                        sink.EndFigure(D2D1_FIGURE_END_CLOSED);
                        figure_open = false;
                    }
                },
            }
        }
        if figure_open {
            sink.EndFigure(D2D1_FIGURE_END_OPEN);
        }
        sink.Close()?;
        Ok(geometry)
    }
}

#[cfg(windows)]
pub fn cat_cmds_to_svg_commands(cmds: &[CatPathCmd]) -> Vec<SvgCommand> {
    let mut out = Vec::new();
    let mut current = [0.0_f32; 2];
    for cmd in cmds {
        match cmd {
            CatPathCmd::MoveTo {
                x,
                y,
            } => {
                out.push(SvgCommand::MoveTo {
                    x: *x,
                    y: *y,
                });
                current = [*x, *y];
            },
            CatPathCmd::LineTo {
                x,
                y,
            } => {
                out.push(SvgCommand::LineTo {
                    x: *x,
                    y: *y,
                });
                current = [*x, *y];
            },
            CatPathCmd::ArcTo {
                rx,
                ry,
                sweep_cw,
                x,
                y,
            } => {
                push_arc_as_cubics(&mut out, current, [*x, *y], *rx, *ry, 0.0, false, *sweep_cw);
                current = [*x, *y];
            },
            CatPathCmd::Close => {
                out.push(SvgCommand::Close);
            },
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use uzu_app_core::{CatAnimator, CatDrawOp, CatSettings, IconId, icon_spec};

    use crate::svg_path::{SvgCommand, parse_svg_path};

    #[test]
    fn parses_every_core_icon_vector_spec() {
        let icons = [
            IconId::Models,
            IconId::Chats,
            IconId::NewChat,
            IconId::Settings,
            IconId::Sidebar,
            IconId::CircleArrowDown,
            IconId::RotateCw,
            IconId::Info,
            IconId::Close,
            IconId::Ellipsis,
            IconId::CircleAlert,
            IconId::Zap,
            IconId::FileText,
            IconId::Pencil,
            IconId::Plus,
            IconId::Minus,
            IconId::Copy,
            IconId::Download,
            IconId::CircleCheck,
            IconId::Heart,
            IconId::ArrowUp,
            IconId::Eject,
            IconId::Play,
            IconId::Pause,
            IconId::StopSquare,
            IconId::Code,
        ];
        for id in icons {
            let spec = icon_spec(id);
            assert!(!spec.paths.is_empty());
            for path in spec.paths {
                let parsed = parse_svg_path(path.d);
                assert!(!parsed.commands.is_empty(), "empty parse for {:?}", id);
                assert!(matches!(parsed.commands.first(), Some(SvgCommand::MoveTo { .. })));
            }
        }
    }

    #[test]
    fn parses_cat_render_frame_svg_paths() {
        let mut animator = CatAnimator::new(CatSettings::default().for_size(120.0));
        animator.step(0.016);
        let frame = animator.render_frame(120.0);
        assert!(!frame.ops.is_empty());
        for op in frame.ops {
            if let CatDrawOp::Path {
                svg_path,
                ..
            } = op
            {
                let parsed = parse_svg_path(&svg_path);
                assert!(!parsed.commands.is_empty());
            }
        }
    }
}
