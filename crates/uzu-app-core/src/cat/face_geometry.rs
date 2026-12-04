use std::f32::consts::PI;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum CatDetail {
    Tiny,
    Medium,
    #[default]
    Full,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum CatLook {
    #[default]
    Eyes,
    Text,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CatSettings {
    pub detail: CatDetail,
    pub weight: f32,
    pub eye_size: f32,
    pub eye_aspect: f32,
    pub eye_radius: f32,
    pub gap: f32,
    pub spread: f32,
    pub bracket_height: f32,
    pub corner_radius: f32,
    pub round_ends: bool,
    pub ear_scale: f32,
    pub ear_rise: f32,
    pub ear_tip: f32,
    pub ear_inset: f32,
    pub ear_radius: f32,
    pub ear_base: bool,
    pub ear_arm: bool,
    pub ear_motion: bool,
    pub ear_solid: bool,
    pub unit: f32,
    pub gaze_range: f32,
    pub blink_rate: f32,
    pub speed: f32,
    pub ear_b_override: Option<f32>,
    pub arm_grow: f32,
}

impl Default for CatSettings {
    fn default() -> Self {
        // Matches `FAVOURITE` from `apps/mirai-gui/client/src/components/uzu-cat/settings.ts`.
        Self {
            detail: CatDetail::Full,
            weight: 5.0,
            eye_size: 38.0,
            eye_aspect: 0.54,
            eye_radius: 0.5,
            gap: 30.0,
            spread: 50.0,
            bracket_height: 64.0,
            corner_radius: 10.0,
            round_ends: true,
            ear_scale: 0.8,
            ear_rise: 1.0,
            ear_tip: 0.3,
            ear_inset: 11.0,
            ear_radius: 2.0,
            ear_base: false,
            ear_arm: true,
            ear_motion: true,
            ear_solid: false,
            unit: 1.0,
            gaze_range: 0.7,
            blink_rate: 1.0,
            speed: 1.0,
            ear_b_override: None,
            arm_grow: 0.0,
        }
    }
}

impl CatSettings {
    /// Adapts `FAVOURITE` settings to pixel size `px`, preserving minimum strokes and gaps.
    pub fn for_size(
        &self,
        px: f32,
    ) -> Self {
        let safe_px = px.max(1.0);
        let unit = 160.0 / safe_px;
        if safe_px >= 96.0 {
            let mut out = self.clone();
            out.detail = CatDetail::Full;
            out.unit = unit;
            return out;
        }
        let tiny = safe_px < 28.0;
        let weight = self.weight.max(
            if tiny {
                1.5
            } else {
                1.25
            } * unit,
        );
        let aspect = self.eye_aspect.max(0.1);
        let mut eye_size = self.eye_size;
        if self.gap > self.eye_size * aspect {
            eye_size = (unit * 3.0).max(eye_size.min(
                (self.gap
                    - if tiny {
                        1.4
                    } else {
                        1.2
                    } * unit)
                    / aspect,
            ));
        }
        let side_room = self.spread - weight / 2.0 - (self.gap / 2.0 + (eye_size * aspect) / 2.0);
        if side_room < unit {
            eye_size -= (2.0 * (unit - side_room)) / aspect;
        }
        let bracket_height = self.bracket_height.max(2.0 * (weight + eye_size / 2.0 + unit));
        let mut adapted = Self {
            detail: if tiny {
                CatDetail::Tiny
            } else {
                CatDetail::Medium
            },
            weight,
            eye_size,
            bracket_height,
            unit,
            ear_solid: self.ear_solid || tiny,
            ..self.clone()
        };
        let (_, rise) = ear_dimensions(&adapted);
        let over = 80.0 - bracket_height / 2.0 - rise * 0.58 - weight - 2.0;
        if over < 0.0 {
            adapted.bracket_height = (2.0 * (weight + eye_size / 2.0)).max(bracket_height + over * 1.2);
        }
        adapted
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CatZParticle {
    pub id: u64,
    pub age: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CatFace {
    pub gx: f32,
    pub gy: f32,
    pub blink_l: f32,
    pub blink_r: f32,
    pub squint: f32,
    pub happy: f32,
    pub size: f32,
    pub fill: f32,
    pub turn: f32,
    pub lift: f32,
    pub bracket_l: f32,
    pub bracket_r: f32,
    pub asym: f32,
    pub sleep: f32,
    pub jitter: f32,
    pub look: CatLook,
    pub text: f32,
    pub shake: f32,
    pub phone: f32,
    pub mac: f32,
    pub tilt: f32,
    pub bob: f32,
    pub glasses: f32,
    pub ear_h: f32,
    pub ear_l: f32,
    pub ear_r: f32,
    pub breath: f32,
    pub spin: f32,
    pub zs: Vec<CatZParticle>,
    pub state_label: String,
    pub t: f32,
}

impl Default for CatFace {
    fn default() -> Self {
        Self {
            gx: 0.0,
            gy: 0.0,
            blink_l: 0.0,
            blink_r: 0.0,
            squint: 0.0,
            happy: 0.0,
            size: 1.0,
            fill: -1.0,
            turn: 0.0,
            lift: 0.0,
            bracket_l: 0.0,
            bracket_r: 0.0,
            asym: 0.0,
            sleep: 0.0,
            jitter: 0.0,
            look: CatLook::Eyes,
            text: 0.0,
            shake: 0.0,
            phone: 0.0,
            mac: 0.0,
            tilt: 0.0,
            bob: 0.0,
            glasses: 0.0,
            ear_h: 1.0,
            ear_l: 0.0,
            ear_r: 0.0,
            breath: 0.0,
            spin: 0.0,
            zs: Vec::new(),
            state_label: "Idle".to_string(),
            t: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum CatPoseId {
    Default,
    Happy,
    Wink,
    Thinking,
    Sleepy,
    Goggles,
    Loading,
    Listening,
    LookLeft,
    LookRight,
}

impl CatPoseId {
    pub fn to_face(self) -> CatFace {
        let mut face = CatFace::default();
        match self {
            Self::Default => {},
            Self::Happy => face.happy = 1.0,
            Self::Wink => face.blink_r = 1.0,
            Self::Thinking => {
                face.gx = 0.35;
                face.gy = -0.65;
                face.squint = 0.3;
                face.asym = 1.0;
                face.turn = 0.3;
            },
            Self::Sleepy => face.sleep = 1.0,
            Self::Goggles => face.glasses = 1.0,
            Self::Loading => face.fill = 0.6,
            Self::Listening => {
                face.size = 1.08;
                face.ear_h = 1.15;
                face.ear_l = -6.0;
                face.ear_r = -6.0;
            },
            Self::LookLeft => {
                face.gx = -0.6;
                face.turn = -0.5;
            },
            Self::LookRight => {
                face.gx = 0.6;
                face.turn = 0.5;
            },
        }
        face
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum CatPaintTone {
    Ink,
    Paper,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase", rename_all_fields = "camelCase")]
pub enum CatPathCmd {
    MoveTo {
        x: f32,
        y: f32,
    },
    LineTo {
        x: f32,
        y: f32,
    },
    ArcTo {
        rx: f32,
        ry: f32,
        sweep_cw: bool,
        x: f32,
        y: f32,
    },
    Close,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CatLocalTransform {
    pub pivot_x: f32,
    pub pivot_y: f32,
    pub rotate_deg: f32,
    pub scale: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "camelCase", rename_all_fields = "camelCase")]
pub enum CatDrawOp {
    RoundedRect {
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        rx: f32,
        fill: Option<CatPaintTone>,
        stroke: Option<CatPaintTone>,
        stroke_width: f32,
        transform: Option<CatLocalTransform>,
    },
    Path {
        commands: Vec<CatPathCmd>,
        svg_path: String,
        fill: Option<CatPaintTone>,
        stroke: Option<CatPaintTone>,
        stroke_width: f32,
        round_joins_and_caps: bool,
        transform: Option<CatLocalTransform>,
        clip_rect: Option<[f32; 4]>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CatRenderFrame {
    pub view_box_size: f32,
    pub translate_x: f32,
    pub translate_y: f32,
    pub tilt_deg: f32,
    pub ops: Vec<CatDrawOp>,
}

fn lerp(
    a: f32,
    b: f32,
    t: f32,
) -> f32 {
    a + (b - a) * t
}

fn hash_unit(n: f32) -> f32 {
    let x = (n * 127.1 + 311.7).sin() * 43_758.545;
    x - x.floor()
}

fn r1(v: f32) -> f32 {
    (v * 10.0).round() / 10.0
}

pub fn ear_dimensions(s: &CatSettings) -> (f32, f32) {
    let k = s.ear_scale;
    let base = s.ear_b_override.unwrap_or_else(|| {
        k * match s.detail {
            CatDetail::Tiny => (s.weight * 2.2).max(s.bracket_height * 0.34),
            CatDetail::Medium => (s.weight * 3.0).max(s.bracket_height * 0.4),
            CatDetail::Full => (s.weight * 3.6).max(s.bracket_height * 0.42),
        }
    });
    (base, base * s.ear_rise)
}

fn commands_to_svg(cmds: &[CatPathCmd]) -> String {
    let mut out = String::new();
    for cmd in cmds {
        match cmd {
            CatPathCmd::MoveTo {
                x,
                y,
            } => {
                out.push_str(&format!("M{} {}", r1(*x), r1(*y)));
            },
            CatPathCmd::LineTo {
                x,
                y,
            } => {
                out.push_str(&format!(" L{} {}", r1(*x), r1(*y)));
            },
            CatPathCmd::ArcTo {
                rx,
                ry,
                sweep_cw,
                x,
                y,
            } => {
                let sweep = if *sweep_cw {
                    1
                } else {
                    0
                };
                out.push_str(&format!(" A{} {} 0 0 {sweep} {} {}", r1(*rx), r1(*ry), r1(*x), r1(*y)));
            },
            CatPathCmd::Close => out.push_str(" Z"),
        }
    }
    out
}

fn rounded_polyline_commands(
    pts: &[[f32; 2]],
    radius_for: impl Fn(usize) -> f32,
    closed: bool,
    round_at: impl Fn(usize) -> bool,
) -> Vec<CatPathCmd> {
    let n = pts.len();
    if n == 0 {
        return Vec::new();
    }
    let mut cmds = Vec::new();
    let mut started = false;

    for i in 0..n {
        let p = pts[i];
        let is_end = !closed && (i == 0 || i == n - 1);
        let a = pts[(i + n - 1) % n];
        let b = pts[(i + 1) % n];
        let la = (a[0] - p[0]).hypot(a[1] - p[1]);
        let lb = (b[0] - p[0]).hypot(b[1] - p[1]);
        let ri = radius_for(i);

        let push_pt = |cmds: &mut Vec<CatPathCmd>, started: &mut bool, x: f32, y: f32| {
            if !*started {
                cmds.push(CatPathCmd::MoveTo {
                    x,
                    y,
                });
                *started = true;
            } else {
                cmds.push(CatPathCmd::LineTo {
                    x,
                    y,
                });
            }
        };

        if is_end || !round_at(i) || ri <= 0.05 || la < 1e-6 || lb < 1e-6 {
            push_pt(&mut cmds, &mut started, p[0], p[1]);
            continue;
        }
        let da = [(a[0] - p[0]) / la, (a[1] - p[1]) / la];
        let db = [(b[0] - p[0]) / lb, (b[1] - p[1]) / lb];
        let angle = (da[0] * db[0] + da[1] * db[1]).clamp(-1.0, 1.0).acos();
        if angle > PI - 0.01 {
            push_pt(&mut cmds, &mut started, p[0], p[1]);
            continue;
        }
        let half = (angle / 2.0).tan();
        let max_a = if closed || i > 1 {
            la / 2.0
        } else {
            la
        };
        let max_b = if closed || i + 1 < n - 1 {
            lb / 2.0
        } else {
            lb
        };
        let tan = (ri / half).min(max_a).min(max_b);
        let rr = tan * half;
        let p1 = [p[0] + da[0] * tan, p[1] + da[1] * tan];
        let p2 = [p[0] + db[0] * tan, p[1] + db[1] * tan];
        let sweep_cw = (p[0] - a[0]) * (b[1] - p[1]) - (p[1] - a[1]) * (b[0] - p[0]) > 0.0;

        push_pt(&mut cmds, &mut started, p1[0], p1[1]);
        cmds.push(CatPathCmd::ArcTo {
            rx: rr,
            ry: rr,
            sweep_cw,
            x: p2[0],
            y: p2[1],
        });
    }
    if closed {
        cmds.push(CatPathCmd::Close);
    }
    cmds
}

struct DeviceResult {
    settings: CatSettings,
    mac: f32,
    arm: Option<f32>,
    dev_y: f32,
}

fn with_device(
    s: &CatSettings,
    f: &CatFace,
) -> DeviceResult {
    let closing = (f.phone + f.mac).min(1.0);
    if closing < 0.001 {
        return DeviceResult {
            settings: s.clone(),
            mac: 0.0,
            arm: None,
            dev_y: 0.0,
        };
    }
    let ease = |x: f32| x * x * (3.0 - 2.0 * x);
    let shape = ease(closing);
    let phone_w = (f.phone / closing) * shape;
    let mac_w = (f.mac / closing) * shape;
    let spread = s.spread + (30.0 - s.spread) * phone_w + (60.0 - s.spread) * mac_w;
    let bracket_height = s.bracket_height + (100.0 - s.bracket_height) * phone_w + (70.0 - s.bracket_height) * mac_w;
    let scale = 1.0 - (1.0 - 0.6) * phone_w - (1.0 - 0.85) * mac_w;
    let (ear_b, _) = ear_dimensions(s);
    let span = s.ear_inset + ear_b;
    let room = |half: f32| ((half - (s.weight * 1.2).max(4.0)) / span.max(1.0)).min(1.0);
    let fit = 1.0 - (1.0 - room(30.0)) * phone_w - (1.0 - room(60.0)) * mac_w;
    let out = CatSettings {
        spread,
        bracket_height,
        eye_size: s.eye_size * scale,
        gap: s.gap * scale,
        ear_b_override: Some(ear_b * fit),
        ear_inset: s.ear_inset * fit,
        arm_grow: shape,
        ..s.clone()
    };
    let arm = lerp((s.weight * 1.6).max(bracket_height * 0.2), spread, shape);
    DeviceResult {
        settings: out,
        mac: mac_w,
        arm: Some(arm),
        dev_y: -5.0 * mac_w,
    }
}

pub fn build_render_frame(
    f: &CatFace,
    base: &CatSettings,
) -> CatRenderFrame {
    let device = with_device(base, f);
    let s = &device.settings;
    let spread = s.spread;
    let aspect = s.eye_aspect.max(0.1);
    let rest_w = s.eye_size * aspect;
    let small = matches!(s.detail, CatDetail::Medium | CatDetail::Tiny);
    let tiny = s.detail == CatDetail::Tiny;
    let line = s.weight;
    let (_, ear_rise) = ear_dimensions(s);
    let shift = ear_rise * 0.42;

    let grow = 1.0 - (1.0 - f.glasses).powi(3);
    let unit = s.unit;
    let clear = 2.5_f32.max(unit * 1.1);
    let e_size = s.eye_size * f.size * (1.0 + 0.1 * grow);

    let inner_half = spread - line / 2.0 - clear - line * 0.5;
    let bridge_min = (line * 1.2).max(4.0).max(unit * 1.5);
    let lens_w = (e_size * aspect).max((e_size * 0.72).min(inner_half - bridge_min / 2.0));
    let lens_c = ((s.gap / 2.0).max(bridge_min / 2.0 + lens_w / 2.0)).min(inner_half - lens_w / 2.0);
    let w_eye = lerp(e_size * aspect, lens_w, grow);
    let open_x = w_eye - 2.0 * line - 2.0 * clear;
    let open_y = e_size - 2.0 * line - 2.0 * clear;
    let pupil_h = (open_y * 0.74).min((open_x * 0.88) / aspect).max(0.0);
    let pupil_w = pupil_h * aspect;
    let show_pupil = pupil_w > unit * 0.8;
    let pupil_x = ((open_x - pupil_w) / 2.0).max(0.0);
    let pupil_y = ((open_y - pupil_h) / 2.0).max(0.0);

    let ox = (spread - s.weight - rest_w / 2.0 - s.gap / 2.0 - 3.0).max(1.5) * (1.0 - grow);
    let oy = (s.bracket_height / 2.0 - s.weight - s.eye_size / 2.0 - 3.0).max(1.5) * (1.0 - grow);
    let eye_c = lerp(s.gap / 2.0, lens_c, grow);
    let min_h = (s.weight * 0.55).max(2.0);

    let h_bracket = s.bracket_height * (1.0 + 0.012 * f.breath);
    let bk = if tiny {
        1.8
    } else if small {
        1.4
    } else {
        1.0
    };
    let xl = 80.0 - spread - f.bracket_l * bk;
    let xr = 80.0 + spread + f.bracket_r * bk;

    let mut ops = Vec::new();
    for (side, bx) in [(-1.0_f32, xl), (1.0_f32, xr)] {
        emit_cat_bracket(side, bx, h_bracket, f, s, device.arm, &mut ops);
    }

    if device.mac > 0.6 {
        let mac_t = (device.mac - 0.6) / 0.4;
        let soft = if s.round_ends || s.eye_radius >= 0.25 || s.corner_radius >= 6.0 {
            1.0
        } else {
            0.0
        };
        ops.push(CatDrawOp::RoundedRect {
            x: 80.0 - spread - 11.0 * mac_t,
            y: 80.0 + s.bracket_height / 2.0 + 2.5,
            w: 2.0 * spread + 22.0 * mac_t,
            h: line * 1.1,
            rx: line * 0.55 * soft,
            fill: Some(CatPaintTone::Ink),
            stroke: None,
            stroke_width: 0.0,
            transform: None,
        });
    }

    struct EyeBox {
        side: f32,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        cx: f32,
        cy: f32,
        closed: f32,
    }

    let eyes: Vec<EyeBox> = [-1.0_f32, 1.0_f32]
        .into_iter()
        .map(|side| {
            let b = if side < 0.0 {
                f.blink_l
            } else {
                f.blink_r
            };
            let closed = b.max(f.sleep);
            let squint = f.squint
                + if side > 0.0 {
                    0.18 * f.asym
                } else {
                    0.0
                };
            let w = w_eye * (1.0 + 0.1 * f.turn * side) * (1.0 + 0.05 * f.happy) * (1.0 + 0.03 * b);
            let cx = 80.0 + side * eye_c + f.gx * ox + f.jitter;
            let cy = 80.0 + f.gy * oy + f.lift - e_size * 0.05 * f.happy;
            let h = e_size;
            let mut top = cy - h / 2.0 + h * (0.8 * closed + 0.2 * squint);
            let mut bottom = cy + h / 2.0 - h * (0.12 * closed + 0.15 * squint);
            if bottom - top < min_h {
                let mid = (top + bottom) / 2.0;
                top = mid - min_h / 2.0;
                bottom = mid + min_h / 2.0;
            }
            EyeBox {
                side,
                x: cx - w / 2.0,
                y: top,
                w,
                h: bottom - top,
                cx,
                cy,
                closed,
            }
        })
        .collect();

    let rx_for = |w: f32, h: f32| w.min(h) * s.eye_radius;
    let outline_rx_for = |w: f32, h: f32| (w.min(h) * s.eye_radius - line / 2.0).max(0.0);
    let soft = if s.round_ends || s.eye_radius >= 0.25 || s.corner_radius >= 6.0 {
        1.0
    } else {
        0.0
    };

    if f.look != CatLook::Eyes && eyes[0].closed < 0.6 {
        let e = &eyes[0];
        let pad = line / 2.0 + 4.0_f32.max(line).max(unit * 1.2);
        emit_text_block(
            80.0 - spread + pad,
            80.0 + spread - pad,
            e.cy,
            e_size,
            f.text,
            small,
            soft,
            [80.0 - spread, e.y, 2.0 * spread, e.h],
            &mut ops,
        );
    } else if f.glasses > 0.02 {
        for e in &eyes {
            ops.push(CatDrawOp::RoundedRect {
                x: e.x + line / 2.0,
                y: e.y + line / 2.0,
                w: (e.w - line).max(0.0),
                h: (e.h - line).max(0.0),
                rx: outline_rx_for(e.w, e.h),
                fill: Some(CatPaintTone::Paper),
                stroke: Some(CatPaintTone::Ink),
                stroke_width: line,
                transform: None,
            });
            let pw = lerp(
                e.w,
                if show_pupil {
                    pupil_w
                } else {
                    0.0
                },
                grow,
            );
            let ph = lerp(
                e.h,
                if show_pupil {
                    pupil_h
                } else {
                    0.0
                },
                grow,
            );
            if pw >= 0.3 && ph >= 0.3 {
                let pcx = e.cx + f.gx * pupil_x * grow;
                let pcy = e.cy + f.gy * pupil_y * grow;
                ops.push(CatDrawOp::RoundedRect {
                    x: pcx - pw / 2.0,
                    y: pcy - ph / 2.0,
                    w: pw,
                    h: ph,
                    rx: rx_for(pw, ph),
                    fill: Some(CatPaintTone::Ink),
                    stroke: None,
                    stroke_width: 0.0,
                    transform: None,
                });
            }
        }
    } else if f.fill >= 0.0 {
        let clamped_fill = f.fill.clamp(0.0, 1.0);
        for e in &eyes {
            ops.push(CatDrawOp::RoundedRect {
                x: e.x + line / 2.0,
                y: e.y + line / 2.0,
                w: (e.w - line).max(0.0),
                h: (e.h - line).max(0.0),
                rx: outline_rx_for(e.w, e.h),
                fill: Some(CatPaintTone::Paper),
                stroke: Some(CatPaintTone::Ink),
                stroke_width: line,
                transform: None,
            });
            let fill_h = e.h * clamped_fill;
            if fill_h > 0.2 {
                ops.push(CatDrawOp::RoundedRect {
                    x: e.x + line / 2.0,
                    y: e.y + e.h - fill_h,
                    w: (e.w - line).max(0.0),
                    h: fill_h,
                    rx: outline_rx_for(e.w, fill_h),
                    fill: Some(CatPaintTone::Ink),
                    stroke: None,
                    stroke_width: 0.0,
                    transform: None,
                });
            }
        }
    } else if f.happy > 0.001 {
        let chevron = f.happy;
        for e in &eyes {
            let a_h = e_size * 0.5;
            let thick = (line * 1.6).max(e_size * 0.17).max(min_h * 1.3);
            let cos_a = a_h.atan2(e.w / 2.0).cos();
            let r_rect = ((e.w.min(e.h) * s.eye_radius).min(e.w.min(e.h) / 2.0)).max(0.0);
            let k = if s.eye_radius > 0.0 {
                lerp(2.0 * r_rect, thick.min(2.0 * r_rect + thick * 0.5), chevron)
            } else {
                0.0
            };
            let t = ((thick - k) / cos_a.max(0.1)).max(0.0);
            let arms_y = e.cy - a_h / 2.0;
            let apex_y = e.cy + a_h / 2.0;
            let x0 = e.x + k / 2.0;
            let x1 = e.x + e.w - k / 2.0;
            let y0 = e.y + k / 2.0;
            let y1 = e.y + e.h - k / 2.0;
            let from = [[x0, y0], [e.cx, y0], [x1, y0], [x1, y1], [e.cx, y1], [x0, y1]];
            let to = [
                [x0, arms_y - t / 2.0],
                [e.cx, apex_y - t / 2.0],
                [x1, arms_y - t / 2.0],
                [x1, arms_y + t / 2.0],
                [e.cx, apex_y + t / 2.0],
                [x0, arms_y + t / 2.0],
            ];
            let mut cmds = Vec::with_capacity(7);
            for (idx, (fp, tp)) in from.iter().zip(to.iter()).enumerate() {
                let x = lerp(fp[0], tp[0], chevron);
                let y = lerp(fp[1], tp[1], chevron);
                if idx == 0 {
                    cmds.push(CatPathCmd::MoveTo {
                        x,
                        y,
                    });
                } else {
                    cmds.push(CatPathCmd::LineTo {
                        x,
                        y,
                    });
                }
            }
            cmds.push(CatPathCmd::Close);
            let svg_path = commands_to_svg(&cmds);
            ops.push(CatDrawOp::Path {
                commands: cmds,
                svg_path,
                fill: Some(CatPaintTone::Ink),
                stroke: (k > 0.05).then_some(CatPaintTone::Ink),
                stroke_width: if k > 0.05 {
                    k
                } else {
                    0.0
                },
                round_joins_and_caps: k > 0.05,
                transform: None,
                clip_rect: None,
            });
        }
    } else {
        for e in &eyes {
            let transform = if (f.spin % 180.0).abs() >= 0.05 {
                let angle_rad = (f.spin * e.side * PI) / 180.0;
                let turned = e.w * angle_rad.cos().abs() + e.h * angle_rad.sin().abs();
                let room = s.gap - 3.0_f32.max(line).max(unit * 1.2);
                let scale = if turned > room {
                    (room / turned.max(1e-4)).max(0.2)
                } else {
                    1.0
                };
                Some(CatLocalTransform {
                    pivot_x: e.cx,
                    pivot_y: e.cy,
                    rotate_deg: f.spin * e.side,
                    scale,
                })
            } else {
                None
            };
            ops.push(CatDrawOp::RoundedRect {
                x: e.x,
                y: e.y,
                w: e.w,
                h: e.h,
                rx: rx_for(e.w, e.h),
                fill: Some(CatPaintTone::Ink),
                stroke: None,
                stroke_width: 0.0,
                transform,
            });
        }
    }

    if f.glasses > 0.5 {
        let k = ((f.glasses - 0.5) / 0.45).min(1.0);
        let l = &eyes[0];
        let r = &eyes[1];
        let y = (l.cy + r.cy) / 2.0 - line / 2.0;
        let spine_l = 80.0 - spread - f.bracket_l * bk + line / 2.0;
        let spine_r = 80.0 + spread + f.bracket_r * bk - line / 2.0;
        let gap_in = r.x - (l.x + l.w);
        let out_l = l.x - spine_l;
        let out_r = spine_r - (r.x + r.w);
        if gap_in > 0.2 {
            ops.push(CatDrawOp::RoundedRect {
                x: (l.x + l.w + r.x) / 2.0 - (gap_in * k) / 2.0 - 0.3,
                y,
                w: gap_in * k + 0.6,
                h: line,
                rx: 0.0,
                fill: Some(CatPaintTone::Ink),
                stroke: None,
                stroke_width: 0.0,
                transform: None,
            });
        }
        if out_l > 0.2 {
            ops.push(CatDrawOp::RoundedRect {
                x: l.x - out_l * k - 0.3,
                y,
                w: out_l * k + 0.6,
                h: line,
                rx: 0.0,
                fill: Some(CatPaintTone::Ink),
                stroke: None,
                stroke_width: 0.0,
                transform: None,
            });
        }
        if out_r > 0.2 {
            ops.push(CatDrawOp::RoundedRect {
                x: r.x + r.w - 0.3,
                y,
                w: out_r * k + 0.6,
                h: line,
                rx: 0.0,
                fill: Some(CatPaintTone::Ink),
                stroke: None,
                stroke_width: 0.0,
                transform: None,
            });
        }
    }

    let (ear_b, ear_r_dim) = ear_dimensions(s);
    let zx = 80.0 + spread - s.ear_inset - s.ear_tip * ear_b + line;
    let zy = 80.0 - s.bracket_height / 2.0 - (ear_r_dim + line);
    let z_scale = if tiny {
        2.6
    } else if small {
        1.7
    } else {
        1.0
    };
    for z in &f.zs {
        let u = z.age / 3.0;
        let size = (4.2 * z_scale * (u * 6.0).min(1.0) * ((1.0 - u) * 4.0).min(1.0)).max(0.0) * (0.8 + 0.5 * u);
        if size < 0.4 {
            continue;
        }
        let x = zx + 8.0 * u + (z.age * 2.0).sin() * 2.0;
        let y = zy - 30.0 * u;
        ops.push(CatDrawOp::RoundedRect {
            x: x - size / 2.0,
            y: y - size / 2.0,
            w: size,
            h: size,
            rx: size * s.eye_radius.min(0.5),
            fill: Some(CatPaintTone::Ink),
            stroke: None,
            stroke_width: 0.0,
            transform: None,
        });
    }

    let shake = f.shake
        * if tiny {
            6.0
        } else if small {
            3.0
        } else {
            1.0
        };
    let bob = f.bob
        * if tiny {
            3.0
        } else if small {
            2.0
        } else {
            1.0
        };

    CatRenderFrame {
        view_box_size: 160.0,
        translate_x: shake,
        translate_y: shift + device.dev_y + bob,
        tilt_deg: f.tilt,
        ops,
    }
}

fn emit_cat_bracket(
    side: f32,
    x: f32,
    h: f32,
    f: &CatFace,
    s: &CatSettings,
    arm_len: Option<f32>,
    ops: &mut Vec<CatDrawOp>,
) {
    let w = s.weight;
    let top_c = 80.0 - h / 2.0 + w / 2.0;
    let bot_c = 80.0 + h / 2.0 - w / 2.0;
    let arm = arm_len.unwrap_or_else(|| (w * 1.6).max(h * 0.2));
    let (ear_b_raw, rise) = ear_dimensions(s);
    let reach = if arm_len.is_some() {
        (80.0 - x).abs()
    } else {
        f32::INFINITY
    };
    let inset = s.ear_inset.min(reach);
    let b = ear_b_raw.min(reach - inset);
    let inward = -side;
    let foot = x + inward * inset;
    let inner = foot + inward * b;
    let lean = if s.ear_motion {
        let deg = if side < 0.0 {
            f.ear_l
        } else {
            f.ear_r
        };
        deg * PI / 180.0
    } else {
        0.0
    };
    let u0 = s.ear_tip * b;
    let h0 = rise
        * if s.ear_motion {
            f.ear_h
        } else {
            1.0
        };
    let u = u0 * lean.cos() - h0 * lean.sin();
    let v = u0 * lean.sin() + h0 * lean.cos();
    let tip = [foot + inward * u, top_c - v];

    let solid = s.ear_solid || s.detail == CatDetail::Tiny;
    let base_on = solid || s.ear_base;
    let after_off = if !s.ear_arm {
        let finite_reach = if reach.is_finite() {
            reach
        } else {
            0.0
        };
        s.arm_grow * (finite_reach - b - inset).max(0.0)
    } else {
        0.0
    };
    let has_arm = s.ear_arm || after_off > 0.05;
    let top_arm_end = if s.ear_arm {
        x + inward * reach.min(b + inset + (w * 1.2).max(arm - b - inset))
    } else {
        inner + inward * after_off
    };

    if solid {
        let ear_cmds =
            rounded_polyline_commands(&[[foot, top_c], tip, [inner, top_c]], |_| s.ear_radius, true, |i| i == 1);
        let svg_path = commands_to_svg(&ear_cmds);
        ops.push(CatDrawOp::Path {
            commands: ear_cmds,
            svg_path,
            fill: Some(CatPaintTone::Ink),
            stroke: None,
            stroke_width: 0.0,
            round_joins_and_caps: false,
            transform: None,
            clip_rect: None,
        });
    }

    let mut pts = vec![[x + inward * arm, bot_c], [x, bot_c], [x, top_c]];
    if inset > 0.05 {
        pts.push([foot, top_c]);
    }
    pts.push(tip);
    pts.push([inner, top_c]);
    if has_arm {
        pts.push([top_arm_end, top_c]);
    } else if base_on {
        pts.push([foot, top_c]);
    }
    let ear_start = if inset > 0.05 {
        3
    } else {
        2
    };
    let mut cmds = rounded_polyline_commands(
        &pts,
        |i| {
            if i >= ear_start {
                s.ear_radius
            } else {
                s.corner_radius
            }
        },
        false,
        |_| true,
    );
    if base_on && has_arm {
        let corner_at = if inset > 0.05 {
            s.corner_radius.min(inset / 2.0)
        } else {
            0.0
        };
        let base_from = x + inward * corner_at;
        cmds.push(CatPathCmd::MoveTo {
            x: base_from,
            y: top_c,
        });
        cmds.push(CatPathCmd::LineTo {
            x: top_arm_end,
            y: top_c,
        });
    }
    let svg_path = commands_to_svg(&cmds);
    ops.push(CatDrawOp::Path {
        commands: cmds,
        svg_path,
        fill: None,
        stroke: Some(CatPaintTone::Ink),
        stroke_width: w,
        round_joins_and_caps: s.round_ends,
        transform: None,
        clip_rect: None,
    });
}

fn line_tokens(
    j: usize,
    w: f32,
    gap: f32,
    small: bool,
) -> Vec<f32> {
    let short = j % 3 == 2;
    let jf = j as f32;
    let n = if small {
        if short {
            1
        } else if hash_unit(jf) > 0.5 {
            3
        } else {
            2
        }
    } else if short {
        if hash_unit(jf) > 0.5 {
            3
        } else {
            2
        }
    } else {
        3 + (hash_unit(jf) * 3.0).floor() as usize
    };
    let raw: Vec<f32> = (0..n).map(|k| 0.55 + hash_unit(jf * 7.0 + k as f32 + 1.0)).collect();
    let sum: f32 = raw.iter().sum();
    let room = w * if short {
        0.5
    } else {
        1.0
    } - gap * (n.saturating_sub(1) as f32);
    raw.into_iter().map(|r| (r / sum.max(1e-4)) * room).collect()
}

fn emit_text_block(
    x0: f32,
    x1: f32,
    cy: f32,
    e: f32,
    written: f32,
    small: bool,
    round: f32,
    clip: [f32; 4],
    ops: &mut Vec<CatDrawOp>,
) {
    let rows = if small {
        2
    } else {
        3
    };
    let w = (x1 - x0).max(1.0);
    let gap = 2.0_f32.max(
        e * if small {
            0.12
        } else {
            0.08
        },
    );
    let th = e * if small {
        0.3
    } else {
        0.17
    };
    let pitch = if small {
        e - th
    } else {
        e * 0.33
    };

    let mut left = written.floor().max(0.0) as usize;
    let mut line_idx = 0usize;
    loop {
        let count = line_tokens(line_idx, w, gap, small).len();
        if left < count {
            break;
        }
        left -= count;
        line_idx += 1;
    }
    let first = line_idx.saturating_sub(rows - 1);
    let clip_top = clip[1];
    let clip_bot = clip[1] + clip[3];

    for l in first..=line_idx {
        let widths = line_tokens(l, w, gap, small);
        let shown = if l < line_idx {
            widths.len()
        } else {
            left
        };
        let y = cy - e / 2.0
            + if small {
                0.0
            } else {
                e * 0.085
            }
            + ((l - first) as f32) * pitch;
        if y + th <= clip_top || y >= clip_bot {
            continue;
        }
        let clamped_y = y.max(clip_top);
        let clamped_h = (y + th).min(clip_bot) - clamped_y;
        let mut x = x0;
        for width in widths.iter().take(shown) {
            ops.push(CatDrawOp::RoundedRect {
                x,
                y: clamped_y,
                w: *width,
                h: clamped_h,
                rx: (th / 2.0) * round,
                fill: Some(CatPaintTone::Ink),
                stroke: None,
                stroke_width: 0.0,
                transform: None,
            });
            x += *width + gap;
        }
        if l == line_idx {
            ops.push(CatDrawOp::RoundedRect {
                x,
                y: clamped_y,
                w: th * 0.9,
                h: clamped_h,
                rx: (th / 2.0) * round,
                fill: Some(CatPaintTone::Ink),
                stroke: None,
                stroke_width: 0.0,
                transform: None,
            });
        }
    }
}
