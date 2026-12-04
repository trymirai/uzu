use std::f32::consts::PI;

use serde::{Deserialize, Serialize};

use crate::cat::face_geometry::{CatFace, CatLook, CatRenderFrame, CatSettings, CatZParticle, build_render_frame};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum CatStateId {
    #[default]
    Idle,
    Resting,
    Waking,
    Loading,
    Warming,
    Reading,
    Thinking,
    Drafting,
    Writing,
    Tool,
    Memory,
    Freeing,
    Done,
    Local,
    Follow,
    Ready,
    Welcome,
    Watch,
    Grumpy,
    Story,
}

impl CatStateId {
    pub fn label(self) -> &'static str {
        match self {
            Self::Resting => "Resting",
            Self::Waking => "Waking up",
            Self::Loading => "Loading model",
            Self::Warming => "Warming up",
            Self::Reading => "Reading prompt",
            Self::Thinking => "Thinking",
            Self::Drafting => "Drafting tokens",
            Self::Writing => "Writing answer",
            Self::Tool => "Calling a tool",
            Self::Memory => "Memory tight",
            Self::Freeing => "Freeing memory",
            Self::Done => "Done",
            Self::Local => "Stays on device",
            Self::Idle | Self::Story => "Idle",
            Self::Follow => "Watching you",
            Self::Ready => "Ready for you",
            Self::Welcome => "Introducing uzu by mirai labs",
            Self::Watch => "Watching you type",
            Self::Grumpy => "Not pleased",
        }
    }
}

const STORY: [(CatStateId, f32); 15] = [
    (CatStateId::Resting, 3.2),
    (CatStateId::Waking, 3.4),
    (CatStateId::Loading, 3.6),
    (CatStateId::Warming, 2.2),
    (CatStateId::Reading, 3.8),
    (CatStateId::Thinking, 2.8),
    (CatStateId::Drafting, 2.6),
    (CatStateId::Writing, 3.6),
    (CatStateId::Tool, 2.4),
    (CatStateId::Memory, 2.2),
    (CatStateId::Freeing, 2.2),
    (CatStateId::Writing, 2.4),
    (CatStateId::Done, 2.6),
    (CatStateId::Local, 7.6),
    (CatStateId::Resting, 3.6),
];

const LID_CLOSED_AT: f32 = 0.1;

#[derive(Debug, Clone)]
pub struct CatAnimator {
    settings: CatSettings,
    state: CatStateId,
    sim: CatFace,
    pointer_x: f32,
    pointer_y: f32,
    pointer_age: f32,
    look_at: Option<[f32; 2]>,
    progress: Option<f32>,
    target: [f32; 2],
    next_saccade: f32,
    next_blink: f32,
    blink_at: f32,
    pair_at: f32,
    next_z: f32,
    z_seq: u64,
    next_token: f32,
    look_switch_at: f32,
    next_look: CatLook,
    flick_l: f32,
    flick_r: f32,
    next_flick: f32,
    tilt_l: f32,
    tilt_r: f32,
    last_resolved_state: Option<CatStateId>,
    entered_at: f32,
    fired_key: Option<String>,
    rng_state: u64,
}

impl CatAnimator {
    pub fn new(settings: CatSettings) -> Self {
        Self {
            settings,
            state: CatStateId::Ready,
            sim: CatFace::default(),
            pointer_x: 0.0,
            pointer_y: 0.0,
            pointer_age: 100.0,
            look_at: None,
            progress: None,
            target: [0.0, 0.0],
            next_saccade: 0.0,
            next_blink: 1.0,
            blink_at: -10.0,
            pair_at: -1.0,
            next_z: 0.0,
            z_seq: 0,
            next_token: 0.0,
            look_switch_at: -1.0,
            next_look: CatLook::Eyes,
            flick_l: -10.0,
            flick_r: -10.0,
            next_flick: 2.5,
            tilt_l: 0.0,
            tilt_r: 0.0,
            last_resolved_state: None,
            entered_at: 0.0,
            fired_key: None,
            rng_state: 0x9E37_79B9_7F4A_7C15,
        }
    }

    pub fn set_state(
        &mut self,
        state: CatStateId,
    ) {
        self.state = state;
    }

    pub fn state(&self) -> CatStateId {
        self.state
    }

    pub fn set_pointer(
        &mut self,
        norm_x: f32,
        norm_y: f32,
    ) {
        self.pointer_x = norm_x.clamp(-1.0, 1.0);
        self.pointer_y = norm_y.clamp(-1.0, 1.0);
        self.pointer_age = 0.0;
    }

    pub fn set_look_at(
        &mut self,
        look_at: Option<[f32; 2]>,
    ) {
        self.look_at = look_at;
    }

    pub fn set_progress(
        &mut self,
        progress: Option<f32>,
    ) {
        self.progress = progress;
    }

    pub fn face(&self) -> &CatFace {
        &self.sim
    }

    pub fn step(
        &mut self,
        dt_real: f32,
    ) -> &CatFace {
        let clamped_dt = dt_real.clamp(0.0, 0.064);
        self.pointer_age += clamped_dt;
        let dt = clamped_dt * self.settings.speed;
        self.sim.t += dt;
        let t = self.sim.t;

        let (id, local, duration) = resolve_state(self.state, t);
        if self.last_resolved_state != Some(id) {
            self.last_resolved_state = Some(id);
            self.entered_at = t;
            self.fired_key = None;
            self.next_saccade = t + 0.2;
            let want_look = if id == CatStateId::Writing {
                CatLook::Text
            } else {
                CatLook::Eyes
            };
            if want_look != self.next_look {
                self.next_look = want_look;
                self.blink_at = t;
                self.pair_at = -1.0;
                self.look_switch_at = t + LID_CLOSED_AT;
            } else if !matches!(id, CatStateId::Resting | CatStateId::Loading | CatStateId::Waking)
                && self.next_rand() < 0.3
            {
                self.trigger_blink(t + 0.08);
            }
            if id == CatStateId::Reading {
                self.sim.text = 0.0;
            }
            self.next_blink = self.next_blink.max(t + 1.5);
        }
        if self.look_switch_at > 0.0 && t >= self.look_switch_at {
            self.sim.look = self.next_look;
            self.look_switch_at = -1.0;
        }
        let since = t - self.entered_at;
        let loop_len = STORY.iter().find(|(sid, _)| *sid == id).map(|(_, d)| *d).unwrap_or(3.0);
        let p = if duration.is_finite() {
            local / duration
        } else {
            (since % loop_len) / loop_len
        };
        self.sim.state_label = id.label().to_string();

        let mut gx = 0.0_f32;
        let mut gy = 0.0_f32;
        let mut squint = 0.0_f32;
        let mut happy = 0.0_f32;
        let mut size = 1.0_f32;
        let mut fill = -1.0_f32;
        let mut bracket_l = 0.0_f32;
        let mut bracket_r = 0.0_f32;
        let mut asym = 0.0_f32;
        let mut sleep = 0.0_f32;
        let mut lift = 0.0_f32;
        let mut saccades = false;
        let mut saccade_gap = 2.0_f32;
        let mut blinks = true;
        let mut gaze_rate = 14.0_f32;
        let mut sleep_rate = 10.0_f32;
        let mut glasses = 0.0_f32;
        let mut shake = 0.0_f32;
        let mut spin = 0.0_f32;
        let mut phone = 0.0_f32;
        let mut mac = 0.0_f32;
        let mut tilt = 0.0_f32;
        let mut bob = 0.0_f32;
        let mut ear_h = 1.0_f32;
        let mut ear_tilt_l = 0.0_f32;
        let mut ear_tilt_r = 0.0_f32;
        let mut flicks = true;

        let full = 1.0 / self.settings.gaze_range.max(0.3);

        match id {
            CatStateId::Resting => {
                sleep = 1.0;
                blinks = false;
                gy = 0.35;
                ear_h = 0.84;
                ear_tilt_l = 9.0;
                ear_tilt_r = 9.0;
            },
            CatStateId::Waking => {
                sleep = if since < 0.7 {
                    1.0
                } else if since < 2.1 {
                    0.5
                } else {
                    0.0
                };
                sleep_rate = if since < 2.1 {
                    3.0
                } else {
                    5.0
                };
                gaze_rate = 4.0;
                gx = if since < 1.2 {
                    0.0
                } else if since < 2.4 {
                    -0.35
                } else {
                    0.3
                };
                gy = if since < 2.1 {
                    0.3
                } else {
                    0.0
                };
                if since > 1.95 && self.fire_once("awake") {
                    self.blink_at = t;
                }
                blinks = false;
                ear_h = if since < 2.1 {
                    0.86
                } else {
                    1.06
                };
                let et = if since < 2.1 {
                    8.0
                } else {
                    -3.0
                };
                ear_tilt_l = et;
                ear_tilt_r = et;
                if since > 2.15 && self.fire_once("ear-awake") {
                    self.flick_r = t;
                }
            },
            CatStateId::Loading => {
                fill =
                    self.progress.map(|v| v.clamp(0.0, 1.0)).unwrap_or_else(|| (ease_in(p) * 0.15 + p * 0.85).min(1.0));
                gy = 0.55;
                blinks = false;
                if p > 0.95 && self.fire_once("loaded") {
                    self.trigger_blink(t);
                }
            },
            CatStateId::Warming => {
                saccades = true;
                saccade_gap = 0.75;
                squint = 0.12;
            },
            CatStateId::Reading => {
                glasses = 1.0;
                let span = if duration.is_finite() {
                    duration
                } else {
                    3.8
                };
                let q = (since - 0.5).max(0.0) / (span - 0.9).max(1.0);
                let line = ((q * 2.0).floor() as i32) % 2;
                let pos = (q * 2.0) % 1.0;
                gx = if since < 0.5 {
                    0.0
                } else if pos > 0.9 {
                    -1.0
                } else {
                    -1.0 + (pos * 4.0).floor() * (2.0 / 3.0)
                };
                gy = if since < 0.5 {
                    0.0
                } else {
                    -0.45 + line as f32 * 0.9
                };
                gaze_rate = 18.0;
                blinks = false;
                ear_tilt_l = -4.0;
                ear_tilt_r = -4.0;
            },
            CatStateId::Thinking => {
                gx = (0.5 + 0.2 * (since * 0.75).sin()) * full * 0.9;
                gy = (-0.85 - 0.12 * (since * 1.1 + 1.0).sin()) * full * 0.9;
                gaze_rate = 3.5;
                squint = 0.3;
                asym = 1.0;
                blinks = since > 1.6;
                ear_tilt_r = 22.0;
                ear_tilt_l = -2.0;
            },
            CatStateId::Drafting => {
                gx = if ((since / 0.65).floor() as i32) % 2 == 0 {
                    -0.7
                } else {
                    0.7
                };
                gy = 0.1;
                squint = 0.1;
                ear_tilt_l = if gx < 0.0 {
                    -8.0
                } else {
                    6.0
                };
                ear_tilt_r = if gx > 0.0 {
                    -8.0
                } else {
                    6.0
                };
            },
            CatStateId::Writing => {
                if self.sim.look == CatLook::Text && t > self.next_token {
                    self.sim.text += 1.0;
                    self.next_token = t + 0.09 + self.next_rand() * 0.07;
                }
                blinks = false;
            },
            CatStateId::Tool => {
                let step = 0.55;
                let u = ((since % step) / 0.22).min(1.0);
                spin = 45.0 * ((since / step).floor() + (1.0 - (1.0 - u).powi(3)));
                size = 0.9;
                gaze_rate = 8.0;
                blinks = false;
                ear_h = 1.06;
                ear_tilt_l = -6.0;
                ear_tilt_r = -6.0;
            },
            CatStateId::Memory => {
                size = 1.06;
                bracket_l = -6.0;
                bracket_r = -6.0;
                blinks = false;
                let k = since % 1.15;
                let envelope = if k < 0.8 {
                    ((k / 0.8) * PI).sin()
                } else {
                    0.0
                };
                shake = 1.2 * envelope * (t * PI * 2.0 * 15.0).sin();
                ear_h = 0.6;
                ear_tilt_l = 38.0;
                ear_tilt_r = 38.0;
                flicks = false;
            },
            CatStateId::Freeing => {
                let k = since % 3.0;
                shake = if k < 0.4 {
                    1.2 * (1.0 - k / 0.4) * (t * PI * 2.0 * 15.0).sin()
                } else {
                    0.0
                };
                size = if k < 0.4 {
                    1.06
                } else {
                    1.0
                };
                sleep = if k > 0.45 && k < 0.95 {
                    1.0
                } else {
                    0.0
                };
                sleep_rate = 7.0;
                bracket_l = if k < 0.5 {
                    -6.0
                } else if k < 1.3 {
                    2.5
                } else {
                    0.0
                };
                bracket_r = bracket_l;
                blinks = false;
                ear_h = if k < 0.5 {
                    0.6
                } else if k < 1.3 {
                    1.1
                } else {
                    1.0
                };
                let et = if k < 0.5 {
                    38.0
                } else {
                    0.0
                };
                ear_tilt_l = et;
                ear_tilt_r = et;
            },
            CatStateId::Done => {
                happy = 1.0;
                lift = -2.0 * (since * 4.5).sin().abs() * (1.0 - since / 1.2).max(0.0);
                blinks = false;
                ear_h = 1.12;
                ear_tilt_l = -6.0;
                ear_tilt_r = -6.0;
            },
            CatStateId::Local => {
                let k = since % 7.6;
                phone = if k > 0.6 && k < 3.2 {
                    1.0
                } else {
                    0.0
                };
                mac = if (3.2..6.0).contains(&k) {
                    1.0
                } else {
                    0.0
                };
                gy = if phone > 0.0 {
                    0.15
                } else {
                    0.0
                };
                gx = if mac > 0.0 {
                    if k < 4.6 {
                        -0.35
                    } else {
                        0.35
                    }
                } else {
                    0.0
                };
                gaze_rate = 6.0;
                blinks = false;
                flicks = false;
                ear_tilt_l = -3.0;
                ear_tilt_r = if (4.6..6.0).contains(&k) {
                    -8.0
                } else {
                    -3.0
                };
            },
            CatStateId::Watch => {
                let target_pt = self.look_at.unwrap_or([0.0, 0.8]);
                gx = target_pt[0].clamp(-1.0, 1.0) * full;
                gy = target_pt[1].clamp(-1.0, 1.0) * full;
                gaze_rate = 12.0;
                squint = 0.06;
            },
            CatStateId::Grumpy => {
                squint = 0.5;
                blinks = false;
                gaze_rate = 12.0;
                shake = if since < 0.55 {
                    3.2 * (since * PI * 2.0 * 3.6).sin() * (1.0 - since / 0.55)
                } else {
                    0.0
                };
                if since > 0.6 {
                    let target_pt = self.look_at.unwrap_or([0.6, 0.6]);
                    gx = target_pt[0].clamp(-1.0, 1.0) * full;
                    gy = target_pt[1].clamp(-1.0, 1.0) * full;
                }
                ear_h = 0.72;
                ear_tilt_l = 30.0;
                ear_tilt_r = 30.0;
                flicks = false;
            },
            CatStateId::Follow => {
                if self.pointer_age < 2.5 {
                    gx = self.pointer_x;
                    gy = self.pointer_y;
                } else {
                    saccades = true;
                }
            },
            CatStateId::Ready => {
                let k = since % 8.0;
                gaze_rate = 7.0;
                blinks = false;
                if k < 1.3 {
                    gx = 0.0;
                    gy = 0.0;
                } else if k < 2.4 {
                    gx = -0.15 * full;
                    gy = full;
                    squint = 0.3;
                    lift = 2.5;
                } else if k < 3.2 {
                    gx = 0.0;
                    gy = 0.0;
                } else if k < 4.5 {
                    happy = 1.0;
                    let hop = (((k - 3.3) / 0.9) * PI * 2.0).sin().max(0.0);
                    lift = if k < 4.2 {
                        -3.2 * hop
                    } else {
                        0.0
                    };
                    bracket_l = 3.0;
                    bracket_r = 3.0;
                } else if k < 6.0 {
                    lift = ((k - 4.5) * PI * 1.2).sin() * 0.9;
                } else if k < 7.2 {
                    gx = 0.9 * full;
                    gy = -0.3 * full;
                }
                if (2.5..4.6).contains(&k) {
                    ear_h = 1.12;
                    ear_tilt_l = -5.0;
                    ear_tilt_r = -5.0;
                }
                if self.pointer_age < 2.0 {
                    gx = self.pointer_x;
                    gy = self.pointer_y;
                    gaze_rate = 16.0;
                }
            },
            CatStateId::Welcome => {
                let k = since % 7.2;
                let bump = |from: f32, len: f32| {
                    if k >= from && k < from + len {
                        (((k - from) / len) * PI).sin()
                    } else {
                        0.0
                    }
                };
                gaze_rate = 7.0;
                blinks = false;
                flicks = false;
                if k < 0.6 {
                    size = 1.12;
                    bob = -2.5 * bump(0.0, 0.6);
                } else if k < 1.5 {
                    happy = 1.0;
                    bob = -3.2 * bump(0.75, 0.4);
                } else if k < 3.3 {
                    let left = bump(1.5, 0.9);
                    let right = bump(2.4, 0.9);
                    happy = 1.0;
                    shake = -7.0 * left + 7.0 * right;
                    tilt = -11.0 * left + 11.0 * right;
                } else if k < 4.9 {
                    sleep = if k > 3.35 && k < 4.7 {
                        1.0
                    } else {
                        0.0
                    };
                    sleep_rate = 3.5;
                    bob = 0.45 * (t * PI * 2.0 * 22.0).sin() * bump(3.3, 1.6);
                } else if k < 6.2 {
                    tilt = 10.0;
                    gx = 0.25;
                    gy = -0.15;
                }
                ear_h = if k < 1.5 {
                    1.18
                } else if (3.3..4.9).contains(&k) {
                    0.92
                } else {
                    1.0
                };
                ear_tilt_l = if k < 1.5 {
                    -7.0
                } else if k < 3.3 {
                    26.0 * bump(1.5, 0.9)
                } else if k < 4.9 {
                    9.0
                } else {
                    0.0
                };
                ear_tilt_r = if k < 1.5 {
                    -7.0
                } else if k < 3.3 {
                    26.0 * bump(2.4, 0.9)
                } else if k < 4.9 {
                    9.0
                } else if k < 6.2 {
                    -10.0
                } else {
                    0.0
                };
                if self.pointer_age < 2.0 {
                    gx = self.pointer_x;
                    gy = self.pointer_y;
                    gaze_rate = 16.0;
                }
            },
            CatStateId::Idle | CatStateId::Story => {
                saccades = true;
                saccade_gap = 2.0;
            },
        }

        if flicks && t > self.next_flick {
            if self.next_rand() < 0.5 {
                self.flick_l = t;
            } else {
                self.flick_r = t;
            }
            if self.next_rand() < 0.2 {
                if (self.flick_l - t).abs() < 1e-4 {
                    self.flick_r = t + 0.18;
                } else {
                    self.flick_l = t + 0.18;
                }
            }
            self.next_flick =
                t + if id == CatStateId::Resting {
                    7.0
                } else {
                    3.5
                } + self.next_rand() * 5.0;
        }

        if saccades && t > self.next_saccade {
            let angle = self.next_rand() * PI * 2.0;
            let rad = self.next_rand().sqrt();
            self.target = [angle.cos() * rad, angle.sin() * rad * 0.7];
            self.next_saccade = t + saccade_gap * (0.4 + self.next_rand() * 1.2);
            if self.next_rand() < 0.15 {
                self.trigger_blink(t);
            }
        }
        if saccades {
            gx = self.target[0];
            gy = self.target[1];
        }

        let range = self.settings.gaze_range;
        self.sim.gx = approach(self.sim.gx, gx * range, gaze_rate, dt);
        self.sim.gy = approach(self.sim.gy, gy * range, gaze_rate, dt);
        self.sim.turn = approach(self.sim.turn, gx * range, 6.0, dt);
        self.sim.squint = approach(self.sim.squint, squint, 6.0, dt);
        self.sim.glasses = approach(self.sim.glasses, glasses, 7.0, dt);
        self.sim.ear_h = approach(self.sim.ear_h, ear_h, 9.0, dt);
        self.tilt_l = approach(self.tilt_l, ear_tilt_l, 9.0, dt);
        self.tilt_r = approach(self.tilt_r, ear_tilt_r, 9.0, dt);
        self.sim.ear_l = self.tilt_l + 26.0 * flick_curve(t - self.flick_l);
        self.sim.ear_r = self.tilt_r + 26.0 * flick_curve(t - self.flick_r);
        self.sim.shake = shake;
        self.sim.tilt = approach(self.sim.tilt, tilt, 7.0, dt);
        self.sim.bob = bob;
        self.sim.phone = approach(self.sim.phone, phone, 6.0, dt);
        self.sim.mac = approach(self.sim.mac, mac, 6.0, dt);
        self.sim.spin = if id == CatStateId::Tool {
            spin
        } else {
            approach(self.sim.spin, (self.sim.spin / 180.0).round() * 180.0, 8.0, dt)
        };
        self.sim.happy = approach(self.sim.happy, happy, 10.0, dt);
        self.sim.size = approach(
            self.sim.size,
            size,
            if id == CatStateId::Memory {
                6.0
            } else {
                9.0
            },
            dt,
        );
        self.sim.asym = approach(self.sim.asym, asym, 6.0, dt);
        self.sim.sleep = approach(
            self.sim.sleep,
            sleep,
            if id == CatStateId::Resting {
                1.8
            } else {
                sleep_rate
            },
            dt,
        );
        self.sim.bracket_l = approach(self.sim.bracket_l, bracket_l, 9.0, dt);
        self.sim.bracket_r = approach(self.sim.bracket_r, bracket_r, 9.0, dt);
        self.sim.jitter = approach(self.sim.jitter, 0.0, 20.0, dt);
        self.sim.lift = if lift != 0.0 {
            lift
        } else {
            approach(self.sim.lift, 0.0, 20.0, dt)
        };
        self.sim.fill = fill;

        if blinks && t > self.next_blink {
            self.trigger_blink(t);
            self.next_blink = t + (3.0 + self.next_rand() * 4.0) / self.settings.blink_rate.max(0.1);
        }
        if self.pair_at > 0.0 && t > self.pair_at {
            self.blink_at = t;
            self.pair_at = -1.0;
        }
        self.sim.blink_l = lid_curve(t - self.blink_at);
        self.sim.blink_r = lid_curve(t - self.blink_at - 0.012);

        for z in &mut self.sim.zs {
            z.age += dt;
        }
        self.sim.zs.retain(|z| z.age <= 3.0);
        if id == CatStateId::Resting && self.sim.sleep > 0.7 && t > self.next_z {
            self.z_seq += 1;
            self.sim.zs.push(CatZParticle {
                id: self.z_seq,
                age: 0.0,
            });
            self.next_z = t + 1.2;
        }
        self.sim.breath = ((t / 3.6) * PI * 2.0).sin();

        &self.sim
    }

    pub fn render_frame(
        &self,
        size_px: f32,
    ) -> CatRenderFrame {
        let adapted = self.settings.for_size(size_px);
        build_render_frame(&self.sim, &adapted)
    }

    /// Packed scalar state for high-frequency FFI callers (no large struct/enum crossing per frame).
    pub fn pack_face(&self) -> Vec<f32> {
        let f = &self.sim;
        vec![
            f.gx,
            f.gy,
            f.blink_l,
            f.blink_r,
            f.squint,
            f.happy,
            f.size,
            f.fill,
            f.turn,
            f.lift,
            f.bracket_l,
            f.bracket_r,
            f.asym,
            f.sleep,
            f.jitter,
            if f.look == CatLook::Text {
                1.0
            } else {
                0.0
            },
            f.text,
            f.shake,
            f.phone,
            f.mac,
            f.tilt,
            f.bob,
            f.glasses,
            f.ear_h,
            f.ear_l,
            f.ear_r,
            f.breath,
            f.spin,
        ]
    }

    fn trigger_blink(
        &mut self,
        t: f32,
    ) {
        self.blink_at = t;
        if self.next_rand() < 0.12 {
            self.pair_at = t + 0.45;
        }
    }

    fn fire_once(
        &mut self,
        key: &str,
    ) -> bool {
        if self.fired_key.as_deref() == Some(key) {
            false
        } else {
            self.fired_key = Some(key.to_string());
            true
        }
    }

    fn next_rand(&mut self) -> f32 {
        self.rng_state = self.rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.rng_state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 40) as f32) / ((1u64 << 24) as f32)
    }
}

fn resolve_state(
    state: CatStateId,
    t: f32,
) -> (CatStateId, f32, f32) {
    if state != CatStateId::Story {
        return (state, t, f32::INFINITY);
    }
    let total: f32 = STORY.iter().map(|(_, d)| *d).sum();
    let mut at = t % total;
    for (id, d) in STORY {
        if at < d {
            return (id, at, d);
        }
        at -= d;
    }
    (CatStateId::Idle, 0.0, f32::INFINITY)
}

fn approach(
    from: f32,
    to: f32,
    rate: f32,
    dt: f32,
) -> f32 {
    from + (to - from) * (1.0 - (-rate * dt).exp())
}

fn ease_in(x: f32) -> f32 {
    x * x * x
}

fn ease_out_back(x: f32) -> f32 {
    let c = 1.2_f32;
    1.0 + (c + 1.0) * (x - 1.0).powi(3) + c * (x - 1.0).powi(2)
}

fn lid_curve(since: f32) -> f32 {
    if since < 0.0 {
        0.0
    } else if since < 0.1 {
        ease_in(since / 0.1)
    } else if since < 0.15 {
        1.0
    } else if since < 0.37 {
        1.0 - ease_out_back((since - 0.15) / 0.22)
    } else {
        0.0
    }
}

fn flick_curve(since: f32) -> f32 {
    if !(0.0..=0.2).contains(&since) {
        0.0
    } else if since < 0.06 {
        since / 0.06
    } else {
        1.0 - ease_in((since - 0.06) / 0.14).sqrt()
    }
}
