use serde::{Deserialize, Serialize};

const STROKE_REACH_PX: f32 = 14.0;
const PETTING_HOLD_SECS: f32 = 0.75;
const HEART_LIFE_SECS: f32 = 1.10;

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ChatGreeting {
    pub index: i32,
    pub title: &'static str,
    pub subtitle: &'static str,
}

pub const FIRST_GREETING: ChatGreeting = ChatGreeting {
    index: -1,
    title: "Start a private chat",
    subtitle: "It stays fully on your device",
};

pub const GREETINGS: &[ChatGreeting] = &[
    ChatGreeting {
        index: 0,
        title: "What's on your mind?",
        subtitle: "I'm all ears, and they stay right here",
    },
    ChatGreeting {
        index: 1,
        title: "Purr-fectly private",
        subtitle: "Everything we say stays on this device",
    },
    ChatGreeting {
        index: 2,
        title: "Back for more?",
        subtitle: "I kept your spot warm",
    },
    ChatGreeting {
        index: 3,
        title: "Ready when you are",
        subtitle: "Just you, me, and your device",
    },
    ChatGreeting {
        index: 4,
        title: "I was napping",
        subtitle: "But I'm up now. What's new?",
    },
    ChatGreeting {
        index: 5,
        title: "Ask me anything",
        subtitle: "I'll think it over right here",
    },
    ChatGreeting {
        index: 6,
        title: "Let's figure it out",
        subtitle: "Two heads, one device",
    },
    ChatGreeting {
        index: 7,
        title: "Psst, it's just us",
        subtitle: "No cloud listening in",
    },
    ChatGreeting {
        index: 8,
        title: "Fresh page, fresh paws",
        subtitle: "Where should we start?",
    },
    ChatGreeting {
        index: 9,
        title: "Curious about something?",
        subtitle: "So am I. Let's look into it",
    },
    ChatGreeting {
        index: 10,
        title: "Tell me everything",
        subtitle: "It won't leave this device",
    },
    ChatGreeting {
        index: 11,
        title: "Let's think it through",
        subtitle: "Slowly, privately, together",
    },
];

pub const PETTING_LINES: &[&str] = &[
    "Prrr… that's the spot",
    "Mrrp. Right behind the ears",
    "Purring at full power",
    "Okay, five more minutes",
    "Best part of my day",
    "Don't stop now",
    "You've done this before",
    "Prrr… I could get used to this",
];

pub fn choose_greeting(
    seen_before: bool,
    last_index: i32,
    seed: u64,
) -> ChatGreeting {
    if !seen_before {
        return FIRST_GREETING;
    }
    let mut index = (seed as usize) % GREETINGS.len();
    if index as i32 == last_index {
        index = (index + 1) % GREETINGS.len();
    }
    GREETINGS[index].clone()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FloatingHeart {
    pub id: u64,
    pub x_norm: f32,
    pub drift: f32,
    pub size: f32,
    pub age: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PetTransform {
    pub active: bool,
    pub shift_x: f32,
    pub angle_deg: f32,
    pub buzz_y: f32,
    pub scale: f32,
    pub line: Option<String>,
    pub hearts: Vec<FloatingHeart>,
}

#[derive(Debug, Clone)]
pub struct CatPetPhysics {
    elapsed: f32,
    last_stroke_at: Option<f32>,
    pointer_over: bool,
    pointer_norm_x: f32,
    track_dir: i8,
    track_last_px: Option<f32>,
    track_anchor_px: f32,
    level: f32,
    angle_pos: f32,
    angle_vel: f32,
    shift_pos: f32,
    shift_vel: f32,
    line_index: Option<usize>,
    heart_seq: u64,
    hearts: Vec<FloatingHeart>,
}

impl Default for CatPetPhysics {
    fn default() -> Self {
        Self {
            elapsed: 0.0,
            last_stroke_at: None,
            pointer_over: false,
            pointer_norm_x: 0.0,
            track_dir: 0,
            track_last_px: None,
            track_anchor_px: 0.0,
            level: 0.0,
            angle_pos: 0.0,
            angle_vel: 0.0,
            shift_pos: 0.0,
            shift_vel: 0.0,
            line_index: None,
            heart_seq: 0,
            hearts: Vec::new(),
        }
    }
}

impl CatPetPhysics {
    pub fn is_petting(&self) -> bool {
        self.last_stroke_at.is_some_and(|at| self.elapsed - at < PETTING_HOLD_SECS)
    }

    pub fn trigger_pet(
        &mut self,
        norm_x: f32,
    ) {
        if !self.is_petting() {
            let next = match self.line_index {
                Some(last) => (last + 1) % PETTING_LINES.len(),
                None => (self.heart_seq as usize) % PETTING_LINES.len(),
            };
            self.line_index = Some(next);
        }
        self.last_stroke_at = Some(self.elapsed);
        self.heart_seq += 1;
        let id = self.heart_seq;
        if self.hearts.len() >= 12 {
            self.hearts.remove(0);
        }
        self.hearts.push(FloatingHeart {
            id,
            x_norm: norm_x.clamp(0.15, 0.85),
            drift: (((id * 37) % 21) as f32) - 10.0,
            size: 12.0 + ((id * 13) % 7) as f32,
            age: 0.0,
        });
    }

    pub fn pointer_move(
        &mut self,
        local_px: f32,
        width_px: f32,
    ) {
        let w = width_px.max(1.0);
        self.pointer_over = true;
        self.pointer_norm_x = ((local_px - w / 2.0) / (w / 2.0)).clamp(-1.0, 1.0);
        let norm_0_1 = (local_px / w).clamp(0.0, 1.0);

        let Some(prev_x) = self.track_last_px else {
            self.track_last_px = Some(local_px);
            self.track_anchor_px = local_px;
            self.track_dir = 0;
            return;
        };
        let dir = if local_px > prev_x {
            1
        } else if local_px < prev_x {
            -1
        } else {
            self.track_dir
        };
        if dir != self.track_dir && self.track_dir != 0 && (prev_x - self.track_anchor_px).abs() >= STROKE_REACH_PX {
            self.trigger_pet(norm_0_1);
            self.track_anchor_px = prev_x;
        } else if dir != self.track_dir {
            self.track_anchor_px = prev_x;
        }
        self.track_last_px = Some(local_px);
        self.track_dir = dir;
    }

    pub fn pointer_leave(&mut self) {
        self.pointer_over = false;
        self.track_last_px = None;
        self.track_dir = 0;
    }

    pub fn step(
        &mut self,
        dt_secs: f32,
    ) -> PetTransform {
        let dt = dt_secs.clamp(0.0, 0.033);
        self.elapsed += dt;
        let on = self.is_petting();
        let target_level = if on {
            1.0
        } else {
            0.0
        };
        self.level += (target_level - self.level) * 0.15;

        let follow = if on && self.pointer_over {
            self.pointer_norm_x
        } else {
            0.0
        };
        spring_step(&mut self.angle_pos, &mut self.angle_vel, follow * 5.0, dt);
        spring_step(&mut self.shift_pos, &mut self.shift_vel, follow * 2.0, dt);

        for heart in &mut self.hearts {
            heart.age += dt;
        }
        self.hearts.retain(|h| h.age < HEART_LIFE_SECS);

        let buzz_y = (self.elapsed * 140.0).sin() * 0.55 * self.level;
        let scale = 1.0 + (self.elapsed * 7.5).sin() * 0.02 * self.level;
        PetTransform {
            active: on,
            shift_x: self.shift_pos,
            angle_deg: self.angle_pos,
            buzz_y,
            scale,
            line: if on {
                self.line_index.map(|i| PETTING_LINES[i].to_string())
            } else {
                None
            },
            hearts: self.hearts.clone(),
        }
    }
}

fn spring_step(
    pos: &mut f32,
    vel: &mut f32,
    target: f32,
    dt: f32,
) {
    *vel += (-220.0 * (*pos - target) - 15.0 * *vel) * dt;
    *pos += *vel * dt;
}
