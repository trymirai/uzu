use std::sync::{Arc, Mutex};

use uzu_app_core::{
    BirdGamePhase, BirdGameState, CatAnimator, CatDrawOp, CatLocalTransform, CatPaintTone, CatPathCmd, CatPetPhysics,
    CatSettings, CatStateId, ChatGreeting, FloatingHeart, choose_greeting,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FfiCatState {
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

impl From<FfiCatState> for CatStateId {
    fn from(value: FfiCatState) -> Self {
        match value {
            FfiCatState::Idle => Self::Idle,
            FfiCatState::Resting => Self::Resting,
            FfiCatState::Waking => Self::Waking,
            FfiCatState::Loading => Self::Loading,
            FfiCatState::Warming => Self::Warming,
            FfiCatState::Reading => Self::Reading,
            FfiCatState::Thinking => Self::Thinking,
            FfiCatState::Drafting => Self::Drafting,
            FfiCatState::Writing => Self::Writing,
            FfiCatState::Tool => Self::Tool,
            FfiCatState::Memory => Self::Memory,
            FfiCatState::Freeing => Self::Freeing,
            FfiCatState::Done => Self::Done,
            FfiCatState::Local => Self::Local,
            FfiCatState::Follow => Self::Follow,
            FfiCatState::Ready => Self::Ready,
            FfiCatState::Welcome => Self::Welcome,
            FfiCatState::Watch => Self::Watch,
            FfiCatState::Grumpy => Self::Grumpy,
            FfiCatState::Story => Self::Story,
        }
    }
}

impl From<CatStateId> for FfiCatState {
    fn from(value: CatStateId) -> Self {
        match value {
            CatStateId::Idle => Self::Idle,
            CatStateId::Resting => Self::Resting,
            CatStateId::Waking => Self::Waking,
            CatStateId::Loading => Self::Loading,
            CatStateId::Warming => Self::Warming,
            CatStateId::Reading => Self::Reading,
            CatStateId::Thinking => Self::Thinking,
            CatStateId::Drafting => Self::Drafting,
            CatStateId::Writing => Self::Writing,
            CatStateId::Tool => Self::Tool,
            CatStateId::Memory => Self::Memory,
            CatStateId::Freeing => Self::Freeing,
            CatStateId::Done => Self::Done,
            CatStateId::Local => Self::Local,
            CatStateId::Follow => Self::Follow,
            CatStateId::Ready => Self::Ready,
            CatStateId::Welcome => Self::Welcome,
            CatStateId::Watch => Self::Watch,
            CatStateId::Grumpy => Self::Grumpy,
            CatStateId::Story => Self::Story,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FfiCatPaintTone {
    Ink,
    Paper,
}

impl From<CatPaintTone> for FfiCatPaintTone {
    fn from(value: CatPaintTone) -> Self {
        match value {
            CatPaintTone::Ink => Self::Ink,
            CatPaintTone::Paper => Self::Paper,
        }
    }
}

#[derive(Debug, Clone, PartialEq, uniffi::Enum)]
pub enum FfiCatPathCmd {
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

impl From<CatPathCmd> for FfiCatPathCmd {
    fn from(value: CatPathCmd) -> Self {
        match value {
            CatPathCmd::MoveTo {
                x,
                y,
            } => Self::MoveTo {
                x,
                y,
            },
            CatPathCmd::LineTo {
                x,
                y,
            } => Self::LineTo {
                x,
                y,
            },
            CatPathCmd::ArcTo {
                rx,
                ry,
                sweep_cw,
                x,
                y,
            } => Self::ArcTo {
                rx,
                ry,
                sweep_cw,
                x,
                y,
            },
            CatPathCmd::Close => Self::Close,
        }
    }
}

#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FfiCatLocalTransform {
    pub pivot_x: f32,
    pub pivot_y: f32,
    pub rotate_deg: f32,
    pub scale: f32,
}

impl From<CatLocalTransform> for FfiCatLocalTransform {
    fn from(value: CatLocalTransform) -> Self {
        Self {
            pivot_x: value.pivot_x,
            pivot_y: value.pivot_y,
            rotate_deg: value.rotate_deg,
            scale: value.scale,
        }
    }
}

#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FfiCatRect {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

#[derive(Debug, Clone, PartialEq, uniffi::Enum)]
pub enum FfiCatDrawOp {
    RoundedRect {
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        rx: f32,
        fill: Option<FfiCatPaintTone>,
        stroke: Option<FfiCatPaintTone>,
        stroke_width: f32,
        transform: Option<FfiCatLocalTransform>,
    },
    Path {
        commands: Vec<FfiCatPathCmd>,
        svg_path: String,
        fill: Option<FfiCatPaintTone>,
        stroke: Option<FfiCatPaintTone>,
        stroke_width: f32,
        round_joins_and_caps: bool,
        transform: Option<FfiCatLocalTransform>,
        clip_rect: Option<FfiCatRect>,
    },
}

impl From<CatDrawOp> for FfiCatDrawOp {
    fn from(value: CatDrawOp) -> Self {
        match value {
            CatDrawOp::RoundedRect {
                x,
                y,
                w,
                h,
                rx,
                fill,
                stroke,
                stroke_width,
                transform,
            } => Self::RoundedRect {
                x,
                y,
                w,
                h,
                rx,
                fill: fill.map(Into::into),
                stroke: stroke.map(Into::into),
                stroke_width,
                transform: transform.map(Into::into),
            },
            CatDrawOp::Path {
                commands,
                svg_path,
                fill,
                stroke,
                stroke_width,
                round_joins_and_caps,
                transform,
                clip_rect,
            } => Self::Path {
                commands: commands.into_iter().map(Into::into).collect(),
                svg_path,
                fill: fill.map(Into::into),
                stroke: stroke.map(Into::into),
                stroke_width,
                round_joins_and_caps,
                transform: transform.map(Into::into),
                clip_rect: clip_rect.map(|[x, y, width, height]| FfiCatRect {
                    x,
                    y,
                    width,
                    height,
                }),
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FfiCatZParticle {
    pub id: u64,
    pub age: f32,
}

#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FfiFloatingHeart {
    pub id: u64,
    pub x_norm: f32,
    pub drift: f32,
    pub size: f32,
    pub age: f32,
}

impl From<FloatingHeart> for FfiFloatingHeart {
    fn from(value: FloatingHeart) -> Self {
        Self {
            id: value.id,
            x_norm: value.x_norm,
            drift: value.drift,
            size: value.size,
            age: value.age,
        }
    }
}

#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FfiCatRenderFrame {
    pub view_box_size: f32,
    pub translate_x: f32,
    pub translate_y: f32,
    pub tilt_deg: f32,
    pub state_label: String,
    pub ops: Vec<FfiCatDrawOp>,
    pub z_particles: Vec<FfiCatZParticle>,
    pub pet_active: bool,
    pub pet_shift_x: f32,
    pub pet_angle_deg: f32,
    pub pet_buzz_y: f32,
    pub pet_scale: f32,
    pub pet_line: Option<String>,
    pub hearts: Vec<FfiFloatingHeart>,
}

#[derive(Debug, Clone, PartialEq, Eq, uniffi::Record)]
pub struct FfiChatGreeting {
    pub index: i32,
    pub title: String,
    pub subtitle: String,
}

impl From<ChatGreeting> for FfiChatGreeting {
    fn from(value: ChatGreeting) -> Self {
        Self {
            index: value.index,
            title: value.title.to_string(),
            subtitle: value.subtitle.to_string(),
        }
    }
}

struct CatControllerState {
    animator: CatAnimator,
    pet: CatPetPhysics,
    size_px: f32,
}

#[derive(uniffi::Object)]
pub struct CatController(Mutex<CatControllerState>);

#[uniffi::export]
impl CatController {
    #[uniffi::constructor]
    pub fn new(size_px: f32) -> Arc<Self> {
        Arc::new(Self(Mutex::new(CatControllerState {
            animator: CatAnimator::new(CatSettings::default().for_size(size_px)),
            pet: CatPetPhysics::default(),
            size_px,
        })))
    }

    pub fn set_state(
        &self,
        state: FfiCatState,
    ) {
        self.0.lock().expect("cat controller poisoned").animator.set_state(state.into());
    }

    pub fn set_pointer(
        &self,
        norm_x: f32,
        norm_y: f32,
        local_px: f32,
        width_px: f32,
    ) {
        let mut inner = self.0.lock().expect("cat controller poisoned");
        inner.animator.set_pointer(norm_x, norm_y);
        inner.pet.pointer_move(local_px, width_px);
    }

    pub fn clear_pointer(&self) {
        let mut inner = self.0.lock().expect("cat controller poisoned");
        inner.animator.set_look_at(None);
        inner.pet.pointer_leave();
    }

    pub fn trigger_pet_reaction(
        &self,
        norm_x: f32,
    ) {
        self.0.lock().expect("cat controller poisoned").pet.trigger_pet(norm_x);
    }

    pub fn step_frame(
        &self,
        dt_secs: f32,
        size_px: f32,
    ) -> FfiCatRenderFrame {
        let mut inner = self.0.lock().expect("cat controller poisoned");
        inner.size_px = size_px.max(1.0);
        let pet = inner.pet.step(dt_secs);
        let (state_label, z_particles) = {
            let face = inner.animator.step(dt_secs);
            (
                face.state_label.clone(),
                face.zs
                    .iter()
                    .map(|z| FfiCatZParticle {
                        id: z.id,
                        age: z.age,
                    })
                    .collect(),
            )
        };
        let frame = inner.animator.render_frame(inner.size_px);
        FfiCatRenderFrame {
            view_box_size: frame.view_box_size,
            translate_x: frame.translate_x,
            translate_y: frame.translate_y,
            tilt_deg: frame.tilt_deg,
            state_label,
            ops: frame.ops.into_iter().map(Into::into).collect(),
            z_particles,
            pet_active: pet.active,
            pet_shift_x: pet.shift_x,
            pet_angle_deg: pet.angle_deg,
            pet_buzz_y: pet.buzz_y,
            pet_scale: pet.scale,
            pet_line: pet.line,
            hearts: pet.hearts.into_iter().map(Into::into).collect(),
        }
    }

    pub fn step_packed(
        &self,
        dt_secs: f32,
    ) -> Vec<f32> {
        let mut inner = self.0.lock().expect("cat controller poisoned");
        let pet = inner.pet.step(dt_secs);
        let _ = inner.animator.step(dt_secs);
        let mut packed = inner.animator.pack_face();
        packed.push(if pet.active {
            1.0
        } else {
            0.0
        });
        packed.push(pet.shift_x);
        packed.push(pet.angle_deg);
        packed.push(pet.buzz_y);
        packed.push(pet.scale);
        packed
    }

    pub fn choose_greeting(
        &self,
        seen_before: bool,
        last_index: i32,
        seed: u64,
    ) -> FfiChatGreeting {
        choose_greeting(seen_before, last_index, seed).into()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FfiBirdGamePhase {
    Playing,
    GameOver,
}

#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FfiBirdPipe {
    pub x: f32,
    pub gap_y: f32,
    pub passed: bool,
}

#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FfiBirdSnapshot {
    pub phase: FfiBirdGamePhase,
    pub cat_y: f32,
    pub velocity_y: f32,
    pub score: u32,
    pub best_score: u32,
    pub pipes: Vec<FfiBirdPipe>,
    pub best_increased: bool,
}

#[derive(uniffi::Object)]
pub struct BirdController(Mutex<BirdGameState>);

#[uniffi::export]
impl BirdController {
    #[uniffi::constructor]
    pub fn new(best_score: u32) -> Arc<Self> {
        Arc::new(Self(Mutex::new(BirdGameState::new(best_score))))
    }

    pub fn flap(&self) {
        self.0.lock().expect("bird controller poisoned").flap();
    }

    pub fn step(
        &self,
        dt_secs: f32,
    ) -> FfiBirdSnapshot {
        let mut game = self.0.lock().expect("bird controller poisoned");
        let best_increased = game.step(dt_secs);
        snapshot_from(&game, best_increased)
    }

    pub fn reset(&self) -> FfiBirdSnapshot {
        let mut game = self.0.lock().expect("bird controller poisoned");
        game.reset();
        snapshot_from(&game, false)
    }

    pub fn snapshot(&self) -> FfiBirdSnapshot {
        let game = self.0.lock().expect("bird controller poisoned");
        snapshot_from(&game, false)
    }
}

fn snapshot_from(
    game: &BirdGameState,
    best_increased: bool,
) -> FfiBirdSnapshot {
    FfiBirdSnapshot {
        phase: match game.phase {
            BirdGamePhase::Playing => FfiBirdGamePhase::Playing,
            BirdGamePhase::GameOver => FfiBirdGamePhase::GameOver,
        },
        cat_y: game.cat_y,
        velocity_y: game.velocity_y,
        score: game.score,
        best_score: game.best_score,
        pipes: game
            .pipes
            .iter()
            .map(|pipe| FfiBirdPipe {
                x: pipe.x,
                gap_y: pipe.gap_y,
                passed: pipe.passed,
            })
            .collect(),
        best_increased,
    }
}
