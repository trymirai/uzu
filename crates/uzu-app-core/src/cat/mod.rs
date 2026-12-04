//! Interactive Uzu cat animation engine, 160x160 vector geometry, petting physics, and Uzu Bird game.

pub mod bird_game;
pub mod cat_animator;
pub mod face_geometry;
pub mod pet_physics;

pub use bird_game::{BirdGamePhase, BirdGameState, BirdPipe};
pub use cat_animator::{CatAnimator, CatStateId};
pub use face_geometry::{
    CatDetail, CatDrawOp, CatFace, CatLocalTransform, CatLook, CatPaintTone, CatPathCmd, CatPoseId, CatRenderFrame,
    CatSettings, CatZParticle, build_render_frame,
};
pub use pet_physics::{
    CatPetPhysics, ChatGreeting, FIRST_GREETING, FloatingHeart, GREETINGS, PetTransform, choose_greeting,
};
