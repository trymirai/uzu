use serde::{Deserialize, Serialize};

pub const BIRD_WIDTH: f32 = 360.0;
pub const BIRD_HEIGHT: f32 = 360.0;
pub const BIRD_CAT_SIZE: f32 = 40.0;
pub const BIRD_CAT_X: f32 = 72.0;
pub const BIRD_HITBOX: f32 = 24.0;
pub const BIRD_GRAVITY: f32 = 1500.0;
pub const BIRD_FLAP_VELOCITY: f32 = -430.0;
pub const BIRD_SPEED: f32 = 140.0;
pub const BIRD_PIPE_WIDTH: f32 = 52.0;
pub const BIRD_GAP: f32 = 138.0;
pub const BIRD_SPACING: f32 = 190.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum BirdGamePhase {
    Playing,
    GameOver,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BirdPipe {
    pub x: f32,
    pub gap_y: f32,
    pub passed: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BirdGameState {
    pub phase: BirdGamePhase,
    pub cat_y: f32,
    pub velocity_y: f32,
    pub score: u32,
    pub best_score: u32,
    pub pipes: Vec<BirdPipe>,
    pub since_last_flap: f32,
    #[serde(skip)]
    rng_state: u64,
}

impl BirdGameState {
    pub fn new(best_score: u32) -> Self {
        let mut game = Self {
            phase: BirdGamePhase::Playing,
            cat_y: BIRD_HEIGHT / 2.0 - BIRD_CAT_SIZE / 2.0,
            velocity_y: BIRD_FLAP_VELOCITY,
            score: 0,
            best_score,
            pipes: Vec::with_capacity(3),
            since_last_flap: 0.0,
            rng_state: 0x1234_5678_9ABC_DEF0,
        };
        let p0 = game.spawn_pipe(BIRD_WIDTH + 40.0);
        let p1 = game.spawn_pipe(BIRD_WIDTH + 40.0 + BIRD_SPACING);
        game.pipes.push(p0);
        game.pipes.push(p1);
        game
    }

    pub fn reset(&mut self) {
        self.phase = BirdGamePhase::Playing;
        self.cat_y = BIRD_HEIGHT / 2.0 - BIRD_CAT_SIZE / 2.0;
        self.velocity_y = BIRD_FLAP_VELOCITY;
        self.score = 0;
        self.since_last_flap = 0.0;
        self.pipes.clear();
        let p0 = self.spawn_pipe(BIRD_WIDTH + 40.0);
        let p1 = self.spawn_pipe(BIRD_WIDTH + 40.0 + BIRD_SPACING);
        self.pipes.push(p0);
        self.pipes.push(p1);
    }

    pub fn flap(&mut self) {
        if self.phase == BirdGamePhase::GameOver {
            self.reset();
            return;
        }
        self.velocity_y = BIRD_FLAP_VELOCITY;
        self.since_last_flap = 0.0;
    }

    pub fn step(
        &mut self,
        dt_secs: f32,
    ) -> bool {
        if self.phase != BirdGamePhase::Playing {
            return false;
        }
        let dt = dt_secs.clamp(0.0, 0.05);
        self.since_last_flap += dt;
        self.velocity_y += BIRD_GRAVITY * dt;
        self.cat_y += self.velocity_y * dt;

        for pipe in &mut self.pipes {
            pipe.x -= BIRD_SPEED * dt;
        }
        if self.pipes.first().is_some_and(|p| p.x < -BIRD_PIPE_WIDTH) {
            self.pipes.remove(0);
            let next_x = self.pipes.last().map(|p| p.x).unwrap_or(BIRD_WIDTH) + BIRD_SPACING;
            let spawned = self.spawn_pipe(next_x);
            self.pipes.push(spawned);
        }

        let cx = BIRD_CAT_X + BIRD_CAT_SIZE / 2.0;
        let cy = self.cat_y + BIRD_CAT_SIZE / 2.0;
        let half = BIRD_HITBOX / 2.0;
        let mut crashed = cy - half < 0.0 || cy + half > BIRD_HEIGHT;
        let mut best_increased = false;

        for pipe in &mut self.pipes {
            let overlaps_x = cx + half > pipe.x && cx - half < pipe.x + BIRD_PIPE_WIDTH;
            if overlaps_x && (cy - half < pipe.gap_y || cy + half > pipe.gap_y + BIRD_GAP) {
                crashed = true;
            }
            if !pipe.passed && pipe.x + BIRD_PIPE_WIDTH < cx {
                pipe.passed = true;
                self.score += 1;
                if self.score > self.best_score {
                    self.best_score = self.score;
                    best_increased = true;
                }
            }
        }
        if crashed {
            self.phase = BirdGamePhase::GameOver;
        }
        best_increased
    }

    fn spawn_pipe(
        &mut self,
        x: f32,
    ) -> BirdPipe {
        self.rng_state = self.rng_state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let unit = ((self.rng_state >> 32) as f32) / (u32::MAX as f32);
        let gap_y = 90.0 + unit * (BIRD_HEIGHT - 180.0 - BIRD_GAP);
        BirdPipe {
            x,
            gap_y,
            passed: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::cat::bird_game::{BirdGamePhase, BirdGameState};

    #[test]
    fn bird_game_tracks_gravity_flap_and_bounds() {
        let mut game = BirdGameState::new(0);
        game.flap();
        assert!(game.velocity_y < 0.0);
        for _ in 0..200 {
            game.step(0.016);
        }
        assert_eq!(game.phase, BirdGamePhase::GameOver);
        game.reset();
        assert_eq!(game.phase, BirdGamePhase::Playing);
        assert_eq!(game.score, 0);
    }
}
