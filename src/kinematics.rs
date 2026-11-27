//! Area-Preserving Viscous Droplet Squash & Stretch Jacobian (`det(J) = 1.0`)
//! and Coupled Dual-Spring Morph Kinematics (`vitrea::kinematics`).
//!
//! ## Example
//!
//! ```
//! use glam::{vec2, Vec2};
//! use vitrea::kinematics::deform_viscous_droplet_point;
//!
//! let center = Vec2::ZERO;
//! let velocity = vec2(24.0, 0.0);
//! let p0 = deform_viscous_droplet_point(center, center, velocity, 28.0, 0.0, (0.125, 0.0625));
//! let ex = deform_viscous_droplet_point(vec2(1.0, 0.0), center, velocity, 28.0, 0.0, (0.125, 0.0625)) - p0;
//! let ey = deform_viscous_droplet_point(vec2(0.0, 1.0), center, velocity, 28.0, 0.0, (0.125, 0.0625)) - p0;
//!
//! // Pure velocity stretch preserves 2D surface area identically (det(J) == 1.0)
//! let det_j = ex.x * ey.y - ex.y * ey.x;
//! assert!((det_j - 1.0).abs() < 1e-4);
//! ```

use glam::{vec2, Vec2};
use serde::{Deserialize, Serialize};

/// Pure UI-agnostic controller state for a velocity-stretched 1D liquid selection droplet (`DualSpringMorphBlob`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct DualSpringMorphController {
    /// Current leading/left edge coordinate.
    pub min_x: f32,
    /// Current trailing/right edge coordinate.
    pub max_x: f32,
}

impl DualSpringMorphController {
    /// Creates a new controller initialized at `[min_x, max_x]`.
    pub const fn new(min_x: f32, max_x: f32) -> Self {
        Self { min_x, max_x }
    }

    /// Returns whether the selection interval is moving right (`target_min_x >= prev_min_x`).
    pub fn is_moving_right(prev_min_x: f32, target_min_x: f32) -> bool {
        target_min_x >= prev_min_x
    }
}

/// Applies the area-preserving viscous Squash & Stretch Jacobian to point `pt`
/// around droplet center `center`, given instantaneous motion/deflection vector `vel_offset`,
/// reference radius `r_ref`, finger press compression `press_amount` in `[0.0, 1.0]`,
/// and token gains `(stretch_gain, press_gain)`.
///
/// For pure velocity stretch (`press_amount == 0.0`), `lambda_parallel * lambda_perp = 1.0`
/// holds identically so the 2D Jacobian determinant satisfies `det(J) = 1.0`.
pub fn deform_viscous_droplet_point(
    pt: Vec2,
    center: Vec2,
    vel_offset: Vec2,
    r_ref: f32,
    press_amount: f32,
    (stretch_gain, press_gain): (f32, f32),
) -> Vec2 {
    let rel = pt - center;
    let v_len = vel_offset.length();
    let press_scale = 1.0 + press_amount.clamp(0.0, 1.0) * press_gain;
    if v_len <= 1e-5 || r_ref <= 1e-5 {
        return center + rel * press_scale;
    }
    let u = vel_offset / v_len;
    let u_perp = vec2(-u.y, u.x);
    let stretch_ratio = (v_len / r_ref.max(1.0)).clamp(0.0, 0.5) * stretch_gain;
    let stretch_factor = 1.0 + stretch_ratio;
    let lambda_par = stretch_factor * press_scale;
    let lambda_perp = press_scale / stretch_factor;
    let c_par = rel.dot(u);
    let c_perp = rel.dot(u_perp);
    center + u * (c_par * lambda_par) + u_perp * (c_perp * lambda_perp)
}

/// Canonical 60 Hz second-order viscous spring-damper state for 2D moving glass droplets
/// with `0 Hz` Reactive Idle settle detection and isochoric area conservation (`det(J) == 1.0`) (`REQ-VITREA-08.4`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ViscousSpringState2d {
    /// Current 2D droplet center in logical points.
    pub position_pt: [f32; 2],
    /// Current 2D velocity vector in points per second (`[0.0, 0.0]` when settled at `0 Hz`).
    pub velocity_pt_per_sec: [f32; 2],
}

impl ViscousSpringState2d {
    /// Creates a stationary [`ViscousSpringState2d`] at `initial_pt`.
    #[must_use]
    pub const fn new(initial_pt: [f32; 2]) -> Self {
        Self {
            position_pt: initial_pt,
            velocity_pt_per_sec: [0.0, 0.0],
        }
    }

    /// Advances the spring by one 60 Hz timestep (`dt = 1/60 s`) toward `target_pt`.
    /// Returns `true` while motion continues, or `false` (`0 Hz` Reactive Idle) once settled.
    pub fn step_60hz(&mut self, target_pt: [f32; 2], omega: f32, zeta: f32) -> bool {
        const DT: f32 = 1.0 / 60.0;
        let dx = target_pt[0] - self.position_pt[0];
        let dy = target_pt[1] - self.position_pt[1];
        let ax = dx * (omega * omega) - self.velocity_pt_per_sec[0] * (2.0 * zeta * omega);
        let ay = dy * (omega * omega) - self.velocity_pt_per_sec[1] * (2.0 * zeta * omega);
        self.velocity_pt_per_sec[0] += ax * DT;
        self.velocity_pt_per_sec[1] += ay * DT;
        self.position_pt[0] += self.velocity_pt_per_sec[0] * DT;
        self.position_pt[1] += self.velocity_pt_per_sec[1] * DT;

        let rem_dist = (target_pt[0] - self.position_pt[0])
            .hypot(target_pt[1] - self.position_pt[1]);
        let speed = self.velocity_pt_per_sec[0].hypot(self.velocity_pt_per_sec[1]);
        if rem_dist < 0.05 && speed < 0.5 {
            self.position_pt = target_pt;
            self.velocity_pt_per_sec = [0.0, 0.0];
            false
        } else {
            true
        }
    }

    /// Evaluates the 2D Jacobian determinant `det(J)` of [`deform_viscous_droplet_point`] at the current velocity.
    #[must_use]
    pub fn jacobian_determinant(&self, r_ref: f32, stretch_gain: f32) -> f32 {
        let v = Vec2::from_array(self.velocity_pt_per_sec) * (1.0 / 60.0);
        let px = deform_viscous_droplet_point(Vec2::X, Vec2::ZERO, v, r_ref, 0.0, (stretch_gain, 0.0));
        let py = deform_viscous_droplet_point(Vec2::Y, Vec2::ZERO, v, r_ref, 0.0, (stretch_gain, 0.0));
        (px.x * py.y - px.y * py.x).abs()
    }
}
