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
