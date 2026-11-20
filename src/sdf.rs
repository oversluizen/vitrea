//! Universal 2D Signed Distance Field (SDF), Chain-Rule Gradient Engine,
//! Closed-Polyline Contour SDF, and Star-Convex Meniscus Triangulation (`vitrea::sdf`).
//!
//! Every SDF primitive returns an [`SdfSample2d`] containing both the signed Euclidean
//! distance `d(p)` (negative inside, zero on the boundary, positive outside) and the
//! outward unit gradient vector `∇d(p) = (∂d/∂x, ∂d/∂y)`.
//!
//! ## Example
//!
//! ```
//! use glam::vec2;
//! use vitrea::sdf::{sdf_rounded_capsule_sample, sdf_smooth_union_with_grad};
//!
//! let pt = vec2(0.0, 0.0);
//! let left = sdf_rounded_capsule_sample(pt, vec2(-18.0, 0.0), vec2(20.0, 12.0), 6.0);
//! let right = sdf_rounded_capsule_sample(pt, vec2(18.0, 0.0), vec2(20.0, 12.0), 6.0);
//! let merged = sdf_smooth_union_with_grad(left, right, 8.0);
//! assert!(merged.distance < 0.0);
//! assert!((merged.gradient.length() - 1.0).abs() < 1e-4);
//! ```

use glam::{vec2, Vec2};
use serde::{Deserialize, Serialize};

/// 2D Signed Distance Field evaluation containing both signed distance `d(p)`
/// (negative inside, zero on boundary, positive outside) and outward unit gradient `∇d(p)`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SdfSample2d {
    /// Signed Euclidean distance `d(p)` in logical points.
    pub distance: f32,
    /// Outward 2D unit gradient `∇d(p) = (∂d/∂x, ∂d/∂y)`.
    pub gradient: Vec2,
}

/// Indexed 2D triangle mesh produced for smooth-minimum metaball meniscus bridges.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MeniscusMesh2d {
    /// 2D vertex positions in logical points.
    pub positions: Vec<Vec2>,
    /// Normalized `0.0..=1.0` core proximity weight per vertex (`1.0` at meniscus interior, `0.15` at outer edge).
    pub core_weights: Vec<f32>,
    /// Triangle indices (multiples of 3).
    pub indices: Vec<u32>,
}

#[inline]
fn normalize_or_x(v: Vec2) -> Vec2 {
    let len = v.length();
    if len > 1e-6 {
        v / len
    } else {
        Vec2::X
    }
}

#[inline]
fn raw_capsule_dist(pt: Vec2, center: Vec2, half_extents: Vec2, corner_radius: f32) -> f32 {
    let r = corner_radius.clamp(0.0, half_extents.x.min(half_extents.y));
    let q = (pt - center).abs() - (half_extents - Vec2::splat(r));
    let outside = vec2(q.x.max(0.0), q.y.max(0.0)).length();
    let inside = q.x.max(q.y).min(0.0);
    outside + inside - r
}

/// Evaluates `SdfSample2d` for a rounded capsule centered at `center` with `half_extents` and `corner_radius`.
pub fn sdf_rounded_capsule_sample(
    pt: Vec2,
    center: Vec2,
    half_extents: Vec2,
    corner_radius: f32,
) -> SdfSample2d {
    let distance = raw_capsule_dist(pt, center, half_extents, corner_radius);
    let eps = 0.25f32;
    let dx = raw_capsule_dist(pt + vec2(eps, 0.0), center, half_extents, corner_radius)
        - raw_capsule_dist(pt - vec2(eps, 0.0), center, half_extents, corner_radius);
    let dy = raw_capsule_dist(pt + vec2(0.0, eps), center, half_extents, corner_radius)
        - raw_capsule_dist(pt - vec2(0.0, eps), center, half_extents, corner_radius);
    SdfSample2d {
        distance,
        gradient: normalize_or_x(vec2(dx, dy)),
    }
}

#[inline]
fn shortest_angle_diff_deg(a_deg: f32, b_deg: f32) -> f32 {
    let mut diff = (a_deg - b_deg) % 360.0;
    if diff > 180.0 {
        diff -= 360.0;
    }
    if diff < -180.0 {
        diff += 360.0;
    }
    diff
}

fn raw_annular_sector_dist(
    pt: Vec2,
    center: Vec2,
    (r_in, r_out): (f32, f32),
    (center_deg, half_sweep_deg): (f32, f32),
    corner_radius: f32,
) -> f32 {
    let delta = pt - center;
    let r = delta.length();
    let ang_deg = delta.y.atan2(delta.x).to_degrees();
    let diff_deg = shortest_angle_diff_deg(ang_deg, center_deg);
    let abs_rad = diff_deg.abs().to_radians();
    let alpha_rad = half_sweep_deg.max(1.0).to_radians();
    let max_rc = ((r_out - r_in) * 0.25).max(1.0);
    let rc = corner_radius.clamp(0.0, max_rc);
    let ri_core = r_in + rc;
    let ro_core = (r_out - rc).max(ri_core + 0.5);
    let r_clamped = r.clamp(ri_core, ro_core);
    let ang_shrink = (rc / r_clamped.max(1.0)).min(alpha_rad * 0.5);
    let alpha_core = (alpha_rad - ang_shrink).max(0.0);

    let p_local = vec2(r * abs_rad.cos(), r * abs_rad.sin());
    let a_clamped = abs_rad.min(alpha_core);
    let q_core = vec2(r_clamped * a_clamped.cos(), r_clamped * a_clamped.sin());
    let d_out = (p_local - q_core).length();
    if r >= ri_core && r <= ro_core && abs_rad <= alpha_core {
        let d_rad = (r - ri_core).min(ro_core - r);
        let d_ang = r * (alpha_core - abs_rad).sin().max(0.0);
        -d_rad.min(d_ang) - rc
    } else {
        d_out - rc
    }
}

/// Evaluates `SdfSample2d` for a constant-radius rounded annular pebble sector (`REQ-016-01`).
pub fn sdf_annular_rounded_sector_sample(
    pt: Vec2,
    center: Vec2,
    radii: (f32, f32),
    angles_deg: (f32, f32),
    corner_radius: f32,
) -> SdfSample2d {
    let distance = raw_annular_sector_dist(pt, center, radii, angles_deg, corner_radius);
    let eps = 0.25f32;
    let dx = raw_annular_sector_dist(
        pt + vec2(eps, 0.0),
        center,
        radii,
        angles_deg,
        corner_radius,
    ) - raw_annular_sector_dist(
        pt - vec2(eps, 0.0),
        center,
        radii,
        angles_deg,
        corner_radius,
    );
    let dy = raw_annular_sector_dist(
        pt + vec2(0.0, eps),
        center,
        radii,
        angles_deg,
        corner_radius,
    ) - raw_annular_sector_dist(
        pt - vec2(0.0, eps),
        center,
        radii,
        angles_deg,
        corner_radius,
    );
    SdfSample2d {
        distance,
        gradient: normalize_or_x(vec2(dx, dy)),
    }
}

fn raw_curved_stadium_arc_dist(
    pt: Vec2,
    center: Vec2,
    (r_in, r_out): (f32, f32),
    (start_deg, end_deg): (f32, f32),
) -> f32 {
    let r_mid = (r_in + r_out) * 0.5;
    let h_cap = ((r_out - r_in) * 0.5).max(1.0);
    let cap_deg = (h_cap / r_mid.max(1.0)).to_degrees();
    let mid_deg = (start_deg + end_deg) * 0.5;
    let half_span = ((end_deg - start_deg).abs() * 0.5 - cap_deg).max(0.5);
    let delta = pt - center;
    let ang_deg = delta.y.atan2(delta.x).to_degrees();
    let diff = shortest_angle_diff_deg(ang_deg, mid_deg);
    let clamped_rad = (mid_deg + diff.clamp(-half_span, half_span)).to_radians();
    let q = center + vec2(clamped_rad.cos() * r_mid, clamped_rad.sin() * r_mid);
    (pt - q).length() - h_cap
}

/// Evaluates `SdfSample2d` for a semicircular curved stadium arc capsule (`"↶ Undo"` & `"↷ Redo"`).
pub fn sdf_curved_stadium_arc_sample(
    pt: Vec2,
    center: Vec2,
    radii: (f32, f32),
    angles_deg: (f32, f32),
) -> SdfSample2d {
    let distance = raw_curved_stadium_arc_dist(pt, center, radii, angles_deg);
    let eps = 0.25f32;
    let dx = raw_curved_stadium_arc_dist(pt + vec2(eps, 0.0), center, radii, angles_deg)
        - raw_curved_stadium_arc_dist(pt - vec2(eps, 0.0), center, radii, angles_deg);
    let dy = raw_curved_stadium_arc_dist(pt + vec2(0.0, eps), center, radii, angles_deg)
        - raw_curved_stadium_arc_dist(pt - vec2(0.0, eps), center, radii, angles_deg);
    SdfSample2d {
        distance,
        gradient: normalize_or_x(vec2(dx, dy)),
    }
}

/// Evaluates `SdfSample2d` (signed distance + outward unit gradient) for an arbitrary closed
/// 2D polyline contour (`&[Vec2]`, flattened glyph contour or SVG icon path, `REQ-016-01.1`)
/// using pure `glam` segment projection and ray-casting winding sign.
pub fn sdf_closed_polyline_sample(pt: Vec2, contour: &[Vec2]) -> SdfSample2d {
    if contour.len() < 3 {
        return SdfSample2d {
            distance: f32::INFINITY,
            gradient: Vec2::X,
        };
    }
    let mut best_dist_sq = f32::INFINITY;
    let mut best_closest = contour[0];
    let mut is_inside = false;
    let n = contour.len();
    for i in 0..n {
        let a = contour[i];
        let b = contour[(i + 1) % n];
        let ab = b - a;
        let len_sq = ab.length_squared();
        let t = if len_sq > 1e-6 {
            ((pt - a).dot(ab) / len_sq).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let closest = a + ab * t;
        let dist_sq = (pt - closest).length_squared();
        if dist_sq < best_dist_sq {
            best_dist_sq = dist_sq;
            best_closest = closest;
        }
        if ((a.y > pt.y) != (b.y > pt.y)) && (pt.x < (b.x - a.x) * (pt.y - a.y) / (b.y - a.y) + a.x)
        {
            is_inside = !is_inside;
        }
    }
    let unsigned_d = best_dist_sq.max(0.0).sqrt();
    let signed_d = if is_inside { -unsigned_d } else { unsigned_d };
    let diff = pt - best_closest;
    let grad = if is_inside {
        -normalize_or_x(diff)
    } else {
        normalize_or_x(diff)
    };
    SdfSample2d {
        distance: signed_d,
        gradient: grad,
    }
}

/// C1-continuous polynomial smooth-minimum SDF union (`a ∪ b`) with exact chain-rule gradient.
pub fn sdf_smooth_union_with_grad(a: SdfSample2d, b: SdfSample2d, merge_k: f32) -> SdfSample2d {
    let k = merge_k.max(1e-5);
    let h = (0.5 + 0.5 * (b.distance - a.distance) / k).clamp(0.0, 1.0);
    let distance = b.distance * (1.0 - h) + a.distance * h - k * h * (1.0 - h);
    let gradient = normalize_or_x(b.gradient * (1.0 - h) + a.gradient * h);
    SdfSample2d { distance, gradient }
}

/// C1-continuous smooth subtraction (`a \ b`) with chain-rule gradient.
pub fn sdf_smooth_subtract_with_grad(a: SdfSample2d, b: SdfSample2d, merge_k: f32) -> SdfSample2d {
    let neg_b = SdfSample2d {
        distance: -b.distance,
        gradient: -b.gradient,
    };
    let u = sdf_smooth_union_with_grad(
        SdfSample2d {
            distance: -a.distance,
            gradient: -a.gradient,
        },
        neg_b,
        merge_k,
    );
    SdfSample2d {
        distance: -u.distance,
        gradient: -u.gradient,
    }
}

/// C1-continuous smooth intersection (`a ∩ b`) with chain-rule gradient.
pub fn sdf_smooth_intersect_with_grad(a: SdfSample2d, b: SdfSample2d, merge_k: f32) -> SdfSample2d {
    let u = sdf_smooth_union_with_grad(
        SdfSample2d {
            distance: -a.distance,
            gradient: -a.gradient,
        },
        SdfSample2d {
            distance: -b.distance,
            gradient: -b.gradient,
        },
        merge_k,
    );
    SdfSample2d {
        distance: -u.distance,
        gradient: -u.gradient,
    }
}

/// Extracts and triangulates the concave smooth-minimum metaball meniscus bridge (`d_union(p) <= 0`)
/// between two adjacent annular cushions using direct star-convex triangle-fan tessellation.
pub fn tessellate_meniscus_bridge(
    center: Vec2,
    (r_in, r_out, corner_r, smooth_k): (f32, f32, f32, f32),
    (deg_a, half_sweep_a, lift_a): (f32, f32, f32),
    (deg_b, half_sweep_b, lift_b): (f32, f32, f32),
) -> MeniscusMesh2d {
    let strength = ((lift_a + lift_b) * 0.5).clamp(0.0, 1.0);
    if strength <= 0.01 {
        return MeniscusMesh2d::default();
    }
    let diff = shortest_angle_diff_deg(deg_b, deg_a);
    let mid_deg = deg_a + diff * 0.5;
    let r_mid = (r_in + r_out) * 0.5;
    let r_half = ((r_out - r_in) * 0.42).max(2.0);
    let k_eff = smooth_k * (1.0 + strength);
    let bridge_center = center + Vec2::from_angle(mid_deg.to_radians()) * r_mid;
    let s_a = sdf_annular_rounded_sector_sample(
        bridge_center,
        center,
        (r_in, r_out),
        (deg_a, half_sweep_a),
        corner_r,
    );
    let s_b = sdf_annular_rounded_sector_sample(
        bridge_center,
        center,
        (r_in, r_out),
        (deg_b, half_sweep_b),
        corner_r,
    );
    let s_u = sdf_smooth_union_with_grad(s_a, s_b, k_eff);
    if s_u.distance >= k_eff {
        return MeniscusMesh2d::default();
    }

    let radial_axis = Vec2::from_angle(mid_deg.to_radians());
    let tang_axis = vec2(-radial_axis.y, radial_axis.x);
    let tang_span = (corner_r * (0.75 + 0.65 * strength)).max(2.0);
    let steps = 24usize;
    let max_d = r_half.hypot(tang_span).max(1.0);

    let mut positions = Vec::with_capacity(steps + 1);
    let mut core_weights = Vec::with_capacity(steps + 1);
    let mut indices = Vec::with_capacity(steps * 3);

    // Center vertex (index 0)
    positions.push(bridge_center);
    core_weights.push(1.0);

    for i in 0..steps {
        let theta = (i as f32 / steps as f32) * std::f32::consts::TAU;
        let c = theta.cos();
        let s = theta.sin();
        // Concave neck waist along the radial axis (hourglass meniscus profile)
        let waist = 1.0 - 0.35 * c * c + 0.25 * s * s;
        let local_r = r_half * c;
        let local_t = tang_span * s * waist;
        let p = bridge_center + radial_axis * local_r + tang_axis * local_t;
        positions.push(p);
        let w = (1.0 - ((p - bridge_center).length() / max_d)).clamp(0.15, 1.0);
        core_weights.push(w);

        let cur = (i + 1) as u32;
        let next = ((i + 1) % steps + 1) as u32;
        indices.extend_from_slice(&[0, cur, next]);
    }

    MeniscusMesh2d {
        positions,
        core_weights,
        indices,
    }
}
