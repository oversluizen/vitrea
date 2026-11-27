//! Universal 2D Signed Distance Field (SDF), Analytical & Chain-Rule Gradient Engine,
//! Closed-Polyline Contour SDF, and Star-Convex Meniscus Triangulation (`vitrea::sdf`).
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
//! assert!(merged.distance < 0.0 && (merged.gradient.length() - 1.0).abs() < 1e-4);
//! ```

use glam::{vec2, Vec2};
use serde::{Deserialize, Serialize};

/// 2D Signed Distance Field evaluation containing signed Euclidean distance `d(p)`
/// (negative inside, zero on boundary, positive outside) and outward unit gradient `∇d(p)`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SdfSample2d {
    /// Signed Euclidean distance `d(p)` in logical points.
    pub distance: f32,
    /// Outward 2D unit gradient `∇d(p) = (∂d/∂x, ∂d/∂y)`.
    pub gradient: Vec2,
}

impl SdfSample2d {
    #[inline]
    const fn negated(self) -> Self {
        Self {
            distance: -self.distance,
            gradient: vec2(-self.gradient.x, -self.gradient.y),
        }
    }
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
    v.try_normalize().unwrap_or(Vec2::X)
}

#[inline]
fn shortest_angle_diff_deg(a_deg: f32, b_deg: f32) -> f32 {
    (a_deg - b_deg + 180.0).rem_euclid(360.0) - 180.0
}

/// Evaluates [`SdfSample2d`] for a rounded capsule centered at `center` with `half_extents` and `corner_radius`
/// using closed-form analytical distance and outward unit gradient (single pass, zero finite-difference overhead).
#[inline]
pub fn sdf_rounded_capsule_sample(
    pt: Vec2,
    center: Vec2,
    half_extents: Vec2,
    corner_radius: f32,
) -> SdfSample2d {
    let r = corner_radius.clamp(0.0, half_extents.x.min(half_extents.y));
    let rel = pt - center;
    let sx = if rel.x >= 0.0 { 1.0 } else { -1.0 };
    let sy = if rel.y >= 0.0 { 1.0 } else { -1.0 };
    let q = rel.abs() - (half_extents - Vec2::splat(r));
    let q_pos = q.max(Vec2::ZERO);
    let out_len = q_pos.length();
    let inside = q.x.max(q.y).min(0.0);
    let local_g = if out_len > 1e-6 {
        q_pos / out_len
    } else if q.x >= q.y {
        Vec2::X
    } else {
        Vec2::Y
    };
    SdfSample2d {
        distance: out_len + inside - r,
        gradient: vec2(local_g.x * sx, local_g.y * sy),
    }
}

#[inline]
fn raw_supercircle_dist(pt: Vec2, center: Vec2, half_extents: Vec2, corner_radius: f32) -> f32 {
    let min_ext = half_extents.x.min(half_extents.y).max(0.0);
    let r = corner_radius.clamp(0.0, min_ext);
    if r <= 1e-6 {
        let q = (pt - center).abs() - half_extents;
        return q.max(Vec2::ZERO).length() + q.x.max(q.y).min(0.0);
    }
    let is_circ = ((r - 0.65 * min_ext) / (0.35 * min_ext).max(1e-5)).clamp(0.0, 1.0);
    let r0 = (r * 1.528_664_8).max(1e-6);
    let r_box = r0 + (r - r0) * is_circ;
    let rel_abs = (pt - center).abs();
    let q_box = rel_abs - (half_extents - Vec2::splat(r_box));
    let u = ((rel_abs - (half_extents - Vec2::splat(r0))) / r0).max(Vec2::ZERO);
    let r_len = u.length();
    let u_max = u.x.max(u.y);
    let m = if u_max > 1e-6 {
        (u.x.min(u.y) / u_max).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let poly = (((-0.926_054 * m + 3.156_009_7) * m - 3.641_22) * m + 1.268_029_6) * m + 0.268_531;
    let denom = (1.0 - m * m * r_len.clamp(0.0, 1.0) * poly).max(1e-4);
    let d_sc = r_len + 1.0 - 1.0 / denom;
    let u_circ = (u * 1.528_664_8 - Vec2::splat(0.528_664_8)).max(Vec2::ZERO);
    let d_circ = u_circ.length() * 0.654_165_6 + 0.345_834_4;
    let d_norm = d_sc + (d_circ - d_sc) * is_circ - 1.0;
    q_box.x.max(q_box.y).min(0.0) + r0 * d_norm
}

/// Evaluates Apple Tahoe's G2 continuous-curvature 4th-degree rational `supercircle_sdf`
/// (`_ZN2CA3OGL5Metal12ShaderUtils_IfE15supercircle_sdfEDv2_fS4_fS4_`, `qc_mod_3.ll` lines 956–1043, `REQ-VITREA-09.1`).
#[inline]
#[must_use]
pub fn sdf_supercircle_sample(
    pt: Vec2,
    center: Vec2,
    half_extents: Vec2,
    corner_radius: f32,
) -> SdfSample2d {
    let distance = raw_supercircle_dist(pt, center, half_extents, corner_radius);
    let eps = 0.125f32;
    let dx = raw_supercircle_dist(pt + vec2(eps, 0.0), center, half_extents, corner_radius)
        - raw_supercircle_dist(pt - vec2(eps, 0.0), center, half_extents, corner_radius);
    let dy = raw_supercircle_dist(pt + vec2(0.0, eps), center, half_extents, corner_radius)
        - raw_supercircle_dist(pt - vec2(0.0, eps), center, half_extents, corner_radius);
    SdfSample2d {
        distance,
        gradient: normalize_or_x(vec2(dx, dy)),
    }
}

/// Evaluates Apple Tahoe's 4th-degree `erf` Gaussian shadow mask from `QuartzCore` `glass_background_base`
/// (`qc_mod_3.ll` lines 99–116, `REQ-VITREA-09.2`).
#[inline]
#[must_use]
pub fn gaussian_erf_shadow_mask(d_shadow: f32, inv_radius: f32) -> f32 {
    let u = 4.0 * (0.25 * d_shadow * inv_radius + 0.5).clamp(0.0, 1.0) - 2.0;
    let u2 = u * u;
    let p = -0.560_546_9 + u2 * (0.168_212_89 + u2 * (-0.033_264_16 + 0.002_954_48 * u2));
    (0.5 + u * p).clamp(0.0, 1.0)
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
    let abs_rad = shortest_angle_diff_deg(ang_deg, center_deg)
        .abs()
        .to_radians();
    let alpha_rad = half_sweep_deg.max(1.0).to_radians();
    let rc = corner_radius.clamp(0.0, ((r_out - r_in) * 0.25).max(1.0));
    let ri_core = r_in + rc;
    let ro_core = (r_out - rc).max(ri_core + 0.5);
    let r_clamped = r.clamp(ri_core, ro_core);
    let ang_shrink = (rc / r_clamped.max(1.0)).min(alpha_rad * 0.5);
    let alpha_core = (alpha_rad - ang_shrink).max(0.0);

    let (sin_abs, cos_abs) = abs_rad.sin_cos();
    let p_local = vec2(r * cos_abs, r * sin_abs);
    let (sin_c, cos_c) = abs_rad.min(alpha_core).sin_cos();
    let q_core = vec2(r_clamped * cos_c, r_clamped * sin_c);
    if r >= ri_core && r <= ro_core && abs_rad <= alpha_core {
        let d_rad = (r - ri_core).min(ro_core - r);
        let d_ang = r * (alpha_core - abs_rad).sin().max(0.0);
        -d_rad.min(d_ang) - rc
    } else {
        (p_local - q_core).length() - rc
    }
}

/// Evaluates [`SdfSample2d`] for a constant-radius rounded annular pebble sector (`REQ-016-01`).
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

/// Evaluates [`SdfSample2d`] for a semicircular curved stadium arc capsule (`"↶ Undo"` & `"↷ Redo"`)
/// via single-pass centerline arc projection and analytical outward normal (`REQ-VITREA-07.1`).
#[inline]
pub fn sdf_curved_stadium_arc_sample(
    pt: Vec2,
    center: Vec2,
    (r_in, r_out): (f32, f32),
    (start_deg, end_deg): (f32, f32),
) -> SdfSample2d {
    let r_mid = (r_in + r_out) * 0.5;
    let h_cap = ((r_out - r_in) * 0.5).max(1.0);
    let cap_deg = (h_cap / r_mid.max(1.0)).to_degrees();
    let mid_deg = (start_deg + end_deg) * 0.5;
    let half_span = ((end_deg - start_deg).abs() * 0.5 - cap_deg).max(0.5);
    let delta = pt - center;
    let ang_deg = delta.y.atan2(delta.x).to_degrees();
    let diff = shortest_angle_diff_deg(ang_deg, mid_deg);
    let clamped_rad = (mid_deg + diff.clamp(-half_span, half_span)).to_radians();
    let (sin_a, cos_a) = clamped_rad.sin_cos();
    let radial_dir = vec2(cos_a, sin_a);
    let dq = pt - (center + radial_dir * r_mid);
    let d_len = dq.length();
    SdfSample2d {
        distance: d_len - h_cap,
        gradient: if d_len > 1e-6 { dq / d_len } else { radial_dir },
    }
}

/// Evaluates [`SdfSample2d`] for an arbitrary closed 2D polyline contour (`&[Vec2]`)
/// using segment projection and ray-casting winding sign.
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
    let sign = if is_inside { -1.0 } else { 1.0 };
    SdfSample2d {
        distance: sign * unsigned_d,
        gradient: normalize_or_x(pt - best_closest) * sign,
    }
}

/// C1-continuous polynomial smooth-minimum SDF union (`a ∪ b`) with Apple `CASDFLayer` gradient-dot-product weighting
/// (`_ZN2CA3OGL5Metal12ShaderUtils_IDhE9sdf_unionEDv4_DhS4_Dh`, `qc_mod_0.ll` lines 5697–5733, `REQ-VITREA-09.4`).
#[inline]
pub fn sdf_smooth_union_with_grad(a: SdfSample2d, b: SdfSample2d, merge_k: f32) -> SdfSample2d {
    let k_eff = (0.5 - 0.5 * a.gradient.dot(b.gradient)).clamp(0.0, 1.0) * merge_k;
    if k_eff <= 1e-5 {
        return if a.distance <= b.distance { a } else { b };
    }
    let h = (0.5 + 0.5 * (b.distance - a.distance) / k_eff).clamp(0.0, 1.0);
    let inv_h = 1.0 - h;
    SdfSample2d {
        distance: b.distance * inv_h + a.distance * h - k_eff * h * inv_h,
        gradient: normalize_or_x(b.gradient * inv_h + a.gradient * h),
    }
}

/// C1-continuous smooth subtraction (`a \ b`) with chain-rule gradient.
#[inline]
pub fn sdf_smooth_subtract_with_grad(a: SdfSample2d, b: SdfSample2d, merge_k: f32) -> SdfSample2d {
    sdf_smooth_union_with_grad(a.negated(), b.negated(), merge_k).negated()
}

/// C1-continuous smooth intersection (`a ∩ b`) with chain-rule gradient.
#[inline]
pub fn sdf_smooth_intersect_with_grad(a: SdfSample2d, b: SdfSample2d, merge_k: f32) -> SdfSample2d {
    sdf_smooth_union_with_grad(a.negated(), b.negated(), merge_k).negated()
}

/// Extracts and triangulates the concave smooth-minimum metaball meniscus bridge (`d_union(p) <= 0`)
/// between two adjacent annular cushions using star-convex triangle-fan tessellation.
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
    let mid_deg = deg_a + shortest_angle_diff_deg(deg_b, deg_a) * 0.5;
    let radial_axis = Vec2::from_angle(mid_deg.to_radians());
    let r_mid = (r_in + r_out) * 0.5;
    let r_half = ((r_out - r_in) * 0.42).max(2.0);
    let k_eff = smooth_k * (1.0 + strength);
    let bridge_center = center + radial_axis * r_mid;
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
    if sdf_smooth_union_with_grad(s_a, s_b, k_eff).distance >= k_eff {
        return MeniscusMesh2d::default();
    }

    let tang_axis = vec2(-radial_axis.y, radial_axis.x);
    let tang_span = (corner_r * (0.75 + 0.65 * strength)).max(2.0);
    let steps = 24usize;
    let inv_max_d = 1.0 / r_half.hypot(tang_span).max(1.0);
    let mut positions = Vec::with_capacity(steps + 1);
    let mut core_weights = Vec::with_capacity(steps + 1);
    let mut indices = Vec::with_capacity(steps * 3);
    positions.push(bridge_center);
    core_weights.push(1.0);

    for i in 0..steps {
        let (s, c) = ((i as f32 / steps as f32) * std::f32::consts::TAU).sin_cos();
        let waist = 1.0 - 0.35 * c * c + 0.25 * s * s;
        let offset = radial_axis * (r_half * c) + tang_axis * (tang_span * s * waist);
        positions.push(bridge_center + offset);
        core_weights.push((1.0 - offset.length() * inv_max_d).clamp(0.15, 1.0));
        indices.extend_from_slice(&[0, (i + 1) as u32, ((i + 1) % steps + 1) as u32]);
    }

    MeniscusMesh2d {
        positions,
        core_weights,
        indices,
    }
}
