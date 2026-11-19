# `vitrea` — UI-Agnostic 2D/3D Liquid Glass Optical & Kinematic Math Engine

[![Crates.io](https://img.shields.io/crates/v/vitrea.svg)](https://crates.io/crates/vitrea)
[![Documentation](https://docs.rs/vitrea/badge.svg)](https://docs.rs/vitrea)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)

**`vitrea`** is a pure-Rust, UI-framework-agnostic Model & Controller (MC) mathematics crate for **3D Liquid Glass UI optics, 2D/3D Signed Distance Fields (SDF), Snellius vector refraction, RGB chromatic dispersion, Schlick-Fresnel rim lighting, star-convex metaball meniscus triangulation, and area-preserving viscous droplet kinematics**.

It provides the complete mathematical and physical foundation required to build next-generation **refractive glassmorphic / spatial liquid-glass user interfaces** in any rendering backend (`egui`, `wgpu`, `vello`, `skia`, HTML5/WebGL canvas, or custom font/vector editors) without pulling in any UI toolkit or heavy path-tessellation dependencies.

---

## Why `vitrea`?

- **Zero UI-Framework & Zero Bloat Dependencies:** Depends **exclusively** on [`glam`](https://crates.io/crates/glam) (SIMD `Vec2`/`Vec3`) and [`serde`](https://crates.io/crates/serde). No `egui`, no `winit`, no `kurbo`, and no `lyon_tessellation`.
- **Universal 2D SDF + Outward Unit Gradient (`SdfSample2d`):**
  - Rounded capsules (`sdf_rounded_capsule_sample`)
  - Constant-radius rounded annular pebble sectors (`sdf_annular_rounded_sector_sample`)
  - Semicircular curved stadium arcs (`sdf_curved_stadium_arc_sample`)
  - Arbitrary closed 2D polyline contours (`sdf_closed_polyline_sample`) for flattened cubic/quadratic Bézier glyph outlines and SVG icons
  - Smooth-minimum CSG combinators with exact chain-rule gradients (`sdf_smooth_union_with_grad`, `sdf_smooth_subtract_with_grad`, `sdf_smooth_intersect_with_grad`)
- **Analytical 3D Dome Surface Normals & Physical Snellius Refraction:**
  - Lifts any 2D `SdfSample2d` into a 3D convex lens surface normal `N(p) = (nx, ny, nz)` (`dome_normal_3d_from_sdf`) guaranteed to have unit length (`||N(p)|| = 1`).
  - Exact 3D vector Snellius ray refraction (`refract_ray_snell_3d`) with Total Internal Reflection (TIR) reflection fallback and RGB wavelength chromatic dispersion (`refract_chromatic_rgb`).
  - Physical fifth-power Schlick-Fresnel dielectric rim reflectance combined with 3D point-light Blinn-Phong proximity glint (`evaluate_schlick_fresnel_and_blinn_phong`).
- **Area-Preserving Viscous Droplet Kinematics (`det(J) = 1.0`):**
  - Deforms 2D control vertices under velocity stretch and press squash (`deform_viscous_droplet_point`) while conserving 2D droplet surface area (`lambda_parallel * lambda_perp = 1.0`).
- **100% Safe Rust:** `#![forbid(unsafe_code)]`, `#![deny(missing_docs)]`, and verified with [`proptest`](https://crates.io/crates/proptest) invariant suites.

---

## Architecture: How to Build a Refractive Liquid-Glass UI Renderer with `vitrea`

`vitrea` implements the **Model & Controller (MC)** mathematics. Your **View / Renderer** layer (whether a GPU fragment shader, an `egui::epaint::Mesh` vertex builder, or a CPU rasterizer) turns `vitrea` into a complete refractive Liquid Glass UI in five deterministic steps:

```text
+-------------------------------------------------------------------------+
| 1. 2D Shape & Metaball SDF (vitrea::sdf)                                |
|    Evaluate d(p) and outward unit gradient ∇d(p) for capsules, radial   |
|    sectors, curved arcs, or closed glyph contours; blend nearby shapes  |
|    with C1 smooth-minimum union (sdf_smooth_union_with_grad).           |
+------------------------------------+------------------------------------+
                                     | SdfSample2d { distance, gradient }
                                     v
+-------------------------------------------------------------------------+
| 2. 3D Convex Dome Normal Lifting (vitrea::optics)                       |
|    Map bevel band d(p) in [-bevel_width_pt, 0] via Hermite profile      |
|    into unit 3D normal N(p) = (nx, ny, nz) with ||N(p)|| = 1.0.         |
+-----------------+-------------------------------------+-----------------+
                  |                                     |
                  v                                     v
+-----------------------------------+ +-----------------------------------+
| 3. Snellius Backdrop Refraction   | | 4. Schlick-Fresnel Specular Rim   |
|    & RGB Chromatic Dispersion     | |    & Cursor Proximity Glint       |
|    refract_chromatic_rgb()        | |    evaluate_schlick_fresnel_...() |
|    Sample blurred backdrop at     | |    Fifth-power grazing rim glow   |
|    [uv_R, uv_G, uv_B] for true    | |    + 3D Blinn-Phong pointer       |
|    lens bending & prismatic edge. | |    specular highlight.            |
+-----------------------------------+ +-----------------------------------+
                                     |
                                     v
+-------------------------------------------------------------------------+
| 5. Metaball Meniscus Mesh & Viscous Droplet Kinematics                  |
|    Triangulate concave hourglass bridges between adjacent controls      |
|    (tessellate_meniscus_bridge) and deform moving selection droplets    |
|    with area-preserving Squash & Stretch (deform_viscous_droplet_point, |
|    det(J) = 1.0).                                                       |
+-------------------------------------------------------------------------+
```

| Step | Renderer / View Responsibility | `vitrea` Primitives |
| :--- | :--- | :--- |
| **1. Contour & Metaball Field** | Sample 2D signed distance `d(p)` and unit gradient `∇d(p)` across control bounds or mesh rings. Fuse neighboring buttons/toolbars smoothly with `merge_k`. | `sdf_rounded_capsule_sample`, `sdf_annular_rounded_sector_sample`, `sdf_curved_stadium_arc_sample`, `sdf_closed_polyline_sample`, `sdf_smooth_union_with_grad` |
| **2. 3D Lens Normal** | Convert the 2D SDF sample and `bevel_width_pt` (`8.0pt` default) into a 3D outward unit normal `N(p)`. | `dome_normal_3d_from_sdf` |
| **3. Backdrop Refraction & Dispersion** | Offset backdrop texture coordinates using 3D Snell's Law (`ior_glass = 1.48`) or per-channel RGB dispersion (`[1.474, 1.480, 1.488]`). | `refract_ray_snell_3d`, `refract_chromatic_rgb`, `LiquidGlassOpticalParams` |
| **4. Specular Rim & Proximity Light** | Modulate perimeter rim alpha/luminance using fifth-power Schlick-Fresnel reflectance and optional cursor coordinates. | `evaluate_schlick_fresnel_and_blinn_phong` |
| **5. Meniscus Bridges & Viscous Motion** | Emit triangle-fan meshes for concave liquid bridges between nearby segments and apply area-preserving velocity deformation (`det(J) = 1.0`). | `tessellate_meniscus_bridge`, `MeniscusMesh2d`, `deform_viscous_droplet_point`, `DualSpringMorphController` |

---

## Quick Start

Add `vitrea` to your `Cargo.toml`:

```toml
[dependencies]
vitrea = "0.1"
glam = "0.29"
```

### Evaluating a 3D Liquid Glass Lens over a 2D Capsule or Glyph Contour

```rust
use glam::vec2;
use vitrea::{
    dome_normal_3d_from_sdf, evaluate_schlick_fresnel_and_blinn_phong,
    refract_chromatic_rgb, sdf_rounded_capsule_sample, LiquidGlassOpticalParams,
};

let params = LiquidGlassOpticalParams::default();

// 1. Sample the 2D Signed Distance Field and outward gradient near the capsule rim
let pt = vec2(136.0, 100.0);
let sample = sdf_rounded_capsule_sample(pt, vec2(100.0, 100.0), vec2(40.0, 20.0), 12.0);
assert!(sample.distance < 0.0); // Inside the capsule

// 2. Lift the 2D SDF sample into a 3D unit dome surface normal N = (nx, ny, nz)
let normal_3d = dome_normal_3d_from_sdf(sample, params.bevel_width_pt);
assert!((normal_3d.length() - 1.0).abs() < 1e-4);

// 3. Refract background sample coordinates with RGB chromatic dispersion (Red, Green, Blue)
let [uv_r, uv_g, uv_b] = refract_chromatic_rgb(
    pt,
    normal_3d,
    params.dome_thickness_pt,
    params.ior_dispersion_rgb,
);
assert!((uv_b - pt).length() > (uv_r - pt).length());

// 4. Compute physical Schlick-Fresnel rim reflectance + cursor proximity specular glint
let rim_highlight = evaluate_schlick_fresnel_and_blinn_phong(
    pt,
    normal_3d,
    Some(vec2(148.0, 96.0)),
    72.0,
    params.ior_glass,
);
assert!((0.0..=1.0).contains(&rim_highlight));
```

---

## Classical Physics & Mathematical Foundations

`vitrea` is a clean-room implementation built strictly on classical optics, analytical differential geometry, and continuum mechanics literature:

1. **Snell's Law of Refraction (Willebrord Snellius, 1621):**
   3D vector refraction `I.refract(N, eta_1 / eta_2)` across a curved dielectric interface (`eta_glass = 1.48`), with exact Total Internal Reflection (TIR) fallback (`I.reflect(N)`).
2. **Cauchy Dispersion & Chromatic Aberration (Augustin-Louis Cauchy, 1836):**
   Wavelength-dependent refractive indices (`eta_R = 1.474`, `eta_G = 1.480`, `eta_B = 1.488`) bending shorter blue wavelengths more strongly than longer red wavelengths at curved lens bevels.
3. **Fresnel Equations (1821) & Schlick's Approximation (Christophe Schlick, 1994):**
   Unpolarized dielectric normal-incidence reflectance `F0 = ((eta - 1) / (eta + 1))^2 ≈ 0.0375` and fifth-power grazing rim reflectance `F(cos_theta) = F0 + (1 - F0) * (1 - cos_theta)^5`.
4. **Blinn-Phong Specular Reflection Model (Jim Blinn, 1977):**
   3D halfway-vector specular proximity glint `max(N · H, 0)^8` attenuated by inverse-square cursor distance.
5. **Signed Distance Fields & Polynomial Smooth Minimum (Inigo Quilez, 2008–2020):**
   Exact 2D Euclidean distance fields and `C1`-continuous polynomial smooth-minimum union `smin(d_a, d_b, k)` with analytical chain-rule gradient blending.
6. **Isochoric 2D Continuum Kinematics:**
   Area-preserving longitudinal stretch `lambda_parallel` and transverse compression `lambda_perp = 1 / lambda_parallel` satisfying `det(J) = lambda_parallel * lambda_perp = 1.0`.

> **Clean-Room & Independence Notice:** `vitrea` is an independent mathematical and physical optics library derived from first-principles classical mechanics and optics literature. It is not affiliated with, endorsed by, or derived from any proprietary operating system or UI framework vendor.

---

## License

Licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or <http://www.apache.org/licenses/LICENSE-2.0>)
- MIT license ([LICENSE-MIT](LICENSE-MIT) or <http://opensource.org/licenses/MIT>)

at your option.
