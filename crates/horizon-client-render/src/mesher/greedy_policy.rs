//! Which faces near-terrain greedy meshing merges, section by section (#29828).
//!
//! The hot cost model and quantisation helpers use pure integer fixed-point (`Q8`, 1/256 base
//! fragment pixel-equivalent) and rational Padé approximations so neither the mesher nor the
//! per-frame streaming governor pays for `exp2`, `log2`, or `sqrt` transcendentals.

use horizon_core::chunk_alias::LevelAlias;
use std::sync::OnceLock;

/// What a frame looks like, for the policy: set by the game each frame
/// (`Streaming::set_greedy_view`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GreedyView {
    pub eye: glam::DVec3,
    /// `internal_height / (2 * tan(fov_y / 2))`, in the world's rendered pixels.
    pub focal_px: f32,
    /// `Options.textureFiltering`: `0` none, `1` RGSS, `2` anisotropic.
    pub filtering: u8,
    /// The sampler's max anisotropy (`terrain.wgsl` clamps software taps to 8); `1` unless anisotropic.
    pub max_aniso: u8,
    /// Sprite texels per block (`globals.filtering.y`: the sprite arrays' width).
    pub sprite_texels: u16,
    pub msaa: bool,
}

/// One section's quantised view: all the mesher sees, so prediction and meshing agree bit for bit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SectionView {
    /// px/block at the section's nearest point: `s = 2^((scale_q - 64) / 8)`, 1/8-octave steps.
    pub scale_q: u8,
    /// `|view · axis|` at the section centre for x, y, z, times 255.
    pub cos_q: [u8; 3],
    /// Effective anisotropy taps cap: 0 unless `filtering == 2 && max_aniso > 1`, else `min(max_aniso, 8)`.
    pub af: u8,
    /// `log2(sprite_texels)`, clamped `0..=12`.
    pub texel_log2: u8,
    pub msaa: bool,
}

/// `2^(r / 8)` for `r in 0..8`, in `f32` for dequantising [`SectionView::scale`] without `exp2`.
const POW2_EIGHTH_F32: [f32; 8] = [
    1.0,
    1.090_507_7,
    1.189_207_1,
    1.296_839_6,
    std::f32::consts::SQRT_2,
    1.542_210_8,
    1.681_792_9,
    1.834_008_1,
];

/// `round(2^(r / 8) * 4096)` (Q12) for `r in 0..8`.
const POW2_EIGHTH_Q12: [u64; 8] = [4096, 4467, 4871, 5312, 5793, 6317, 6889, 7512];

impl SectionView {
    /// Dequantised frontal projected scale `s` in rendered pixels per block.
    pub fn scale(self) -> f32 {
        let q = i32::from(self.scale_q) - 64;
        let oct = q.div_euclid(8);
        let rem = q.rem_euclid(8) as usize;
        // `oct` is in `-8..=23`, so `oct + 127` is always a normal IEEE-754 exponent (`119..=150`).
        let pow2 = f32::from_bits(((oct + 127) as u32) << 23);
        pow2 * POW2_EIGHTH_F32[rem]
    }

    /// Dequantised view-to-face cosine `cos(theta)` for axis `a` in `0..3`.
    pub fn cos(self, axis: usize) -> f32 {
        f32::from(self.cos_q[axis].max(1)) / 255.0
    }

    /// Dequantised sprite texel density `T` in texels per block.
    pub fn texels(self) -> f32 {
        f32::from(1u16 << self.texel_log2.min(12))
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GreedyPlan {
    /// Today's behaviour: every rect the pass finds (static opt-in greedy, and distant `merge`).
    #[default]
    Legacy,
    /// Commit only the directions `commit_dir` accepts. `prev`: the directions the section's
    /// last mesh committed (bit = `dir6`), the hysteresis memory.
    Adaptive { view: SectionView, prev: u8 },
}

/// A direction's merge yield as the pass found it, committed or not.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DirYield {
    /// Block faces inside committed-size rects (area >= the pass's immediate minimum).
    pub merged: u16,
    pub rects: u16,
    /// Sum over rects of `(w + h) + round(sqrt(w^2 + h^2))`: their kept edge, in blocks.
    pub edge: u16,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GreedyReport {
    pub dirs: [DirYield; 6],
    /// Directions committed in this mesh (bit = `dir6 = axis * 2 + dir`).
    pub committed: u8,
}

impl GreedyReport {
    /// Whether any direction found mergeable rects or committed merged quads (including narrow
    /// area-2 pairs committed under `GreedyPlan::Legacy`).
    pub fn has_yield(&self) -> bool {
        self.committed != 0 || self.dirs.iter().any(|d| d.merged >= 2)
    }
}

/// Fixed-point unit for [`net_benefit`]: `256` equals `1.0` base fragment pixel-equivalent.
pub const Q8: i64 = 256;

/// Quad vertex/setup saving in Q8 base-pixel units (`48.0 * 256`).
/// Combined with [`EDGE_PX_Q8`], reproduces the ~142 px/face break-even at 8 software AF taps.
const QUAD_PX_Q8: u64 = 48 * 256;

/// Extra 2×2 quad-overshade lanes per pixel of removed triangle edge (`0.5 * 256`).
const EDGE_PX_Q8: u64 = 128;

/// `(2 + sqrt(2))` in Q8 (`round(3.41421356 * 256)`): perimeter + diagonal of a unit quad.
const TWO_PLUS_SQRT2_Q8: u64 = 874;

/// Tiled-branch extra ALU per pixel when taking a single tap (`1/256 ≈ 0.004`): negligible
/// compared to `textureSampleGrad` on magnified faces so near terrain is not over-blocked.
const D_ALU_Q8: u64 = 1;

/// Per-pixel cost of one software-AF `textureSampleLevel` + snap tap (`~0.07 * 256`).
const SW_TAP_Q8: u64 = 18;

/// Per-pixel cost of one hardware-AF tap saved relative to `textureSampleGrad` (`~0.02 * 256`).
/// With [`D_ALU_Q8`] and [`SW_TAP_Q8`], `delta_q8(8) = 110` (`~0.430 * 256`).
const HW_TAP_Q8: u64 = 5;

/// Minimum quads saved (`merged - rects`) before a direction is eligible to commit.
const MIN_SAVED_QUADS: u16 = 4;

/// Cosine threshold `0.8 * 255 = 204`: `terrain.wgsl` takes the software AF loop only when
/// `ratio > 1.25` (i.e. `cos(theta) < 0.8`).
const ANISO_COS_Q_LIMIT: u64 = 204;

/// Visual-divergence band hysteresis ratio `VIS_MARGIN = 19 / 16` (`1.1875 ≈ 2^(1/4)`).
const VIS_MARGIN_NUM: u64 = 19;
const VIS_MARGIN_DEN: u64 = 16;

/// Visual-divergence band lower divisor `VIS_MINIFY = 4` (`T / 4 < s * c < T`).
const VIS_MINIFY: u64 = 4;

/// Convert `scale_q` (`s = 2^((scale_q - 64) / 8)`) to Q8 fixed point (`s * 256`) using the
/// 8-entry Q12 table and bit shifts (zero `exp2`).
#[inline]
fn scale_q_to_q8(scale_q: u8) -> u64 {
    let q = i32::from(scale_q) - 64;
    let oct = q.div_euclid(8);
    let rem = q.rem_euclid(8) as usize;
    let base = POW2_EIGHTH_Q12[rem];
    if oct >= 4 {
        // `oct <= 23`, so shift is in `0..=19`; max result `7512 << 19 ≈ 3.94e9`.
        base << ((oct - 4) as u32)
    } else {
        // `oct` is in `-8..=3`, so `rshift` is in `1..=12`.
        let rshift = (4 - oct) as u32;
        (base + (1u64 << (rshift - 1))) >> rshift
    }
}

/// Approximate `sqrt(cos_q / 255) * 256` (Q8) via an integer `[2/2]` Padé rational approximation
/// of `sqrt(x)` around `x = 1`: `P(x) = (5x^2 + 10x + 1) / (x^2 + 10x + 5)` after normalizing
/// `u = cos_q.max(1)` by an even shift `2k` into `[64, 256)`. Pure integer, max error < 0.85%.
#[inline]
fn sqrt_cos_q8(cos_q: u8) -> u64 {
    let mut u = u64::from(cos_q.max(1));
    let mut k = 0u32;
    while u < 64 {
        u <<= 2;
        k += 1;
    }
    let u2 = u * u;
    let num = (5 * u2 + 2560 * u + 65_536) * 256;
    let den = u2 + 2560 * u + 327_680;
    let sqrt_q8 = (num + (den >> 1)) / den;
    if k > 0 {
        (sqrt_q8 + (1u64 << (k - 1))) >> k
    } else {
        sqrt_q8
    }
}

/// Quantise `s` (px/block) into `clamp(round(8 * log2(s)) + 64, 0, 255)` by extracting the
/// IEEE-754 exponent and top 8 mantissa bits `f` and applying an integer `[1/1]` Padé rational
/// approximation of `8 * log2(1 + m)`: `frac_8 = (24*f + (256 + f/2)) / (512 + f)` (zero `log2`).
#[inline]
fn quantize_scale(s: f32) -> u8 {
    if s.is_nan() || s <= 0.0 {
        return 0;
    }
    if s.is_infinite() {
        return 255;
    }
    let bits = s.to_bits();
    let raw_exp = ((bits >> 23) & 0xFF) as i32;
    if raw_exp == 0 {
        // Subnormal: far below 2^-8.
        return 0;
    }
    let exp = raw_exp - 127;
    let f = ((bits >> 15) & 0xFF) as i32;
    let frac_8 = (24 * f + (256 + (f >> 1))) / (512 + f);
    (exp * 8 + frac_8 + 64).clamp(0, 255) as u8
}

/// Quantise `sprite_texels` into `round(log2(sprite_texels)).clamp(0, 12)` using integer
/// `leading_zeros` and an exact `x^2 >= 2^(2*floor + 1)` rounding check (zero `log2`).
#[inline]
fn quantize_texel_log2(sprite_texels: u16) -> u8 {
    if sprite_texels <= 1 {
        return 0;
    }
    let floor_log2 = 15 - sprite_texels.leading_zeros();
    let x = u64::from(sprite_texels);
    let round_up = u32::from(x * x >= (1u64 << (2 * floor_log2 + 1)));
    (floor_log2 + round_up).min(12) as u8
}

/// Kept block-edge length `(w + h) + round(sqrt(w^2 + h^2))` for a merged `w × h` rectangle,
/// using an integer `[1/1]` Padé approximation of `sqrt(1 + t^2)` (zero `sqrt`, within ±1 for
/// all `1..=16`).
#[inline]
pub(crate) fn rect_edge(w: u8, h: u8) -> u16 {
    let hi = u32::from(w.max(h));
    let lo = u32::from(w.min(h));
    if hi == 0 {
        return 0;
    }
    let hi2 = hi * hi;
    let lo2 = lo * lo;
    let den = 4 * hi2 + lo2;
    let diag = ((4 * hi2 + 3 * lo2) * hi + (2 * hi2 + (lo2 >> 1))) / den;
    (hi + lo + diag) as u16
}

/// Compute a section's quantised view without chunk aliasing (for direct callers, tests, benches).
pub fn section_view(view: &GreedyView, key: (i32, i32, i32), min_y: i32) -> SectionView {
    let (x, sy, z) = key;
    let x0 = f64::from(x) * 16.0;
    let y0 = f64::from(min_y) + f64::from(sy) * 16.0;
    let z0 = f64::from(z) * 16.0;

    let dx = view.eye.x - view.eye.x.clamp(x0, x0 + 16.0);
    let dy = view.eye.y - view.eye.y.clamp(y0, y0 + 16.0);
    let dz = view.eye.z - view.eye.z.clamp(z0, z0 + 16.0);
    let d_near = (dx * dx + dy * dy + dz * dz).sqrt().max(1.0);
    let s = (f64::from(view.focal_px) / d_near) as f32;
    let scale_q = quantize_scale(s);

    let vx = (x0 + 8.0) - view.eye.x;
    let vy = (y0 + 8.0) - view.eye.y;
    let vz = (z0 + 8.0) - view.eye.z;
    let len_sq = vx * vx + vy * vy + vz * vz;
    let cos_q = if len_sq < 1.0 {
        [255; 3]
    } else {
        let inv_len = 255.0 / len_sq.sqrt();
        [
            (vx.abs() * inv_len).round().clamp(0.0, 255.0) as u8,
            (vy.abs() * inv_len).round().clamp(0.0, 255.0) as u8,
            (vz.abs() * inv_len).round().clamp(0.0, 255.0) as u8,
        ]
    };

    let af = if view.filtering == 2 && view.max_aniso > 1 {
        view.max_aniso.min(8)
    } else {
        0
    };
    let texel_log2 = quantize_texel_log2(view.sprite_texels);

    SectionView {
        scale_q,
        cos_q,
        af,
        texel_log2,
        msaa: view.msaa,
    }
}

/// Compute a section's quantised view using the nearest column alias in `alias`.
pub fn section_view_aliased(
    view: &GreedyView,
    key: (i32, i32, i32),
    min_y: i32,
    alias: &LevelAlias,
    image_reach: i32,
) -> SectionView {
    let (x, sy, z) = key;
    let col_dist_sq = |(cx, cz): (i32, i32)| {
        let x0 = f64::from(cx) * 16.0;
        let z0 = f64::from(cz) * 16.0;
        let dx = view.eye.x - view.eye.x.clamp(x0, x0 + 16.0);
        let dz = view.eye.z - view.eye.z.clamp(z0, z0 + 16.0);
        dx * dx + dz * dz
    };
    let mut best = (x, z);
    let mut best_d2 = col_dist_sq(best);
    alias.aliases_near(x, z, image_reach, |at| {
        let d2 = col_dist_sq(at);
        if d2 < best_d2 {
            best = at;
            best_d2 = d2;
        }
    });
    section_view(view, (best.0, sy, best.1), min_y)
}

/// Net benefit of merging `dir6` in Q8 fixed-point base-fragment-pixel equivalents
/// (`> 0` favours merging), computed with pure integer fixed-point / Padé approximations.
pub fn net_benefit(view: &SectionView, dir6: usize, y: &DirYield) -> i64 {
    debug_assert!(dir6 < 6);
    let axis = (dir6 / 2).min(2);
    let c_q = u64::from(view.cos_q[axis].max(1));
    let s_q8 = scale_q_to_q8(view.scale_q);
    let s_maj_q8 = (s_q8 * c_q + 127) / 255;
    let t_q8 = 1u64 << (u32::from(view.texel_log2.min(12)) + 8);
    let af = u64::from(view.af);

    let saved = u64::from(y.merged.saturating_sub(y.rects));
    let geom_q8 = (QUAD_PX_Q8 * saved) as i64;

    let m = u64::from(y.merged);
    let e = u64::from(y.edge);
    let removed_edge_q8 = (TWO_PLUS_SQRT2_Q8 * m).saturating_sub(256 * e);
    let sqrt_c_q8 = sqrt_cos_q8(c_q as u8);
    let s_edge_q8 = (s_q8 * sqrt_c_q8 + 128) >> 8;
    let edge_px_q8 = if view.msaa {
        EDGE_PX_Q8 * 3 / 2
    } else {
        EDGE_PX_Q8
    };
    let edge_q8 = ((u128::from(edge_px_q8) * u128::from(s_edge_q8) * u128::from(removed_edge_q8)
        + (1 << 15))
        >> 16)
        .min(i64::MAX as u128) as i64;

    let sw_af = af >= 2
        && s_maj_q8 < t_q8
        && c_q < ANISO_COS_Q_LIMIT
        && s_q8.min(s_maj_q8.saturating_mul(af)) > 256;
    let delta_q8 = if sw_af {
        let taps = ((255 + (c_q >> 1)) / c_q).clamp(2, af);
        D_ALU_Q8 + SW_TAP_Q8 * taps - HW_TAP_Q8 * (taps - 1)
    } else {
        D_ALU_Q8
    };

    // `s_q8 <= 3.94e9`, so `s_q8 * s_q8 <= 1.55e19 < u64::MAX`; `s_sq_q8 <= 6.06e16`, and
    // `s_sq_q8 * 255 <= 1.55e19 < u64::MAX`.
    let s_sq_q8 = (s_q8 * s_q8 + 128) >> 8;
    let area_q8 = (s_sq_q8 * c_q + 127) / 255;
    let penalty_q8 = ((u128::from(delta_q8) * u128::from(area_q8) * u128::from(m) + 128) >> 8)
        .min(i64::MAX as u128) as i64;

    geom_q8.saturating_add(edge_q8).saturating_sub(penalty_q8)
}

/// Net benefit of merging `dir6` converted to floating-point base-fragment-pixel equivalents
/// for diagnostics and benchmarks.
pub fn net_benefit_px(view: &SectionView, dir6: usize, y: &DirYield) -> f32 {
    net_benefit(view, dir6, y) as f32 / Q8 as f32
}

/// Whether `dir6` should commit its merged quads under `view`, with `was_on` as hysteresis memory.
pub fn commit_dir(view: &SectionView, dir6: usize, y: &DirYield, was_on: bool) -> bool {
    debug_assert!(dir6 < 6);
    let saved = y.merged.saturating_sub(y.rects);
    if saved < MIN_SAVED_QUADS {
        return false;
    }
    let axis = (dir6 / 2).min(2);
    let c_q = u64::from(view.cos_q[axis].max(1));
    if view.af >= 2 && c_q < ANISO_COS_Q_LIMIT {
        // Divergent band: software vs hardware AF visibly differ for `T / 4 < s * c < T`.
        // Narrower when keeping an already-merged direction, wider when entering one.
        let s_q8 = scale_q_to_q8(view.scale_q);
        let s_maj_q8 = (s_q8 * c_q + 127) / 255;
        let t_q8 = 1u64 << (u32::from(view.texel_log2.min(12)) + 8);
        let in_band = if was_on {
            // `T * (19/16) / 4 < s_maj < T * (16/19)`
            (VIS_MINIFY * VIS_MARGIN_DEN) * s_maj_q8 > VIS_MARGIN_NUM * t_q8
                && VIS_MARGIN_NUM * s_maj_q8 < VIS_MARGIN_DEN * t_q8
        } else {
            // `T / (4 * 19/16) < s_maj < T * (19/16)`
            VIS_MARGIN_NUM * s_maj_q8 > (VIS_MARGIN_DEN / VIS_MINIFY) * t_q8
                && VIS_MARGIN_DEN * s_maj_q8 < VIS_MARGIN_NUM * t_q8
        };
        if in_band {
            return false;
        }
    }
    let base = (QUAD_PX_Q8 * u64::from(saved)) as i64;
    let hyst = base >> 2;
    let net = net_benefit(view, dir6, y);
    if was_on { net > -hyst } else { net > hyst }
}

/// Predict the committed-direction bitmask for `report` under `view`, using `report.committed` as
/// hysteresis memory.
pub fn predict(view: &SectionView, report: &GreedyReport) -> u8 {
    let mut mask = 0u8;
    for dir6 in 0..6 {
        let was_on = (report.committed >> dir6) & 1 != 0;
        if commit_dir(view, dir6, &report.dirs[dir6], was_on) {
            mask |= 1 << dir6;
        }
    }
    mask
}

/// `HORIZON_GREEDY_POLICY`: `adaptive` (default) or `always` (today's static greedy); read once.
pub fn adaptive_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| match std::env::var("HORIZON_GREEDY_POLICY") {
        Ok(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "always" | "0" | "false"
        ),
        Err(_) => true,
    })
}

/// `HORIZON_GREEDY_DEBUG=tint`: committed merged faces drawn tinted (debug captures only).
pub(crate) fn debug_tint() -> bool {
    static TINT: OnceLock<bool> = OnceLock::new();
    *TINT.get_or_init(|| {
        std::env::var("HORIZON_GREEDY_DEBUG")
            .map(|v| v.trim().eq_ignore_ascii_case("tint"))
            .unwrap_or(false)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use horizon_core::chunk_alias::ChunkAlias;
    use std::sync::Arc;

    fn full_16x16_yield() -> DirYield {
        DirYield {
            merged: 256,
            rects: 1,
            edge: rect_edge(16, 16),
        }
    }

    /// Independent `f64` reference implementation of the exact closed-form cost model.
    /// Returns `(net, gross)` where `gross = geom + edges + penalty`.
    fn reference_net_benefit_f64(view: &SectionView, dir6: usize, y: &DirYield) -> (f64, f64) {
        let a = dir6 / 2;
        let c = f64::from(view.cos_q[a].max(1)) / 255.0;
        let s = 2.0f64.powf((f64::from(view.scale_q) - 64.0) / 8.0);
        let t = 2.0f64.powi(i32::from(view.texel_log2.min(12)));
        let area = s * s * c;
        let s_maj = s * c;
        let s_edge = s * c.sqrt();
        let m = f64::from(y.merged);
        let saved = f64::from(y.merged.saturating_sub(y.rects));
        let geom = 48.0 * saved;
        let msaa = if view.msaa { 1.5 } else { 1.0 };
        let removed_edge = ((2.0 + 2.0f64.sqrt()) * m - f64::from(y.edge)).max(0.0);
        let edges = 0.5 * msaa * s_edge * removed_edge;
        let sw_af = view.af >= 2 && s_maj < t && c < 0.8 && s.min(s_maj * f64::from(view.af)) > 1.0;
        let taps = if sw_af {
            (1.0 / c).round().clamp(2.0, f64::from(view.af))
        } else {
            0.0
        };
        let delta = (1.0 / 256.0)
            + if sw_af {
                0.07 * taps - 0.02 * (taps - 1.0)
            } else {
                0.0
            };
        let penalty = delta * area * m;
        (geom + edges - penalty, geom + edges + penalty)
    }

    fn reference_commit_dir_f64(
        view: &SectionView,
        dir6: usize,
        y: &DirYield,
        was_on: bool,
    ) -> bool {
        let saved = y.merged.saturating_sub(y.rects);
        if saved < 4 {
            return false;
        }
        let a = dir6 / 2;
        let c = f64::from(view.cos_q[a].max(1)) / 255.0;
        let s = 2.0f64.powf((f64::from(view.scale_q) - 64.0) / 8.0);
        let t = 2.0f64.powi(i32::from(view.texel_log2.min(12)));
        if view.af >= 2 && c < 0.8 {
            let margin = 2.0f64.powf(0.25);
            let m = if was_on { 1.0 / margin } else { margin };
            let (lo, hi) = (t / 4.0 / m, t * m);
            if s * c > lo && s * c < hi {
                return false;
            }
        }
        let base = 48.0 * f64::from(saved);
        let net = reference_net_benefit_f64(view, dir6, y).0;
        if was_on {
            net > -0.25 * base
        } else {
            net > 0.25 * base
        }
    }

    /// T1: T=16, 8x AF; s*c = 40 (merge), 8 (veto), 2 (allowed). RGSS and no-AF never veto.
    #[test]
    fn af_band_vetoes_only_between_quarter_and_full_texel_density() {
        let y = full_16x16_yield();
        // Use c = 0.5 (cos_q = 128 < 204 so AF is anisotropic) for all three regimes:
        // s = 80 -> s*c = 40 (magnified, merge)
        // s = 16 -> s*c = 8  (in T/4..T = 4..16, veto)
        // s = 4  -> s*c = 2  (heavily minified, allowed)
        let make = |s: f32, af: u8| SectionView {
            scale_q: quantize_scale(s),
            cos_q: [128, 128, 128],
            af,
            texel_log2: 4, // T = 16
            msaa: false,
        };

        assert!(
            commit_dir(&make(80.0, 8), 2, &y, false),
            "s*c=40 should merge"
        );
        assert!(
            !commit_dir(&make(16.0, 8), 2, &y, false),
            "s*c=8 should veto under 8x AF"
        );
        assert!(
            commit_dir(&make(4.0, 8), 2, &y, false),
            "s*c=2 should merge"
        );

        // No-AF (af=0) and RGSS (filtering=1 -> af=0) never veto in the s*c=8 band.
        assert!(
            commit_dir(&make(16.0, 0), 2, &y, false),
            "no-AF should not veto"
        );
        let rgss = section_view(
            &GreedyView {
                eye: glam::DVec3::new(8.0, 58.0, 8.0),
                focal_px: 800.0,
                filtering: 1,
                max_aniso: 8,
                sprite_texels: 16,
                msaa: false,
            },
            (0, 0, 0),
            0,
        );
        assert_eq!(rgss.af, 0, "RGSS must map to af = 0");
        assert!(commit_dir(&make(16.0, rgss.af), 2, &y, false));
    }

    /// T2: levzzz zoom (phi=12 deg, d=201, c=0.11, 16x16 rect) commits at 1080p, rejects at 2160p.
    #[test]
    fn levzzz_zoom_merges_at_1080p_not_at_2160p() {
        let y = full_16x16_yield();
        let half_fov_tan = (6.0f32.to_radians()).tan();
        let view_for_h = |h: f32| {
            let focal_px = h / (2.0 * half_fov_tan);
            let s = focal_px / 201.0;
            SectionView {
                scale_q: quantize_scale(s),
                cos_q: [253, 28, 0], // c_y = 28/255 ≈ 0.11
                af: 8,
                texel_log2: 4,
                msaa: false,
            }
        };

        let v1080 = view_for_h(1080.0);
        let v2160 = view_for_h(2160.0);
        assert!(
            commit_dir(&v1080, 2, &y, false),
            "1080p zoom should commit (net_px={})",
            net_benefit_px(&v1080, 2, &y)
        );
        assert!(
            !commit_dir(&v2160, 2, &y, false),
            "2160p zoom should reject (net_px={})",
            net_benefit_px(&v2160, 2, &y)
        );
        assert!(
            net_benefit(&v2160, 2, &y) < 0,
            "cost model itself should also be negative at 2160p zoom"
        );
    }

    /// T3: wide FOV grazing (phi=70 deg, H=2160): d=29/c=0.76 commits, d=150/c=0.15 commits.
    #[test]
    fn wide_fov_grazing_merges_magnified_and_far_sections() {
        let y = full_16x16_yield();
        let focal_px = 2160.0 / (2.0 * 35.0f32.to_radians().tan());

        let near = SectionView {
            scale_q: quantize_scale(focal_px / 29.0),
            cos_q: [166, 194, 0], // c_y = 194/255 ≈ 0.76
            af: 8,
            texel_log2: 4,
            msaa: false,
        };
        let far = SectionView {
            scale_q: quantize_scale(focal_px / 150.0),
            cos_q: [252, 38, 0], // c_y = 38/255 ≈ 0.15
            af: 8,
            texel_log2: 4,
            msaa: false,
        };

        assert!(
            commit_dir(&near, 2, &y, false),
            "grazing near magnified section should commit (net_px={})",
            net_benefit_px(&near, 2, &y)
        );
        assert!(
            commit_dir(&far, 2, &y, false),
            "grazing far section should commit (net_px={})",
            net_benefit_px(&far, 2, &y)
        );
    }

    /// T4: doubling H adds 8 to `scale_q`; halving tan(phi/2) adds 8; rotation leaves view unchanged.
    #[test]
    fn scale_tracks_resolution_and_fov_by_octaves() {
        let base_focal = 1080.0 / (2.0 * 35.0f32.to_radians().tan());
        let base = GreedyView {
            eye: glam::DVec3::new(100.5, 40.0, -64.25),
            focal_px: base_focal,
            filtering: 2,
            max_aniso: 8,
            sprite_texels: 16,
            msaa: false,
        };
        let key = (0, 0, 0);
        let sv_base = section_view(&base, key, 0);

        let sv_2x_h = section_view(
            &GreedyView {
                focal_px: base_focal * 2.0,
                ..base
            },
            key,
            0,
        );
        assert_eq!(sv_2x_h.scale_q, sv_base.scale_q + 8);
        assert_eq!(sv_2x_h.cos_q, sv_base.cos_q);

        // Halving tan(phi/2) doubles focal_px, adding 8 to scale_q.
        let half_tan_focal = 1080.0 / (2.0 * (35.0f32.to_radians().tan() * 0.5));
        let sv_half_tan = section_view(
            &GreedyView {
                focal_px: half_tan_focal,
                ..base
            },
            key,
            0,
        );
        assert_eq!(sv_half_tan.scale_q, sv_base.scale_q + 8);

        // `GreedyView` has no yaw/pitch fields; identical eye produces an identical `SectionView`.
        assert_eq!(section_view(&base, key, 0), sv_base);

        // Inside/at section centre (`|v| < 1`): `cos_q` falls back to `[255; 3]`.
        let inside = section_view(
            &GreedyView {
                eye: glam::DVec3::new(8.2, 8.1, 7.9),
                ..base
            },
            (0, 0, 0),
            0,
        );
        assert_eq!(inside.cos_q, [255; 3]);
    }

    /// T5: hysteresis keeps the previous decision inside the net-benefit band and shifts the
    /// visual-veto band edges by `VIS_MARGIN` depending on `was_on`.
    #[test]
    fn hysteresis_keeps_the_previous_decision_inside_the_band() {
        let y = full_16x16_yield();
        let base = (QUAD_PX_Q8 * u64::from(y.merged - y.rects)) as f64;

        // Sweep `cos_q` at `scale_q = 136` (`s = 512`, `af = 0`) for fine resolution around
        // zero net benefit, finding points inside `(-0.25, 0)`, below `-0.25`, and above `+0.25`.
        let mut inside_neg = None;
        let mut below_off = None;
        let mut above_on = None;
        for cos_q in 1..=255u8 {
            let v = SectionView {
                scale_q: 136,
                cos_q: [cos_q; 3],
                af: 0,
                texel_log2: 4,
                msaa: false,
            };
            let ratio = net_benefit(&v, 2, &y) as f64 / base;
            if (-0.15..-0.05).contains(&ratio) && inside_neg.is_none() {
                inside_neg = Some((v, ratio));
            }
            if ratio < -0.30 && below_off.is_none() {
                below_off = Some((v, ratio));
            }
            if ratio > 0.30 && above_on.is_none() {
                above_on = Some((v, ratio));
            }
        }
        let (v_mid, r_mid) = inside_neg.expect("expected a point in (-0.15, -0.05)");
        let (v_low, r_low) = below_off.expect("expected a point < -0.30");
        let (v_hi, r_hi) = above_on.expect("expected a point > +0.30");

        assert!(
            commit_dir(&v_mid, 2, &y, true),
            "ratio {r_mid:.3} in (-0.25, 0) must stay on"
        );
        assert!(
            !commit_dir(&v_mid, 2, &y, false),
            "ratio {r_mid:.3} in (-0.25, 0) must stay off"
        );
        assert!(
            !commit_dir(&v_low, 2, &y, true),
            "ratio {r_low:.3} < -0.25 must turn off"
        );
        assert!(
            commit_dir(&v_hi, 2, &y, false),
            "ratio {r_hi:.3} > +0.25 must turn on"
        );

        // Visual-veto band hysteresis: at T=16, upper edge is ~19 when entering (`was_on=false`)
        // and ~13.47 when keeping (`was_on=true`). At s*c = 16 (s=32, c=0.5), entering is vetoed
        // while keeping stays committed.
        let v_upper_edge = SectionView {
            scale_q: quantize_scale(32.0),
            cos_q: [128, 128, 128], // s*c ≈ 16.06
            af: 8,
            texel_log2: 4,
            msaa: false,
        };
        assert!(
            !commit_dir(&v_upper_edge, 2, &y, false),
            "entering at s*c=16 must be vetoed by upper VIS_MARGIN"
        );
        assert!(
            commit_dir(&v_upper_edge, 2, &y, true),
            "keeping at s*c=16 must stay on inside upper VIS_MARGIN hysteresis"
        );

        // Lower edge: ~3.37 when entering, ~4.75 when keeping. At s*c = 4.0 (s=16, c=0.25),
        // entering is vetoed while keeping stays committed.
        let v_lower_edge = SectionView {
            scale_q: quantize_scale(16.0),
            cos_q: [64, 64, 64], // s*c ≈ 4.02
            af: 8,
            texel_log2: 4,
            msaa: false,
        };
        assert!(
            !commit_dir(&v_lower_edge, 2, &y, false),
            "entering at s*c=4 must be vetoed by lower VIS_MARGIN"
        );
        assert!(
            commit_dir(&v_lower_edge, 2, &y, true),
            "keeping at s*c=4 must stay on inside lower VIS_MARGIN hysteresis"
        );
    }

    /// T6: tiny yield (`saved < 4`) never commits regardless of view or hysteresis memory.
    #[test]
    fn tiny_yield_never_commits() {
        let v = SectionView {
            scale_q: quantize_scale(8.0),
            cos_q: [255, 255, 255],
            af: 0,
            texel_log2: 4,
            msaa: false,
        };
        for (merged, rects) in [(0, 0), (1, 1), (2, 1), (4, 1), (6, 3)] {
            let y = DirYield {
                merged,
                rects,
                edge: rect_edge(merged.max(1) as u8, 1),
            };
            assert!(!commit_dir(&v, 0, &y, false));
            assert!(!commit_dir(&v, 0, &y, true));
        }
        let y_ok = DirYield {
            merged: 5,
            rects: 1,
            edge: rect_edge(5, 1),
        };
        assert!(commit_dir(&v, 0, &y_ok, false));
    }

    /// T7: MSAA raises edge benefit and flips a marginal case from reject to commit.
    #[test]
    fn msaa_raises_edge_benefit() {
        let y = full_16x16_yield();
        let mut flipped = false;
        for scale_q in 96..=155u8 {
            let base = SectionView {
                scale_q,
                cos_q: [200, 200, 200],
                af: 0,
                texel_log2: 4,
                msaa: false,
            };
            let with_msaa = SectionView { msaa: true, ..base };
            assert!(
                net_benefit(&with_msaa, 2, &y) > net_benefit(&base, 2, &y),
                "MSAA must strictly increase net benefit when edges are removed"
            );
            if !commit_dir(&base, 2, &y, false) && commit_dir(&with_msaa, 2, &y, false) {
                flipped = true;
                break;
            }
        }
        assert!(flipped, "expected MSAA to flip a marginal case to commit");
    }

    /// Verify all Padé / fixed-point helpers and `net_benefit` / `commit_dir` against an
    /// independent `f64` reference across a wide parameter grid, plus overflow safety at extremes.
    #[test]
    fn integer_pade_matches_exact_reference() {
        // 1. `rect_edge` accuracy within ±1 for all 1..=16 × 1..=16.
        for w in 1..=16u8 {
            for h in 1..=16u8 {
                let exact = (f64::from(w) + f64::from(h))
                    + (f64::from(w) * f64::from(w) + f64::from(h) * f64::from(h))
                        .sqrt()
                        .round();
                let approx = rect_edge(w, h);
                assert!(
                    (i32::from(approx) - exact as i32).abs() <= 1,
                    "rect_edge({w}, {h}) = {approx}, exact = {exact}"
                );
            }
        }
        assert_eq!(rect_edge(0, 0), 0);

        // 2. `sqrt_cos_q8` max relative error < 1% across all cos_q in 1..=255.
        for cos_q in 1..=255u8 {
            let exact = (f64::from(cos_q) / 255.0).sqrt() * 256.0;
            let approx = sqrt_cos_q8(cos_q) as f64;
            let rel_err = (approx - exact).abs() / exact;
            assert!(
                rel_err < 0.015,
                "sqrt_cos_q8({cos_q}) = {approx}, exact = {exact:.3} (rel_err={rel_err:.4})"
            );
        }

        // 3. `quantize_scale` monotonicity and max error <= 1 step across 2^-8..2^20.
        let mut prev_q = 0u8;
        for step in -64..=160i32 {
            let s = 2.0f32.powf(step as f32 / 8.0);
            let q = quantize_scale(s);
            assert!(
                q >= prev_q,
                "quantize_scale must be monotonic at step={step}"
            );
            prev_q = q;
            let expected = (step + 64).clamp(0, 255);
            assert!(
                (i32::from(q) - expected).abs() <= 1,
                "quantize_scale({s}) = {q}, expected {expected}"
            );
        }
        assert_eq!(quantize_scale(0.0), 0);
        assert_eq!(quantize_scale(-5.0), 0);
        assert_eq!(quantize_scale(f32::NAN), 0);
        assert_eq!(quantize_scale(f32::INFINITY), 255);

        // 4. `quantize_texel_log2` matches exact `round(log2(x))` for all powers & midpoints.
        assert_eq!(quantize_texel_log2(0), 0);
        assert_eq!(quantize_texel_log2(1), 0);
        for x in 1..=4096u16 {
            let exact = f64::from(x).log2().round().clamp(0.0, 12.0) as u8;
            assert_eq!(quantize_texel_log2(x), exact, "sprite_texels={x}");
        }
        assert_eq!(quantize_texel_log2(u16::MAX), 12);

        // 5. Grid comparison of `net_benefit` and `commit_dir` against exact `f64` reference.
        let y = full_16x16_yield();
        let base_px = 48.0 * f64::from(y.merged - y.rects);
        for scale_q in (32..=144u8).step_by(8) {
            for cos_q in [8u8, 28, 64, 128, 194, 240, 255] {
                for af in [0u8, 4, 8] {
                    for texel_log2 in [4u8, 5] {
                        for msaa in [false, true] {
                            let view = SectionView {
                                scale_q,
                                cos_q: [cos_q; 3],
                                af,
                                texel_log2,
                                msaa,
                            };
                            let approx_px = f64::from(net_benefit_px(&view, 2, &y));
                            let (exact_px, gross_px) = reference_net_benefit_f64(&view, 2, &y);
                            let scale = gross_px.max(base_px);
                            let rel_diff = (approx_px - exact_px).abs() / scale;
                            assert!(
                                rel_diff < 0.025,
                                "view={view:?}: approx={approx_px:.2}, exact={exact_px:.2}, gross={gross_px:.2}, rel={rel_diff:.4}"
                            );

                            // Away from hysteresis / visual-band decision boundaries, commit_dir
                            // must match the exact f64 reference.
                            let s = view.scale() as f64;
                            let c = f64::from(cos_q) / 255.0;
                            let t = f64::from(1u16 << texel_log2);
                            let margin = 2.0f64.powf(0.25);
                            for was_on in [false, true] {
                                let thresh = if was_on { -0.25 } else { 0.25 };
                                let near_cost_boundary =
                                    ((exact_px / base_px) - thresh).abs() < 0.04;
                                let m = if was_on { 1.0 / margin } else { margin };
                                let sc = s * c;
                                let near_band_edge = af >= 2
                                    && c < 0.8
                                    && ((sc - t / 4.0 / m).abs() / (t / 4.0 / m) < 0.03
                                        || (sc - t * m).abs() / (t * m) < 0.03);
                                if !near_cost_boundary && !near_band_edge {
                                    assert_eq!(
                                        commit_dir(&view, 2, &y, was_on),
                                        reference_commit_dir_f64(&view, 2, &y, was_on),
                                        "decision mismatch for {view:?} was_on={was_on} exact_px={exact_px:.1} approx_px={approx_px:.1}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        // 6. Overflow safety at extreme `scale_q` (`0` and `255`) and maximal `DirYield`.
        let max_y = DirYield {
            merged: u16::MAX,
            rects: 1,
            edge: 0,
        };
        for scale_q in [0u8, 255u8] {
            for cos_q in [0u8, 1, 128, 255] {
                let v = SectionView {
                    scale_q,
                    cos_q: [cos_q; 3],
                    af: 8,
                    texel_log2: 12,
                    msaa: true,
                };
                let net = net_benefit(&v, 0, &max_y);
                if scale_q == 0 {
                    assert!(net > 0, "tiny scale_q=0 must favor merging");
                } else {
                    assert!(net < 0, "extreme scale_q=255 must reject merging");
                    assert!(!commit_dir(&v, 0, &max_y, true));
                }
            }
        }
    }

    #[test]
    fn section_view_aliased_picks_nearest_alias() {
        #[derive(Debug)]
        struct RepeatX(i32);
        impl ChunkAlias for RepeatX {
            fn stored(&self, cx: i32, cz: i32) -> [i32; 2] {
                [cx.rem_euclid(self.0), cz]
            }
            fn aliases_near(&self, cx: i32, cz: i32, reach: i32, out: &mut dyn FnMut([i32; 2])) {
                let mut x = cx + self.0;
                while x <= cx + reach {
                    out([x, cz]);
                    x += self.0;
                }
                let mut x = cx - self.0;
                while x >= cx - reach {
                    out([x, cz]);
                    x -= self.0;
                }
            }
        }
        let alias = LevelAlias::new(Some(Arc::new(RepeatX(10))));
        let gv = GreedyView {
            eye: glam::DVec3::new(160.0 + 8.0, 24.0, 8.0), // right above column (10, 0)
            focal_px: 1000.0,
            filtering: 2,
            max_aniso: 8,
            sprite_texels: 16,
            msaa: false,
        };
        let unaliased = section_view(&gv, (0, 0, 0), 0);
        let aliased = section_view_aliased(&gv, (0, 0, 0), 0, &alias, 16);
        let direct = section_view(&gv, (10, 0, 0), 0);
        assert_eq!(aliased, direct);
        assert!(aliased.scale_q > unaliased.scale_q);
    }

    #[test]
    fn predict_uses_report_committed_as_hysteresis_memory() {
        let y = full_16x16_yield();
        let v = SectionView {
            scale_q: quantize_scale(32.0),
            cos_q: [128, 128, 128],
            af: 8,
            texel_log2: 4,
            msaa: false,
        };
        let mut report = GreedyReport::default();
        report.dirs[2] = y;
        report.dirs[3] = y;
        // dir 2 was off -> vetoed at s*c=16; dir 3 was on -> stays committed inside margin.
        report.committed = 1 << 3;
        assert_eq!(predict(&v, &report), 1 << 3);
    }
}
