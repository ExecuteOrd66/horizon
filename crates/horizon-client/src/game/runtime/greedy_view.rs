//! Per-frame camera, focal-length and filtering view feed for adaptive greedy meshing (#29828).

use std::time::Instant;

use glam::DVec3;
use horizon_client::mesher::greedy_policy::GreedyView;

use super::Game;

/// Compute vertical focal length in internal rendered pixels from the window height,
/// resolution scale percentage, effective renderer TAA upscaling ratio, and vertical FOV in degrees.
fn internal_focal_px(size_y: u32, scale_pct: u32, upscale_ratio: f32, fov_degrees: f32) -> f32 {
    let scale = (scale_pct as f32 / 100.0).clamp(0.25, 2.0);
    let ratio = if upscale_ratio.is_finite() {
        upscale_ratio.clamp(1.0, 4.0)
    } else {
        1.0
    };
    let internal_height = ((size_y as f32 * scale) / ratio).max(1.0);
    let fov = if fov_degrees.is_finite() {
        fov_degrees.clamp(1.0, 175.0)
    } else {
        70.0
    };
    let half_fov_rad = fov.to_radians() * 0.5;
    internal_height / (2.0 * half_fov_rad.tan())
}

impl Game<'_> {
    /// Feed this frame's rotation-invariant view inputs into `Streaming::set_greedy_view`.
    pub(crate) fn feed_greedy_view(&mut self, camera: DVec3, fov_degrees: f32, size: [u32; 2]) {
        if size[1] == 0 {
            return;
        }
        let Some(renderer) = self.renderer.as_ref() else {
            return;
        };
        let horizon = &self.settings.horizon;
        let scale_pct = super::frame_autotune::world_scale(horizon, &self.dynamic_resolution);
        let upscale_ratio = renderer.greedy_upscale_ratio();
        let focal_px = internal_focal_px(size[1], scale_pct, upscale_ratio, fov_degrees);
        let (filtering, max_aniso, sprite_texels, msaa) = renderer.greedy_render_inputs();
        self.streaming.set_greedy_view(
            GreedyView {
                eye: camera,
                focal_px,
                filtering,
                max_aniso,
                sprite_texels,
                msaa,
            },
            Instant::now(),
        );
    }

    /// Seed the adaptive greedy meshing view from the spawn/saved position before initial
    /// chunks mesh behind the loading screen, avoiding a second pass on join.
    pub(crate) fn seed_greedy_view_if_unset(&mut self) {
        if self.streaming.greedy.has_view() {
            return;
        }
        let Some(renderer) = self.renderer.as_ref() else {
            return;
        };
        let size = [renderer.config.width, renderer.config.height];
        let eye = if let Some(player) = &self.player {
            DVec3::new(
                player.position.x,
                player.position.y + 1.62,
                player.position.z,
            )
        } else if let Some(pos) = self.level.position {
            DVec3::new(pos[0], pos[1] + 1.62, pos[2])
        } else if let Some(spawn) = self.spawn {
            DVec3::new(spawn.x, spawn.y + 1.62, spawn.z)
        } else {
            let (cx, cz) = self.streaming.center;
            DVec3::new(f64::from(cx * 16 + 8), 80.0, f64::from(cz * 16 + 8))
        };
        self.feed_greedy_view(eye, self.settings.fov, size);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn focal_px_scales_with_resolution_upscaling_and_fov() {
        let f_1080 = internal_focal_px(1080, 100, 1.0, 90.0);
        assert!((f_1080 - 540.0).abs() < 1e-3);

        // Doubling height doubles focal length.
        let f_2160 = internal_focal_px(2160, 100, 1.0, 90.0);
        assert!((f_2160 - 1080.0).abs() < 1e-3);

        // Resolution scale 50% halves internal height and focal length.
        let f_half = internal_focal_px(2160, 50, 1.0, 90.0);
        assert!((f_half - 540.0).abs() < 1e-3);

        // Effective 2x TAA upscaling halves internal height; fallback 1.0 leaves it unscaled.
        let f_taa_perf = internal_focal_px(2160, 100, 2.0, 90.0);
        assert!((f_taa_perf - 540.0).abs() < 1e-3);
        let f_fallback = internal_focal_px(2160, 100, 1.0, 90.0);
        assert!((f_fallback - 1080.0).abs() < 1e-3);

        // 12-degree zoom at 2160p matches design plan (~10275 px).
        let f_zoom = internal_focal_px(2160, 100, 1.0, 12.0);
        assert!((f_zoom - 10_275.5).abs() < 1.0);
    }

    #[test]
    fn focal_px_clamps_extreme_and_non_finite_fov() {
        let f_nan = internal_focal_px(1080, 100, f32::NAN, f32::NAN);
        let f_70 = internal_focal_px(1080, 100, 1.0, 70.0);
        assert!((f_nan - f_70).abs() < 1e-3);

        let f_zero = internal_focal_px(1080, 100, 1.0, 0.0);
        let f_one = internal_focal_px(1080, 100, 1.0, 1.0);
        assert!((f_zero - f_one).abs() < 1e-3);
    }
}
