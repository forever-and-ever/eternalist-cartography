use crate::Frame;
use egui::{Color32, Painter, Rect, Stroke, pos2, vec2};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScaleStyle {
    Outlined,
    Light,
}

#[derive(Debug, Default)]
pub struct ScaleBar {
    current_m: Option<f64>,
    born: Option<Instant>,
    departing: Option<(f64, Instant)>,
}

impl ScaleBar {
    pub fn paint(&mut self, painter: &Painter, frame: Frame, style: ScaleStyle) {
        let meters_per_point = frame.meters_per_point();
        let target = pleasant_length(meters_per_point * 105.0);
        let current = self.current_m.get_or_insert(target);
        let current_width = *current / meters_per_point;
        if current.to_bits() != target.to_bits() && !(72.0..=148.0).contains(&current_width) {
            self.departing = Some((*current, Instant::now()));
            *current = target;
            self.born = Some(Instant::now());
        }

        let now = Instant::now();
        if let Some((departing, begun)) = self.departing {
            let maturity = smooth_transition(now.saturating_duration_since(begun));
            paint_scale_length(
                painter,
                frame.rect,
                departing,
                meters_per_point,
                1.0 - maturity,
                style,
            );
            if maturity >= 1.0 {
                self.departing = None;
            } else {
                painter.ctx().request_repaint();
            }
        }
        let maturity = self.born.map_or(1.0, |begun| {
            smooth_transition(now.saturating_duration_since(begun))
        });
        paint_scale_length(
            painter,
            frame.rect,
            *current,
            meters_per_point,
            maturity,
            style,
        );
        if maturity < 1.0 {
            painter.ctx().request_repaint();
        } else {
            self.born = None;
        }
    }
}

fn smooth_transition(elapsed: Duration) -> f32 {
    let phase = (elapsed.as_secs_f32() / 0.16).clamp(0.0, 1.0);
    phase * phase * 2.0_f32.mul_add(-phase, 3.0)
}

fn pleasant_length(target: f64) -> f64 {
    let exponent = target.max(1.0).log10().floor();
    let magnitude = 10_f64.powf(exponent);
    let unit = target / magnitude;
    let step = if unit >= 5.0 {
        5.0
    } else if unit >= 2.0 {
        2.0
    } else {
        1.0
    };
    step * magnitude
}

fn paint_scale_length(
    painter: &Painter,
    rect: Rect,
    meters: f64,
    meters_per_point: f64,
    maturity: f32,
    style: ScaleStyle,
) {
    if style == ScaleStyle::Light {
        return paint_light(painter, rect, meters, meters_per_point, maturity);
    }
    let width = (meters / meters_per_point) as f32;
    let origin = pos2(rect.left() + 18.0, rect.bottom() - 19.0);
    let paper = Color32::from_white_alpha(220).gamma_multiply(maturity);
    let ink = Color32::from_rgb(35, 31, 26).gamma_multiply(maturity);
    for stroke in [Stroke::new(4.0_f32, paper), Stroke::new(1.5_f32, ink)] {
        let _bar = painter.line_segment([origin, origin + vec2(width, 0.0)], stroke);
        let _left =
            painter.line_segment([origin - vec2(0.0, 4.0), origin + vec2(0.0, 4.0)], stroke);
        let _right = painter.line_segment(
            [origin + vec2(width, -4.0), origin + vec2(width, 4.0)],
            stroke,
        );
    }
    let label = if meters >= 1_000.0 {
        format!("{:.0} km", meters / 1_000.0)
    } else {
        format!("{meters:.0} m")
    };
    let anchor = origin + vec2(width * 0.5, -5.0);
    let font =
        brass_poolrooms::chrome::spatial_font(painter.ctx(), 11.0, egui::FontFamily::Monospace);
    for offset in [
        vec2(-1.0, 0.0),
        vec2(1.0, 0.0),
        vec2(0.0, -1.0),
        vec2(0.0, 1.0),
    ] {
        let _halo = painter.text(
            anchor + offset,
            egui::Align2::CENTER_BOTTOM,
            &label,
            font.clone(),
            paper,
        );
    }
    let _ink = painter.text(anchor, egui::Align2::CENTER_BOTTOM, label, font, ink);
}

fn paint_light(painter: &Painter, rect: Rect, meters: f64, meters_per_point: f64, maturity: f32) {
    let width = (meters / meters_per_point) as f32;
    let origin = pos2(rect.left() + 18.0, rect.bottom() - 19.0);
    let ink = Color32::from_rgb(238, 232, 216).gamma_multiply(maturity);
    let stroke = Stroke::new(2.0_f32, ink);
    painter.line_segment([origin, origin + vec2(width, 0.0)], stroke);
    painter.line_segment([origin - vec2(0.0, 4.0), origin + vec2(0.0, 4.0)], stroke);
    painter.line_segment(
        [origin + vec2(width, -4.0), origin + vec2(width, 4.0)],
        stroke,
    );
    let label = if meters >= 1_000.0 {
        format!("{:.1} km", meters / 1_000.0)
    } else {
        format!("{meters:.0} m")
    };
    painter.text(
        origin + vec2(width * 0.5, -5.0),
        egui::Align2::CENTER_BOTTOM,
        label,
        brass_poolrooms::chrome::spatial_font(painter.ctx(), 11.0, egui::FontFamily::Monospace),
        ink,
    );
}
