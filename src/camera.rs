use egui::{Pos2, Rect, Vec2, vec2};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

pub const EARTH_CIRCUMFERENCE_M: f64 = 40_075_016.686;
const TILE_EDGE: f64 = 256.0;
const FIT_PADDING: f32 = 44.0;
const MERCATOR_LIMIT: f64 = 85.051_128_78;

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "[f64; 2]", into = "[f64; 2]")]
pub struct World([f64; 2]);

impl World {
    pub const EQUATOR: Self = Self([0.5, 0.5]);

    pub fn new([x, y]: [f64; 2]) -> Option<Self> {
        (x.is_finite() && y.is_finite()).then(|| Self([x.rem_euclid(1.0), y.clamp(0.0, 1.0)]))
    }

    pub fn from_lon_lat(lon: f64, lat: f64) -> Option<Self> {
        if !lat.is_finite() {
            return None;
        }
        let lat = lat.clamp(-MERCATOR_LIMIT, MERCATOR_LIMIT).to_radians();
        Self::new([(lon + 180.0) / 360.0, (1.0 - lat.tan().asinh() / PI) * 0.5])
    }

    pub fn lon_lat(self) -> [f64; 2] {
        lon_lat(self.0)
    }

    pub const fn xy(self) -> [f64; 2] {
        self.0
    }

    pub fn shifted(self, [x, y]: [f64; 2]) -> Self {
        Self::new([self.0[0] + x, self.0[1] + y]).unwrap_or(self)
    }
}

impl TryFrom<[f64; 2]> for World {
    type Error = &'static str;

    fn try_from(xy: [f64; 2]) -> Result<Self, Self::Error> {
        Self::new(xy).ok_or("non-finite Mercator coordinate")
    }
}

impl From<World> for [f64; 2] {
    fn from(world: World) -> Self {
        world.xy()
    }
}

pub fn lon_lat([x, y]: [f64; 2]) -> [f64; 2] {
    [
        x.mul_add(360.0, -180.0),
        (PI * 2.0_f64.mul_add(-y, 1.0)).sinh().atan().to_degrees(),
    ]
}

pub fn wrapped_delta(x: f64, center: f64) -> f64 {
    let delta = (x - center) % 1.0;
    if delta > 0.5 {
        delta - 1.0
    } else if delta < -0.5 {
        delta + 1.0
    } else {
        delta
    }
}

#[derive(Clone, Copy, Debug, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(try_from = "f64", into = "f64")]
pub struct Zoom(f64);

impl Zoom {
    pub const ZERO: Self = Self(0.0);

    pub const fn new(level: f64) -> Option<Self> {
        let scale = level.is_finite() && level >= -128.0 && level <= 128.0;
        if scale { Some(Self(level)) } else { None }
    }

    pub const fn get(self) -> f64 {
        self.0
    }

    pub fn world_points(self) -> f64 {
        TILE_EDGE * self.0.exp2()
    }
}

impl TryFrom<f64> for Zoom {
    type Error = &'static str;

    fn try_from(level: f64) -> Result<Self, Self::Error> {
        Self::new(level).ok_or("unrepresentable camera zoom")
    }
}

impl From<Zoom> for f64 {
    fn from(zoom: Zoom) -> Self {
        zoom.get()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Envelope {
    min: Zoom,
    max: Zoom,
}

impl Envelope {
    pub const fn new(min: f64, max: f64) -> Option<Self> {
        match (Zoom::new(min), Zoom::new(max)) {
            (Some(min), Some(max)) if min.0 <= max.0 => Some(Self { min, max }),
            _ => None,
        }
    }

    pub const fn between(min: Zoom, max: Zoom) -> Self {
        assert!(min.0 <= max.0, "inverted camera envelope");
        Self { min, max }
    }

    pub const fn min(self) -> Zoom {
        self.min
    }

    pub const fn max(self) -> Zoom {
        self.max
    }

    pub fn clamp(self, zoom: Zoom) -> Zoom {
        Zoom(zoom.get().clamp(self.min.get(), self.max.get()))
    }

    pub fn vertical_span(self, height: f32, max_world_span: f64) -> Self {
        let level = (f64::from(height.max(1.0)) / (TILE_EDGE * max_world_span)).log2();
        Self {
            min: self.clamp(Zoom(level)),
            ..self
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Camera {
    #[serde(alias = "center_mercator")]
    pub center: World,
    pub zoom: Zoom,
}

impl Camera {
    pub const WORLD: Self = Self::new(World::EQUATOR, Zoom(2.0));

    pub const fn new(center: World, zoom: Zoom) -> Self {
        Self { center, zoom }
    }

    pub fn constrain(mut self, envelope: Envelope) -> Self {
        self.zoom = envelope.clamp(self.zoom);
        self
    }

    pub fn pan(mut self, delta: Vec2) -> Self {
        let scale = self.zoom.world_points();
        self.center = self
            .center
            .shifted([-f64::from(delta.x) / scale, -f64::from(delta.y) / scale]);
        self
    }

    pub fn wheel(self, rect: Rect, pointer: Pos2, scroll: f32, envelope: Envelope) -> Self {
        self.anchored(rect, pointer, pointer, f64::from(scroll) * 0.008, envelope)
    }

    pub fn pinch(
        self,
        rect: Rect,
        center: Pos2,
        translation: Vec2,
        zoom_factor: f32,
        envelope: Envelope,
    ) -> Self {
        let step = if zoom_factor.is_finite() && zoom_factor > 0.0 {
            f64::from(zoom_factor).log2()
        } else {
            0.0
        };
        self.anchored(rect, center - translation, center, step, envelope)
    }

    fn anchored(self, rect: Rect, from: Pos2, to: Pos2, step: f64, envelope: Envelope) -> Self {
        let anchor = Frame::new(self, rect).world_at_raw(from);
        let zoom = Zoom::new(self.zoom.get() + step).map_or_else(
            || {
                if step.is_sign_negative() {
                    envelope.min
                } else {
                    envelope.max
                }
            },
            |zoom| envelope.clamp(zoom),
        );
        let next = Frame::new(Self::new(self.center, zoom), rect).world_at_raw(to);
        let center = self
            .center
            .shifted([anchor[0] - next[0], anchor[1] - next[1]]);
        Self::new(center, zoom)
    }

    pub fn preserve_visible_extent(self, prior: Rect, next: Rect, envelope: Envelope) -> Self {
        if !prior.is_positive() || !next.is_positive() {
            return self;
        }
        let contraction = (next.width() / prior.width())
            .min(next.height() / prior.height())
            .min(1.0);
        if !contraction.is_normal() {
            return self;
        }
        Self {
            zoom: envelope.clamp(Zoom(self.zoom.get() + f64::from(contraction).log2())),
            ..self
        }
    }

    pub fn fit(points: impl IntoIterator<Item = World>, rect: Rect, envelope: Envelope) -> Self {
        let mut xs = Vec::new();
        let mut north: f64 = 1.0;
        let mut south: f64 = 0.0;
        for World([x, y]) in points {
            xs.push(x);
            north = north.min(y);
            south = south.max(y);
        }
        if xs.is_empty() {
            return Self::WORLD.constrain(envelope);
        }
        xs.sort_unstable_by(f64::total_cmp);
        let last = xs.len() - 1;
        let (west, east) = xs.windows(2).fold((xs[0], xs[last]), |(west, east), pair| {
            if pair[1] - pair[0] > 1.0 - (east - west) {
                (pair[1], pair[0] + 1.0)
            } else {
                (west, east)
            }
        });
        let available = (rect.size() - Vec2::splat(FIT_PADDING * 2.0)).max(Vec2::splat(32.0));
        let scale = (f64::from(available.x) / (east - west).max(1.0e-9))
            .min(f64::from(available.y) / (south - north).max(1.0e-9));
        let center = World([
            f64::midpoint(west, east).rem_euclid(1.0),
            f64::midpoint(north, south),
        ]);
        Self::new(center, envelope.clamp(Zoom((scale / TILE_EDGE).log2())))
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Frame {
    pub camera: Camera,
    pub rect: Rect,
}

impl Frame {
    pub const fn new(camera: Camera, rect: Rect) -> Self {
        Self { camera, rect }
    }

    pub fn world_points(self) -> f64 {
        self.camera.zoom.world_points()
    }

    pub fn meters_per_point(self) -> f64 {
        EARTH_CIRCUMFERENCE_M * self.camera.center.lon_lat()[1].to_radians().cos()
            / self.world_points()
    }

    pub fn world_bounds(self) -> [f64; 4] {
        let [west, north] = self.world_at_raw(self.rect.min);
        let [east, south] = self.world_at_raw(self.rect.max);
        [west, north, east, south]
    }

    pub fn world_at(self, point: Pos2) -> World {
        World::new(self.world_at_raw(point)).unwrap_or(self.camera.center)
    }

    pub fn world_at_raw(self, point: Pos2) -> [f64; 2] {
        let [x, y] = self.camera.center.xy();
        let delta = point - self.rect.center();
        let scale = self.world_points();
        [
            x + f64::from(delta.x) / scale,
            y + f64::from(delta.y) / scale,
        ]
    }

    pub fn screen_at(self, World([x, y]): World) -> Pos2 {
        let [center_x, center_y] = self.camera.center.xy();
        self.screen_delta(wrapped_delta(x, center_x), y - center_y)
    }

    pub fn screen_at_raw(self, [x, y]: [f64; 2]) -> Pos2 {
        let [center_x, center_y] = self.camera.center.xy();
        self.screen_delta(x - center_x, y - center_y)
    }

    fn screen_delta(self, x: f64, y: f64) -> Pos2 {
        let scale = self.world_points();
        self.rect.center() + vec2((x * scale) as f32, (y * scale) as f32)
    }
}

pub const PROJECTION_WGSL: &str = "
fn mercator_lon_lat(world: vec2f) -> vec2f {
    return vec2f(world.x * 6.28318530718 - 3.14159265359,
                 atan(sinh(3.14159265359 * (1.0 - 2.0 * world.y))));
}

fn mercator_tile_points(local: vec2f, origin_delta: vec2f, tile_span: f32, instance: u32, wrap_radius: u32, world_points: f32) -> vec2f {
    // The whole tile wraps together; wrapping each vertex tears its triangles.
    var delta = origin_delta + local * tile_span;
    delta.x -= round(origin_delta.x + tile_span * 0.5);
    delta.x += f32(instance) - f32(wrap_radius);
    return delta * world_points;
}

fn mercator_clip(offset_points: vec2f, viewport_points: vec2f) -> vec4f {
    let clip = offset_points / viewport_points * 2.0;
    return vec4f(clip.x, -clip.y, 0.0, 1.0);
}
";

#[cfg(test)]
mod tests {
    use super::*;
    use egui::pos2;

    fn envelope() -> Envelope {
        Envelope::new(1.0, 18.5).expect("valid cartographic zoom envelope")
    }

    #[test]
    fn mercator_round_trip() {
        let [lon, lat] = [-74.102, 41.221];
        let round_trip = World::from_lon_lat(lon, lat)
            .expect("finite coordinates")
            .lon_lat();
        assert!((round_trip[0] - lon).abs() < 1.0e-10);
        assert!((round_trip[1] - lat).abs() < 1.0e-10);
    }

    #[test]
    fn panel_contraction_preserves_the_entire_prior_geographic_extent() {
        let camera = Camera::new(World::EQUATOR, Zoom(12.0));
        let prior = Rect::from_min_size(Pos2::ZERO, vec2(1_000.0, 800.0));
        let contracted = Rect::from_min_size(Pos2::ZERO, vec2(1_000.0, 600.0));
        let preserved = camera.preserve_visible_extent(prior, contracted, envelope());
        assert!(
            (preserved.zoom.world_points() / camera.zoom.world_points() - 0.75).abs() < 1.0e-12
        );
        assert_eq!(
            preserved.preserve_visible_extent(contracted, prior, envelope()),
            preserved
        );
    }

    #[test]
    fn pinch_keeps_the_ground_beneath_its_translated_centroid() {
        let rect = Rect::from_min_size(pos2(20.0, 40.0), vec2(900.0, 700.0));
        let before = Camera::new(
            World::new([0.229_166_666_666_666_67, 0.383_960_077_341_341_9])
                .expect("finite position"),
            Zoom(4.7),
        );
        let center = pos2(570.0, 330.0);
        let translation = vec2(24.0, -18.0);
        let ground = Frame::new(before, rect).world_at(center - translation);
        let after = before.pinch(rect, center, translation, 1.25, envelope());
        assert!((after.zoom.get() - before.zoom.get() - 1.25_f64.log2()).abs() < 1e-12);
        assert!(Frame::new(after, rect).screen_at(ground).distance(center) < 0.001);
    }
}
