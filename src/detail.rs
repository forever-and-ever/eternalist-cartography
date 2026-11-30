use crate::{Frame, wrapped_delta};
use anyhow::{Context as _, Result};
use pmtiles::TileCoord;
use std::time::{Duration, Instant};

pub const MAX_SOURCE_ZOOM: u8 = 15;
const CANONICAL_TILE_POINTS: f64 = 256.0;
const PROMOTION_SPAN_POINTS: f64 = 640.0;
const DEMOTION_SPAN_POINTS: f64 = 512.0;
const PREFETCH_GUARD_ZOOM: f64 = 0.12;
const PREFETCH_MARGIN_CEILING: f64 = 0.50;
const MOTION_LEASE: Duration = Duration::from_millis(120);
const FALLBACK_DEPTH: u8 = 2;
const REQUIRED_APRON: i64 = 1;

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct TileKey {
    pub zoom: u8,
    pub x: u32,
    pub y: u32,
}

impl TileKey {
    pub(crate) fn coordinate(self) -> Result<TileCoord> {
        TileCoord::new(self.zoom, self.x, self.y).context("invalid PMTiles coordinate")
    }

    #[must_use]
    pub fn ancestor(self, level: SourceLevel) -> Self {
        assert!(level.get() <= self.zoom, "a tile ancestor cannot be finer");
        let shift = u32::from(self.zoom - level.get());
        Self {
            zoom: level.get(),
            x: self.x >> shift,
            y: self.y >> shift,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct SourceLevel(u8);

impl SourceLevel {
    #[must_use]
    pub const fn new(level: u8) -> Self {
        assert!(level <= MAX_SOURCE_ZOOM, "source level exceeds archive law");
        Self(level)
    }

    #[must_use]
    pub const fn get(self) -> u8 {
        self.0
    }

    #[must_use]
    const fn saturating_sub(self, depth: u8) -> Self {
        Self(self.0.saturating_sub(depth))
    }

    #[must_use]
    fn successor(self) -> Self {
        Self(self.0.saturating_add(1).min(MAX_SOURCE_ZOOM))
    }

    fn tile_span(self, view_zoom: f64) -> f64 {
        CANONICAL_TILE_POINTS * (view_zoom - f64::from(self.0)).exp2()
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DetailPlan {
    pub source: SourceLevel,
    pub prefetch: bool,
}

#[derive(Debug)]
pub struct DetailGovernor {
    source: Option<SourceLevel>,
    prior: Option<(f64, Instant)>,
    last_motion: Option<Instant>,
    zooming_in: bool,
    zoom_rate: f64,
}

impl Default for DetailGovernor {
    fn default() -> Self {
        Self {
            source: None,
            prior: None,
            last_motion: None,
            zooming_in: false,
            zoom_rate: 0.0,
        }
    }
}

impl DetailGovernor {
    pub fn resolve(
        &mut self,
        view_zoom: f64,
        ceiling: SourceLevel,
        ready_latency: Duration,
        now: Instant,
    ) -> DetailPlan {
        self.observe_motion(view_zoom, now);
        let mut source = self.source.map_or_else(
            || coarsest_adequate_source(view_zoom, ceiling),
            |source| source.min(ceiling),
        );
        while source < ceiling && source.tile_span(view_zoom) > PROMOTION_SPAN_POINTS {
            source = source.successor();
        }
        while source.get() > 0 {
            let parent = source.saturating_sub(1);
            if parent.tile_span(view_zoom) >= DEMOTION_SPAN_POINTS {
                break;
            }
            source = parent;
        }
        self.source = Some(source);
        let remaining = (PROMOTION_SPAN_POINTS / source.tile_span(view_zoom))
            .log2()
            .max(0.0);
        let margin = self
            .zoom_rate
            .mul_add(ready_latency.as_secs_f64(), PREFETCH_GUARD_ZOOM)
            .min(PREFETCH_MARGIN_CEILING);
        DetailPlan {
            source,
            prefetch: self.zooming_in && source < ceiling && remaining <= margin,
        }
    }

    fn observe_motion(&mut self, view_zoom: f64, now: Instant) {
        if let Some((prior_zoom, prior_at)) = self.prior {
            let delta = view_zoom - prior_zoom;
            if delta.abs() > f64::EPSILON {
                self.zooming_in = delta > 0.0;
                let elapsed = now.saturating_duration_since(prior_at).as_secs_f64();
                self.zoom_rate = if self.zooming_in && elapsed > 0.0 {
                    (delta / elapsed).clamp(0.0, 32.0)
                } else {
                    0.0
                };
                self.prior = Some((view_zoom, now));
                self.last_motion = Some(now);
            } else if self
                .last_motion
                .is_none_or(|motion| now.saturating_duration_since(motion) > MOTION_LEASE)
            {
                self.zooming_in = false;
                self.zoom_rate = 0.0;
            }
        } else {
            self.prior = Some((view_zoom, now));
        }
    }
}

fn coarsest_adequate_source(view_zoom: f64, ceiling: SourceLevel) -> SourceLevel {
    (0..=ceiling.get())
        .map(SourceLevel)
        .find(|source| source.tile_span(view_zoom) <= PROMOTION_SPAN_POINTS)
        .unwrap_or(ceiling)
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct TileCell {
    pub key: TileKey,
    wrap: i32,
}

impl TileCell {
    #[must_use]
    pub fn world_bounds(self) -> [f64; 4] {
        let scale = f64::from(1_u32 << self.key.zoom);
        let west = f64::from(self.key.x) / scale + f64::from(self.wrap);
        [
            west,
            f64::from(self.key.y) / scale,
            west + 1.0 / scale,
            f64::from(self.key.y + 1) / scale,
        ]
    }

    #[must_use]
    pub fn contains(self, world: [f64; 2]) -> bool {
        let bounds = self.world_bounds();
        let x = world[0] + f64::from(self.wrap);
        x >= bounds[0] && x < bounds[2] && world[1] >= bounds[1] && world[1] < bounds[3]
    }
}

#[derive(Debug)]
pub struct Cover {
    pub source: SourceLevel,
    pub cells: Vec<TileCell>,
    pub strata: Vec<Stratum>,
}

impl Cover {
    pub fn demand_order(&self) -> Vec<TileKey> {
        let mut ordered = Vec::new();
        for intent in [Intent::Fallback, Intent::Required, Intent::Prefetch] {
            ordered.extend(
                self.strata
                    .iter()
                    .filter(|stratum| stratum.intent == intent)
                    .flat_map(|stratum| stratum.keys.iter().copied()),
            );
        }
        ordered
    }
}

#[derive(Debug)]
pub struct Stratum {
    pub intent: Intent,
    pub keys: Vec<TileKey>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Intent {
    Fallback,
    Required,
    Prefetch,
}

pub fn cover(frame: Frame, detail: DetailPlan, archive_zoom: Option<u8>) -> Cover {
    let source = detail.source;
    let fallback = archive_zoom
        .filter(|archive_zoom| *archive_zoom < source.get())
        .map_or_else(|| source.saturating_sub(FALLBACK_DEPTH), SourceLevel::new);
    let mut strata = (fallback != source)
        .then(|| Stratum {
            intent: Intent::Fallback,
            keys: keys_at(frame, fallback, 0),
        })
        .into_iter()
        .collect::<Vec<_>>();
    strata.push(Stratum {
        intent: Intent::Required,
        keys: keys_at(frame, source, REQUIRED_APRON),
    });
    if detail.prefetch {
        strata.push(Stratum {
            intent: Intent::Prefetch,
            keys: keys_at(frame, source.successor(), 0),
        });
    }
    Cover {
        source,
        cells: cells_at(frame, source, 0),
        strata,
    }
}

pub fn visible_keys(frame: Frame, level: SourceLevel, apron: u8) -> Vec<TileKey> {
    keys_at(frame, level, i64::from(apron))
}

fn keys_at(frame: Frame, level: SourceLevel, apron: i64) -> Vec<TileKey> {
    let mut keys = cells_at(frame, level, apron)
        .into_iter()
        .map(|cell| cell.key)
        .collect::<Vec<_>>();
    keys.sort_unstable();
    keys.dedup();
    keys.sort_unstable_by(|left, right| {
        tile_distance(*left, frame.camera.center.xy())
            .total_cmp(&tile_distance(*right, frame.camera.center.xy()))
    });
    keys
}

fn cells_at(frame: Frame, level: SourceLevel, apron: i64) -> Vec<TileCell> {
    let divisions = 1_u32 << level.get();
    let bounds = frame.world_bounds();
    let scale = f64::from(divisions);
    let left = (bounds[0] * scale).floor() as i64 - apron;
    let right = (bounds[2] * scale).floor() as i64 + apron;
    let top = ((bounds[1] * scale).floor() as i64 - apron).max(0);
    let bottom = (bounds[3] * scale)
        .floor()
        .min(f64::from(divisions.saturating_sub(1))) as i64
        + apron;
    let bottom = bottom.min(i64::from(divisions.saturating_sub(1)));
    let mut cells = Vec::new();
    for raw_y in top..=bottom {
        for raw_x in left..=right {
            cells.push(TileCell {
                key: TileKey {
                    zoom: level.get(),
                    x: raw_x.rem_euclid(i64::from(divisions)) as u32,
                    y: raw_y as u32,
                },
                wrap: i32::try_from(raw_x.div_euclid(i64::from(divisions))).unwrap_or_default(),
            });
        }
    }
    cells.sort_unstable_by(|left, right| {
        tile_distance(left.key, frame.camera.center.xy())
            .total_cmp(&tile_distance(right.key, frame.camera.center.xy()))
    });
    cells
}

fn tile_distance(key: TileKey, center: [f64; 2]) -> f64 {
    let scale = f64::from(1_u32 << key.zoom);
    let x = (f64::from(key.x) + 0.5) / scale;
    let y = (f64::from(key.y) + 0.5) / scale;
    let dx = wrapped_delta(x, center[0]);
    dx.mul_add(dx, (y - center[1]).powi(2))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Camera, World, Zoom};

    fn view(level: f64) -> Camera {
        Camera::new(World::EQUATOR, Zoom::new(level).expect("finite zoom"))
    }

    const fn detail(source: u8, prefetch: bool) -> DetailPlan {
        DetailPlan {
            source: SourceLevel::new(source),
            prefetch,
        }
    }

    #[test]
    fn cover_demands_one_fallback_and_current_detail_only() {
        let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1200.0, 800.0));
        let cover = cover(Frame::new(view(10.0), rect), detail(9, false), None);
        assert_eq!(cover.strata.len(), 2);
        assert_eq!(cover.strata[0].intent, Intent::Fallback);
        assert_eq!(cover.strata[1].intent, Intent::Required);
        assert_eq!(cover.source, SourceLevel::new(9));
        assert!(
            cover
                .cells
                .iter()
                .all(|cell| cell.key.zoom == cover.source.get())
        );
    }

    #[test]
    fn visible_cells_are_independent_units_of_refinement() {
        let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1200.0, 800.0));
        let cover = cover(Frame::new(view(10.0), rect), detail(9, true), None);
        assert_eq!(cover.strata.len(), 3);
        assert_eq!(cover.strata[2].intent, Intent::Prefetch);
        let cells = cover.cells;
        assert!(cells.len() > 1);
        let demoted = cells[0]
            .key
            .ancestor(SourceLevel::new(cover.source.get() - 1));
        assert_eq!(demoted.zoom + 1, cells[0].key.zoom);
        assert!(
            cells[1..]
                .iter()
                .all(|cell| cell.key.zoom == cover.source.get())
        );
    }

    #[test]
    fn world_wrap_never_duplicates_archive_demand() {
        let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1440.0, 920.0));
        let cover = cover(Frame::new(view(1.0), rect), detail(0, false), None);
        for stratum in cover.strata {
            let distinct = stratum
                .keys
                .iter()
                .copied()
                .collect::<std::collections::HashSet<_>>();
            assert_eq!(distinct.len(), stratum.keys.len());
        }
    }

    #[test]
    fn detail_governor_overscales_hysteretically_and_prefetches_by_deadline() {
        let now = Instant::now();
        let mut governor = DetailGovernor::default();
        let ceiling = SourceLevel::new(15);
        assert_eq!(
            governor.resolve(10.0, ceiling, Duration::from_millis(250), now),
            detail(9, false)
        );
        assert_eq!(
            governor.resolve(
                10.30,
                ceiling,
                Duration::from_millis(250),
                now + Duration::from_millis(100),
            ),
            detail(9, true)
        );
        assert_eq!(
            governor.resolve(
                10.30,
                ceiling,
                Duration::from_millis(250),
                now + Duration::from_millis(250),
            ),
            detail(9, false)
        );
        assert_eq!(
            governor.resolve(
                10.34,
                ceiling,
                Duration::from_millis(250),
                now + Duration::from_millis(300),
            ),
            detail(10, false)
        );
        assert_eq!(
            governor.resolve(
                10.05,
                ceiling,
                Duration::from_millis(250),
                now + Duration::from_millis(400),
            ),
            detail(10, false)
        );
        assert_eq!(
            governor.resolve(
                9.99,
                ceiling,
                Duration::from_millis(250),
                now + Duration::from_millis(500),
            ),
            detail(9, false)
        );
    }
}
