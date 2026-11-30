use crate::{Camera, Zoom};
use std::time::{Duration, Instant};

const CARTOGRAPHIC_SETTLE: Duration = Duration::from_millis(90);

#[derive(Clone, Copy, Debug)]
pub struct CartographicPlan {
    pub zoom: Zoom,
    pub epoch: u64,
    pub moving: bool,
}

#[derive(Debug)]
pub struct CartographicClock {
    observed: Camera,
    committed_zoom: Zoom,
    last_motion: Option<Instant>,
    epoch: u64,
}

impl CartographicClock {
    #[must_use]
    pub fn new(viewport: Camera) -> Self {
        Self {
            observed: viewport,
            committed_zoom: viewport.zoom,
            last_motion: None,
            epoch: 0,
        }
    }

    pub fn observe(&mut self, viewport: Camera, ctx: &egui::Context) -> CartographicPlan {
        let (plan, repaint_after) = self.resolve(viewport, Instant::now());
        if let Some(repaint_after) = repaint_after {
            ctx.request_repaint_after(repaint_after);
        }
        plan
    }

    fn resolve(&mut self, viewport: Camera, now: Instant) -> (CartographicPlan, Option<Duration>) {
        let changed = viewport != self.observed;
        if changed {
            self.observed = viewport;
            self.last_motion = Some(now);
        }

        let repaint_after = if let Some(last_motion) = self.last_motion {
            let quiet = now.saturating_duration_since(last_motion);
            if quiet >= CARTOGRAPHIC_SETTLE {
                self.committed_zoom = viewport.zoom;
                self.epoch = self.epoch.saturating_add(1);
                self.last_motion = None;
                None
            } else {
                Some(CARTOGRAPHIC_SETTLE.saturating_sub(quiet))
            }
        } else {
            None
        };
        (
            CartographicPlan {
                zoom: self.committed_zoom,
                epoch: self.epoch,
                moving: self.last_motion.is_some(),
            },
            repaint_after,
        )
    }
}
