use crate::{
    AnnotationComposition, Corpus, Envelope, Frame, Lettering, Sheet, SourceLevel, Supply, TileKey,
    VectorGap, VectorTile, World,
    annotation::{self, Marker},
    clock::{CartographicClock, CartographicPlan},
    decoder::{APPARITION_SPAN, apparition},
    detail as tiles,
    render::{GeometryPass, VectorLayer, VectorMapGpu, VectorPaint, VectorPatch},
    worker::{Armory, Event},
};
use anyhow::Result;
use brass_poolrooms::chrome;
use egui::{Color32, Painter};
use eternalist_apps::{
    Capabilities,
    egui_wgpu::{CallbackResources, wgpu},
};
use std::{
    collections::{HashMap, HashSet, VecDeque},
    sync::Arc,
    time::{Duration, Instant},
};
const VECTOR_CEILING: usize = 512 * 1_048_576;
const RETRY_FLOOR: Duration = Duration::from_millis(250);
const RETRY_CEILING: Duration = Duration::from_secs(30);
const READY_LATENCY_SEED: Duration = Duration::from_millis(250);
const PRESENTATION_TRANSITION: Duration = Duration::from_millis(160);
const ABSORB_BUDGET: Duration = Duration::from_millis(2);
const ABSORB_LIMIT: usize = 8;

pub struct Basemap {
    annotations: annotation::Engine,
    corpus: Corpus,
    armory: Option<Armory>,
    tiles: VectorBank,
    presented: Arc<[VectorPatch]>,
    prewarm: Arc<[VectorPatch]>,
    transition: Option<PresentationTransition>,
    inflight: HashMap<TileKey, Instant>,
    missing: HashSet<TileKey>,
    retries: HashMap<TileKey, Retry>,
    demand: Vec<TileKey>,
    demand_dirty: bool,
    detail: tiles::DetailGovernor,
    cartographic_zoom: f32,
    readiness: ReadinessOracle,
    presentation: Option<PresentationStamp>,
    presentation_revision: u64,
    archive_zoom: Option<u8>,
    sheet: Arc<dyn Sheet>,
    envelope: Envelope,
    clock: Option<CartographicClock>,
    cartography: Option<CartographicPlan>,
    ceiling: SourceLevel,
    archive: ArchiveState,
    source_ready: bool,
    fault: Option<String>,
    tile_fault: Option<(TileKey, String)>,
}

struct Retry {
    failures: u8,
    after: Instant,
    ready: bool,
}

struct ReadinessOracle(Duration);

/// Every input of one presentation choice; any change re-chooses residents.
struct PresentationStamp {
    frame: Frame,
    source: SourceLevel,
    cells: Vec<tiles::TileCell>,
    bank_revision: u64,
    /// Settled cartography may upgrade every cell coherently; a moving camera
    /// keeps prior patches. The stamp must remember which law chose it, or a
    /// camera that settles after its last tile arrives never upgrades.
    permit_upgrade: bool,
}

struct PresentationTransition {
    prior: Arc<[VectorPatch]>,
    begun: Instant,
}

impl Retry {
    fn fail(prior: Option<&Self>, now: Instant) -> Self {
        let failures = prior.map_or(1, |retry| retry.failures.saturating_add(1));
        let factor = 1_u32 << failures.saturating_sub(1).min(7);
        let delay = RETRY_FLOOR.saturating_mul(factor).min(RETRY_CEILING);
        Self {
            failures,
            after: now + delay,
            ready: false,
        }
    }
}

impl Default for ReadinessOracle {
    fn default() -> Self {
        Self(READY_LATENCY_SEED)
    }
}

impl ReadinessOracle {
    const fn estimate(&self) -> Duration {
        self.0
    }

    fn observe(&mut self, elapsed: Duration) {
        self.0 = if elapsed > self.0 {
            elapsed
        } else {
            self.0.mul_f64(0.875) + elapsed.mul_f64(0.125)
        };
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ArchiveState {
    Absent,
    Pending,
    Open,
    Failed(String),
}

impl Basemap {
    pub fn raise(
        ctx: &egui::Context,
        supply: Supply,
        sheet: impl Sheet,
        envelope: Envelope,
    ) -> Result<Self> {
        let ceiling = supply.configured_ceiling();
        let archive = if matches!(supply, Supply::Origin(_)) {
            ArchiveState::Absent
        } else {
            ArchiveState::Pending
        };
        let sheet: Arc<dyn Sheet> = Arc::new(sheet);
        let armory = Armory::spawn(ctx, supply, Arc::clone(&sheet))?;
        Ok(Self {
            annotations: annotation::Engine::default(),
            corpus: Corpus::mint(),
            armory: Some(armory),
            tiles: VectorBank::new(VECTOR_CEILING),
            presented: Arc::from([]),
            prewarm: Arc::from([]),
            transition: None,
            inflight: HashMap::new(),
            missing: HashSet::new(),
            retries: HashMap::new(),
            demand: Vec::new(),
            demand_dirty: true,
            detail: tiles::DetailGovernor::default(),
            cartographic_zoom: 0.0,
            readiness: ReadinessOracle::default(),
            presentation: None,
            presentation_revision: 0,
            archive_zoom: None,
            sheet,
            envelope,
            clock: None,
            cartography: None,
            ceiling,
            archive,
            source_ready: false,
            fault: None,
            tile_fault: None,
        })
    }

    pub fn install_gpu(
        resources: &mut CallbackResources,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        capabilities: Capabilities,
    ) {
        if !resources.contains::<VectorMapGpu>() {
            resources.insert(VectorMapGpu::new(device, format, capabilities));
        }
    }

    pub fn retarget(&mut self, ctx: &egui::Context, supply: Supply) -> Result<()> {
        let ceiling = supply.configured_ceiling();
        let archive = if matches!(supply, Supply::Origin(_)) {
            ArchiveState::Absent
        } else {
            ArchiveState::Pending
        };
        self.armory = Some(Armory::spawn(ctx, supply, Arc::clone(&self.sheet))?);
        self.inflight.clear();
        self.missing.clear();
        self.retries.clear();
        self.demand.clear();
        self.demand_dirty = true;
        self.archive_zoom = None;
        self.readiness = ReadinessOracle::default();
        self.presentation = None;
        self.prewarm = Arc::from([]);
        self.ceiling = ceiling;
        self.archive = archive;
        self.source_ready = false;
        self.fault = None;
        self.tile_fault = None;
        Ok(())
    }

    pub const fn envelope(&self) -> Envelope {
        self.envelope
    }

    pub const fn archive_state(&self) -> &ArchiveState {
        &self.archive
    }

    pub const fn source_ready(&self) -> bool {
        self.source_ready
    }

    pub fn tile_fault(&self) -> Option<(TileKey, &str)> {
        self.tile_fault
            .as_ref()
            .map(|(key, message)| (*key, message.as_str()))
    }

    pub fn fault(&self) -> Option<&str> {
        self.fault.as_deref()
    }

    pub fn survey(&mut self, frame: Frame, ctx: &egui::Context) -> CartographicPlan {
        let cartography = self
            .clock
            .get_or_insert_with(|| CartographicClock::new(frame.camera))
            .observe(frame.camera, ctx);
        self.survey_with_plan(frame, ctx, cartography);
        cartography
    }

    /// Survey with a clock the caller also uses while no basemap is available.
    pub fn survey_with_plan(
        &mut self,
        frame: Frame,
        ctx: &egui::Context,
        cartography: CartographicPlan,
    ) {
        self.absorb(ctx);
        self.service_deadline_reached(Instant::now());
        self.cartography = Some(cartography);
        self.resolve(frame, cartography, ctx);
        if let Some(deadline) = self.service_deadline() {
            ctx.request_repaint_after(deadline.saturating_duration_since(Instant::now()));
        }
    }

    pub fn paint_paper(&self, painter: &Painter, frame: Frame) {
        painter.rect_filled(frame.rect, 0.0, self.sheet.paper());
    }

    pub fn paint_fills(&self, painter: &Painter, frame: Frame) {
        self.submit(painter, frame, GeometryPass::Fills, Arc::from([]));
    }

    pub fn paint_strokes(&self, painter: &Painter, frame: Frame) {
        self.paint_strokes_with_gaps(painter, frame, Arc::from([]));
    }

    pub fn paint_strokes_with_gaps(&self, painter: &Painter, frame: Frame, gaps: Arc<[VectorGap]>) {
        self.submit(painter, frame, GeometryPass::Strokes, gaps);
    }

    pub fn paint_base(&self, painter: &Painter, frame: Frame) {
        self.submit(painter, frame, GeometryPass::Both, Arc::from([]));
    }

    pub fn paint_lettering(&mut self, painter: &Painter, frame: Frame) {
        match self.sheet.lettering() {
            Lettering::Outlined => self.paint_outlined(painter, frame),
            Lettering::Composed => self
                .compose_annotations(painter, frame, 0, [], [])
                .paint(painter),
        }
    }

    #[must_use]
    pub fn has_presented_tiles(&self) -> bool {
        !self.presented.is_empty()
    }

    #[must_use]
    pub fn presented_tile_count(&self) -> usize {
        self.presented.len()
    }

    /// Whether a settled camera's every visible cell presents its own tile,
    /// not an ancestor, with no presentation cross-fade remaining. A moving
    /// camera's cells still belong to the zoom it is leaving.
    #[must_use]
    pub fn painted(&self) -> bool {
        self.transition.is_none()
            && self.presentation.as_ref().is_some_and(|stamp| {
                stamp.permit_upgrade
                    && stamp.cells.iter().all(|cell| {
                        self.missing.contains(&cell.key)
                            || self.presented.iter().any(|patch| {
                                patch.cell == Some(*cell) && patch.tile.key == cell.key
                            })
                    })
            })
    }

    /// Whether the basemap archive this field reads is materialized and open.
    #[must_use]
    pub const fn archived(&self) -> bool {
        self.archive_zoom.is_some()
    }

    pub fn absorb(&mut self, ctx: &egui::Context) {
        let _phase = tracing::info_span!(
            target: "eternalist::product",
            "basemap.absorb"
        )
        .entered();
        if self.armory.is_none() {
            return;
        }
        let begun = Instant::now();
        let mut absorbed = 0;
        while absorbed < ABSORB_LIMIT
            && begun.elapsed() < ABSORB_BUDGET
            && let Some(event) = self
                .armory
                .as_ref()
                .and_then(|armory| armory.events.try_recv().ok())
        {
            absorbed += 1;
            match event {
                Event::Ready {
                    ceiling,
                    archive_zoom,
                } => {
                    self.source_ready = true;
                    self.ceiling = ceiling;
                    self.archive_zoom = archive_zoom;
                    if archive_zoom.is_some() {
                        self.archive = ArchiveState::Open;
                    }
                }
                Event::ArchiveOpen(level) => {
                    self.archive_zoom = Some(level);
                    self.archive = ArchiveState::Open;
                }
                Event::ArchiveFailed(message) => self.archive = ArchiveState::Failed(message),
                Event::Loaded(tile) => {
                    let key = tile.key;
                    if let Some(begun) = self.inflight.remove(&key) {
                        self.readiness.observe(begun.elapsed());
                    }
                    self.retries.remove(&key);
                    self.tiles.insert(tile);
                }
                Event::Missing(key) => {
                    self.inflight.remove(&key);
                    self.retries.remove(&key);
                    self.missing.insert(key);
                }
                Event::Fault { key, message } => {
                    eprintln!("basemap unavailable: {message}");
                    if let Some(key) = key {
                        self.inflight.remove(&key);
                        let retry = Retry::fail(self.retries.get(&key), Instant::now());
                        self.retries.insert(key, retry);
                        self.tile_fault = Some((key, message));
                    } else {
                        self.fault = Some(message.clone());
                        if self.archive == ArchiveState::Pending {
                            self.archive = ArchiveState::Failed(message);
                        }
                    }
                }
            }
            self.demand_dirty = true;
        }
        if self
            .armory
            .as_ref()
            .is_some_and(|armory| !armory.events.is_empty())
        {
            ctx.request_repaint();
        }
    }

    #[must_use]
    pub fn service_deadline(&self) -> Option<Instant> {
        self.demand
            .iter()
            .filter(|key| !self.inflight.contains_key(key))
            .filter_map(|key| self.retries.get(key))
            .filter(|retry| !retry.ready)
            .map(|retry| retry.after)
            .min()
    }

    pub fn service_deadline_reached(&mut self, now: Instant) -> bool {
        let mut matured = false;
        for (key, retry) in &mut self.retries {
            if self.demand.contains(key) && !retry.ready && retry.after <= now {
                retry.ready = true;
                matured = true;
            }
        }
        self.demand_dirty |= matured;
        matured
    }

    fn resolve(&mut self, frame: Frame, cartography: CartographicPlan, ctx: &egui::Context) {
        let _phase = tracing::info_span!(
            target: "eternalist::product",
            "basemap.resolve"
        )
        .entered();
        self.retire_mature_transition();
        if !self.source_ready {
            return;
        }
        self.cartographic_zoom = frame.camera.zoom.get() as f32;
        let bank_revision = self.tiles.revision();
        let permit_upgrade = !cartography.moving;
        if !self.demand_dirty
            && self.presentation.as_ref().is_some_and(|stamp| {
                stamp.frame == frame
                    && stamp.bank_revision == bank_revision
                    && stamp.permit_upgrade == permit_upgrade
            })
        {
            return;
        }
        let detail = self.detail.resolve(
            frame.camera.zoom.get(),
            self.ceiling,
            self.readiness.estimate(),
            Instant::now(),
        );
        let cover = tiles::cover(frame, detail, self.archive_zoom);
        self.demand_cover(&cover, ctx);
        if self.presentation.as_ref().is_some_and(|stamp| {
            stamp.frame == frame
                && stamp.source == cover.source
                && stamp.cells == cover.cells
                && stamp.bank_revision == bank_revision
                && stamp.permit_upgrade == permit_upgrade
        }) {
            return;
        }
        let preferred = self
            .presented
            .iter()
            .filter_map(|patch| patch.cell.map(|cell| (cell, patch.tile.key)))
            .collect::<HashMap<_, _>>();
        let choices = choose_residents(
            &cover.cells,
            cover.source,
            permit_upgrade,
            &preferred,
            |key| self.tiles.contains(key),
        );
        let mut resident = choices.iter().map(|(_, key)| *key).collect::<Vec<_>>();
        resident.sort_unstable();
        resident.dedup();
        let resident = resident
            .into_iter()
            .filter_map(|key| self.tiles.get(key).cloned().map(|tile| (key, tile)))
            .collect::<HashMap<_, _>>();
        let patches = choices
            .into_iter()
            .filter_map(|(cell, key)| {
                resident
                    .get(&key)
                    .cloned()
                    .map(|tile| VectorPatch::clipped(tile, cell))
            })
            .collect::<Vec<_>>();
        let chosen = patches
            .iter()
            .map(|patch| patch.tile.key)
            .collect::<HashSet<_>>();
        let mut prewarm = cover
            .cells
            .iter()
            .copied()
            .filter(|cell| !chosen.contains(&cell.key))
            .filter_map(|cell| {
                self.tiles
                    .get(cell.key)
                    .cloned()
                    .map(|tile| VectorPatch::clipped(tile, cell))
            })
            .collect::<Vec<_>>();
        prewarm.sort_unstable_by_key(|patch| patch.tile.key);
        prewarm.dedup_by_key(|patch| patch.tile.key);
        self.prewarm = prewarm.into();
        if !same_patches(&patches, &self.presented) {
            if !cartography.moving
                && !self.presented.is_empty()
                && patch_sources_differ(&patches, &self.presented)
            {
                self.transition = Some(PresentationTransition {
                    prior: Arc::clone(&self.presented),
                    begun: Instant::now(),
                });
            }
            self.presented = patches.into();
            self.presentation_revision = self.presentation_revision.saturating_add(1);
        }
        self.presentation = Some(PresentationStamp {
            frame,
            source: cover.source,
            cells: cover.cells,
            bank_revision,
            permit_upgrade,
        });
    }

    fn retire_mature_transition(&mut self) {
        if self
            .transition
            .as_ref()
            .is_some_and(|transition| transition.begun.elapsed() >= PRESENTATION_TRANSITION)
        {
            self.transition = None;
        }
    }

    fn submit(
        &self,
        painter: &Painter,
        frame: Frame,
        geometry: GeometryPass,
        gaps: Arc<[VectorGap]>,
    ) {
        if !self.presented.is_empty() {
            let patches = self.presentation_layers(painter);
            painter.add(eternalist_apps::egui_wgpu::Callback::new_paint_callback(
                frame.rect,
                VectorPaint {
                    layer: VectorLayer::Basemap,
                    corpus: self.corpus,
                    geometry,
                    gaps,
                    patches,
                    prewarm: Arc::clone(&self.prewarm),
                    repaint: painter.ctx().clone(),
                    frame,
                    settled: self.cartography.is_some_and(|plan| !plan.moving),
                    outlined: self.sheet.lettering() == Lettering::Outlined,
                    view_zoom: self.cartographic_zoom,
                    apparition_span: APPARITION_SPAN,
                },
            ));
        }
    }

    fn presentation_layers(&self, painter: &Painter) -> Arc<[VectorPatch]> {
        let Some(transition) = &self.transition else {
            return Arc::clone(&self.presented);
        };
        let maturity = smooth_transition(
            transition.begun.elapsed().as_secs_f32() / PRESENTATION_TRANSITION.as_secs_f32(),
        );
        if maturity >= 1.0 {
            return Arc::clone(&self.presented);
        }
        painter.ctx().request_repaint();
        transition
            .prior
            .iter()
            .cloned()
            .map(|patch| patch.with_opacity(1.0))
            .chain(
                self.presented
                    .iter()
                    .cloned()
                    .map(|patch| patch.with_opacity(maturity)),
            )
            .collect()
    }

    pub fn compose_annotations<'a>(
        &'a mut self,
        painter: &Painter,
        frame: Frame,
        supplement_revision: u64,
        line_supplements: impl IntoIterator<Item = annotation::LineLabel<'a>>,
        markers: impl IntoIterator<Item = Marker<'a>>,
    ) -> Arc<AnnotationComposition> {
        self.compose_annotations_with(painter, frame, supplement_revision, |_| {
            (line_supplements, markers)
        })
    }

    pub const fn marker_count(&self) -> usize {
        self.annotations.marker_count()
    }

    pub fn compose_annotations_with<'a, L, M>(
        &'a mut self,
        painter: &Painter,
        frame: Frame,
        supplement_revision: u64,
        supplements: impl FnOnce(CartographicPlan) -> (L, M),
    ) -> Arc<AnnotationComposition>
    where
        L: IntoIterator<Item = annotation::LineLabel<'a>>,
        M: IntoIterator<Item = Marker<'a>>,
    {
        let cartography = self.cartography.unwrap_or(CartographicPlan {
            zoom: frame.camera.zoom,
            epoch: 0,
            moving: false,
        });
        let _phase = tracing::info_span!(
            target: "eternalist::product",
            "basemap.annotations"
        )
        .entered();
        let stamp = annotation::Stamp {
            epoch: cartography.epoch,
            presentation: self.presentation_revision,
            supplement: supplement_revision,
        };
        if (cartography.moving && self.annotations.inhabited()) || self.annotations.coherent(stamp)
        {
            return self.annotations.project(painter, frame.camera, frame.rect);
        }
        let points = self
            .presented
            .iter()
            .flat_map(|patch| {
                patch
                    .tile
                    .labels
                    .iter()
                    .filter(|label| patch.owns_label_anchor(label.world))
            })
            .map(|label| annotation::PointLabel {
                world: label.world,
                text: label.text.as_ref(),
                kind: label.kind,
                rank: label.rank,
                size: label.size,
                onset_zoom: label.onset_zoom,
            });
        let roads = self
            .presented
            .iter()
            .flat_map(|patch| {
                patch.tile.line_labels.iter().filter(|label| {
                    label
                        .path
                        .get(label.path.len() / 2)
                        .is_some_and(|world| patch.owns_label_anchor(*world))
                })
            })
            .map(|label| annotation::LineLabel {
                path: &label.path,
                text: label.text.as_ref(),
                rank: label.rank,
                size: label.size + 1.0,
                onset_zoom: label.onset_zoom,
                ink: Color32::BLACK,
                halo: None,
                repeatable: true,
                break_line: false,
            });
        let (line_supplements, markers) = supplements(cartography);
        self.annotations.reconcile(
            painter,
            annotation::Reconciliation {
                frame,
                cartography,
                stamp,
            },
            points,
            roads.chain(line_supplements),
            markers,
        )
    }

    fn paint_outlined(&self, painter: &Painter, frame: Frame) {
        let map_rect = frame.rect;
        let mut candidates = self
            .presented
            .iter()
            .flat_map(|patch| {
                patch
                    .tile
                    .labels
                    .iter()
                    .filter(|label| patch.owns_label_anchor(label.world))
            })
            .collect::<Vec<_>>();
        candidates.sort_unstable_by_key(|label| label.rank);
        let mut occupied = Vec::<egui::Rect>::new();
        for label in candidates {
            let maturity = apparition(frame.camera.zoom.get() as f32, label.onset_zoom);
            if maturity <= 0.01 {
                continue;
            }
            let Some(world) = World::new(label.world) else {
                continue;
            };
            let anchor = frame.screen_at(world);
            let size = label.size * (0.88 + 0.12 * maturity);
            let width = label.text.chars().count() as f32 * size * 0.58;
            let footprint =
                egui::Rect::from_center_size(anchor, egui::vec2(width.max(size), size * 1.25))
                    .expand(2.0);
            if !map_rect.contains_rect(footprint)
                || occupied.iter().any(|prior| prior.intersects(footprint))
            {
                continue;
            }
            occupied.push(footprint);
            if occupied.len() >= 180 {
                break;
            }
            let font = chrome::spatial_font(painter.ctx(), size, egui::FontFamily::Proportional);
            let [r, g, b, _] = self.sheet.paper().to_array();
            let halo = Color32::from_rgba_unmultiplied(r, g, b, (178.0 * maturity) as u8);
            for offset in [
                egui::vec2(-1.0, 0.0),
                egui::vec2(1.0, 0.0),
                egui::vec2(0.0, -1.0),
                egui::vec2(0.0, 1.0),
                egui::vec2(-0.7, -0.7),
                egui::vec2(0.7, -0.7),
                egui::vec2(-0.7, 0.7),
                egui::vec2(0.7, 0.7),
            ] {
                let _halo = painter.text(
                    anchor + offset,
                    egui::Align2::CENTER_CENTER,
                    label.text.as_ref(),
                    font.clone(),
                    halo,
                );
            }
            let _label = painter.text(
                anchor,
                egui::Align2::CENTER_CENTER,
                label.text.as_ref(),
                font,
                Color32::from_black_alpha((215.0 * maturity) as u8),
            );
        }
    }

    fn demand_cover(&mut self, cover: &tiles::Cover, ctx: &egui::Context) {
        let demand = cover.demand_order();
        let changed = demand != self.demand;
        if changed {
            if let Some(armory) = &self.armory {
                for key in armory.preempt() {
                    self.inflight.remove(&key);
                }
            }
            self.demand = demand;
        }
        if !changed && !std::mem::take(&mut self.demand_dirty) {
            return;
        }
        let mut unsettled = false;
        for key in self.demand.clone() {
            unsettled |= self.demand(key, ctx);
        }
        self.demand_dirty = unsettled;
    }

    fn demand(&mut self, key: TileKey, ctx: &egui::Context) -> bool {
        let Some(armory) = &self.armory else {
            return false;
        };
        if self.tiles.contains(key)
            || self.inflight.contains_key(&key)
            || self.missing.contains(&key)
        {
            return false;
        }
        if self.retries.get(&key).is_some_and(|retry| !retry.ready) {
            return true;
        }
        if armory.request(key) {
            self.inflight.insert(key, Instant::now());
            false
        } else {
            ctx.request_repaint();
            true
        }
    }
}

fn choose_residents(
    cells: &[tiles::TileCell],
    source: SourceLevel,
    permit_upgrade: bool,
    preferred: &HashMap<tiles::TileCell, TileKey>,
    mut resident: impl FnMut(TileKey) -> bool,
) -> Vec<(tiles::TileCell, TileKey)> {
    let coherent = permit_upgrade && cells.iter().all(|cell| resident(cell.key));
    cells
        .iter()
        .copied()
        .filter_map(|cell| {
            if coherent {
                return Some((cell, cell.key));
            }
            if let Some(&key) = preferred.get(&cell)
                && resident(key)
            {
                return Some((cell, key));
            }
            (0..=source.get()).rev().find_map(|level| {
                let key = cell.key.ancestor(SourceLevel::new(level));
                resident(key).then_some((cell, key))
            })
        })
        .collect()
}

fn same_patches(left: &[VectorPatch], right: &[VectorPatch]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|(left, right)| Arc::ptr_eq(&left.tile, &right.tile) && left.cell == right.cell)
}

fn patch_sources_differ(left: &[VectorPatch], right: &[VectorPatch]) -> bool {
    left.len() != right.len()
        || left
            .iter()
            .zip(right)
            .any(|(left, right)| left.tile.key != right.tile.key)
}

fn smooth_transition(phase: f32) -> f32 {
    let phase = phase.clamp(0.0, 1.0);
    phase * phase * 2.0_f32.mul_add(-phase, 3.0)
}

struct VectorBank {
    ceiling: usize,
    bytes: usize,
    epoch: u64,
    revision: u64,
    tiles: HashMap<TileKey, VectorEntry>,
    order: VecDeque<(TileKey, u64)>,
}

struct VectorEntry {
    tile: Arc<VectorTile>,
    bytes: usize,
    touched: u64,
}

impl VectorBank {
    fn new(ceiling: usize) -> Self {
        Self {
            ceiling,
            bytes: 0,
            epoch: 0,
            revision: 0,
            tiles: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    fn contains(&self, key: TileKey) -> bool {
        self.tiles.contains_key(&key)
    }

    const fn revision(&self) -> u64 {
        self.revision
    }

    fn get(&mut self, key: TileKey) -> Option<&Arc<VectorTile>> {
        self.epoch = self.epoch.saturating_add(1);
        let entry = self.tiles.get_mut(&key)?;
        entry.touched = self.epoch;
        self.order.push_back((key, self.epoch));
        Some(&entry.tile)
    }

    fn insert(&mut self, tile: Arc<VectorTile>) {
        let key = tile.key;
        let bytes = tile.resident_bytes();
        self.epoch = self.epoch.saturating_add(1);
        self.revision = self.revision.saturating_add(1);
        let fresh = VectorEntry {
            tile,
            bytes,
            touched: self.epoch,
        };
        self.order.push_back((key, self.epoch));
        if let Some(prior) = self.tiles.insert(key, fresh) {
            self.bytes = self.bytes.saturating_sub(prior.bytes);
        }
        self.bytes = self.bytes.saturating_add(bytes);
        while self.bytes > self.ceiling && self.tiles.len() > 1 {
            let Some((victim, epoch)) = self.order.pop_front() else {
                break;
            };
            if self
                .tiles
                .get(&victim)
                .is_none_or(|entry| entry.touched != epoch)
            {
                continue;
            }
            let Some(victim) = self.tiles.remove(&victim) else {
                break;
            };
            self.bytes = self.bytes.saturating_sub(victim.bytes);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Camera, Zoom};

    fn frame() -> Frame {
        let rect = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(1_200.0, 800.0));
        Frame::new(
            Camera::new(World::EQUATOR, Zoom::new(10.0).expect("finite zoom")),
            rect,
        )
    }

    #[test]
    fn transient_vector_faults_back_off_monotonically_and_cap() {
        let now = Instant::now();
        let mut retry = Retry::fail(None, now);
        let mut prior = retry.after;
        for _ in 0..32 {
            retry = Retry::fail(Some(&retry), now);
            assert!(retry.after >= prior);
            prior = retry.after;
        }
        assert_eq!(retry.after.duration_since(now), RETRY_CEILING);
    }

    #[test]
    fn demand_serves_detail_and_fallback_before_speculation() {
        fn stratum(intent: tiles::Intent, zoom: u8) -> tiles::Stratum {
            tiles::Stratum {
                intent,
                keys: vec![TileKey { zoom, x: 0, y: 0 }],
            }
        }
        let cover = tiles::Cover {
            source: SourceLevel::new(10),
            cells: Vec::new(),
            strata: vec![
                stratum(tiles::Intent::Fallback, 7),
                stratum(tiles::Intent::Required, 10),
                stratum(tiles::Intent::Prefetch, 11),
            ],
        };

        assert_eq!(
            {
                cover
                    .demand_order()
                    .into_iter()
                    .map(|key| key.zoom)
                    .collect::<Vec<_>>()
            },
            [7, 10, 11]
        );
    }

    #[test]
    fn each_visible_cell_selects_its_own_finest_resident_ancestor() {
        let frame = frame();
        let cover = tiles::cover(
            frame,
            tiles::DetailPlan {
                source: SourceLevel::new(9),
                prefetch: false,
            },
            None,
        );
        assert!(cover.cells.len() > 1);
        let exact = cover.cells[0].key;
        let fallback = cover.cells[1]
            .key
            .ancestor(SourceLevel::new(cover.source.get() - 1));
        let choices = choose_residents(
            &cover.cells[..2],
            cover.source,
            true,
            &HashMap::new(),
            |key| key == exact || key == fallback,
        );
        assert_eq!(choices.len(), 2);
        assert_eq!(choices[0].1, exact);
        assert_eq!(choices[1].1, fallback);
    }

    #[test]
    fn source_cover_upgrades_only_when_every_visible_cell_is_ready() {
        let frame = frame();
        let cover = tiles::cover(
            frame,
            tiles::DetailPlan {
                source: SourceLevel::new(9),
                prefetch: false,
            },
            None,
        );
        let cells = &cover.cells[..2];
        let parent = SourceLevel::new(8);
        let preferred = cells
            .iter()
            .map(|cell| (*cell, cell.key.ancestor(parent)))
            .collect::<HashMap<_, _>>();
        let mut resident = preferred.values().copied().collect::<HashSet<_>>();
        resident.insert(cells[0].key);

        let partial = choose_residents(cells, cover.source, true, &preferred, |key| {
            resident.contains(&key)
        });
        assert!(partial.iter().all(|(cell, key)| *key == preferred[cell]));

        resident.extend(cells.iter().map(|cell| cell.key));
        let coherent = choose_residents(cells, cover.source, true, &preferred, |key| {
            resident.contains(&key)
        });
        assert!(coherent.iter().all(|(cell, key)| *key == cell.key));
    }
}
