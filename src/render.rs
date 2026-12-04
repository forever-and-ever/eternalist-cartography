use crate::{
    FillPoint, Frame, PROJECTION_WGSL, StrokePoint, TileCell, TileKey, VectorTile,
    decoder::MATERIAL_MASK_EDGE,
};
use bytemuck::{Pod, Zeroable};
use egui::Rect;
use eternalist_apps::Capabilities;
use eternalist_apps::egui_wgpu::{CallbackResources, CallbackTrait, ScreenDescriptor, wgpu};
use std::{
    collections::{HashMap, HashSet, VecDeque},
    ops::Range,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};
use wgpu::util::DeviceExt as _;

const GPU_CEILING: usize = 384 * 1_048_576;
const MAX_WRAP_RADIUS: u32 = 2;
const MAX_WRAP_INSTANCES: usize = (MAX_WRAP_RADIUS * 2 + 1) as usize;
const MAX_GAPS: usize = 32;
const GPU_UPLOAD_BUDGET: Duration = Duration::from_millis(3);
const GPU_UPLOAD_BYTES: usize = 8 * 1_048_576;
static NEXT_CORPUS: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct Corpus(u64);

impl Corpus {
    #[must_use]
    pub fn mint() -> Self {
        Self(NEXT_CORPUS.fetch_add(1, Ordering::Relaxed))
    }
}

#[derive(Clone)]
pub struct VectorPaint {
    pub layer: VectorLayer,
    pub corpus: Corpus,
    pub geometry: GeometryPass,
    pub gaps: Arc<[VectorGap]>,
    pub patches: Arc<[VectorPatch]>,
    /// Resident refinements prepared before the CPU presentation promotes
    /// them. They are uploaded but never drawn by this callback.
    pub prewarm: Arc<[VectorPatch]>,
    pub repaint: egui::Context,
    pub frame: Frame,
    pub settled: bool,
    pub outlined: bool,
    pub view_zoom: f32,
    pub apparition_span: f32,
}

#[derive(Clone)]
pub struct VectorPatch {
    pub tile: Arc<VectorTile>,
    pub cell: Option<TileCell>,
    pub detail: u8,
    pub opacity: f32,
}

impl VectorPatch {
    #[must_use]
    pub const fn whole(tile: Arc<VectorTile>) -> Self {
        Self {
            tile,
            cell: None,
            detail: 0,
            opacity: 1.0,
        }
    }

    #[must_use]
    pub const fn clipped(tile: Arc<VectorTile>, cell: TileCell) -> Self {
        Self {
            tile,
            cell: Some(cell),
            detail: 0,
            opacity: 1.0,
        }
    }

    #[must_use]
    pub const fn stratum(mut self, detail: u8) -> Self {
        self.detail = detail;
        self
    }

    #[must_use]
    pub const fn with_opacity(mut self, opacity: f32) -> Self {
        self.opacity = opacity;
        self
    }

    #[must_use]
    pub fn contains(&self, world: [f64; 2]) -> bool {
        self.cell.is_none_or(|cell| cell.contains(world))
    }

    pub(crate) fn owns_label_anchor(&self, world: [f64; 2]) -> bool {
        let Some(cell) = self.cell else {
            return true;
        };
        let key = self.tile.key;
        if cell.key == key {
            return true;
        }
        // The buffer belongs to the supplying tile, but drawing still uses
        // the real anchor. A split ancestor admits that anchor in one cell.
        let divisions = f64::from(1_u32 << key.zoom);
        let origin = [key.x, key.y];
        let [x, y] = std::array::from_fn(|axis| {
            let lower = f64::from(origin[axis]) / divisions;
            let upper = f64::from(origin[axis] + 1) / divisions;
            world[axis].clamp(lower, upper.next_down())
        });
        cell.contains([x, y])
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum VectorLayer {
    Basemap,
    Interrupted,
}

impl VectorLayer {
    const fn slot(self) -> usize {
        match self {
            Self::Basemap => 0,
            Self::Interrupted => 1,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GeometryPass {
    Fills,
    Strokes,
    Both,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct VectorGap {
    center: [f32; 2],
    axis: [f32; 2],
    half_extent: [f32; 2],
    maturity: f32,
    _pad: f32,
}

impl VectorGap {
    #[must_use]
    pub fn screen(
        center: egui::Pos2,
        axis: egui::Vec2,
        half_extent: egui::Vec2,
        maturity: f32,
    ) -> Self {
        Self {
            center: center.to_vec2().into(),
            axis: axis.into(),
            half_extent: half_extent.into(),
            maturity,
            _pad: 0.0,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct GpuKey {
    layer: VectorLayer,
    corpus: Corpus,
    tile: TileKey,
    detail: u8,
}

struct ActiveCorpus {
    corpus: Corpus,
    tiles: Vec<(u8, TileKey)>,
}

impl CallbackTrait for VectorPaint {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        screen: &ScreenDescriptor,
        encoder: &mut wgpu::CommandEncoder,
        resources: &mut CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        if let Some(gpu) = resources.get_mut::<VectorMapGpu>() {
            gpu.prepare(device, queue, encoder, screen.pixels_per_point, self);
        }
        Vec::new()
    }

    fn paint(
        &self,
        info: egui::PaintCallbackInfo,
        pass: &mut wgpu::RenderPass<'static>,
        resources: &CallbackResources,
    ) {
        let Some(gpu) = resources.get::<VectorMapGpu>() else {
            return;
        };
        let projection = &gpu.projections[self.layer.slot()];
        let Some(uniform) = projection.value.as_ref() else {
            return;
        };
        let instances = uniform.wrap_radius * 2 + 1;
        pass.set_bind_group(0, &projection.bind, &[]);
        if self.geometry != GeometryPass::Strokes {
            pass.set_pipeline(&gpu.fill_pipeline);
            for patch in self.patches.iter() {
                if !set_patch_scissor(pass, &info, self, patch) {
                    continue;
                }
                let tile = &patch.tile;
                let Some(tile) = gpu.tiles.get(&GpuKey {
                    layer: self.layer,
                    corpus: self.corpus,
                    tile: tile.key,
                    detail: patch.detail,
                }) else {
                    continue;
                };
                if let Some(baking) = &gpu.baking
                    && let Some(material) = &tile.material
                    && material.view_zoom.is_some()
                    && !exact_fills(self, tile.key)
                {
                    pass.set_pipeline(&baking.material_pipeline);
                    material.paint(pass, &tile.buffer, &tile.transform, instances);
                } else if let Some(draw) = &tile.fills {
                    pass.set_pipeline(&gpu.fill_pipeline);
                    draw.paint(pass, &tile.buffer, &tile.transform, instances);
                }
            }
        }
        if self.geometry != GeometryPass::Fills {
            pass.set_pipeline(if self.layer == VectorLayer::Interrupted {
                &gpu.interrupted_stroke_pipeline
            } else {
                &gpu.stroke_pipeline
            });
            for patch in self.patches.iter() {
                if !set_patch_scissor(pass, &info, self, patch) {
                    continue;
                }
                let tile = &patch.tile;
                if let Some(tile) = gpu.tiles.get(&GpuKey {
                    layer: self.layer,
                    corpus: self.corpus,
                    tile: tile.key,
                    detail: patch.detail,
                }) && let Some(draw) = &tile.strokes
                {
                    draw.paint(pass, &tile.buffer, &tile.transform, instances);
                }
            }
        }
        let clip = info.clip_rect_in_pixels();
        pass.set_scissor_rect(
            clip.left_px.max(0) as u32,
            clip.top_px.max(0) as u32,
            clip.width_px.max(0) as u32,
            clip.height_px.max(0) as u32,
        );
    }
}

fn set_patch_scissor(
    pass: &mut wgpu::RenderPass<'static>,
    info: &egui::PaintCallbackInfo,
    paint: &VectorPaint,
    patch: &VectorPatch,
) -> bool {
    let rect = patch.cell.map_or(info.clip_rect, |cell| {
        let [west, north, east, south] = cell.world_bounds();
        Rect::from_min_max(
            paint.frame.screen_at_raw([west, north]),
            paint.frame.screen_at_raw([east, south]),
        )
        .intersect(info.clip_rect)
    });
    if !rect.is_positive() {
        return false;
    }
    let clip = egui::epaint::ViewportInPixels::from_points(
        &rect,
        info.pixels_per_point,
        info.screen_size_px,
    );
    if clip.width_px <= 0 || clip.height_px <= 0 {
        return false;
    }
    pass.set_scissor_rect(
        clip.left_px.max(0) as u32,
        clip.top_px.max(0) as u32,
        clip.width_px as u32,
        clip.height_px as u32,
    );
    true
}

// A corpus's projection cannot overwrite an earlier layer's draw. Callback
// preparation completes for both layers before either begins painting.
struct Projection {
    buffer: wgpu::Buffer,
    bind: wgpu::BindGroup,
    value: Option<Uniform>,
}

impl Projection {
    fn raise(device: &wgpu::Device, layout: &wgpu::BindGroupLayout) -> Self {
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("vector-map-uniform"),
            size: size_of::<Uniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vector-map"),
            layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            }],
        });
        Self {
            buffer,
            bind,
            value: None,
        }
    }

    fn update(&mut self, queue: &wgpu::Queue, uniform: &Uniform) {
        if self
            .value
            .is_none_or(|current| bytemuck::bytes_of(&current) != bytemuck::bytes_of(uniform))
        {
            queue.write_buffer(&self.buffer, 0, bytemuck::bytes_of(uniform));
            self.value = Some(*uniform);
        }
    }
}

pub(crate) struct VectorMapGpu {
    fill_pipeline: wgpu::RenderPipeline,
    stroke_pipeline: wgpu::RenderPipeline,
    interrupted_stroke_pipeline: wgpu::RenderPipeline,
    baking: Option<Baking>,
    projections: [Projection; 2],
    tiles: HashMap<GpuKey, GpuTile>,
    active: HashMap<VectorLayer, ActiveCorpus>,
    active_set: HashSet<GpuKey>,
    order: VecDeque<(GpuKey, u64)>,
    epoch: u64,
    bytes: usize,
    profile: bool,
}

impl VectorMapGpu {
    pub(crate) fn new(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        capabilities: Capabilities,
    ) -> Self {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vector-map"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(size_of::<Uniform>() as u64),
                },
                count: None,
            }],
        });
        let projections = std::array::from_fn(|_| Projection::raise(device, &layout));
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("vector-map"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vector-map"),
            source: wgpu::ShaderSource::Wgsl([PROJECTION_WGSL, WGSL].concat().into()),
        });
        let fill_pipeline = pipeline(
            device,
            format,
            &pipeline_layout,
            &shader,
            PipelineLaw {
                label: "vector-fill",
                vertex_entry: "fill_vertex",
                fragment_entry: fragment_entry(format),
                vertex: fill_layout(),
            },
        );
        let stroke_pipeline = pipeline(
            device,
            format,
            &pipeline_layout,
            &shader,
            PipelineLaw {
                label: "vector-stroke",
                vertex_entry: "stroke_vertex",
                fragment_entry: fragment_entry(format),
                vertex: stroke_layout(),
            },
        );
        let interrupted_stroke_pipeline = pipeline(
            device,
            format,
            &pipeline_layout,
            &shader,
            PipelineLaw {
                label: "interrupted-stroke",
                vertex_entry: "stroke_vertex",
                fragment_entry: interrupted_fragment_entry(format),
                vertex: stroke_layout(),
            },
        );
        let baking = (!capabilities.power_unconstrained)
            .then(|| Baking::raise(device, format, &layout, &shader));
        Self {
            fill_pipeline,
            baking,
            stroke_pipeline,
            interrupted_stroke_pipeline,
            projections,
            tiles: HashMap::new(),
            active: HashMap::new(),
            active_set: HashSet::new(),
            order: VecDeque::new(),
            epoch: 0,
            bytes: 0,
            profile: std::env::var_os("ETERNALIST_PROFILE_BASEMAP").is_some(),
        }
    }

    fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        pixels_per_point: f32,
        paint: &VectorPaint,
    ) {
        let _phase = tracing::info_span!(
            target: "eternalist::main",
            "gpu.vector_prepare",
            patches = paint.patches.len(),
            prewarm = paint.prewarm.len(),
        )
        .entered();
        let begun = Instant::now();
        let mut incoming = paint
            .patches
            .iter()
            .chain(paint.prewarm.iter())
            .map(|patch| (patch.detail, patch.tile.key))
            .collect::<Vec<_>>();
        incoming.sort_unstable();
        incoming.dedup();
        let changed = self.reconcile_active(paint, &incoming);
        let mut uploaded = 0_usize;
        let mut opacity_uploaded = 0_usize;
        let visible = paint
            .patches
            .iter()
            .map(|patch| GpuKey {
                layer: paint.layer,
                corpus: paint.corpus,
                tile: patch.tile.key,
                detail: patch.detail,
            })
            .collect::<HashSet<_>>();
        let mut seen = HashSet::new();
        let mut deferred = false;
        for patch in paint.patches.iter().chain(paint.prewarm.iter()) {
            let tile = &patch.tile;
            let key = GpuKey {
                layer: paint.layer,
                corpus: paint.corpus,
                tile: tile.key,
                detail: patch.detail,
            };
            if !seen.insert(key) {
                continue;
            }
            if let Some(resident) = self.tiles.get_mut(&key) {
                if visible.contains(&key) {
                    opacity_uploaded += resident.refresh_opacity(queue, patch.opacity);
                }
                continue;
            }
            if uploaded > 0
                && (uploaded >= GPU_UPLOAD_BYTES || begun.elapsed() >= GPU_UPLOAD_BUDGET)
            {
                deferred = true;
                break;
            }
            let resident = GpuTile::raise(
                device,
                queue,
                self.baking.as_ref(),
                tile,
                patch.opacity,
                self.epoch,
            );
            uploaded = uploaded.saturating_add(resident.bytes);
            self.bytes = self.bytes.saturating_add(resident.bytes);
            self.order.push_back((key, self.epoch));
            let _prior = self.tiles.insert(key, resident);
        }
        if deferred {
            paint.repaint.request_repaint();
        }
        let uniform = Uniform::forge(paint, pixels_per_point);
        let projection = &mut self.projections[paint.layer.slot()];
        projection.update(queue, &uniform);
        if let Some(baking) = &self.baking
            && paint.geometry != GeometryPass::Strokes
        {
            for patch in paint
                .patches
                .iter()
                .chain(paint.prewarm.iter().take(usize::from(paint.settled)))
            {
                if exact_fills(paint, patch.tile.key) {
                    continue;
                }
                let key = GpuKey {
                    layer: paint.layer,
                    corpus: paint.corpus,
                    tile: patch.tile.key,
                    detail: patch.detail,
                };
                if let Some(tile) = self.tiles.get_mut(&key)
                    && let Some(material) = &mut tile.material
                {
                    material.bake(
                        encoder,
                        baking,
                        &projection.bind,
                        &tile.buffer,
                        &tile.transform,
                        uniform.wrap_radius,
                        paint.view_zoom,
                        paint.settled,
                    );
                }
            }
        }
        self.reap();
        if self.profile {
            let strata = incoming
                .iter()
                .map(|(detail, _)| *detail)
                .collect::<HashSet<_>>()
                .len();
            eprintln!(
                "vector-gpu prepare_us={} upload_bytes={uploaded} opacity_upload_bytes={opacity_uploaded} active_tiles={} strata={strata} changed={changed}",
                begun.elapsed().as_micros(),
                incoming.len(),
            );
        }
    }

    fn reconcile_active(&mut self, paint: &VectorPaint, incoming: &[(u8, TileKey)]) -> bool {
        let changed = self
            .active
            .get(&paint.layer)
            .is_none_or(|active| active.corpus != paint.corpus || active.tiles != incoming);
        if !changed {
            return false;
        }
        self.epoch = self.epoch.saturating_add(1);
        self.active.insert(
            paint.layer,
            ActiveCorpus {
                corpus: paint.corpus,
                tiles: incoming.to_vec(),
            },
        );
        self.active_set.clear();
        self.active_set
            .extend(self.active.iter().flat_map(|(layer, active)| {
                active.tiles.iter().map(|(detail, tile)| GpuKey {
                    layer: *layer,
                    corpus: active.corpus,
                    tile: *tile,
                    detail: *detail,
                })
            }));
        for key in incoming.iter().map(|(detail, tile)| GpuKey {
            layer: paint.layer,
            corpus: paint.corpus,
            tile: *tile,
            detail: *detail,
        }) {
            if let Some(resident) = self.tiles.get_mut(&key) {
                resident.touched = self.epoch;
                self.order.push_back((key, self.epoch));
            }
        }
        true
    }

    fn reap(&mut self) {
        if self.bytes <= GPU_CEILING {
            return;
        }
        let candidates = self.order.len();
        for _ in 0..candidates {
            let Some((key, epoch)) = self.order.pop_front() else {
                break;
            };
            let Some(resident) = self.tiles.get(&key) else {
                continue;
            };
            if resident.touched != epoch {
                continue;
            }
            if self.active_set.contains(&key) {
                self.order.push_back((key, epoch));
                continue;
            }
            let Some(victim) = self.tiles.remove(&key) else {
                continue;
            };
            self.bytes = self.bytes.saturating_sub(victim.bytes);
            if self.bytes <= GPU_CEILING {
                break;
            }
        }
    }
}

struct PipelineLaw {
    label: &'static str,
    vertex_entry: &'static str,
    fragment_entry: &'static str,
    vertex: wgpu::VertexBufferLayout<'static>,
}

fn pipeline(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    law: PipelineLaw,
) -> wgpu::RenderPipeline {
    let buffers = [Some(law.vertex), Some(tile_layout())];
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(law.label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some(law.vertex_entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &buffers,
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(law.fragment_entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

fn fragment_entry(format: wgpu::TextureFormat) -> &'static str {
    if format.is_srgb() {
        "fragment_linear"
    } else {
        "fragment_gamma"
    }
}

fn interrupted_fragment_entry(format: wgpu::TextureFormat) -> &'static str {
    if format.is_srgb() {
        "fragment_linear_interrupted"
    } else {
        "fragment_gamma_interrupted"
    }
}

const fn fill_layout() -> wgpu::VertexBufferLayout<'static> {
    const ATTRIBUTES: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
        0 => Float32x2,
        1 => Unorm8x4,
        7 => Float32,
        10 => Uint32
    ];
    wgpu::VertexBufferLayout {
        array_stride: size_of::<FillPoint>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &ATTRIBUTES,
    }
}

const fn stroke_layout() -> wgpu::VertexBufferLayout<'static> {
    const ATTRIBUTES: [wgpu::VertexAttribute; 6] = wgpu::vertex_attr_array![
        0 => Float32x2,
        1 => Float32x2,
        2 => Unorm8x4,
        3 => Float32,
        9 => Float32,
        7 => Float32
    ];
    wgpu::VertexBufferLayout {
        array_stride: size_of::<StrokePoint>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &ATTRIBUTES,
    }
}

const fn tile_layout() -> wgpu::VertexBufferLayout<'static> {
    const ATTRIBUTES: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
        4 => Float32x2,
        5 => Float32x2,
        6 => Float32,
        8 => Float32
    ];
    wgpu::VertexBufferLayout {
        array_stride: size_of::<TileInstance>() as u64,
        step_mode: wgpu::VertexStepMode::Instance,
        attributes: &ATTRIBUTES,
    }
}

struct GpuTile {
    key: TileKey,
    fills: Option<Draw>,
    material: Option<MaterialTile>,
    strokes: Option<Draw>,
    buffer: wgpu::Buffer,
    transform: Range<u64>,
    opacity: f32,
    bytes: usize,
    touched: u64,
}

impl GpuTile {
    fn raise(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        baking: Option<&Baking>,
        tile: &VectorTile,
        opacity: f32,
        touched: u64,
    ) -> Self {
        let mut blade = Vec::with_capacity(
            tile.resident_bytes()
                .saturating_add(size_of::<TileInstance>() * MAX_WRAP_INSTANCES),
        );
        let fills = Draw::pack(&mut blade, &tile.fills.vertices, &tile.fills.indices);
        let strokes = Draw::pack(&mut blade, &tile.strokes.vertices, &tile.strokes.indices);
        let transform = append(
            &mut blade,
            &[TileInstance::forge(tile.key, opacity); MAX_WRAP_INSTANCES],
        );
        let material = baking
            .filter(|_| !tile.material_mask.is_empty())
            .map(|baking| {
                MaterialTile::raise(
                    device,
                    queue,
                    &baking.material_layout,
                    &baking.mask_layout,
                    tile,
                )
            });
        let bytes = blade.len() + material.as_ref().map_or(0, |material| material.bytes);

        let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vector-tile"),
            contents: &blade,
            usage: wgpu::BufferUsages::VERTEX
                | wgpu::BufferUsages::INDEX
                | wgpu::BufferUsages::COPY_DST,
        });
        Self {
            key: tile.key,
            fills,
            material,
            strokes,
            buffer,
            transform,
            opacity,
            bytes,
            touched,
        }
    }

    fn refresh_opacity(&mut self, queue: &wgpu::Queue, opacity: f32) -> usize {
        if self.opacity.to_bits() == opacity.to_bits() {
            return 0;
        }
        let transforms = [TileInstance::forge(self.key, opacity); MAX_WRAP_INSTANCES];
        queue.write_buffer(
            &self.buffer,
            self.transform.start,
            bytemuck::cast_slice(&transforms),
        );
        self.opacity = opacity;
        size_of_val(&transforms)
    }
}

struct Draw {
    vertices: Range<u64>,
    indices: Range<u64>,
    index_count: u32,
}

impl Draw {
    fn pack<V: Pod>(blade: &mut Vec<u8>, vertices: &[V], indices: &[u32]) -> Option<Self> {
        if vertices.is_empty() || indices.is_empty() {
            return None;
        }
        let index_count = u32::try_from(indices.len()).ok()?;
        let vertices = append(blade, vertices);
        let indices = append(blade, indices);
        Some(Self {
            vertices,
            indices,
            index_count,
        })
    }

    fn paint(
        &self,
        pass: &mut wgpu::RenderPass<'static>,
        buffer: &wgpu::Buffer,
        transform: &Range<u64>,
        instances: u32,
    ) {
        pass.set_vertex_buffer(0, buffer.slice(self.vertices.clone()));
        pass.set_vertex_buffer(1, buffer.slice(transform.clone()));
        pass.set_index_buffer(
            buffer.slice(self.indices.clone()),
            wgpu::IndexFormat::Uint32,
        );
        pass.draw_indexed(0..self.index_count, 0, 0..instances);
    }
}

fn append<T: Pod>(blade: &mut Vec<u8>, values: &[T]) -> Range<u64> {
    let start = blade.len() as u64;
    blade.extend_from_slice(bytemuck::cast_slice(values));
    start..blade.len() as u64
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Uniform {
    center_high: [f32; 2],
    center_low: [f32; 2],
    viewport: [f32; 2],
    plate_phase: [f32; 2],
    world_points: f32,
    wrap_radius: u32,
    view_zoom: f32,
    apparition_span: f32,
    gap_count: u32,
    pixels_per_point: f32,
    outlined: u32,
    _pad: u32,
    gaps: [VectorGap; MAX_GAPS],
}

impl Uniform {
    fn forge(paint: &VectorPaint, pixels_per_point: f32) -> Self {
        let center = paint.frame.camera.center.xy();
        let viewport = [paint.frame.rect.width(), paint.frame.rect.height()];
        let world_points = paint.frame.world_points() as f32;
        let plate_points = plate_points(paint.view_zoom);
        let [x_high, x_low] = split(center[0]);
        let [y_high, y_low] = split(center[1]);
        let wrap_radius = wrap_radius(viewport[0] / world_points, center[0] as f32);
        Self {
            center_high: [x_high, y_high],
            center_low: [x_low, y_low],
            viewport,
            plate_phase: center.map(|axis| plate_phase(axis, plate_points)),
            world_points,
            wrap_radius,
            view_zoom: paint.view_zoom,
            apparition_span: paint.apparition_span,
            gap_count: paint.gaps.len().min(MAX_GAPS) as u32,
            pixels_per_point,
            outlined: u32::from(paint.outlined),
            _pad: 0,
            gaps: std::array::from_fn(|slot| {
                paint
                    .gaps
                    .get(slot)
                    .copied()
                    .unwrap_or_else(VectorGap::zeroed)
            }),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TileInstance {
    origin_high: [f32; 2],
    origin_low: [f32; 2],
    span: f32,
    opacity: f32,
    _pad: [f32; 2],
}

impl TileInstance {
    fn forge(key: TileKey, opacity: f32) -> Self {
        let divisions = f64::from(1_u32 << key.zoom);
        let [x_high, x_low] = split(f64::from(key.x) / divisions);
        let [y_high, y_low] = split(f64::from(key.y) / divisions);
        Self {
            origin_high: [x_high, y_high],
            origin_low: [x_low, y_low],
            span: (1.0 / divisions) as f32,
            opacity,
            _pad: [0.0; 2],
        }
    }
}

fn split(value: f64) -> [f32; 2] {
    let high = value as f32;
    [high, (value - f64::from(high)) as f32]
}

fn wrap_radius(world_width: f32, center_x: f32) -> u32 {
    let half = world_width * 0.5;
    let west = (half - center_x).max(0.0);
    let east = (center_x + half - 1.0).max(0.0);
    (west.max(east).ceil() as u32).min(MAX_WRAP_RADIUS)
}

/// Magnification past a tile's zoom from which its exact fills draw instead of its baked
/// material: few tiles then cover the sheet, so exact fills cost little, while the material's
/// fixed texels would show. The law ignores motion: a pan that fell back to the material
/// would turn every drag at depth into a smear of texels.
const EXACT_FILL_MAGNIFICATION: f32 = 0.75;

fn exact_fills(paint: &VectorPaint, key: TileKey) -> bool {
    paint.view_zoom >= f32::from(key.zoom) + EXACT_FILL_MAGNIFICATION
}

const PLATE_TILE_EDGE: f64 = 256.0;
const PLATE_PERIOD: f64 = 192.0;
const MATERIAL_COLOR_EDGE: u32 = 512;
const MATERIAL_COLOR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
struct Baking {
    empty: wgpu::BindGroup,
    material_layout: wgpu::BindGroupLayout,
    mask_layout: wgpu::BindGroupLayout,
    material_pipeline: wgpu::RenderPipeline,
    bake_pipeline: wgpu::RenderPipeline,
}

impl Baking {
    fn raise(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        layout: &wgpu::BindGroupLayout,
        shader: &wgpu::ShaderModule,
    ) -> Self {
        let material_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vector-material-color"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let mask_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vector-material-mask"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Uint,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            }],
        });
        let empty_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("vector-material-empty"),
            entries: &[],
        });
        let material_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("vector-material-color"),
                bind_group_layouts: &[Some(layout), Some(&material_layout)],
                immediate_size: 0,
            });
        let bake_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("vector-material-bake"),
            bind_group_layouts: &[Some(layout), Some(&empty_layout), Some(&mask_layout)],
            immediate_size: 0,
        });
        Self {
            empty: device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &empty_layout,
                entries: &[],
            }),
            material_pipeline: material_pipeline(
                device,
                format,
                &material_pipeline_layout,
                shader,
                "vector-material-color",
            ),
            bake_pipeline: material_bake_pipeline(device, format, &bake_pipeline_layout, shader),
            material_layout,
            mask_layout,
        }
    }
}

fn material_pipeline(
    device: &wgpu::Device,
    format: wgpu::TextureFormat,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    label: &'static str,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("material_vertex"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(tile_layout())],
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(if format.is_srgb() {
                "material_fragment_linear"
            } else {
                "material_fragment_gamma"
            }),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

fn material_bake_pipeline(
    device: &wgpu::Device,
    surface_format: wgpu::TextureFormat,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("vector-material-bake"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("material_bake_vertex"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(tile_layout())],
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(if surface_format.is_srgb() {
                "material_bake_fragment_linear"
            } else {
                "material_bake_fragment_gamma"
            }),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: MATERIAL_COLOR_FORMAT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

struct MaterialTile {
    bind: wgpu::BindGroup,
    mask_bind: wgpu::BindGroup,
    _color: wgpu::Texture,
    color_view: wgpu::TextureView,
    bytes: usize,
    view_zoom: Option<f32>,
}

impl MaterialTile {
    fn raise(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        material_layout: &wgpu::BindGroupLayout,
        mask_layout: &wgpu::BindGroupLayout,
        tile: &VectorTile,
    ) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("vector-material-mask"),
            size: wgpu::Extent3d {
                width: MATERIAL_MASK_EDGE,
                height: MATERIAL_MASK_EDGE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Uint,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[wgpu::TextureFormat::Rgba16Uint],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&tile.material_mask),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(MATERIAL_MASK_EDGE * size_of::<[u16; 4]>() as u32),
                rows_per_image: Some(MATERIAL_MASK_EDGE),
            },
            wgpu::Extent3d {
                width: MATERIAL_MASK_EDGE,
                height: MATERIAL_MASK_EDGE,
                depth_or_array_layers: 1,
            },
        );
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("vector-material-mask"),
            dimension: Some(wgpu::TextureViewDimension::D2),
            ..Default::default()
        });
        let mask_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vector-material-mask"),
            layout: mask_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            }],
        });
        let color = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("vector-material-color"),
            size: wgpu::Extent3d {
                width: MATERIAL_COLOR_EDGE,
                height: MATERIAL_COLOR_EDGE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: MATERIAL_COLOR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[MATERIAL_COLOR_FORMAT],
        });
        let color_view = color.create_view(&wgpu::TextureViewDescriptor::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("vector-material-color"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vector-material-color"),
            layout: material_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });
        Self {
            bind,
            mask_bind,
            _color: color,
            color_view,
            bytes: tile
                .material_mask
                .len()
                .saturating_mul(size_of::<u16>())
                .saturating_add(
                    MATERIAL_COLOR_EDGE as usize
                        * MATERIAL_COLOR_EDGE as usize
                        * size_of::<[u8; 4]>(),
                ),
            view_zoom: None,
        }
    }

    fn bake(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        baking: &Baking,
        uniform: &wgpu::BindGroup,
        buffer: &wgpu::Buffer,
        transform: &Range<u64>,
        middle_instance: u32,
        view_zoom: f32,
        settled: bool,
    ) {
        if self.view_zoom == Some(view_zoom) || (self.view_zoom.is_some() && !settled) {
            return;
        }
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("vector-material-bake"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.color_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(&baking.bake_pipeline);
        pass.set_bind_group(0, uniform, &[]);
        pass.set_bind_group(1, &baking.empty, &[]);
        pass.set_bind_group(2, &self.mask_bind, &[]);
        pass.set_vertex_buffer(0, buffer.slice(transform.clone()));
        pass.draw(0..6, middle_instance..middle_instance + 1);
        drop(pass);
        self.view_zoom = Some(view_zoom);
    }

    fn paint(
        &self,
        pass: &mut wgpu::RenderPass<'static>,
        buffer: &wgpu::Buffer,
        transform: &Range<u64>,
        instances: u32,
    ) {
        pass.set_bind_group(1, &self.bind, &[]);
        pass.set_vertex_buffer(0, buffer.slice(transform.clone()));
        pass.draw(0..6, 0..instances);
    }
}

fn plate_points(view_zoom: f32) -> f32 {
    (PLATE_TILE_EDGE * f64::from(view_zoom.floor()).exp2()) as f32
}

fn plate_phase(world: f64, world_points: f32) -> f32 {
    (world * f64::from(world_points)).rem_euclid(PLATE_PERIOD) as f32
}

const WGSL: &str = r"
struct Gap {
    center: vec2f,
    axis: vec2f,
    half_extent: vec2f,
    maturity: f32,
    pad: f32,
};

struct Uniform {
    center_high: vec2f,
    center_low: vec2f,
    viewport: vec2f,
    plate_phase: vec2f,
    world_points: f32,
    wrap_radius: u32,
    view_zoom: f32,
    apparition_span: f32,
    gap_count: u32,
    pixels_per_point: f32,
    outlined: u32,
    pad: u32,
    gaps: array<Gap, 32>,
};

@group(0) @binding(0) var<uniform> u: Uniform;
@group(1) @binding(0) var material_color: texture_2d<f32>;
@group(1) @binding(1) var material_sampler: sampler;
@group(2) @binding(0) var material_mask: texture_2d<u32>;



struct VertexOut {
    @builtin(position) position: vec4f,
    @location(0) color: vec4f,
    @location(1) edge_distance: f32,
    @location(2) solid_radius: f32,
    @location(3) tile_local: vec2f,
    @location(4) map_point: vec2f,
    @location(5) plate_point: vec2f,
    @location(6) @interpolate(flat) material: u32,
};

struct MaterialOut {
    @builtin(position) position: vec4f,
    @location(0) tile_local: vec2f,
    @location(1) plate_point: vec2f,
    @location(2) opacity: f32,
};

fn apparition(onset_zoom: f32) -> f32 {
    let phase = clamp(
        (u.view_zoom - onset_zoom) / max(u.apparition_span, 0.001),
        0.0,
        1.0,
    );
    return phase * phase * (3.0 - 2.0 * phase);
}

fn points_at(
    local: vec2f,
    origin_high: vec2f,
    origin_low: vec2f,
    tile_span: f32,
    instance: u32,
) -> vec2f {
    let origin_delta = (origin_high - u.center_high)
        + (origin_low - u.center_low);
    return mercator_tile_points(local, origin_delta, tile_span, instance, u.wrap_radius, u.world_points);
}

fn clip_at(points: vec2f) -> vec2f {
    return mercator_clip(points, u.viewport).xy;
}

@vertex
fn material_vertex(
    @location(4) origin_high: vec2f,
    @location(5) origin_low: vec2f,
    @location(6) tile_span: f32,
    @location(8) opacity: f32,
    @builtin(vertex_index) vertex: u32,
    @builtin(instance_index) instance: u32,
) -> MaterialOut {
    let corners = array<vec2f, 6>(
        vec2f(0.0, 0.0),
        vec2f(1.0, 0.0),
        vec2f(0.0, 1.0),
        vec2f(0.0, 1.0),
        vec2f(1.0, 0.0),
        vec2f(1.0, 1.0),
    );
    let local = corners[vertex];
    let points = points_at(local, origin_high, origin_low, tile_span, instance);
    var out: MaterialOut;
    out.position = vec4f(clip_at(points), 0.0, 1.0);
    out.tile_local = local;
    out.opacity = opacity;
    out.plate_point = points * exp2(floor(u.view_zoom) - u.view_zoom) + u.plate_phase;
    return out;
}

@vertex
fn material_bake_vertex(
    @location(4) origin_high: vec2f,
    @location(5) origin_low: vec2f,
    @location(6) tile_span: f32,
    @location(8) opacity: f32,
    @builtin(vertex_index) vertex: u32,
    @builtin(instance_index) instance: u32,
) -> MaterialOut {
    let corners = array<vec2f, 6>(
        vec2f(0.0, 0.0),
        vec2f(1.0, 0.0),
        vec2f(0.0, 1.0),
        vec2f(0.0, 1.0),
        vec2f(1.0, 0.0),
        vec2f(1.0, 1.0),
    );
    let local = corners[vertex];
    let points = points_at(local, origin_high, origin_low, tile_span, instance);
    var out: MaterialOut;
    out.position = vec4f(
        vec2f(local.x * 2.0 - 1.0, 1.0 - local.y * 2.0),
        0.0,
        1.0,
    );
    out.tile_local = local;
    out.opacity = opacity;
    out.plate_point = points * exp2(floor(u.view_zoom) - u.view_zoom) + u.plate_phase;
    return out;
}

@vertex
fn fill_vertex(
    @location(0) local: vec2f,
    @location(1) color: vec4f,
    @location(7) onset_zoom: f32,
    @location(10) material: u32,
    @location(4) origin_high: vec2f,
    @location(5) origin_low: vec2f,
    @location(6) tile_span: f32,
    @location(8) opacity: f32,
    @builtin(instance_index) instance: u32,
) -> VertexOut {
    var out: VertexOut;
    let points = points_at(local, origin_high, origin_low, tile_span, instance);
    let clip = clip_at(points);
    out.position = vec4f(clip, 0.0, 1.0);
    let maturity = apparition(onset_zoom);
    out.color = vec4f(color.rgb, select(color.a, 1.0, material != 0u) * maturity * opacity);
    out.material = material;
    out.plate_point = points * exp2(floor(u.view_zoom) - u.view_zoom) + u.plate_phase;
    out.edge_distance = 0.0;
    out.solid_radius = -1.0;
    out.tile_local = local;
    out.map_point = (clip * vec2f(0.5, -0.5) + vec2f(0.5)) * u.viewport;
    return out;
}

@vertex
fn stroke_vertex(
    @location(0) local: vec2f,
    @location(1) extrusion: vec2f,
    @location(2) color: vec4f,
    @location(3) radius: f32,
    @location(9) radius_world: f32,
    @location(7) onset_side: f32,
    @location(4) origin_high: vec2f,
    @location(5) origin_low: vec2f,
    @location(6) tile_span: f32,
    @location(8) opacity: f32,
    @builtin(instance_index) instance: u32,
) -> VertexOut {
    var out: VertexOut;
    let onset_zoom = abs(onset_side) - 1.0;
    let side = sign(onset_side);
    let maturity = apparition(onset_zoom);
    let visible_radius = max(radius, radius_world * u.world_points) * select(maturity, mix(0.12, 1.0, maturity), u.outlined != 0u);
    let expanded_radius = visible_radius + 0.8;
    let offset = extrusion * expanded_radius * 2.0 / u.viewport;
    let points = points_at(local, origin_high, origin_low, tile_span, instance);
    let clip = clip_at(points)
        + vec2f(offset.x, -offset.y);
    out.position = vec4f(clip, 0.0, 1.0);
    out.color = vec4f(color.rgb, color.a * opacity * select(maturity, mix(0.16, 1.0, maturity), u.outlined != 0u));
    out.material = 0u;
    out.plate_point = vec2f(0.0);
    out.edge_distance = side * expanded_radius;
    out.solid_radius = visible_radius;
    out.tile_local = local
        + extrusion * expanded_radius / (u.world_points * tile_span);
    out.map_point = (clip * vec2f(0.5, -0.5) + vec2f(0.5)) * u.viewport;
    return out;
}

fn accretion() -> f32 {
    return smoothstep(0.08, 0.92, fract(u.view_zoom));
}

fn ruled_at(
    value: f32,
    period: f32,
    offset: f32,
    half_width: f32,
    gradient_in: f32,
) -> f32 {
    let gradient = max(gradient_in, 0.0001);
    let folded = abs(fract((value - offset) / period + 0.5) - 0.5) * period;
    let radius = half_width * gradient;
    let antialias = gradient * 0.62;
    return 1.0 - smoothstep(
        max(radius - antialias, 0.0),
        radius + antialias,
        folded,
    );
}

fn nested_rule(value: f32, period: f32, half_width: f32, gradient: f32) -> f32 {
    let elder = ruled_at(value, period, 0.0, half_width, gradient);
    let newborn = ruled_at(value, period, period * 0.5, half_width, gradient);
    return max(elder, newborn * accretion());
}

fn dotted_at(
    point: vec2f,
    period: f32,
    offset: vec2f,
    radius: f32,
    gradient_in: f32,
) -> f32 {
    let delta = (fract((point - offset) / period + 0.5) - 0.5) * period;
    let distance = length(delta);
    let gradient = max(gradient_in, 0.0001);
    let dot_radius = radius * gradient;
    let antialias = gradient * 0.62;
    return 1.0 - smoothstep(
        max(dot_radius - antialias, 0.0),
        dot_radius + antialias,
        distance,
    );
}

fn nested_dot(point: vec2f, period: f32, radius: f32, gradient: f32) -> f32 {
    let half = period * 0.5;
    let elder = dotted_at(point, period, vec2f(0.0), radius, gradient);
    let edge = max(
        dotted_at(point, period, vec2f(half, 0.0), radius, gradient),
        dotted_at(point, period, vec2f(0.0, half), radius, gradient),
    );
    let heart = dotted_at(point, period, vec2f(half), radius, gradient);
    let phase = fract(u.view_zoom);
    let edge_birth = smoothstep(0.04, 0.78, phase);
    let heart_birth = smoothstep(0.22, 0.94, phase);
    return max(elder, max(edge * edge_birth, heart * heart_birth));
}

fn ink(mark: f32, mean: f32, value: f32, opacity: f32, maturity: f32) -> vec4f {
    let disclosure = smoothstep(6.25, 9.25, u.view_zoom);
    let coverage = mean + mark * disclosure * (1.0 - mean);
    return vec4f(vec3f(value), coverage * opacity * maturity);
}

fn plate(material: u32, point: vec2f, maturity: f32, gradient: vec2f) -> vec4f {
    if material == 0u {
        return vec4f(vec3f(0.825), maturity);
    }
    if material == 1u {
        let mark = nested_dot(point, 8.0, 0.72, max(gradient.x, gradient.y));
        return ink(mark, 0.045, 0.27, 0.74, maturity);
    }
    if material == 2u {
        let mark = nested_rule(point.x + point.y, 12.0, 0.24, gradient.x + gradient.y);
        return ink(mark, 0.038, 0.38, 0.54, maturity);
    }
    if material == 3u {
        let mark = nested_rule(point.y, 8.0, 0.22, gradient.y);
        return ink(mark, 0.032, 0.31, 0.62, maturity);
    }
    if material == 4u {
        let mark = max(
            nested_rule(point.x + point.y, 16.0, 0.22, gradient.x + gradient.y),
            nested_rule(point.x - point.y, 16.0, 0.22, gradient.x + gradient.y),
        );
        return ink(mark, 0.043, 0.40, 0.45, maturity);
    }
    if material == 5u {
        let mark = nested_dot(point, 12.0, 0.50, max(gradient.x, gradient.y));
        return ink(mark, 0.014, 0.42, 0.44, maturity);
    }
    if material == 6u {
        let mark = max(
            nested_rule(point.x + point.y, 8.0, 0.22, gradient.x + gradient.y),
            nested_rule(point.x - point.y, 8.0, 0.22, gradient.x + gradient.y),
        );
        return ink(mark, 0.078, 0.22, 0.58, maturity);
    }
    if material == 7u {
        let mark = nested_dot(point, 8.0, 0.58, max(gradient.x, gradient.y));
        return ink(mark, 0.025, 0.29, 0.48, maturity);
    }
    if material == 8u {
        let mark = nested_dot(point, 6.0, 0.52, max(gradient.x, gradient.y));
        return ink(mark, 0.040, 0.31, 0.38, maturity);
    }
    if material == 9u {
        let waterline = nested_rule(point.y, 16.0, 0.18, gradient.y);
        let value = mix(0.915, 0.54, waterline * 0.24);
        return vec4f(vec3f(value), maturity);
    }
    return vec4f(0.0);
}

fn gap_maturity(point: vec2f) -> f32 {
    var maturity = 0.0;
    for (var slot = 0u; slot < min(u.gap_count, 32u); slot += 1u) {
        let gap = u.gaps[slot];
        let delta = point - gap.center;
        let normal = vec2f(-gap.axis.y, gap.axis.x);
        if abs(dot(delta, gap.axis)) <= gap.half_extent.x
            && abs(dot(delta, normal)) <= gap.half_extent.y {
            maturity = max(maturity, gap.maturity);
        }
    }
    return maturity;
}

fn painted(in: VertexOut, break_contours: bool) -> vec4f {
    // MVTs overlap their neighbors; half-open ownership prevents translucent
    // skirts from double-blending into visible tile seams.
    if any(in.tile_local < vec2f(0.0)) || any(in.tile_local >= vec2f(1.0)) {
        discard;
    }
    if in.material != 0u {
        return plate(in.material - 1u, in.plate_point, in.color.a, fwidth(in.plate_point));
    }
    let gap = select(0.0, gap_maturity(in.map_point), break_contours);
    var coverage = 1.0;
    if in.solid_radius >= 0.0 {
        let feather = max(fwidth(in.edge_distance), 0.65);
        coverage = clamp(
            (in.solid_radius + feather * 0.5 - abs(in.edge_distance)) / feather,
            0.0,
            1.0,
        );
    }
    return vec4f(in.color.rgb, in.color.a * coverage * (1.0 - gap));
}

@fragment
fn fragment_gamma(in: VertexOut) -> @location(0) vec4f {
    return painted(in, false);
}

@fragment
fn fragment_gamma_interrupted(in: VertexOut) -> @location(0) vec4f {
    return painted(in, true);
}

fn linear_channel(encoded: f32) -> f32 {
    if encoded <= 0.04045 { return encoded / 12.92; }
    return pow((encoded + 0.055) / 1.055, 2.4);
}

@fragment
fn fragment_linear(in: VertexOut) -> @location(0) vec4f {
    let color = painted(in, false);
    return vec4f(
        linear_channel(color.r),
        linear_channel(color.g),
        linear_channel(color.b),
        color.a,
    );
}

@fragment
fn fragment_linear_interrupted(in: VertexOut) -> @location(0) vec4f {
    let color = painted(in, true);
    return vec4f(
        linear_channel(color.r),
        linear_channel(color.g),
        linear_channel(color.b),
        color.a,
    );
}
fn over(bottom: vec4f, top: vec4f) -> vec4f {
    let alpha = top.a + bottom.a * (1.0 - top.a);
    if alpha <= 0.0 {
        return vec4f(0.0);
    }
    let premultiplied = top.rgb * top.a
        + bottom.rgb * bottom.a * (1.0 - top.a);
    return vec4f(premultiplied / alpha, alpha);
}

fn material_stack(in: MaterialOut, linear: bool) -> vec4f {
    if any(in.tile_local < vec2f(0.0)) || any(in.tile_local >= vec2f(1.0)) {
        discard;
    }
    let texel = vec2i(clamp(floor(in.tile_local * 512.0), vec2f(0.0), vec2f(511.0)));
    let stack = textureLoad(material_mask, texel, 0);
    let gradient = vec2f(
        exp2(floor(u.view_zoom) - u.view_zoom) / u.pixels_per_point,
    );
    var color = vec4f(0.0);
    for (var slot = 0u; slot < 4u; slot++) {
        let packed = stack[slot];
        if packed == 0u {
            break;
        }
        let material = (packed & 15u) - 1u;
        let onset = f32((packed >> 4u) - 1u) / 16.0;
        var layer = plate(material, in.plate_point, apparition(onset), gradient);
        if linear {
            layer = vec4f(
                linear_channel(layer.r),
                linear_channel(layer.g),
                linear_channel(layer.b),
                layer.a,
            );
        }
        color = over(color, layer);
    }
    return color;
}

@fragment
fn material_bake_fragment_gamma(in: MaterialOut) -> @location(0) vec4f {
    return material_stack(in, false);
}

@fragment
fn material_bake_fragment_linear(in: MaterialOut) -> @location(0) vec4f {
    return material_stack(in, true);
}

fn sampled_material(in: MaterialOut) -> vec4f {
    if any(in.tile_local < vec2f(0.0)) || any(in.tile_local >= vec2f(1.0)) {
        discard;
    }
    let color = textureSample(material_color, material_sampler, in.tile_local);
    return vec4f(color.rgb, color.a * in.opacity);
}

@fragment
fn material_fragment_gamma(in: MaterialOut) -> @location(0) vec4f {
    return sampled_material(in);
}

@fragment
fn material_fragment_linear(in: MaterialOut) -> @location(0) vec4f {
    return sampled_material(in);
}

";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_residency_identity_includes_layer_corpus_tile_and_detail() {
        let tile = TileKey {
            zoom: 12,
            x: 1_204,
            y: 1_532,
        };
        let corpus = Corpus::mint();
        let other_corpus = Corpus::mint();
        let other_tile = TileKey {
            x: tile.x + 1,
            ..tile
        };
        let keys = [
            GpuKey {
                layer: VectorLayer::Basemap,
                corpus,
                tile,
                detail: 0,
            },
            GpuKey {
                layer: VectorLayer::Interrupted,
                corpus,
                tile,
                detail: 0,
            },
            GpuKey {
                layer: VectorLayer::Interrupted,
                corpus: other_corpus,
                tile,
                detail: 0,
            },
            GpuKey {
                layer: VectorLayer::Interrupted,
                corpus,
                tile: other_tile,
                detail: 0,
            },
            GpuKey {
                layer: VectorLayer::Interrupted,
                corpus,
                tile,
                detail: 1,
            },
        ];
        assert_eq!(keys.into_iter().collect::<HashSet<_>>().len(), keys.len());
    }

    #[test]
    fn split_coordinates_hold_subpixel_precision_at_z24() {
        let center = 0.229_166_666_666_666_67_f64;
        let zoom = 24.0_f64;
        let world_points = 256.0 * zoom.exp2();
        let key = TileKey {
            zoom: 12,
            x: (center * 4096.0).floor() as u32,
            y: 0,
        };
        let tile = TileInstance::forge(key, 1.0);
        let local = 1234.0_f32 / 4096.0;
        let [center_high, center_low] = split(center);
        let actual = f64::from(local.mul_add(
            tile.span,
            (tile.origin_high[0] - center_high) + (tile.origin_low[0] - center_low),
        )) * world_points;
        let point = (f64::from(key.x) + f64::from(local)) / 4096.0;
        let expected = (point - center) * world_points;
        assert!((actual - expected).abs() < 0.1, "{actual} != {expected}");
    }

    #[test]
    fn repetition_covers_every_world_crossing() {
        assert_eq!(wrap_radius(0.99, 0.5), 0);
        assert_eq!(wrap_radius(0.99, 0.229), 1);
        assert_eq!(wrap_radius(0.1, 0.99), 1);
        assert_eq!(wrap_radius(1.01, 0.5), 1);
        assert_eq!(wrap_radius(2.2, 0.5), 1);
        assert_eq!(wrap_radius(3.2, 0.5), 2);
        assert_eq!(
            wrap_radius(f32::INFINITY, 0.5) * 2 + 1,
            MAX_WRAP_INSTANCES as u32
        );
    }
}
