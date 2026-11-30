use crate::{
    Boundary, Disclosure, FillStyle, Ink, LabelStyle, Letter, Line, Place, Road, Sheet,
    StrokeStyle, Surface, TileKey, WaterName,
};
use anyhow::{Context as _, Result};
use bytemuck::{Pod, Zeroable};
use fast_mvt::{MvtFeatureRef, MvtGeometry, MvtReaderRef, MvtValueRef};
use geo_types::{Coord, LineString, Point, Polygon};
use lyon_tessellation::{
    BuffersBuilder, FillOptions, FillRule, FillTessellator, FillVertex, VertexBuffers, math::point,
    path::Path,
};
use std::{borrow::Cow, sync::Arc};

const MAX_SOURCE_ZOOM: u8 = crate::detail::MAX_SOURCE_ZOOM;
const MATERIAL_STACK: usize = 4;
pub const MATERIAL_MASK_EDGE: u32 = 512;
pub const APPARITION_SPAN: f32 = 1.35;

pub(crate) fn decode_tile(
    key: TileKey,
    bytes: &[u8],
    sheet: &dyn Sheet,
    bake: bool,
) -> Result<VectorTile> {
    let reader = MvtReaderRef::new(bytes)?;
    let mut forge = Forge::new(key);
    for layer in reader.layers() {
        forge.layer(layer, sheet)?;
    }
    Ok(forge.finish(bake && sheet.baked_plate_fills()))
}

pub fn apparition(view_zoom: f32, onset_zoom: f32) -> f32 {
    let phase = ((view_zoom - onset_zoom) / APPARITION_SPAN).clamp(0.0, 1.0);
    phase * phase * 2.0_f32.mul_add(-phase, 3.0)
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct FillPoint {
    pub local: [f32; 2],
    pub srgb: [u8; 4],
    pub onset_zoom: f32,
    pub material: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct StrokePoint {
    pub local: [f32; 2],
    pub extrusion: [f32; 2],
    pub srgb: [u8; 4],
    pub radius_points: f32,
    pub radius_world: f32,
    /// Magnitude is `onset_zoom + 1`; sign selects the extrusion bank.
    pub onset_side: f32,
}

#[derive(Clone, Debug)]
pub struct Label {
    pub world: [f64; 2],
    pub text: Arc<str>,
    pub kind: LabelKind,
    pub rank: u16,
    pub size: f32,
    pub onset_zoom: f32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LabelKind {
    Place,
    Lake,
    Peak,
}

#[derive(Clone, Debug)]
pub struct LineLabel {
    pub path: Arc<[[f64; 2]]>,
    pub text: Arc<str>,
    pub rank: u16,
    pub size: f32,
    pub onset_zoom: f32,
}

#[derive(Clone, Debug)]
pub struct Mesh<V> {
    pub vertices: Arc<[V]>,
    pub indices: Arc<[u32]>,
}

impl<V> Default for Mesh<V> {
    fn default() -> Self {
        Self {
            vertices: Arc::from([]),
            indices: Arc::from([]),
        }
    }
}

#[derive(Clone, Debug)]
pub struct VectorTile {
    pub key: TileKey,
    pub fills: Mesh<FillPoint>,
    pub strokes: Mesh<StrokePoint>,
    pub material_mask: Arc<[u16]>,
    pub labels: Arc<[Label]>,
    pub line_labels: Arc<[LineLabel]>,
}

impl VectorTile {
    pub fn resident_bytes(&self) -> usize {
        (self.material_mask.len() * size_of::<u16>()).saturating_add(
            self.fills
                .vertices
                .len()
                .saturating_mul(size_of::<FillPoint>())
                .saturating_add(self.fills.indices.len().saturating_mul(size_of::<u32>()))
                .saturating_add(
                    self.strokes
                        .vertices
                        .len()
                        .saturating_mul(size_of::<StrokePoint>()),
                )
                .saturating_add(self.strokes.indices.len().saturating_mul(size_of::<u32>()))
                .saturating_add(self.labels.len().saturating_mul(size_of::<Label>()))
                .saturating_add(
                    self.labels
                        .iter()
                        .map(|label| label.text.len())
                        .sum::<usize>(),
                )
                .saturating_add(
                    self.line_labels
                        .len()
                        .saturating_mul(size_of::<LineLabel>()),
                )
                .saturating_add(
                    self.line_labels
                        .iter()
                        .map(|label| {
                            label
                                .path
                                .len()
                                .saturating_mul(size_of::<[f64; 2]>())
                                .saturating_add(label.text.len())
                        })
                        .sum::<usize>(),
                ),
        )
    }
}

struct Forge {
    key: TileKey,
    fills: VertexBuffers<FillPoint, u32>,
    strokes: VertexBuffers<StrokePoint, u32>,
    labels: Vec<Label>,
    line_labels: Vec<LineLabel>,
    tessellator: FillTessellator,
}

impl Forge {
    fn new(key: TileKey) -> Self {
        Self {
            key,
            fills: VertexBuffers::new(),
            strokes: VertexBuffers::new(),
            labels: Vec::new(),
            line_labels: Vec::new(),
            tessellator: FillTessellator::new(),
        }
    }

    fn layer(&mut self, layer: fast_mvt::MvtLayerRef<'_>, sheet: &dyn Sheet) -> Result<()> {
        let extent = layer.extent();
        let name = layer.name();
        if !matches!(
            name,
            "earth"
                | "landcover"
                | "landuse"
                | "water"
                | "boundaries"
                | "roads"
                | "places"
                | "pois"
        ) {
            return Ok(());
        }
        for feature in layer.features() {
            let tags = FeatureTags::read(feature)?;
            let disclosure = tags.disclosure();
            let fill = classify_surface(name, tags.kind)
                .and_then(|surface| sheet.fill(surface, disclosure));
            let road = if name == "roads" {
                classify_road(tags.kind, tags.detail)
            } else {
                None
            };
            let line = match name {
                "roads" => road.map(Line::Road),
                "water" => Some(Line::Water),
                "boundaries" => Some(Line::Boundary(classify_boundary(integer_property(
                    feature,
                    "kind_detail",
                )?))),
                _ => None,
            };
            let stroke = line.and_then(|line| sheet.stroke(line, disclosure, self.key));
            let letter = match name {
                "roads" => road.map(Letter::Road),
                "water" => match tags.detail.or(tags.kind) {
                    Some("lake" | "reservoir") => Some(Letter::Water(WaterName::Lake)),
                    Some("pond") => Some(Letter::Water(WaterName::Pond)),
                    Some("water") | None => Some(Letter::Water(WaterName::Water)),
                    _ => None,
                },
                "places" => classify_place(tags.kind, tags.detail).map(Letter::Place),
                "pois" => match tags.kind {
                    Some("peak") => Some(Letter::Peak),
                    Some("lake" | "pond" | "reservoir") => Some(Letter::Water(WaterName::Pond)),
                    _ => None,
                },
                _ => None,
            };
            let label = tags.name.zip(letter).and_then(|(text, letter)| {
                sheet
                    .label(letter, disclosure)
                    .map(|style| (text, letter, style))
            });
            if fill.is_none() && stroke.is_none() && label.is_none() {
                continue;
            }
            let geometry = feature.geometry()?;
            if let Some(style) = fill {
                self.fill_geometry(&geometry, extent, style)?;
            }
            if let Some(style) = stroke {
                self.stroke_geometry(&geometry, extent, style);
            }
            let Some((text, letter, style)) = label else {
                continue;
            };
            if let Letter::Road(_) = letter {
                match geometry {
                    MvtGeometry::LineString(line) => {
                        self.push_line_label(&line, extent, text, style);
                    }
                    MvtGeometry::MultiLineString(lines) => {
                        for line in lines {
                            self.push_line_label(&line, extent, text, style);
                        }
                    }
                    _ => {}
                }
            } else {
                let (kind, text) = match letter {
                    Letter::Peak => (
                        LabelKind::Peak,
                        tags.elevation_m.map_or_else(
                            || Cow::Borrowed(text),
                            |elevation| Cow::Owned(format!("{text} · {elevation:.0} m")),
                        ),
                    ),
                    Letter::Water(_) => (LabelKind::Lake, Cow::Borrowed(text)),
                    _ => (LabelKind::Place, Cow::Borrowed(text)),
                };
                match geometry {
                    MvtGeometry::Point(point) => self.push_label(point, extent, &text, style, kind),
                    MvtGeometry::MultiPoint(points) => {
                        for point in points {
                            self.push_label(point, extent, &text, style, kind);
                        }
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }

    fn push_line_label(
        &mut self,
        line: &LineString<i32>,
        extent: u32,
        text: &str,
        style: LabelStyle,
    ) {
        let path = line
            .0
            .iter()
            .copied()
            .map(|point| world64(self.key, extent, point))
            .collect::<Vec<_>>();
        if path.len() >= 2 {
            self.line_labels.push(LineLabel {
                path: path.into(),
                text: Arc::from(text),
                rank: style.rank,
                size: style.size,
                onset_zoom: style.onset_zoom,
            });
        }
    }

    fn push_label(
        &mut self,
        point: Point<i32>,
        extent: u32,
        text: &str,
        style: LabelStyle,
        kind: LabelKind,
    ) {
        self.labels.push(Label {
            world: world64(self.key, extent, point.0),
            text: Arc::from(text),
            kind,
            rank: style.rank,
            size: style.size,
            onset_zoom: style.onset_zoom,
        });
    }

    fn fill_geometry(
        &mut self,
        geometry: &MvtGeometry,
        extent: u32,
        style: FillStyle,
    ) -> Result<()> {
        match geometry {
            MvtGeometry::Polygon(polygon) => {
                self.fill_polygon(polygon, extent, style)?;
            }
            MvtGeometry::MultiPolygon(polygons) => {
                for polygon in polygons {
                    self.fill_polygon(polygon, extent, style)?;
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn fill_polygon(
        &mut self,
        polygon: &Polygon<i32>,
        extent: u32,
        style: FillStyle,
    ) -> Result<()> {
        let mut path = Path::builder();
        push_ring(&mut path, extent, polygon.exterior());
        for ring in polygon.interiors() {
            push_ring(&mut path, extent, ring);
        }
        let path = path.build();
        self.tessellator
            .tessellate_path(
                &path,
                &FillOptions::default().with_fill_rule(FillRule::EvenOdd),
                &mut BuffersBuilder::new(&mut self.fills, |vertex: FillVertex<'_>| FillPoint {
                    local: vertex.position().to_array(),
                    srgb: match style.ink {
                        Ink::Flat(srgb) => srgb,
                        Ink::Plate(_) => [0; 4],
                    },
                    material: match style.ink {
                        Ink::Flat(_) => 0,
                        Ink::Plate(plate) => plate as u32,
                    },
                    onset_zoom: style.onset_zoom,
                }),
            )
            .context("tessellate vector polygon")?;
        Ok(())
    }

    fn stroke_geometry(&mut self, geometry: &MvtGeometry, extent: u32, style: StrokeStyle) {
        match geometry {
            MvtGeometry::LineString(line) => self.stroke_line(line, extent, style),
            MvtGeometry::MultiLineString(lines) => {
                for line in lines {
                    self.stroke_line(line, extent, style);
                }
            }
            _ => {}
        }
    }

    fn stroke_line(&mut self, line: &LineString<i32>, extent: u32, style: StrokeStyle) {
        let mut points = Vec::with_capacity(line.0.len());
        for &coordinate in &line.0 {
            let point = local32(extent, coordinate);
            if points.last().is_none_or(|prior| !same_point(*prior, point)) {
                points.push(point);
            }
        }
        if points.len() < 2 {
            return;
        }
        let Ok(base) = u32::try_from(self.strokes.vertices.len()) else {
            return;
        };
        for slot in 0..points.len() {
            let extrusion = join_normal(&points, slot);
            self.strokes.vertices.extend([
                StrokePoint {
                    local: points[slot],
                    extrusion: [-extrusion[0], -extrusion[1]],
                    srgb: style.color,
                    radius_points: style.radius_points,
                    radius_world: style.radius_world,
                    onset_side: -(style.onset_zoom.max(0.0) + 1.0),
                },
                StrokePoint {
                    local: points[slot],
                    extrusion,
                    srgb: style.color,
                    radius_points: style.radius_points,
                    radius_world: style.radius_world,
                    onset_side: style.onset_zoom.max(0.0) + 1.0,
                },
            ]);
        }
        for slot in 0..points.len() - 1 {
            let Some(offset) = u32::try_from(slot)
                .ok()
                .and_then(|slot| slot.checked_mul(2))
            else {
                return;
            };
            let a = base + offset;
            self.strokes
                .indices
                .extend([a, a + 1, a + 2, a + 1, a + 3, a + 2]);
        }
    }

    fn finish(mut self, bake: bool) -> VectorTile {
        self.labels.sort_unstable_by_key(|label| label.rank);
        VectorTile {
            key: self.key,
            material_mask: if bake
                && !self.fills.vertices.is_empty()
                && self
                    .fills
                    .vertices
                    .iter()
                    .all(|vertex| vertex.material != 0)
            {
                raster_materials(&self.fills.vertices, &self.fills.indices).into()
            } else {
                Arc::from([])
            },
            fills: Mesh {
                vertices: self.fills.vertices.into(),
                indices: self.fills.indices.into(),
            },
            strokes: Mesh {
                vertices: self.strokes.vertices.into(),
                indices: self.strokes.indices.into(),
            },
            labels: self.labels.into(),
            line_labels: self.line_labels.into(),
        }
    }
}

#[derive(Clone, Copy, Default)]
struct FeatureTags<'a> {
    kind: Option<&'a str>,
    detail: Option<&'a str>,
    name: Option<&'a str>,
    population_rank: Option<f64>,
    min_zoom: Option<f64>,
    elevation_m: Option<f64>,
}

impl<'a> FeatureTags<'a> {
    const fn disclosure(self) -> Disclosure {
        Disclosure {
            min_zoom: self.min_zoom,
            population_rank: self.population_rank,
        }
    }

    fn read(feature: MvtFeatureRef<'a>) -> Result<Self> {
        let mut tags = Self::default();
        for property in feature.properties() {
            let (key, value) = property?;
            match (key, value) {
                ("kind", MvtValueRef::String(value)) => tags.kind = Some(value),
                ("kind_detail", MvtValueRef::String(value)) => tags.detail = Some(value),
                ("name:en", MvtValueRef::String(value)) => tags.name = Some(value),
                ("name", MvtValueRef::String(value)) if tags.name.is_none() => {
                    tags.name = Some(value);
                }
                ("population_rank", value) => tags.population_rank = numeric(value),
                ("min_zoom", value) => tags.min_zoom = numeric(value),
                ("ele" | "elevation", value) => tags.elevation_m = numeric(value),
                _ => {}
            }
        }
        Ok(tags)
    }
}

fn integer_property(feature: MvtFeatureRef<'_>, needle: &str) -> Result<Option<i64>> {
    for property in feature.properties() {
        let (key, value) = property?;
        if key == needle {
            return Ok(integer(value));
        }
    }
    Ok(None)
}

fn numeric(value: MvtValueRef<'_>) -> Option<f64> {
    match value {
        MvtValueRef::Float(value) => Some(f64::from(value)),
        MvtValueRef::Double(value) => Some(value),
        MvtValueRef::Int(value) | MvtValueRef::SInt(value) => Some(value as f64),
        MvtValueRef::UInt(value) => Some(value as f64),
        _ => None,
    }
}

fn integer(value: MvtValueRef<'_>) -> Option<i64> {
    match value {
        MvtValueRef::Int(value) | MvtValueRef::SInt(value) => Some(value),
        MvtValueRef::UInt(value) => i64::try_from(value).ok(),
        _ => None,
    }
}

fn push_ring(
    path: &mut lyon_tessellation::path::path::Builder,
    extent: u32,
    ring: &LineString<i32>,
) {
    let Some((first, rest)) = ring.0.split_first() else {
        return;
    };
    let first = local32(extent, *first);
    let _first = path.begin(point(first[0], first[1]));
    for coord in rest {
        let next = local32(extent, *coord);
        let _next = path.line_to(point(next[0], next[1]));
    }
    path.end(true);
}

fn local32(extent: u32, coordinate: Coord<i32>) -> [f32; 2] {
    let extent = extent as f32;
    [coordinate.x as f32 / extent, coordinate.y as f32 / extent]
}

fn world64(key: TileKey, extent: u32, coordinate: Coord<i32>) -> [f64; 2] {
    let scale = f64::from(1_u32 << key.zoom);
    let extent = f64::from(extent);
    [
        (f64::from(key.x) + f64::from(coordinate.x) / extent) / scale,
        (f64::from(key.y) + f64::from(coordinate.y) / extent) / scale,
    ]
}

pub fn join_normal(points: &[[f32; 2]], slot: usize) -> [f32; 2] {
    let prior = slot.saturating_sub(1);
    let next = (slot + 1).min(points.len() - 1);
    let incoming = direction(points[prior], points[slot]);
    let outgoing = direction(points[slot], points[next]);
    let first = if slot == 0 { outgoing } else { incoming };
    let second = if slot + 1 == points.len() {
        incoming
    } else {
        outgoing
    };
    let normal_a = [-first[1], first[0]];
    let normal_b = [-second[1], second[0]];
    let sum = [normal_a[0] + normal_b[0], normal_a[1] + normal_b[1]];
    let length = sum[0].hypot(sum[1]);
    if length <= f32::EPSILON {
        return normal_b;
    }
    let miter = [sum[0] / length, sum[1] / length];
    let divisor = miter[0].mul_add(normal_b[0], miter[1] * normal_b[1]);
    let reach = if divisor.abs() <= 0.25 {
        1.0
    } else {
        (1.0 / divisor).clamp(-3.0, 3.0)
    };
    [miter[0] * reach, miter[1] * reach]
}

fn direction(a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
    let delta = [b[0] - a[0], b[1] - a[1]];
    let length = delta[0].hypot(delta[1]);
    if length <= f32::EPSILON {
        [1.0, 0.0]
    } else {
        [delta[0] / length, delta[1] / length]
    }
}

pub fn same_point(left: [f32; 2], right: [f32; 2]) -> bool {
    left.map(f32::to_bits) == right.map(f32::to_bits)
}

fn raster_materials(vertices: &[FillPoint], indices: &[u32]) -> Vec<u16> {
    let pixels = MATERIAL_MASK_EDGE as usize * MATERIAL_MASK_EDGE as usize;
    let mut mask = vec![0; pixels * MATERIAL_STACK];
    for [a, b, c] in indices.as_chunks::<3>().0 {
        let [Some(a), Some(b), Some(c)] = [a, b, c].map(|index| {
            usize::try_from(*index)
                .ok()
                .and_then(|index| vertices.get(index))
        }) else {
            continue;
        };
        raster_material_triangle(&mut mask, [a, b, c]);
    }
    mask
}

fn raster_material_triangle(mask: &mut [u16], triangle: [&FillPoint; 3]) {
    let edge = MATERIAL_MASK_EDGE as f32;
    let points = triangle.map(|vertex| [vertex.local[0] * edge, vertex.local[1] * edge]);
    let signed_area = raster_edge(points[0], points[1], points[2]);
    if signed_area.abs() <= f32::EPSILON {
        return;
    }
    let minimum = [
        points.iter().map(|point| point[0]).fold(edge, f32::min),
        points.iter().map(|point| point[1]).fold(edge, f32::min),
    ];
    let maximum = [
        points.iter().map(|point| point[0]).fold(0.0, f32::max),
        points.iter().map(|point| point[1]).fold(0.0, f32::max),
    ];
    let x0 = minimum[0].floor().clamp(0.0, edge) as u32;
    let y0 = minimum[1].floor().clamp(0.0, edge) as u32;
    let x1 = maximum[0].ceil().clamp(0.0, edge) as u32;
    let y1 = maximum[1].ceil().clamp(0.0, edge) as u32;
    let material = triangle[0].material as u16;
    if material == 0 {
        return;
    }
    let material = (u16::from(encode_material_onset(triangle[0].onset_zoom)) << 4) | material;
    let positive = signed_area > 0.0;
    for y in y0..y1 {
        for x in x0..x1 {
            let sample = [x as f32 + 0.5, y as f32 + 0.5];
            let edges = [
                raster_edge(points[0], points[1], sample),
                raster_edge(points[1], points[2], sample),
                raster_edge(points[2], points[0], sample),
            ];
            if edges.iter().all(|edge| (*edge >= 0.0) == positive) {
                let pixel =
                    (y as usize * MATERIAL_MASK_EDGE as usize + x as usize) * MATERIAL_STACK;
                push_material(&mut mask[pixel..pixel + MATERIAL_STACK], material);
            }
        }
    }
}

fn push_material(stack: &mut [u16], material: u16) {
    let depth = stack.iter().position(|&resident| resident == 0);
    let top = depth
        .and_then(|depth| depth.checked_sub(1))
        .unwrap_or(stack.len() - 1);
    if stack[top] == material {
        return;
    }
    if let Some(depth) = depth {
        stack[depth] = material;
    } else {
        stack.copy_within(2.., 1);
        stack[stack.len() - 1] = material;
    }
}

fn raster_edge(a: [f32; 2], b: [f32; 2], point: [f32; 2]) -> f32 {
    (point[0] - a[0]).mul_add(b[1] - a[1], -(point[1] - a[1]) * (b[0] - a[0]))
}

fn encode_material_onset(onset: f32) -> u8 {
    let maximum = f32::from(MAX_SOURCE_ZOOM);
    ((onset.clamp(0.0, maximum) * 16.0).round() as u8).saturating_add(1)
}

#[derive(Clone, Copy)]
enum FillKind {
    Earth,
    Landcover,
    Landuse,
}

impl FillKind {
    fn classify(self, kind: Option<&str>) -> Option<Surface> {
        match self {
            Self::Earth => Some(Surface::Earth),
            Self::Landcover => match kind {
                Some("forest" | "wood") => Some(Surface::ForestCanopy),
                Some("grass" | "grassland" | "scrub") => Some(Surface::GrassCanopy),
                _ => None,
            },
            Self::Landuse => match kind {
                Some("forest" | "wood" | "nature_reserve") => Some(Surface::ForestUse),
                Some("park" | "garden" | "grass" | "grassland" | "meadow") => {
                    Some(Surface::GrassUse)
                }
                Some("wetland") => Some(Surface::Wetland),
                Some("farmland") => Some(Surface::Farmland),
                Some("beach" | "sand") => Some(Surface::Sand),
                Some("industrial" | "commercial" | "retail" | "railway") => Some(Surface::Industry),
                Some("school" | "college" | "university" | "hospital") => Some(Surface::Civic),
                Some("residential") => Some(Surface::Residential),
                _ => None,
            },
        }
    }
}

fn classify_surface(layer: &str, kind: Option<&str>) -> Option<Surface> {
    match layer {
        "earth" => FillKind::Earth.classify(kind),
        "landcover" => FillKind::Landcover.classify(kind),
        "landuse" => FillKind::Landuse.classify(kind),
        "water" => Some(Surface::Water),
        _ => None,
    }
}

const fn classify_boundary(detail: Option<i64>) -> Boundary {
    match detail {
        Some(2 | 3) => Boundary::National,
        Some(4 | 5) => Boundary::Regional,
        Some(6 | 7) => Boundary::Local,
        _ => Boundary::Other,
    }
}

fn classify_road(kind: Option<&str>, detail: Option<&str>) -> Option<Road> {
    match (kind, detail) {
        (Some("highway"), Some("motorway")) => Some(Road::Motorway),
        (Some("highway"), Some("motorway_link")) => Some(Road::MotorwayLink),
        (Some("major_road"), Some("trunk")) => Some(Road::Trunk),
        (Some("major_road"), Some("trunk_link")) => Some(Road::TrunkLink),
        (Some("major_road"), Some("primary")) => Some(Road::Primary),
        (Some("major_road"), Some("primary_link")) => Some(Road::PrimaryLink),
        (Some("major_road"), Some("secondary")) => Some(Road::Secondary),
        (Some("major_road"), Some("secondary_link")) => Some(Road::SecondaryLink),
        (Some("major_road"), Some("tertiary")) => Some(Road::Tertiary),
        (Some("major_road"), Some("tertiary_link")) => Some(Road::TertiaryLink),
        (Some("minor_road"), Some("residential" | "unclassified" | "road")) => {
            Some(Road::Residential)
        }
        (Some("minor_road"), Some("living_street")) => Some(Road::LivingStreet),
        (Some("minor_road"), Some("service")) => Some(Road::Service),
        (Some("minor_road"), Some("alley" | "parking_aisle" | "driveway")) => Some(Road::Alley),
        (Some("path"), Some("pedestrian" | "cycleway" | "track" | "path" | "footway")) => {
            Some(Road::NamedPath)
        }
        (Some("rail"), _) | (_, Some("rail" | "light_rail" | "tram" | "subway")) => {
            Some(Road::Rail)
        }
        (Some("ferry" | "ferryway"), _) => Some(Road::Ferry),
        (Some("aeroway" | "aerialway"), _) => Some(Road::Aeroway),
        (Some("highway"), _) => Some(Road::Highway),
        (Some("major_road"), _) => Some(Road::Major),
        (Some("minor_road"), _) => Some(Road::Minor),
        (Some("path"), _) => Some(Road::Path),
        _ => None,
    }
}

fn classify_place(kind: Option<&str>, detail: Option<&str>) -> Option<Place> {
    match (kind, detail) {
        (Some("country"), _) => Some(Place::Country),
        (Some("region"), Some("state" | "province")) => Some(Place::State),
        (Some("region"), _) => Some(Place::Region),
        (Some("locality"), Some("city")) => Some(Place::City),
        (Some("locality"), Some("town")) => Some(Place::Town),
        (Some("locality"), Some("village")) => Some(Place::Village),
        (Some("locality"), Some("hamlet" | "locality")) => Some(Place::Hamlet),
        (Some("macrohood"), _) => Some(Place::Macrohood),
        (Some("neighbourhood"), Some("suburb")) => Some(Place::Suburb),
        (Some("neighbourhood"), _) => Some(Place::Neighbourhood),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Intaglio;
    #[test]
    fn line_join_stays_finite_at_reversals() {
        let points = [[0.0, 0.0], [1.0, 0.0], [0.0, 0.0]];
        assert!(
            join_normal(&points, 1)
                .iter()
                .all(|value| value.is_finite())
        );
    }

    #[test]
    fn source_min_zoom_overrides_cartographic_fallback() -> Result<()> {
        let style = Intaglio
            .stroke(
                Line::Road(Road::Residential),
                Disclosure {
                    min_zoom: Some(11.25),
                    population_rank: None,
                },
                TileKey {
                    zoom: 11,
                    x: 0,
                    y: 0,
                },
            )
            .context("residential road style")?;
        assert!((style.onset_zoom - 11.25).abs() < f32::EPSILON);
        Ok(())
    }
}
