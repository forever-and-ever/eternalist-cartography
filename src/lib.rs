//! Shared native map machinery.

mod camera;
mod scale;

pub use camera::{
    Camera, EARTH_CIRCUMFERENCE_M, Envelope, Frame, PROJECTION_WGSL, World, Zoom, lon_lat,
    wrapped_delta,
};
pub use scale::{ScaleBar, ScaleStyle};

pub mod annotation;
mod basemap;
mod clock;
mod decoder;
mod detail;
mod render;
mod sheet;
mod supply;
mod worker;

pub use annotation::Composition as AnnotationComposition;
pub use basemap::{ArchiveState, Basemap};
pub use clock::{CartographicClock, CartographicPlan};
pub use decoder::{
    APPARITION_SPAN, FillPoint, Label, LabelKind, Mesh, StrokePoint, VectorTile, apparition,
    join_normal, same_point,
};
pub use detail::{MAX_SOURCE_ZOOM, SourceLevel, TileCell, TileKey};
pub use render::{Corpus, GeometryPass, VectorGap, VectorLayer, VectorPaint, VectorPatch};
pub use sheet::{
    Boundary, Disclosure, FillStyle, Ink, Intaglio, LabelStyle, Letter, Lettering, Line, Place,
    Plate, Road, Sheet, StrokeStyle, Surface, WaterName,
};
pub use supply::{Archive, Cut, Origin, Region, Supply, frame_keys, latest_protomaps_day};
