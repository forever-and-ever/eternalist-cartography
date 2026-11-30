use crate::TileKey;
use egui::Color32;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Surface {
    Earth,
    ForestCanopy,
    GrassCanopy,
    ForestUse,
    GrassUse,
    Wetland,
    Farmland,
    Sand,
    Industry,
    Civic,
    Residential,
    Water,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u32)]
pub enum Plate {
    Earth = 1,
    Forest,
    Grassland,
    Wetland,
    Farmland,
    Sand,
    Industry,
    Civic,
    Residential,
    Water,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Ink {
    Flat([u8; 4]),
    Plate(Plate),
}

#[derive(Clone, Copy, Debug)]
pub struct FillStyle {
    pub ink: Ink,
    pub onset_zoom: f32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Boundary {
    National,
    Regional,
    Local,
    Other,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Road {
    Motorway,
    MotorwayLink,
    Highway,
    Trunk,
    TrunkLink,
    Primary,
    PrimaryLink,
    Secondary,
    SecondaryLink,
    Tertiary,
    TertiaryLink,
    Major,
    Residential,
    LivingStreet,
    Service,
    Alley,
    Minor,
    NamedPath,
    Path,
    Rail,
    Ferry,
    Aeroway,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WaterName {
    Lake,
    Pond,
    Water,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Place {
    Country,
    State,
    Region,
    City,
    Town,
    Village,
    Hamlet,
    Macrohood,
    Suburb,
    Neighbourhood,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Line {
    Water,
    Boundary(Boundary),
    Road(Road),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Letter {
    Place(Place),
    Water(WaterName),
    Peak,
    Road(Road),
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Disclosure {
    pub min_zoom: Option<f64>,
    pub population_rank: Option<f64>,
}

#[derive(Clone, Copy, Debug)]
pub struct StrokeStyle {
    pub color: [u8; 4],
    pub radius_points: f32,
    pub radius_world: f32,
    pub onset_zoom: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct LabelStyle {
    pub rank: u16,
    pub size: f32,
    pub onset_zoom: f32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Lettering {
    Outlined,
    Composed,
}

pub trait Sheet: Send + Sync + 'static {
    fn paper(&self) -> Color32;
    fn fill(&self, surface: Surface, disclosure: Disclosure) -> Option<FillStyle>;
    fn stroke(&self, line: Line, disclosure: Disclosure, key: TileKey) -> Option<StrokeStyle>;
    fn label(&self, letter: Letter, disclosure: Disclosure) -> Option<LabelStyle>;

    fn lettering(&self) -> Lettering {
        Lettering::Composed
    }

    fn baked_plate_fills(&self) -> bool {
        false
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Intaglio;

impl Intaglio {
    pub const PAPER: [u8; 3] = [229; 3];
}

impl Sheet for Intaglio {
    fn paper(&self) -> Color32 {
        let [r, g, b] = Self::PAPER;
        Color32::from_rgb(r, g, b)
    }

    fn fill(&self, surface: Surface, disclosure: Disclosure) -> Option<FillStyle> {
        let plate = match surface {
            Surface::Earth => Plate::Earth,
            Surface::ForestCanopy | Surface::ForestUse => Plate::Forest,
            Surface::GrassCanopy | Surface::GrassUse => Plate::Grassland,
            Surface::Wetland => Plate::Wetland,
            Surface::Farmland => Plate::Farmland,
            Surface::Sand => Plate::Sand,
            Surface::Industry => Plate::Industry,
            Surface::Civic => Plate::Civic,
            Surface::Residential => Plate::Residential,
            Surface::Water => Plate::Water,
        };
        Some(FillStyle {
            ink: Ink::Plate(plate),
            onset_zoom: disclosure.min_zoom.unwrap_or(0.0) as f32,
        })
    }

    fn stroke(&self, line: Line, disclosure: Disclosure, key: TileKey) -> Option<StrokeStyle> {
        let (color, radius_points, fallback) = match line {
            Line::Water => ([91, 91, 91, 112], 0.36, 0.0),
            Line::Boundary(boundary) => match boundary {
                Boundary::National => ([68, 68, 68, 170], 0.58, 0.0),
                Boundary::Regional => ([82, 82, 82, 128], 0.38, 3.0),
                Boundary::Local => ([96, 96, 96, 88], 0.24, 6.0),
                Boundary::Other => ([104, 104, 104, 58], 0.18, 8.0),
            },
            Line::Road(road) => match road {
                Road::Motorway => ([70, 70, 70, 158], 0.52, 4.0),
                Road::MotorwayLink => ([74, 74, 74, 125], 0.34, 7.0),
                Road::Trunk | Road::TrunkLink => ([73, 73, 73, 140], 0.44, 5.0),
                Road::Primary | Road::PrimaryLink => ([76, 76, 76, 124], 0.37, 7.0),
                Road::Secondary | Road::SecondaryLink => ([82, 82, 82, 102], 0.29, 8.0),
                Road::Tertiary | Road::TertiaryLink => ([88, 88, 88, 82], 0.22, 9.0),
                Road::Residential => ([96, 96, 96, 58], 0.15, 10.5),
                Road::Service | Road::Alley => ([104, 104, 104, 42], 0.11, 11.5),
                Road::NamedPath => ([92, 92, 92, 34], 0.09, 11.5),
                Road::Rail => ([48, 48, 48, 62], 0.13, 9.0),
                Road::Ferry => ([96, 96, 96, 48], 0.11, 8.0),
                Road::Aeroway => return None,
                Road::Highway => ([70, 70, 70, 145], 0.46, 5.0),
                Road::Major => ([82, 82, 82, 102], 0.31, 8.0),
                Road::Minor | Road::LivingStreet => ([98, 98, 98, 54], 0.14, 10.5),
                Road::Path => ([94, 94, 94, 30], 0.08, 11.5),
            },
        };
        let onset_zoom = disclosure.min_zoom.unwrap_or(fallback) as f32;
        (!matches!(line, Line::Road(_)) || f32::from(key.zoom) + 1.0 >= onset_zoom).then_some(
            StrokeStyle {
                color,
                radius_points,
                radius_world: 0.0,
                onset_zoom,
            },
        )
    }

    fn label(&self, letter: Letter, disclosure: Disclosure) -> Option<LabelStyle> {
        let Letter::Place(place) = letter else {
            return None;
        };
        let population = disclosure.population_rank.unwrap_or(0.0).clamp(0.0, 18.0);
        let scarcity = (18.0 - population).round() as u16;
        let (base, size, fallback) = match place {
            Place::Country => (0, 15.0, 1.0),
            Place::State => (40, 13.0, 3.0),
            Place::Region => (50, 12.5, 4.0),
            Place::City => (
                100,
                10.4 + population * 0.22,
                (11.5 - population * 0.48).clamp(3.0, 10.0),
            ),
            Place::Town => (
                220,
                9.6 + population * 0.16,
                (13.0 - population * 0.34).clamp(7.0, 11.5),
            ),
            Place::Village => (
                340,
                9.2 + population * 0.11,
                (13.5 - population * 0.25).clamp(9.0, 12.0),
            ),
            Place::Hamlet => (
                460,
                8.7 + population * 0.07,
                (14.0 - population * 0.20).clamp(10.5, 12.0),
            ),
            Place::Macrohood => (560, 9.5, 10.0),
            Place::Suburb => (620, 9.2, 10.5),
            Place::Neighbourhood => (700, 8.8, 11.5),
        };
        Some(LabelStyle {
            rank: base + scarcity.saturating_mul(4),
            size: size as f32,
            onset_zoom: disclosure.min_zoom.unwrap_or(fallback) as f32,
        })
    }

    fn lettering(&self) -> Lettering {
        Lettering::Outlined
    }

    fn baked_plate_fills(&self) -> bool {
        true
    }
}
