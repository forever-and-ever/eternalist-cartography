#![expect(
    unused_crate_dependencies,
    reason = "the example consumes the library API, not its implementation dependencies"
)]

use anyhow::{Context as _, Result};
use brass_poolrooms::{
    chrome,
    water::{Frame as WaterFrame, Surface, Wetness},
};
use egui::{Context, PointerButton, Rect, Sense, Ui};
use eternalist_apps::{
    Capabilities, Ingress, NativeApp, ProductIdentity, WindowSpec,
    egui_wgpu::{Renderer, wgpu},
};
use eternalist_cartography::{
    Basemap, Camera, Envelope, Frame, Intaglio, Origin, ScaleBar, ScaleStyle, Supply, World, Zoom,
};
use std::{env, path::PathBuf};

struct Prospect {
    map: Basemap,
    camera: Camera,
    scale: ScaleBar,
    water: Surface,
}

impl NativeApp for Prospect {
    const PRODUCT: ProductIdentity =
        ProductIdentity::declare("moe.eternalist.intaglio", "Intaglio");
    const RELEASE: &'static str = env!("CARGO_PKG_VERSION");
    const WINDOW: WindowSpec = WindowSpec::new("Intaglio", [1_200.0, 780.0]);

    fn draw(&mut self, ui: &mut Ui) {
        let (rect, response) = ui.allocate_exact_size(ui.available_size(), Sense::drag());
        if response.dragged_by(PointerButton::Primary) {
            self.camera = self.camera.pan(ui.input(|input| input.pointer.delta()));
        }
        if response.hovered() {
            let (scroll, pointer) =
                ui.input(|input| (input.smooth_scroll_delta.y, input.pointer.hover_pos()));
            if let Some(pointer) = pointer
                && scroll.abs() > f32::EPSILON
            {
                self.camera = self
                    .camera
                    .wheel(rect, pointer, scroll, self.map.envelope());
            }
        }
        let frame = Frame::new(self.camera, rect);
        let painter = ui.painter_at(rect);
        let _plan = self.map.survey(frame, ui.ctx());
        self.map.paint_paper(&painter, frame);
        self.map.paint_fills(&painter, frame);
        self.map.paint_strokes(&painter, frame);
        self.map.paint_lettering(&painter, frame);
        self.scale.paint(&painter, frame, ScaleStyle::Outlined);
    }

    fn water(
        &mut self,
        ctx: &Context,
        pixels_per_point: f32,
        tooltip_rects: &[Rect],
    ) -> WaterFrame {
        self.water.frame(ctx, pixels_per_point, tooltip_rects, None)
    }

    fn register_gpu(
        renderer: &mut Renderer,
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        capabilities: Capabilities,
    ) {
        Basemap::install_gpu(
            &mut renderer.callback_resources,
            device,
            format,
            capabilities,
        );
    }
}

fn main() -> Result<()> {
    let cache = env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| env::home_dir().map(|home| home.join(".cache")))
        .context("no cache directory")?
        .join("eternalist-cartography-example");
    let origin = match env::var("CARTOGRAPHY_EXAMPLE_ORIGIN") {
        Ok(url) => Origin::at(&url, cache, 128 * 1_048_576, 12)?,
        Err(env::VarError::NotPresent) => Origin::protomaps(cache, 128 * 1_048_576, 12)?,
        Err(err) => return Err(err.into()),
    };
    let ctx = Context::default();
    chrome::install(&ctx);
    eternalist_apps::run_with(Ingress::Desktop, ctx, move |ctx, _| {
        let envelope = Envelope::new(1.0, 16.85).context("invalid example envelope")?;
        let camera = Camera::new(
            World::from_lon_lat(-74.05, 40.75).context("invalid example location")?,
            Zoom::new(8.5).context("invalid example zoom")?,
        );
        Ok(Prospect {
            map: Basemap::raise(ctx, Supply::origin(origin), Intaglio, envelope)?,
            camera,
            scale: ScaleBar::default(),
            water: Surface::new(Wetness::Dry),
        })
    })
}
