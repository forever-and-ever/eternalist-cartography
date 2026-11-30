# Eternalist Cartography

Shared native egui map engine for the Poolrooms line. Products own their overlays; the engine owns the Web Mercator camera, Protomaps tiles, and the basemap passes.

- Camera and Frame handle navigation, nearest-wrap placement, visible extent, and scale. Product shaders can use the same projection through `PROJECTION_WGSL`.
- Supply opens a local PMTiles archive, reads an origin through a bounded disk cache, or layers the two. A layered source can cut its archive in-process without blocking the UI. Use `archive_state` to distinguish a pending cut from an open or failed archive.
- A Sheet styles classified features. Intaglio is the paper-and-ink sheet; its procedural plate fills use the host's direct or baked GPU tier.
- Basemap installs its callback resources through `NativeApp`, surveys one Frame, then exposes separate paper, fill, stroke, and lettering passes. Corpus uses the same renderer for product meshes, including clipped tile patches and gaps for annotations.

Run `./check.py verify` for the source gate. Run `cargo run --example intaglio` for a native origin example. The example defaults to the Protomaps build catalogue; `CARTOGRAPHY_EXAMPLE_ORIGIN` can name another MVT PMTiles origin.
