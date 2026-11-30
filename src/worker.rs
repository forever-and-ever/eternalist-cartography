use crate::{
    Sheet, SourceLevel, Supply, TileKey, VectorTile, decoder::decode_tile, supply::Loader,
};
use anyhow::{Context as _, Result};
use crossbeam_channel::{Receiver, Sender, bounded};
use eternalist_apps::NativeWake;
use std::{
    sync::{
        Arc, RwLock,
        atomic::{AtomicBool, Ordering},
    },
    thread,
};

const WORKERS: usize = 8;

pub(crate) enum Event {
    Ready {
        ceiling: SourceLevel,
        archive_zoom: Option<u8>,
    },
    ArchiveOpen(u8),
    ArchiveFailed(String),
    Loaded(Arc<VectorTile>),
    Missing(TileKey),
    Fault {
        key: Option<TileKey>,
        message: String,
    },
}

pub(crate) struct Armory {
    commands: Sender<TileKey>,
    pending: Receiver<TileKey>,
    pub events: Receiver<Event>,
    retired: Arc<AtomicBool>,
}

impl Armory {
    pub(crate) fn spawn(
        ctx: &egui::Context,
        supply: Supply,
        sheet: Arc<dyn Sheet>,
    ) -> Result<Self> {
        let (commands, pending) = bounded(WORKERS * 2);
        let (event_tx, events) = bounded(256);
        let wake = NativeWake::from_context(ctx);
        let work = pending.clone();
        let retired = Arc::new(AtomicBool::new(false));
        let stop = Arc::clone(&retired);
        let bake = !eternalist_apps::Capabilities::of(ctx).power_unconstrained;
        thread::Builder::new()
            .name("vector-armory".to_owned())
            .spawn(move || armory(&wake, supply, sheet.as_ref(), &work, &event_tx, &stop, bake))
            .context("spawn vector armory")?;
        Ok(Self {
            commands,
            pending,
            events,
            retired,
        })
    }

    pub(crate) fn request(&self, key: TileKey) -> bool {
        self.commands.try_send(key).is_ok()
    }

    pub(crate) fn preempt(&self) -> Vec<TileKey> {
        self.pending.try_iter().collect()
    }
}

impl Drop for Armory {
    fn drop(&mut self) {
        self.retired.store(true, Ordering::Relaxed);
    }
}

fn armory(
    wake: &NativeWake,
    supply: Supply,
    sheet: &dyn Sheet,
    commands: &Receiver<TileKey>,
    events: &Sender<Event>,
    retired: &AtomicBool,
    bake: bool,
) {
    let materialize = supply.materialization();
    let (runtime, loader) = match runtime()
        .and_then(|runtime| supply.raise(&runtime).map(|loader| (runtime, loader)))
    {
        Ok(loader) => loader,
        Err(err) => {
            send(
                wake,
                events,
                Event::Fault {
                    key: None,
                    message: format!("{err:#}"),
                },
            );
            return;
        }
    };
    if !send(
        wake,
        events,
        Event::Ready {
            ceiling: loader.ceiling,
            archive_zoom: loader.archive_zoom,
        },
    ) {
        return;
    }
    let loader = RwLock::new(loader);
    thread::scope(|scope| {
        let runtime = &runtime;
        if let Some(archive) = materialize {
            let loader = &loader;
            scope.spawn(move || {
                let cut = (|| {
                    let state = loader
                        .read()
                        .map_err(|_| anyhow::anyhow!("tile supply poisoned"))?;
                    let origin = state.remote.as_ref().context("archive cut has no origin")?;
                    archive.materialize(runtime, origin, || retired.load(Ordering::Relaxed))
                })();
                match cut {
                    Ok(reader) => {
                        let level = reader.get_header().max_zoom;
                        if let Ok(mut state) = loader.write() {
                            state.local = Some(reader);
                            state.archive_zoom = Some(level);
                        }
                        send(wake, events, Event::ArchiveOpen(level));
                    }
                    Err(err) => {
                        send(wake, events, Event::ArchiveFailed(format!("{err:#}")));
                    }
                }
            });
        }
        for _ in 0..WORKERS {
            let commands = commands.clone();
            let loader = &loader;
            scope.spawn(move || {
                quarry(
                    wake, runtime, loader, sheet, &commands, events, retired, bake,
                );
            });
        }
    });
}

fn quarry(
    wake: &NativeWake,
    runtime: &tokio::runtime::Runtime,
    loader: &RwLock<Loader>,
    sheet: &dyn Sheet,
    commands: &Receiver<TileKey>,
    events: &Sender<Event>,
    retired: &AtomicBool,
    bake: bool,
) {
    while let Ok(key) = commands.recv() {
        if retired.load(Ordering::Relaxed) {
            break;
        }
        let result = loader
            .read()
            .map_err(|_| anyhow::anyhow!("tile supply poisoned"))
            .and_then(|state| state.load(runtime, key))
            .and_then(|bytes| {
                bytes
                    .map(|bytes| decode_tile(key, &bytes, sheet, bake))
                    .transpose()
            });
        let event = match result {
            Ok(Some(tile)) => Event::Loaded(Arc::new(tile)),
            Ok(None) => Event::Missing(key),
            Err(err) => Event::Fault {
                key: Some(key),
                message: format!("{err:#}"),
            },
        };
        if !send(wake, events, event) {
            break;
        }
    }
}

fn runtime() -> Result<tokio::runtime::Runtime> {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .context("build tile runtime")
}

fn send(wake: &NativeWake, events: &Sender<Event>, event: Event) -> bool {
    if events.send(event).is_err() {
        return false;
    }
    let _ = wake.request_foreground_repaint();
    true
}
