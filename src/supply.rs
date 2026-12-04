use crate::{Frame, SourceLevel, TileKey, World, detail::MAX_SOURCE_ZOOM, lon_lat};
use anyhow::{Context as _, Result, ensure};
use atomic_write_file::AtomicWriteFile;
use bytes::Bytes;
use futures_util::{StreamExt as _, stream};
use jiff::civil::Date;
use pmtiles::{
    AsyncPmTilesReader, HashMapCache, HttpBackend, MmapBackend, PmTilesWriter, TileCoord, TileId,
    TileType, reqwest::Client,
};
use serde::Deserialize;
use sha2::{Digest as _, Sha256};
use std::{
    collections::HashSet,
    fs,
    io::Write as _,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::{Duration, SystemTime},
};

const BUILDS_INDEX: &str = "https://build-metadata.protomaps.dev/builds.json";
const BUILDS_ORIGIN: &str = "https://build.protomaps.com";
const MAX_CATALOG_BYTES: usize = 1 << 20;
const FORGE_BATCH: usize = 64;
const FORGE_CONCURRENCY: usize = 8;
const MAX_FORGE_TILES: usize = 8_192;
const CONNECT_LIMIT: Duration = Duration::from_secs(8);
const TRANSFER_LIMIT: Duration = Duration::from_secs(20);

#[derive(Clone, Debug)]
pub enum Supply {
    Archive(Archive),
    Origin(Origin),
    Layered { archive: Archive, origin: Origin },
}

impl Supply {
    pub const fn archive(archive: Archive) -> Self {
        Self::Archive(archive)
    }

    pub const fn origin(origin: Origin) -> Self {
        Self::Origin(origin)
    }

    pub const fn layered(archive: Archive, origin: Origin) -> Self {
        Self::Layered { archive, origin }
    }

    pub(crate) fn configured_ceiling(&self) -> SourceLevel {
        match self {
            Self::Archive(_) => SourceLevel::new(MAX_SOURCE_ZOOM),
            Self::Origin(origin) | Self::Layered { origin, .. } => origin.ceiling,
        }
    }

    pub(crate) fn raise(self, runtime: &tokio::runtime::Runtime) -> Result<Loader> {
        match self {
            Self::Archive(archive) => {
                let local = open_local(runtime, &archive)?;
                let level = local.get_header().max_zoom.min(MAX_SOURCE_ZOOM);
                Ok(Loader {
                    local: Some(local),
                    remote: None,
                    archive_zoom: Some(level),
                    ceiling: SourceLevel::new(level),
                })
            }
            Self::Origin(origin) => Ok(Loader {
                local: None,
                remote: Some(Reach::new(origin)),
                archive_zoom: None,
                ceiling: self_ceiling(),
            }
            .with_ceiling()),
            Self::Layered { archive, origin } => {
                let remote = Reach::new(origin);
                let local = if archive.path.is_file() || archive.cut.is_none() {
                    Some(open_local(runtime, &archive)?)
                } else {
                    None
                };
                let archive_zoom = local
                    .as_ref()
                    .map(|reader| reader.get_header().max_zoom.min(MAX_SOURCE_ZOOM));
                Ok(Loader {
                    local,
                    remote: Some(remote),
                    archive_zoom,
                    ceiling: self_ceiling(),
                }
                .with_ceiling())
            }
        }
    }

    pub(crate) fn materialization(&self) -> Option<Archive> {
        match self {
            Self::Layered { archive, .. } if archive.cut.is_some() && !archive.path.is_file() => {
                Some(archive.clone())
            }
            _ => None,
        }
    }
}

const fn self_ceiling() -> SourceLevel {
    SourceLevel::new(MAX_SOURCE_ZOOM)
}

#[derive(Clone, Debug)]
pub struct Archive {
    path: PathBuf,
    cut: Option<Cut>,
}

impl Archive {
    pub const fn open(path: PathBuf) -> Self {
        Self { path, cut: None }
    }

    pub const fn cut(path: PathBuf, cut: Cut) -> Self {
        Self {
            path,
            cut: Some(cut),
        }
    }

    pub(crate) fn materialize(
        &self,
        runtime: &tokio::runtime::Runtime,
        origin: &Reach,
        cancelled: impl Fn() -> bool,
    ) -> Result<LocalArchive> {
        if let Some(cut) = &self.cut
            && !self.path.is_file()
        {
            forge_archive(runtime, &self.path, cut, origin, cancelled)?;
        }
        open_local(runtime, self)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Region([f64; 4]);

impl Region {
    pub const WORLD: Self = Self([-180.0, -85.051_128_78, 180.0, 85.051_128_78]);

    pub fn new(west: f64, south: f64, east: f64, north: f64) -> Result<Self> {
        ensure!(
            (-180.0..180.0).contains(&west)
                && (-180.0..=180.0).contains(&east)
                && (-90.0..90.0).contains(&south)
                && (-90.0..=90.0).contains(&north)
                && west < east
                && south < north,
            "invalid map region [{west}, {south}, {east}, {north}]"
        );
        Ok(Self([west, south, east, north]))
    }

    pub fn around(points: impl IntoIterator<Item = World>) -> Result<Self> {
        let mut points = points.into_iter();
        let [lon, lat] = points
            .next()
            .context("cannot enclose an empty map area")?
            .lon_lat();
        let [west, south, east, north] =
            points.fold([lon, lat, lon, lat], |[west, south, east, north], point| {
                let [lon, lat] = point.lon_lat();
                [west.min(lon), south.min(lat), east.max(lon), north.max(lat)]
            });
        let x = ((east - west) * 0.18).max(0.01);
        let y = ((north - south) * 0.18).max(0.01);
        let [min_x, min_y, max_x, max_y] = Self::WORLD.0;
        Self::new(
            (west - x).max(min_x),
            (south - y).max(min_y),
            (east + x).min(max_x),
            (north + y).min(max_y),
        )
    }

    fn intersects(self, key: TileKey) -> bool {
        let scale = f64::from(1_u32 << key.zoom);
        let [west, north] = lon_lat([f64::from(key.x) / scale, f64::from(key.y) / scale]);
        let [east, south] = lon_lat([f64::from(key.x + 1) / scale, f64::from(key.y + 1) / scale]);
        let [a, b, c, d] = self.0;
        east >= a && west <= c && north >= b && south <= d
    }
}

#[derive(Clone, Debug)]
pub struct Cut {
    regions: Vec<Region>,
    zoom: SourceLevel,
}

impl Cut {
    pub fn world(zoom: u8) -> Result<Self> {
        let cut = Self::regions(vec![Region::WORLD], zoom)?;
        ensure!(
            zoom <= 6,
            "a world cut through z{zoom} exceeds the small archive limit"
        );
        Ok(cut)
    }

    pub fn regions(regions: Vec<Region>, zoom: u8) -> Result<Self> {
        ensure!(
            !regions.is_empty(),
            "a map cut requires at least one region"
        );
        Ok(Self {
            regions,
            zoom: source_level(zoom)?,
        })
    }

    pub fn identity(&self) -> String {
        let mut regions = self.regions.clone();
        regions.sort_unstable_by(|a, b| {
            a.0.iter()
                .zip(b.0)
                .find_map(|(a, b)| {
                    let order = a.total_cmp(&b);
                    order.is_ne().then_some(order)
                })
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut digest = Sha256::new();
        digest.update([self.zoom.get()]);
        for region in regions {
            for value in region.0 {
                digest.update(value.to_le_bytes());
            }
        }
        let digest = digest.finalize();
        format!(
            "{:016x}",
            u64::from_be_bytes(std::array::from_fn(|i| digest[i]))
        )
    }
}

fn source_level(level: u8) -> Result<SourceLevel> {
    ensure!(
        level <= MAX_SOURCE_ZOOM,
        "source zoom {level} exceeds source limit {MAX_SOURCE_ZOOM}"
    );
    Ok(SourceLevel::new(level))
}

#[derive(Clone, Debug)]
pub struct Origin {
    address: Address,
    cache: PathBuf,
    bytes: u64,
    ceiling: SourceLevel,
    region: Option<Region>,
    floor: Option<SourceLevel>,
}

#[derive(Clone, Debug)]
enum Address {
    Catalogue,
    Fixed(pmtiles::reqwest::Url),
}

impl Origin {
    pub fn protomaps(cache: PathBuf, cache_ceiling_bytes: u64, source_ceiling: u8) -> Result<Self> {
        Self::new(
            Address::Catalogue,
            cache,
            cache_ceiling_bytes,
            source_ceiling,
        )
    }

    pub fn at(
        url: &str,
        cache: PathBuf,
        cache_ceiling_bytes: u64,
        source_ceiling: u8,
    ) -> Result<Self> {
        let url = pmtiles::reqwest::Url::parse(url).context("invalid tile origin")?;
        ensure!(
            matches!(url.scheme(), "http" | "https"),
            "tile origin must use HTTP(S)"
        );
        Self::new(
            Address::Fixed(url),
            cache,
            cache_ceiling_bytes,
            source_ceiling,
        )
    }

    fn new(address: Address, cache: PathBuf, bytes: u64, ceiling: u8) -> Result<Self> {
        ensure!(bytes > 0, "tile cache ceiling must be positive");
        Ok(Self {
            address,
            cache,
            bytes,
            ceiling: source_level(ceiling)?,
            region: None,
            floor: None,
        })
    }

    pub const fn within(mut self, region: Region) -> Self {
        self.region = Some(region);
        self
    }

    pub const fn above(mut self, floor: SourceLevel) -> Self {
        self.floor = Some(floor);
        self
    }
}

type LocalArchive = AsyncPmTilesReader<MmapBackend, HashMapCache>;
type RemoteArchive = AsyncPmTilesReader<HttpBackend, HashMapCache>;

fn open_local(runtime: &tokio::runtime::Runtime, archive: &Archive) -> Result<LocalArchive> {
    runtime
        .block_on(LocalArchive::new_with_cached_path(
            HashMapCache::default(),
            &archive.path,
        ))
        .with_context(|| format!("open {}", archive.path.display()))
}

pub(crate) struct Loader {
    pub local: Option<LocalArchive>,
    pub remote: Option<Reach>,
    pub archive_zoom: Option<u8>,
    pub ceiling: SourceLevel,
}

impl Loader {
    fn with_ceiling(mut self) -> Self {
        if let Some(remote) = &self.remote {
            self.ceiling = remote.origin.ceiling;
        }
        self
    }

    pub(crate) fn load(
        &self,
        runtime: &tokio::runtime::Runtime,
        key: TileKey,
    ) -> Result<Option<Bytes>> {
        if let Some(local) = &self.local
            && self.archive_zoom.is_some_and(|zoom| key.zoom <= zoom)
            && let Some(bytes) = runtime.block_on(local.get_tile_decompressed(key.coordinate()?))?
        {
            return Ok(Some(bytes));
        }
        self.remote
            .as_ref()
            .map_or(Ok(None), |remote| remote.fetch(runtime, key))
    }
}

pub(crate) struct Reach {
    origin: Origin,
    reader: Mutex<Option<Arc<RemoteArchive>>>,
    resident: Mutex<Option<u64>>,
}

impl Reach {
    pub(crate) const fn new(origin: Origin) -> Self {
        Self {
            origin,
            reader: Mutex::new(None),
            resident: Mutex::new(None),
        }
    }

    fn open(&self, runtime: &tokio::runtime::Runtime) -> Result<Arc<RemoteArchive>> {
        let mut slot = self
            .reader
            .lock()
            .map_err(|_| anyhow::anyhow!("tile origin reader poisoned"))?;
        if let Some(remote) = slot.as_ref() {
            return Ok(Arc::clone(remote));
        }
        let client = client()?;
        let url = match &self.origin.address {
            Address::Catalogue => runtime.block_on(resolve_catalogue(&client))?,
            Address::Fixed(url) => url.clone(),
        };
        let reader = runtime
            .block_on(RemoteArchive::new_with_cached_url(
                HashMapCache::default(),
                client,
                url.as_str(),
            ))
            .with_context(|| format!("open tile origin {url}"))?;
        ensure!(
            reader.get_header().tile_type == TileType::Mvt,
            "tile origin is not an MVT archive"
        );
        let remote = Arc::new(reader);
        *slot = Some(Arc::clone(&remote));
        Ok(remote)
    }

    fn fetch(&self, runtime: &tokio::runtime::Runtime, key: TileKey) -> Result<Option<Bytes>> {
        if key.zoom > self.origin.ceiling.get()
            || self
                .origin
                .floor
                .is_some_and(|floor| key.zoom <= floor.get())
            || self
                .origin
                .region
                .is_some_and(|region| !region.intersects(key))
        {
            return Ok(None);
        }
        let namespace = match &self.origin.address {
            Address::Catalogue => "protomaps-v4".to_owned(),
            Address::Fixed(url) => build_namespace(url).map_or_else(
                || digest_hex(Sha256::digest(url.as_str()).as_slice()),
                str::to_owned,
            ),
        };
        let target = roaming_tile_path(&self.origin.cache.join(namespace), key);
        if let Ok(bytes) = fs::read(&target) {
            if fast_mvt::MvtReaderRef::new(&bytes).is_ok() {
                return Ok(Some(bytes.into()));
            }
            fs::remove_file(&target)
                .with_context(|| format!("remove invalid tile {}", target.display()))?;
        }
        let reader = self.open(runtime)?;
        let bytes = runtime
            .block_on(reader.get_tile_decompressed(key.coordinate()?))
            .with_context(|| format!("fetch vector tile {key:?}"))?;
        let Some(bytes) = bytes else { return Ok(None) };
        ensure!(
            fast_mvt::MvtReaderRef::new(&bytes).is_ok(),
            "tile origin returned invalid MVT {key:?}"
        );
        if let Err(err) = self.store(&target, &bytes) {
            tracing::warn!(%err, "could not cache vector tile");
        }
        Ok(Some(bytes))
    }

    fn store(&self, target: &Path, bytes: &[u8]) -> Result<()> {
        let mut resident = self
            .resident
            .lock()
            .map_err(|_| anyhow::anyhow!("tile cache state poisoned"))?;
        if resident.is_none() {
            *resident = Some(reap_roaming_cache(&self.origin.cache, self.origin.bytes)?);
        }
        let size = bytes.len() as u64;
        if size > self.origin.bytes {
            return Ok(());
        }
        let parent = target.parent().context("roaming tile has no parent")?;
        fs::create_dir_all(parent)
            .with_context(|| format!("create tile cache {}", parent.display()))?;
        let prior = target.metadata().map_or(0, |metadata| metadata.len());
        let mut staging = AtomicWriteFile::open(target)?;
        staging.write_all(bytes)?;
        staging.commit()?;
        let used = resident
            .unwrap_or_default()
            .saturating_sub(prior)
            .saturating_add(size);
        *resident = Some(if used > self.origin.bytes {
            reap_roaming_cache(&self.origin.cache, self.origin.bytes)?
        } else {
            used
        });
        Ok(())
    }
}

fn client() -> Result<Client> {
    let builder = Client::builder()
        .user_agent(concat!(
            "eternalist-cartography/",
            env!("CARGO_PKG_VERSION")
        ))
        .connect_timeout(CONNECT_LIMIT)
        .timeout(TRANSFER_LIMIT);
    #[cfg(target_os = "android")]
    let builder = builder.tls_certs_only(android_roots()?);
    builder.build().context("build tile origin client")
}

/// Android's trusted roots, read from its system store: updatable in Conscrypt's APEX since
/// Android 14, fixed in the system image before. The platform verifier lives in Java beyond a
/// native activity's reach, so these roots verify directly.
#[cfg(target_os = "android")]
fn android_roots() -> Result<Vec<pmtiles::reqwest::Certificate>> {
    let store = [
        "/apex/com.android.conscrypt/cacerts",
        "/system/etc/security/cacerts",
    ]
    .into_iter()
    .map(Path::new)
    .find(|store| store.is_dir())
    .context("Android exposes no trusted root store")?;
    let roots = fs::read_dir(store)
        .with_context(|| format!("read {}", store.display()))?
        .map(|entry| {
            let path = entry?.path();
            let pem = fs::read(&path).with_context(|| format!("read {}", path.display()))?;
            pmtiles::reqwest::Certificate::from_pem(&pem)
                .with_context(|| format!("parse {}", path.display()))
        })
        .collect::<Result<Vec<_>>>()?;
    ensure!(!roots.is_empty(), "{} holds no roots", store.display());
    Ok(roots)
}

#[derive(Deserialize)]
struct Build {
    key: String,
}

/// Resolve the newest dated Protomaps archive for a blocking installer.
pub fn latest_protomaps_day() -> Result<String> {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("build Protomaps catalogue runtime")?;
    runtime.block_on(async { latest_build(&client()?).await })
}

async fn resolve_catalogue(client: &Client) -> Result<pmtiles::reqwest::Url> {
    let day = latest_build(client).await?;
    pmtiles::reqwest::Url::parse(&format!("{BUILDS_ORIGIN}/{day}.pmtiles"))
        .context("invalid Protomaps URL")
}

async fn latest_build(client: &Client) -> Result<String> {
    let mut response = client
        .get(BUILDS_INDEX)
        .send()
        .await
        .context("fetch Protomaps build index")?
        .error_for_status()
        .context("Protomaps build index rejected request")?;
    let mut body = Vec::new();
    while let Some(chunk) = response
        .chunk()
        .await
        .context("read Protomaps build index")?
    {
        ensure!(
            chunk.len() <= MAX_CATALOG_BYTES - body.len(),
            "Protomaps build index exceeds {MAX_CATALOG_BYTES} bytes"
        );
        body.extend_from_slice(&chunk);
    }
    let builds: Vec<Build> =
        serde_json::from_slice(&body).context("parse Protomaps build index")?;
    newest_build_day(builds.iter().map(|build| build.key.as_str()))
        .map(str::to_owned)
        .context("Protomaps build index contains no dated PMTiles archive")
}

fn newest_build_day<'a>(keys: impl IntoIterator<Item = &'a str>) -> Option<&'a str> {
    keys.into_iter().filter_map(build_day).max()
}

fn build_day(key: &str) -> Option<&str> {
    key.strip_suffix(".pmtiles")
        .filter(|day| day.len() == 8 && Date::strptime("%Y%m%d", day).is_ok())
}

fn build_namespace(url: &pmtiles::reqwest::Url) -> Option<&str> {
    if url.scheme() != "https"
        || url.host_str() != Some("build.protomaps.com")
        || url.port().is_some()
        || url.query().is_some()
        || !url.username().is_empty()
    {
        return None;
    }
    build_day(url.path().strip_prefix('/')?)
}

fn forge_archive(
    runtime: &tokio::runtime::Runtime,
    target: &Path,
    cut: &Cut,
    origin: &Reach,
    cancelled: impl Fn() -> bool,
) -> Result<()> {
    let parent = target.parent().context("basemap archive has no parent")?;
    fs::create_dir_all(parent)
        .with_context(|| format!("create basemap cache {}", parent.display()))?;
    let remote = origin.open(runtime)?;
    let header = remote.get_header();
    let metadata = runtime
        .block_on(remote.get_metadata())
        .context("read tile origin metadata")?;
    let (max_zoom, tiles) = bounded_extraction(
        &cut.regions,
        header.max_zoom.min(cut.zoom.get()),
        MAX_FORGE_TILES,
    )?;
    let [west, south, east, north] = region_hull(&cut.regions)
        .context("basemap cut has no regions")?
        .0;
    let mut staging = AtomicWriteFile::open(target)?;
    let mut writer = PmTilesWriter::new(header.tile_type)
        .tile_compression(header.tile_compression)
        .min_zoom(0)
        .max_zoom(max_zoom)
        .bounds(west, south, east, north)
        .center(f64::midpoint(west, east), f64::midpoint(south, north))
        .center_zoom(max_zoom.saturating_sub(2))
        .metadata(&metadata)
        .create(&mut staging)
        .context("raise basemap writer")?;
    for keys in tiles.chunks(FORGE_BATCH) {
        ensure!(!cancelled(), "archive cut retired with its map");
        for (tile, bytes) in runtime.block_on(fetch_tiles(&remote, keys))? {
            if let Some(bytes) = bytes {
                writer
                    .add_raw_tile(tile, &bytes)
                    .context("write basemap tile")?;
            }
        }
    }
    writer.finalize().context("seal basemap")?;
    staging.commit()?;
    Ok(())
}

fn region_hull(regions: &[Region]) -> Option<Region> {
    regions
        .iter()
        .copied()
        .reduce(|Region([a, b, c, d]), Region([w, s, e, n])| {
            Region([a.min(w), b.min(s), c.max(e), d.max(n)])
        })
}

fn bounded_extraction(
    regions: &[Region],
    requested_zoom: u8,
    ceiling: usize,
) -> Result<(u8, Vec<TileKey>)> {
    let mut accepted = Vec::new();
    for zoom in 0..=requested_zoom {
        let divisions = f64::from(1_u32 << zoom);
        let cell = |p: f64| (p * divisions).floor().clamp(0.0, divisions - 1.0) as u32;
        let y = |lat| World::from_lon_lat(0.0, lat).map_or(0.0, |world| world.xy()[1]);
        let mut level = HashSet::new();
        for Region([west, south, east, north]) in regions.iter().copied() {
            for y in cell(y(north))..=cell(y(south)) {
                for x in cell((west + 180.0) / 360.0)..=cell((east + 180.0) / 360.0) {
                    level.insert(TileKey { zoom, x, y });
                    if accepted.len() + level.len() > ceiling {
                        return Ok((zoom.saturating_sub(1), accepted));
                    }
                }
            }
        }
        let mut sorted = level
            .into_iter()
            .map(|key| key.coordinate().map(|coord| (TileId::from(coord), key)))
            .collect::<Result<Vec<_>>>()?;
        sorted.sort_unstable_by_key(|(id, _)| *id);
        accepted.extend(sorted.into_iter().map(|(_, key)| key));
    }
    Ok((requested_zoom, accepted))
}

pub fn frame_keys(frame: Frame, level: SourceLevel, apron: u8) -> Vec<TileKey> {
    crate::detail::visible_keys(frame, level, apron)
}

async fn fetch_tiles(
    remote: &RemoteArchive,
    keys: &[TileKey],
) -> Result<Vec<(TileCoord, Option<Vec<u8>>)>> {
    let requests = stream::iter(keys.iter().copied().map(|key| async move {
        let coordinate = key.coordinate()?;
        let bytes = remote
            .get_tile(coordinate)
            .await
            .map_err(anyhow::Error::new)
            .with_context(|| format!("fetch Protomaps tile {key:?}"))?;
        Ok::<_, anyhow::Error>((coordinate, bytes.map(|bytes| bytes.to_vec())))
    }))
    .buffered(FORGE_CONCURRENCY);
    futures_util::pin_mut!(requests);
    let mut tiles = Vec::with_capacity(keys.len());
    while let Some(result) = requests.next().await {
        tiles.push(result?);
    }
    Ok(tiles)
}

fn roaming_tile_path(root: &Path, key: TileKey) -> PathBuf {
    root.join(key.zoom.to_string())
        .join(key.x.to_string())
        .join(format!("{}.mvt", key.y))
}

struct CacheFile {
    path: PathBuf,
    bytes: u64,
    modified: SystemTime,
}

fn reap_roaming_cache(root: &Path, ceiling: u64) -> Result<u64> {
    let mut files = Vec::new();
    collect_roaming_cache(root, &mut files)?;
    let mut resident = files.iter().map(|file| file.bytes).sum::<u64>();
    if resident <= ceiling {
        return Ok(resident);
    }
    files.sort_unstable_by_key(|file| file.modified);
    let target = ceiling.saturating_mul(9) / 10;
    for file in files {
        fs::remove_file(&file.path)
            .with_context(|| format!("reap roaming tile {}", file.path.display()))?;
        resident = resident.saturating_sub(file.bytes);
        if resident <= target {
            break;
        }
    }
    Ok(resident)
}

fn collect_roaming_cache(root: &Path, files: &mut Vec<CacheFile>) -> Result<()> {
    let entries = match fs::read_dir(root) {
        Ok(entries) => entries,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(err) => return Err(err).with_context(|| format!("read cache {}", root.display())),
    };
    for entry in entries {
        let entry = entry?;
        let kind = entry.file_type()?;
        if kind.is_dir() {
            collect_roaming_cache(&entry.path(), files)?;
            continue;
        }
        if !kind.is_file() {
            continue;
        }
        let path = entry.path();
        let metadata = entry.metadata()?;
        if path.extension().is_some_and(|extension| extension == "mvt") {
            files.push(CacheFile {
                path,
                bytes: metadata.len(),
                modified: metadata.modified().unwrap_or(SystemTime::UNIX_EPOCH),
            });
        } else if path
            .extension()
            .is_some_and(|extension| extension == "partial")
            && metadata
                .modified()
                .ok()
                .and_then(|modified| SystemTime::now().duration_since(modified).ok())
                .is_some_and(|age| age >= Duration::from_hours(24))
        {
            fs::remove_file(&path)
                .with_context(|| format!("remove stale roaming tile {}", path.display()))?;
        }
    }
    Ok(())
}

fn digest_hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut hex = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        let _ = write!(hex, "{byte:02x}");
    }
    hex
}

#[cfg(test)]
mod tests {
    use super::*;
    use crossbeam_channel::{Receiver, bounded};
    use fast_mvt::MvtTileBuilder;
    use std::{
        fs::File,
        sync::atomic::{AtomicBool, AtomicUsize, Ordering},
        thread::{self, JoinHandle},
    };

    #[test]
    fn build_dates_are_civil_dates_not_digit_soup() {
        assert_eq!(
            newest_build_day([
                "20260824.pmtiles",
                "20260826.layerstats.parquet",
                "../../27.pmtiles",
                "20260230.pmtiles",
                "20260826.pmtiles",
            ]),
            Some("20260826")
        );
        assert_eq!(
            newest_build_day(["latest.pmtiles", "20260826.parquet"]),
            None
        );
    }

    #[test]
    fn detail_crosses_http_range_once_then_resides_in_cache() -> Result<()> {
        let root = tempfile::tempdir()?;
        let local_path = root.path().join("local.pmtiles");
        let remote_path = root.path().join("remote.pmtiles");
        let tile = MvtTileBuilder::new().layer("earth")?.end().encode();
        let core = TileKey {
            zoom: 0,
            x: 0,
            y: 0,
        };
        let key = TileKey {
            zoom: 12,
            x: 939,
            y: 1572,
        };
        fixture_archive(&local_path, core, &tile)?;
        fixture_archive(&remote_path, key, &tile)?;

        let server = RangeServer::raise(fs::read(remote_path)?)?;
        let origin = Origin::at(&server.url(), root.path().join("cache"), 1_048_576, 12)?
            .above(SourceLevel::new(0));
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()?;
        let loader = Supply::layered(Archive::open(local_path), origin).raise(&runtime)?;

        assert_eq!(
            loader.load(&runtime, core)?.as_deref(),
            Some(tile.as_slice())
        );
        assert_eq!(server.requests(), 0);
        assert_eq!(
            loader.load(&runtime, key)?.as_deref(),
            Some(tile.as_slice())
        );
        let requests = server.requests();
        assert!(requests > 0);
        assert_eq!(
            loader.load(&runtime, key)?.as_deref(),
            Some(tile.as_slice())
        );
        assert_eq!(server.requests(), requests);
        server.finish()
    }

    #[test]
    fn disjoint_region_cut_is_sparse_and_order_invariant() -> Result<()> {
        let east = Region::new(-74.2, 41.1, -74.0, 41.3)?;
        let west = Region::new(-105.2, 39.9, -105.0, 40.1)?;
        let (_, sparse) = bounded_extraction(&[east, west], 8, MAX_FORGE_TILES)?;
        let hull = region_hull(&[east, west]).context("two regions have a hull")?;
        let (_, dense) = bounded_extraction(&[hull], 8, MAX_FORGE_TILES)?;
        assert!(sparse.len() < dense.len());
        assert_eq!(
            Cut::regions(vec![east, west], 8)?.identity(),
            Cut::regions(vec![west, east], 8)?.identity()
        );
        assert!(sparse.windows(2).all(|pair| {
            let left = TileId::from(pair[0].coordinate().expect("valid coordinate"));
            let right = TileId::from(pair[1].coordinate().expect("valid coordinate"));
            left < right
        }));
        Ok(())
    }

    fn fixture_archive(path: &Path, key: TileKey, tile: &[u8]) -> Result<()> {
        let file = File::create(path)?;
        let mut writer = PmTilesWriter::new(TileType::Mvt)
            .min_zoom(key.zoom)
            .max_zoom(key.zoom)
            .create(file)?;
        writer.add_tile(key.coordinate()?, tile)?;
        writer.finalize()?;
        Ok(())
    }

    struct RangeServer {
        address: std::net::SocketAddr,
        halt: Arc<AtomicBool>,
        requests: Arc<AtomicUsize>,
        faults: Receiver<String>,
        server: Arc<tiny_http::Server>,
        thread: Option<JoinHandle<()>>,
    }

    impl RangeServer {
        fn raise(bytes: Vec<u8>) -> Result<Self> {
            let server = Arc::new(
                tiny_http::Server::http(("127.0.0.1", 0))
                    .map_err(|error| anyhow::anyhow!("raise range fixture: {error}"))?,
            );
            let address = server
                .server_addr()
                .to_ip()
                .context("range fixture did not bind an IP socket")?;
            let halt = Arc::new(AtomicBool::new(false));
            let thread_halt = Arc::clone(&halt);
            let requests = Arc::new(AtomicUsize::new(0));
            let thread_requests = Arc::clone(&requests);
            let thread_server = Arc::clone(&server);
            let (fault_tx, faults) = bounded(1);
            let thread = thread::Builder::new()
                .name("pmtiles-range-fixture".to_owned())
                .spawn(move || {
                    while !thread_halt.load(Ordering::Acquire) {
                        match thread_server.recv_timeout(Duration::from_millis(10)) {
                            Ok(Some(request)) => {
                                if let Err(error) = serve_range(request, &bytes) {
                                    let _sent = fault_tx.try_send(format!("{error:#}"));
                                    return;
                                }
                                let _previous = thread_requests.fetch_add(1, Ordering::Relaxed);
                            }
                            Ok(None) => {}
                            Err(error) => {
                                let _sent = fault_tx.try_send(error.to_string());
                                return;
                            }
                        }
                    }
                })?;
            Ok(Self {
                address,
                halt,
                requests,
                faults,
                server,
                thread: Some(thread),
            })
        }

        fn url(&self) -> String {
            format!("http://{}/detail.pmtiles", self.address)
        }

        fn requests(&self) -> usize {
            self.requests.load(Ordering::Relaxed)
        }

        fn finish(mut self) -> Result<()> {
            self.stop();
            if let Ok(fault) = self.faults.try_recv() {
                anyhow::bail!("range fixture failed: {fault}");
            }
            Ok(())
        }

        fn stop(&mut self) {
            self.halt.store(true, Ordering::Release);
            self.server.unblock();
            if let Some(thread) = self.thread.take() {
                let _joined = thread.join();
            }
        }
    }

    impl Drop for RangeServer {
        fn drop(&mut self) {
            self.stop();
        }
    }

    fn serve_range(request: tiny_http::Request, bytes: &[u8]) -> Result<()> {
        let range = request
            .headers()
            .iter()
            .find(|header| header.field.equiv("Range"))
            .map(|header| header.value.as_str())
            .context("range request omitted Range header")?;
        let range = range
            .strip_prefix("bytes=")
            .context("malformed Range header")?;
        let (start, end) = range.split_once('-').context("malformed byte range")?;
        let start = start.parse::<usize>().context("invalid range start")?;
        let end = end.parse::<usize>().context("invalid range end")?;
        if start >= bytes.len() || end < start {
            anyhow::bail!("range {start}-{end} exceeds {} bytes", bytes.len());
        }
        let end = end.min(bytes.len() - 1);
        let body = &bytes[start..=end];
        let response = tiny_http::Response::from_data(body)
            .with_status_code(206)
            .with_header(fixture_header(
                "Content-Range",
                &format!("bytes {start}-{end}/{}", bytes.len()),
            )?)
            .with_header(fixture_header("Accept-Ranges", "bytes")?)
            .with_header(fixture_header("ETag", "\"fixture\"")?);
        request
            .respond(response)
            .context("respond to range request")
    }

    fn fixture_header(name: &str, value: &str) -> Result<tiny_http::Header> {
        tiny_http::Header::from_bytes(name.as_bytes(), value.as_bytes())
            .map_err(|()| anyhow::anyhow!("invalid fixture header {name}: {value}"))
    }
}
