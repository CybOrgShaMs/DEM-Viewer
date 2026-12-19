//! GeoDEM TIFF viewer: streams and renders source elevation values from a GeoTIFF.
//!
//! * Reads tiled/striped GeoTIFF windows on demand.
//! * Uses the file's overview IFDs as LOD levels.
//! * Quadtree LOD: every chunk is a 128x128-cell mesh.
//! * NoData cells are omitted; no synthetic terrain or water is generated.
//! * Georeferencing is read from the GeoTIFF tags.
//!
//! Run: cargo run --release -- "D:\\path\\dem.tif"
//! Optional start view: --e <easting m> --n <northing m> --range <m>
//! Camera: right-drag = orbit | middle-drag = pan | wheel = zoom | WASD = pan
//! Lighting: arrow keys rotate the sun (left/right = azimuth, up/down = elevation)
//! 
//! TODO — FUTURE LARGER APPLICATION INTEGRATION
//!
//! This GeoDEM viewer is currently a standalone tool.
//! It will eventually become a component of a larger application.
//!
//! Future integration requirements:
//! - Keep this viewer modular and independently maintainable.
//! - Support georeferenced elevation GeoTIFFs from anywhere in the world.
//! - Do not hard-code countries, regions, UTM zones, EPSG codes, or map projections.
//! - Preserve generic CRS interpretation and coordinate transformation.
//! - Reuse the terrain loading, LOD, rendering, and navigation systems.
//! - Keep dataset-specific configuration separate from the viewer itself.
//!
//! FUTURE TERRAIN VISUALIZATION — COLOURED ELEVATION + HILLSHADE
//!
//! Add an optional colourized elevation layer, draped over the actual DEM terrain mesh,
//! with hillshade retained underneath/through the colour layer. The DEM must continue
//! to provide the real vertex elevations; colour must never replace elevation geometry
//! or make the terrain appear flat. Generate hillshade from elevation gradients/normals,
//! and blend the elevation colour ramp with the hillshade so ridges, valleys, slopes,
//! and local relief remain visible. Keep colour ramps, opacity, and hillshade lighting
//! configurable, and make the rendering work with arbitrary supported GeoTIFF datasets.
//!
//! TODO — TIFF SAMPLE METADATA
//!
//! Read and apply per-band scale/offset and explicit NoData metadata (including
//! GDAL_NODATA) before interpreting stored samples as physical elevations.
//! The current reader converts supported scalar sample types to f32 but does
//! not yet apply those metadata transforms.
//!
//! Do not implement the larger application integration or future visualization yet.
//! Current development scope: standalone GeoDEM TIFF viewer only.



use bevy::{
    input::mouse::{MouseMotion, MouseScrollUnit, MouseWheel},
    math::Vec3A,
    prelude::*,
    render::{
        mesh::{Indices, PrimitiveTopology},
        primitives::{Frustum, Sphere},
        render_asset::RenderAssetUsages,
    },
};
use std::{
    collections::{HashMap, HashSet},
    fs::File,
    io::BufReader,
    path::PathBuf,
    sync::{mpsc, Arc, Mutex, OnceLock},
    thread,
    time::Duration,
};
use tiff::decoder::{Decoder, DecodingResult, Limits};
use tiff::tags::Tag;

// ------------------------------------------------------------------ settings

/// Cells per chunk edge (vertices = CELLS + 1). Every LOD level uses the same count.
const CELLS: usize = 128;
const VERTS: usize = CELLS + 1;
/// A chunk splits into 4 finer ones when camera distance < chunk_size * SPLIT_FACTOR.
/// Bigger = sharper but more chunks.
const SPLIT_FACTOR: f32 = 2.0;
/// Max chunk meshes kept in memory (levels >= PIN_LEVEL are never evicted).
const MAX_CHUNKS: usize = 1500;
const PIN_LEVEL: u8 = 6;
const VERT_EXAG: f32 = 1.0;

static HEIGHT_RANGE: OnceLock<(f32, f32)> = OnceLock::new();

fn height_range() -> (f32, f32) {
    HEIGHT_RANGE.get().copied().unwrap_or((0.0, 1.0))
}

// ------------------------------------------------------------------ georeferencing (read from the file)

/// Georeferencing read from the GeoTIFF's own tags. World origin (0,0,0) = raster centre.
/// Bevy: +X = east, -Z = north, +Y = up, 1 unit = 1 metre.
#[derive(Clone, Copy, Debug)]
struct Geo {
    origin_e: f64, // easting of the raster's top-left corner
    origin_n: f64, // northing of the raster's top-left corner
    center_e: f64, // easting of the raster centre (= world origin)
    center_n: f64, // northing of the raster centre (= world origin)
    px: f64,       // metres per pixel (x) at level 0
    py: f64,       // metres per pixel (y) at level 0
}

static GEO: OnceLock<Geo> = OnceLock::new();

fn geo() -> &'static Geo {
    GEO.get().expect("georeferencing has not been read yet")
}
fn dx0() -> f32 {
    (geo().origin_e - geo().center_e) as f32
}
fn dz0() -> f32 {
    -((geo().origin_n - geo().center_n) as f32)
}
fn center_e() -> f64 {
    geo().center_e
}
fn center_n() -> f64 {
    geo().center_n
}

type TResult<T> = Result<T, Box<dyn std::error::Error>>;

/// Reads (easting of top-left corner, northing of top-left corner, pixel size x, pixel size y) from a GeoTIFF.
fn read_geotags(path: &PathBuf, level: usize) -> TResult<(f64, f64, f64, f64)> {
    let f = File::open(path)?;
    let mut dec = Decoder::new(BufReader::new(f))?.with_limits(Limits::unlimited());
    dec.seek_to_image(level)?;

    // GeoTIFF tags: ModelPixelScale 33550, ModelTiepoint 33922, GeoKeyDirectory 34735
    let scale = dec.get_tag(Tag::from_u16_exhaustive(33550))?.into_f64_vec()?;
    let tie = dec.get_tag(Tag::from_u16_exhaustive(33922))?.into_f64_vec()?;
    let keys = dec.get_tag(Tag::from_u16_exhaustive(34735))?.into_u16_vec()?;
    if scale.len() < 2 || tie.len() < 6 {
        return Err("not a usable GeoTIFF (no georeferencing tags)".into());
    }

    let mut model_type = 0u16;
    let (mut projected_epsg, mut geographic_epsg) = (0u16, 0u16);
    let n_keys = *keys.get(3).unwrap_or(&0) as usize;
    for i in 0..n_keys {
        let b = 4 + i * 4;
        if b + 3 >= keys.len() {
            break;
        }
        if keys[b + 1] == 0 {
            match keys[b] {
                1024 => model_type = keys[b + 3],
                2048 => geographic_epsg = keys[b + 3],
                3072 => projected_epsg = keys[b + 3],
                _ => {}
            }
        }
    }
    let epsg = if model_type == 2 { geographic_epsg } else { projected_epsg };
    if epsg == 32767 || epsg == 0 {
        warn!("GeoTIFF CRS is user-defined or missing (model type {model_type}, projected EPSG {projected_epsg}, geographic EPSG {geographic_epsg}); projection parameters are not interpreted yet");
    } else {
        info!("GeoTIFF CRS metadata: model type {model_type}, EPSG:{epsg}");
    }

    let (px, py) = (scale[0], scale[1]);
    // the tiepoint maps raster position (I, J) to map position (X, Y)
    let e0 = tie[3] - tie[0] * px;
    let n0 = tie[4] + tie[1] * py;
    Ok((e0, n0, px, py))
}

// ------------------------------------------------------------------ sun / lighting controls

/// Directional illumination used to inspect terrain relief from different angles.
/// Arrow keys rotate the light without changing the underlying elevation data.
#[derive(Resource)]
struct Sun {
    azimuth: f32,
    elevation: f32,
    intensity: f32,
}

impl Default for Sun {
    fn default() -> Self {
        Self { azimuth: -1.03, elevation: 0.657, intensity: 1.0 }
    }
}

impl Sun {
    /// Unit vector pointing from the terrain towards the sun.
    fn direction(&self) -> Vec3 {
        let (se, ce) = self.elevation.sin_cos();
        let (sa, ca) = self.azimuth.sin_cos();
        Vec3::new(ce * sa, se, -ce * ca)
    }

    fn color(&self) -> Vec3 {
        let warm = 1.0 - (self.elevation / 0.35).clamp(0.0, 1.0);
        Vec3::new(1.0, 1.0 - 0.18 * warm, 1.0 - 0.40 * warm)
    }
}

/// Arrow keys adjust illumination direction: left/right = azimuth, up/down = elevation.
fn update_sun(
    keys: Res<ButtonInput<KeyCode>>,
    time: Res<Time>,
    mut sun: ResMut<Sun>,
    mut lights: Query<(&mut Transform, &mut DirectionalLight)>,
) {
    let dt = time.delta_secs();
    if keys.pressed(KeyCode::ArrowLeft) { sun.azimuth -= dt * 0.6; }
    if keys.pressed(KeyCode::ArrowRight) { sun.azimuth += dt * 0.6; }
    if keys.pressed(KeyCode::ArrowUp) { sun.elevation = (sun.elevation + dt * 0.4).min(1.5); }
    if keys.pressed(KeyCode::ArrowDown) { sun.elevation = (sun.elevation - dt * 0.4).max(0.08); }

    if !sun.is_changed() {
        return;
    }

    let direction = sun.direction();
    let color = sun.color();
    for (mut transform, mut light) in lights.iter_mut() {
        *transform = Transform::from_translation(direction).looking_at(Vec3::ZERO, Vec3::Y);
        light.illuminance = 10_000.0 * sun.intensity;
        light.color = Color::srgb(color.x, color.y, color.z);
    }
}

// ------------------------------------------------------------------ pyramid / keys

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct Key {
    l: u8,
    x: u32,
    y: u32,
}

/// Raster size of every level (0 = full res, then the overviews).
struct Pyramid {
    dims: Vec<(u32, u32)>,
    sx: Vec<f32>, // metres per pixel at each level
    sy: Vec<f32>,
}

impl Pyramid {
    fn new(dims: Vec<(u32, u32)>) -> Self {
        let (w0, h0) = dims[0];
        let (px, py) = (geo().px as f32, geo().py as f32);
        let sx = dims.iter().map(|d| w0 as f32 / d.0 as f32 * px).collect();
        let sy = dims.iter().map(|d| h0 as f32 / d.1 as f32 * py).collect();
        Self { dims, sx, sy }
    }
    fn top(&self) -> usize {
        self.dims.len() - 1
    }
    fn cols(&self, l: usize) -> u32 {
        (self.dims[l].0 + CELLS as u32 - 1) / CELLS as u32
    }
    fn rows(&self, l: usize) -> u32 {
        (self.dims[l].1 + CELLS as u32 - 1) / CELLS as u32
    }
    /// World position of the chunk's first vertex (pixel centre).
    fn origin(&self, k: Key) -> (f32, f32) {
        let l = k.l as usize;
        (
            dx0() + ((k.x as usize * CELLS) as f32 + 0.5) * self.sx[l],
            dz0() + ((k.y as usize * CELLS) as f32 + 0.5) * self.sy[l],
        )
    }
    /// (min_x, max_x, min_z, max_z)
    fn bounds(&self, k: Key) -> (f32, f32, f32, f32) {
        let l = k.l as usize;
        let (ox, oz) = self.origin(k);
        (ox, ox + CELLS as f32 * self.sx[l], oz, oz + CELLS as f32 * self.sy[l])
    }
    fn children(&self, k: Key) -> Vec<Key> {
        let l = k.l as usize - 1;
        let (cols, rows) = (self.cols(l), self.rows(l));
        let mut v = Vec::with_capacity(4);
        for dy in 0..2 {
            for dx in 0..2 {
                let (x, y) = (k.x * 2 + dx, k.y * 2 + dy);
                if x < cols && y < rows {
                    v.push(Key { l: l as u8, x, y });
                }
            }
        }
        v
    }
}

// ------------------------------------------------------------------ TIFF reading

struct Level {
    dec: Decoder<BufReader<File>>,
    w: u32,
    h: u32,
    tw: u32,
    th: u32,
    across: u32,
}

impl Level {
    fn open(path: &PathBuf, level: usize) -> TResult<Level> {
        let f = File::open(path)?;
        let mut dec = Decoder::new(BufReader::with_capacity(1 << 16, f))?
            .with_limits(Limits::unlimited());
        dec.seek_to_image(level)?;
        let (w, h) = dec.dimensions()?;
        let (tw, th) = dec.chunk_dimensions();
        let across = (w + tw - 1) / tw;
        Ok(Level { dec, w, h, tw, th, across })
    }
}

fn probe(path: &PathBuf) -> TResult<Pyramid> {
    let mut dims = Vec::new();
    for l in 0..32 {
        match Level::open(path, l) {
            Ok(lv) => dims.push((lv.w, lv.h)),
            Err(e) if l == 0 => return Err(e),
            Err(_) => break,
        }
    }

    // georeferencing straight from the file (replaces the values that used to be written into the code)
    let (e0, n0, px, py) = read_geotags(path, 0)?;
    let (w0, h0) = dims[0];
    let _ = GEO.set(Geo {
        origin_e: e0,
        origin_n: n0,
        center_e: e0 + w0 as f64 * px * 0.5,
        center_n: n0 - h0 as f64 * py * 0.5,
        px,
        py,
    });
    info!("georeferencing: top-left E {e0:.2} N {n0:.2}, pixel {px} x {py} m");

    Ok(Pyramid::new(dims))
}

struct TileBuf {
    data: Vec<f32>,
    stride: usize,
}

/// One per worker thread: lazily-opened decoder per level + small tile cache.
struct Reader {
    path: PathBuf,
    levels: Vec<Option<Level>>,
    cache: HashMap<(usize, u32), Arc<TileBuf>>,
}

impl Reader {
    fn new(path: PathBuf, n_levels: usize) -> Self {
        Self { path, levels: (0..n_levels).map(|_| None).collect(), cache: HashMap::new() }
    }

    fn level(&mut self, l: usize) -> TResult<&mut Level> {
        if self.levels[l].is_none() {
            self.levels[l] = Some(Level::open(&self.path, l)?);
        }
        Ok(self.levels[l].as_mut().unwrap())
    }

    fn tile(&mut self, l: usize, idx: u32) -> TResult<Arc<TileBuf>> {
        if let Some(t) = self.cache.get(&(l, idx)) {
            return Ok(t.clone());
        }
        let buf = {
            let lv = self.level(l)?;
            let (cw, ch) = lv.dec.chunk_data_dimensions(idx);
            // Elevation GeoTIFFs commonly store samples as signed/unsigned
            // integers as well as floating point. Normalize supported scalar
            // sample types to f32 for the terrain pipeline.
            let data: Vec<f32> = match lv.dec.read_chunk(idx)? {
                DecodingResult::U8(v) => v.into_iter().map(|x| x as f32).collect(),
                DecodingResult::U16(v) => v.into_iter().map(|x| x as f32).collect(),
                DecodingResult::U32(v) => v.into_iter().map(|x| x as f32).collect(),
                DecodingResult::U64(v) => v.into_iter().map(|x| x as f32).collect(),
                DecodingResult::I8(v) => v.into_iter().map(|x| x as f32).collect(),
                DecodingResult::I16(v) => v.into_iter().map(|x| x as f32).collect(),
                DecodingResult::I32(v) => v.into_iter().map(|x| x as f32).collect(),
                DecodingResult::I64(v) => v.into_iter().map(|x| x as f32).collect(),
                DecodingResult::F32(v) => v,
                DecodingResult::F64(v) => v.into_iter().map(|x| x as f32).collect(),
                other => return Err(format!("unsupported TIFF sample type: {other:?}").into()),
            };
            // Decoder may return the cropped chunk or the full padded tile.
            let stride = if data.len() == (cw * ch) as usize { cw as usize } else { lv.tw as usize };
            Arc::new(TileBuf { data, stride })
        };
        if self.cache.len() > 64 {
            self.cache.clear();
        }
        self.cache.insert((l, idx), buf.clone());
        Ok(buf)
    }

    /// n x n heights starting at pixel (x0,y0) of level `l`. NoData / out-of-bounds = NaN.
    fn window(&mut self, l: usize, x0: i64, y0: i64, n: usize) -> TResult<Vec<f32>> {
        let (w, h, tw, th, across) = {
            let lv = self.level(l)?;
            (lv.w as i64, lv.h as i64, lv.tw as i64, lv.th as i64, lv.across as i64)
        };
        let mut out = vec![f32::NAN; n * n];
        let (x1, y1) = ((x0 + n as i64).min(w), (y0 + n as i64).min(h));
        if x0 >= w || y0 >= h || x0 + n as i64 <= 0 || y0 + n as i64 <= 0 {
            return Ok(out);
        }
        for ty in (y0 / th)..=((y1 - 1) / th) {
            for tx in (x0 / tw)..=((x1 - 1) / tw) {
                let tile = self.tile(l, (ty * across + tx) as u32)?;
                let (tx0, ty0) = (tx * tw, ty * th);
                let (sx0, sx1) = (x0.max(tx0), x1.min(tx0 + tw));
                let (sy0, sy1) = (y0.max(ty0), y1.min(ty0 + th));
                for y in sy0..sy1 {
                    let src = ((y - ty0) * tile.stride as i64 + (sx0 - tx0)) as usize;
                    let dst = ((y - y0) * n as i64 + (sx0 - x0)) as usize;
                    let len = (sx1 - sx0) as usize;
                    let Some(row) = tile.data.get(src..src + len) else { continue };
                    for (k, &v) in row.iter().enumerate() {
                        // Keep source elevations unchanged; discard common NoData sentinels.
                        out[dst + k] = if !v.is_finite() || v <= -9990.0 {
                            f32::NAN
                        } else {
                            v
                        };
                    }
                }
            }
        }
        Ok(out)
    }
}

// ------------------------------------------------------------------ mesh building (worker side)

struct ChunkData {
    mesh: Mesh,
    heights: Vec<f32>, // VERTS*VERTS, already * VERT_EXAG, NaN = nodata
    min_y: f32,
    max_y: f32,
}

fn slope(m: Option<f32>, v: f32, p: Option<f32>, s: f32) -> f32 {
    match (m, p) {
        (Some(a), Some(b)) => (b - a) / (2.0 * s),
        (None, Some(b)) => (b - v) / s,
        (Some(a), None) => (v - a) / s,
        _ => 0.0,
    }
}

fn build_chunk(py: &Pyramid, key: Key, h: &[f32]) -> Option<ChunkData> {
    // The worker supplies a one-pixel halo around the 129x129 mesh vertices.
    // Sampling that halo gives adjacent chunks the same central-difference normals
    // along their shared edges instead of producing a lighting seam.
    let n = VERTS;
    let sample_n = VERTS + 2;
    let core_has_data = (0..n).any(|r| {
        (0..n).any(|c| h[(r + 1) * sample_n + (c + 1)].is_finite())
    });
    if !core_has_data {
        return None;
    }

    let l = key.l as usize;
    let (sx, sy) = (py.sx[l], py.sy[l]);
    let (hmin, hmax) = height_range();

    let at = |r: isize, c: isize| -> Option<f32> {
        // Core coordinates are 0..128; the halo extends the sample range to -1..129.
        if r < -1 || c < -1 || r > n as isize || c > n as isize {
            return None;
        }
        let v = h[(r + 1) as usize * sample_n + (c + 1) as usize];
        if v.is_finite() { Some(v) } else { None }
    };

    let mut pos: Vec<[f32; 3]> = Vec::with_capacity(n * n + 4 * n);
    let mut nor: Vec<[f32; 3]> = Vec::with_capacity(n * n + 4 * n);
    let mut col: Vec<[f32; 4]> = Vec::with_capacity(n * n + 4 * n);
    let mut valid = vec![false; n * n];
    let (mut lo, mut hi) = (f32::MAX, f32::MIN);

    for r in 0..n {
        for c in 0..n {
            let i = r * n + c;
            let v = h[(r + 1) * sample_n + (c + 1)];
            let (x, z) = (c as f32 * sx, r as f32 * sy);
            if v.is_nan() {
                pos.push([x, 0.0, z]);
                nor.push([0.0, 1.0, 0.0]);
                col.push([0.0, 0.0, 0.0, 1.0]);
                continue;
            }
            valid[i] = true;
            let y = v * VERT_EXAG;
            lo = lo.min(y);
            hi = hi.max(y);
            let (ri, ci) = (r as isize, c as isize);
            let dx = slope(at(ri, ci - 1), v, at(ri, ci + 1), sx) * VERT_EXAG;
            let dz = slope(at(ri - 1, ci), v, at(ri + 1, ci), sy) * VERT_EXAG;
            let nrm = Vec3::new(-dx, 1.0, -dz).normalize();
            pos.push([x, y, z]);
            nor.push(nrm.to_array());
            let range = (hmax - hmin).max(f32::EPSILON);
            let g = ((v - hmin) / range).clamp(0.0, 1.0);
            col.push([g, g, g, 1.0]);
        }
    }

    let mut idx: Vec<u32> = Vec::with_capacity(CELLS * CELLS * 6);
    for r in 0..CELLS {
        for c in 0..CELLS {
            let (a, b, cc) = (r * n + c, r * n + c + 1, (r + 1) * n + c);
            let d = cc + 1;
            if valid[a] && valid[cc] && valid[b] {
                idx.extend_from_slice(&[a as u32, cc as u32, b as u32]);
            }
            if valid[b] && valid[cc] && valid[d] {
                idx.extend_from_slice(&[b as u32, cc as u32, d as u32]);
            }
        }
    }
    if idx.is_empty() {
        return None;
    }

    // Both worlds kept so Bevy computes the AABB for frustum culling and frees GPU memory on despawn.
    let mut mesh = Mesh::new(PrimitiveTopology::TriangleList, RenderAssetUsages::default());
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, pos);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, nor);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, col);
    mesh.insert_indices(Indices::U32(idx));

    Some(ChunkData {
        mesh,
        heights: (0..n)
            .flat_map(|r| (0..n).map(move |c| h[(r + 1) * sample_n + (c + 1)] * VERT_EXAG))
            .collect(),
        min_y: lo,
        max_y: hi,
    })
}

// ------------------------------------------------------------------ worker threads

#[derive(Default)]
struct Queue {
    wanted: Vec<Key>, // priority-ordered, rewritten by the main thread every frame
    inflight: HashSet<Key>,
}

struct Built {
    key: Key,
    result: Result<Option<ChunkData>, String>,
}

fn worker(path: PathBuf, py: Arc<Pyramid>, queue: Arc<Mutex<Queue>>, tx: mpsc::Sender<Built>) {
    let mut reader = Reader::new(path, py.dims.len());
    loop {
        let job = {
            let mut q = queue.lock().unwrap();
            let found = q.wanted.iter().find(|k| !q.inflight.contains(k)).copied();
            if let Some(k) = found {
                q.inflight.insert(k);
            }
            found
        };

        let Some(key) = job else {
            thread::sleep(Duration::from_millis(5));
            continue;
        };

        let result = (|| -> TResult<Option<ChunkData>> {
            let l = key.l as usize;
            let (x0, y0) = ((key.x as usize * CELLS) as i64, (key.y as usize * CELLS) as i64);
            // Include one neighbouring source pixel on every side for consistent
            // normals at chunk boundaries. Out-of-raster halo samples become NoData.
            let h = reader.window(l, x0 - 1, y0 - 1, VERTS + 2)?;
            Ok(build_chunk(&py, key, &h))
        })()
        .map_err(|e| e.to_string());

        if tx.send(Built { key, result }).is_err() {
            return;
        }
    }
}

// ------------------------------------------------------------------ main-thread state

enum Slot {
    Empty,  // chunk was read successfully but contains no valid elevation data
    Failed, // chunk could not be read; retain the coarser parent as an LOD fallback
    Ready { entity: Entity, heights: Vec<f32>, min_y: f32, max_y: f32, last_used: u64 },
}

#[derive(Resource)]
struct Terrain {
    py: Arc<Pyramid>,
    roots: Vec<Key>,
    slots: HashMap<Key, Slot>,
    visible: HashSet<Key>,
    queue: Arc<Mutex<Queue>>,
    rx: Mutex<mpsc::Receiver<Built>>,
    material: Handle<StandardMaterial>,
    frame: u64,
}

struct SelectCtx<'a> {
    cam: Vec3,
    frustum: &'a Frustum,
}

impl Terrain {
    fn select(&self, key: Key, ctx: &SelectCtx, draw: &mut Vec<Key>, keep: &mut Vec<Key>, want: &mut Vec<(f32, Key)>) {
        let slot = self.slots.get(&key);
        if let Some(Slot::Empty) = slot {
            return;
        }
        let (min_x, max_x, min_z, max_z) = self.py.bounds(key);
        let (min_y, max_y) = match slot {
            Some(Slot::Ready { min_y, max_y, .. }) => (*min_y, *max_y),
            _ => {
                // until the chunk's real min/max are known, use the whole DEM's range (using the source elevation range)
                let (a, b) = height_range();
                (a, b)
            }
        };

        // frustum cull (bounding sphere, slightly padded because Frustum is one frame old)
        let (ex, ey, ez) = (max_x - min_x, max_y - min_y, max_z - min_z);
        let sphere = Sphere {
            center: Vec3A::new((min_x + max_x) * 0.5, (min_y + max_y) * 0.5, (min_z + max_z) * 0.5),
            radius: 0.5 * (ex * ex + ey * ey + ez * ez).sqrt() * 1.05,
        };
        if !ctx.frustum.intersects_sphere(&sphere, false) {
            return;
        }

        // distance camera -> chunk box
        let c = ctx.cam;
        let d = Vec3::new(
            c.x.clamp(min_x, max_x) - c.x,
            c.y.clamp(min_y, max_y) - c.y,
            c.z.clamp(min_z, max_z) - c.z,
        );
        let dist = d.length();

        if key.l > 0 && dist < ex * SPLIT_FACTOR {
            let kids = self.py.children(key);

            // A child is ready for an LOD hand-off only after a successful read:
            // Ready means it has geometry; Empty means it was validly read and
            // contains only NoData. Failed must not count as complete, otherwise
            // switching away from the parent can expose a hole in the terrain.
            let children_complete = kids.iter().all(|k| {
                matches!(self.slots.get(k), Some(Slot::Ready { .. } | Slot::Empty))
            });

            if children_complete {
                keep.push(key);
                for k in kids {
                    self.select(k, ctx, draw, keep, want);
                }
                return;
            }

            // Children not ready: request missing chunks and keep showing this level.
            // Failed chunks are not immediately re-queued every frame.
            for k in kids {
                if !self.slots.contains_key(&k) {
                    want.push((dist, k));
                }
            }
        }
        match slot {
            Some(Slot::Ready { .. }) => draw.push(key),
            None => want.push((dist, key)),
            _ => {}
        }
    }

    /// Source elevation under a world XZ, from the finest loaded chunk.
    fn ground_height(&self, wx: f32, wz: f32) -> Option<f32> {
        for l in 0..self.py.dims.len() {
            let px = (wx - dx0()) / self.py.sx[l] - 0.5;
            let pz = (wz - dz0()) / self.py.sy[l] - 0.5;
            if px < 0.0 || pz < 0.0 {
                continue;
            }
            let (cx, cy) = ((px / CELLS as f32) as u32, (pz / CELLS as f32) as u32);
            if let Some(Slot::Ready { heights, .. }) = self.slots.get(&Key { l: l as u8, x: cx, y: cy }) {
                let c = ((px - (cx as usize * CELLS) as f32).round() as usize).min(CELLS);
                let r = ((pz - (cy as usize * CELLS) as f32).round() as usize).min(CELLS);
                let v = heights[r * VERTS + c];
                if !v.is_nan() {
                    return Some(v);
                }
            }
        }
        None
    }
}

// ------------------------------------------------------------------ camera

#[derive(Resource)]
struct OrbitCamera {
    yaw: f32,
    pitch: f32,
    radius: f32,
    target: Vec3,
}

impl Default for OrbitCamera {
    fn default() -> Self {
        Self { yaw: 0.0, pitch: 0.9, radius: 200_000.0, target: Vec3::ZERO }
    }
}

/// Start view from the command line: --e <easting m> --n <northing m> --range <m>
/// (easting / northing in the DEM's own projected coordinates). Needs the georeferencing, so it runs after `probe`.
fn apply_start_view(orbit: &mut OrbitCamera) {
    let args: Vec<String> = std::env::args().collect();
    let get = |name: &str| -> Option<f64> {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .and_then(|v| v.parse::<f64>().ok())
    };
    if let (Some(e), Some(n)) = (get("--e"), get("--n")) {
        orbit.target = Vec3::new((e - center_e()) as f32, 0.0, -((n - center_n()) as f32));
        orbit.radius = get("--range").unwrap_or(5000.0).clamp(30.0, 450_000.0) as f32;
    }
}

// ------------------------------------------------------------------ app

fn main() {
    App::new()
        .add_plugins(DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "GeoDEM TIFF Viewer".into(),
                resolution: (1400.0, 900.0).into(),
                ..default()
            }),
            ..default()
        }))
        .insert_resource(ClearColor(Color::srgb(0.04, 0.05, 0.07)))
        .insert_resource(AmbientLight { color: Color::WHITE, brightness: 450.0 })
        .insert_resource(OrbitCamera::default())
        .insert_resource(Sun::default())
        .add_systems(Startup, setup)
        .add_systems(Update, (orbit_camera, update_sun, receive_chunks, select_chunks).chain())
        .run();
}

fn setup(
    mut commands: Commands,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut orbit: ResMut<OrbitCamera>,
) {
    let path = PathBuf::from(
        std::env::args().nth(1).unwrap_or_else(|| "Merged_test_CB_002.tif".to_string()),
    );
    let py = Arc::new(probe(&path).expect("could not open / read the GeoTIFF"));
    for (l, d) in py.dims.iter().enumerate() {
        info!("level {l}: {} x {}  ({:.1} x {:.1} m/px)", d.0, d.1, py.sx[l], py.sy[l]);
    }

    // Measure the source elevation range from an overview in bounded 128x128 windows.
    let mut range_level = py.top();
    for (i, (w, h)) in py.dims.iter().enumerate().rev() {
        if (*w).max(*h) <= 4096 {
            range_level = i;
        } else {
            break;
        }
    }
    let (rw, rh) = py.dims[range_level];
    let mut range_reader = Reader::new(path.clone(), py.dims.len());
    let (mut lo, mut hi) = (f32::MAX, f32::MIN);
    'range_scan: for y in (0..rh).step_by(CELLS) {
        for x in (0..rw).step_by(CELLS) {
            let sample = match range_reader.window(range_level, x as i64, y as i64, VERTS) {
                Ok(sample) => sample,
                Err(e) => {
                    warn!("could not read overview while measuring elevation range: {e}");
                    break 'range_scan;
                }
            };
            for value in sample {
                if value.is_finite() {
                    lo = lo.min(value);
                    hi = hi.max(value);
                }
            }
        }
    }
    if lo < hi {
        let _ = HEIGHT_RANGE.set((lo, hi));
        info!("source elevation range: {lo:.3} .. {hi:.3}");
    } else {
        warn!("could not determine a varying elevation range; using default grayscale range");
    }

    apply_start_view(&mut orbit);

    let queue = Arc::new(Mutex::new(Queue::default()));
    let (tx, rx) = mpsc::channel();
    let n_workers = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .saturating_sub(2)
        .clamp(2, 6);
    for _ in 0..n_workers {
        let (p, y, q, t) = (path.clone(), py.clone(), queue.clone(), tx.clone());
        thread::spawn(move || worker(p, y, q, t));
    }

    let top = py.top();
    let mut roots = Vec::new();
    for y in 0..py.rows(top) {
        for x in 0..py.cols(top) {
            roots.push(Key { l: top as u8, x, y });
        }
    }

    let material = materials.add(StandardMaterial {
        base_color: Color::WHITE,
        perceptual_roughness: 1.0,
        metallic: 0.0,
        reflectance: 0.0,
        double_sided: true,
        cull_mode: None,
        ..default()
    });

    commands.insert_resource(Terrain {
        py,
        roots,
        slots: HashMap::new(),
        visible: HashSet::new(),
        queue,
        rx: Mutex::new(rx),
        material,
        frame: 0,
    });

    let sun = Sun::default();
    let sun_direction = sun.direction();
    let sun_color = sun.color();
    commands.spawn((
        DirectionalLight {
            illuminance: 10_000.0 * sun.intensity,
            color: Color::srgb(sun_color.x, sun_color.y, sun_color.z),
            shadows_enabled: false,
            ..default()
        },
        Transform::from_translation(sun_direction).looking_at(Vec3::ZERO, Vec3::Y),
    ));

    commands.spawn((
        Camera3d::default(),
        Projection::Perspective(PerspectiveProjection { near: 1.0, far: 2_000_000.0, ..default() }),
        Transform::default(),
    ));
}

fn orbit_camera(
    time: Res<Time>,
    mouse: Res<ButtonInput<MouseButton>>,
    keys: Res<ButtonInput<KeyCode>>,
    mut motion: EventReader<MouseMotion>,
    mut scroll: EventReader<MouseWheel>,
    mut orbit: ResMut<OrbitCamera>,
    terrain: Res<Terrain>,
    mut cams: Query<&mut Transform, With<Camera3d>>,
) {
    let Ok(mut cam) = cams.get_single_mut() else { return };
    let dt = time.delta_secs();

    let forward = Vec3::new(-orbit.yaw.sin(), 0.0, -orbit.yaw.cos());
    let right = Vec3::new(-forward.z, 0.0, forward.x);
    let pan_scale = orbit.radius * 0.0015;

    for e in motion.read() {
        if mouse.pressed(MouseButton::Right) {
            orbit.yaw -= e.delta.x * 0.005;
            orbit.pitch = (orbit.pitch + e.delta.y * 0.005).clamp(0.05, 1.50);
        }
        if mouse.pressed(MouseButton::Middle) {
            orbit.target += (forward * e.delta.y - right * e.delta.x) * pan_scale;
        }
    }

    for e in scroll.read() {
        let amount = match e.unit {
            MouseScrollUnit::Line => e.y,
            MouseScrollUnit::Pixel => e.y * 0.02,
        };
        orbit.radius = (orbit.radius * 0.88f32.powf(amount)).clamp(30.0, 450_000.0);
    }

    let speed = orbit.radius * 0.6 * dt * if keys.pressed(KeyCode::ShiftLeft) { 3.0 } else { 1.0 };
    if keys.pressed(KeyCode::KeyW) { orbit.target += forward * speed; }
    if keys.pressed(KeyCode::KeyS) { orbit.target -= forward * speed; }
    if keys.pressed(KeyCode::KeyD) { orbit.target += right * speed; }
    if keys.pressed(KeyCode::KeyA) { orbit.target -= right * speed; }

    // Keep the viewing target aligned with the rendered elevation surface.
    if let Some(g) = terrain.ground_height(orbit.target.x, orbit.target.z) {
        let k = 1.0 - (-6.0 * dt).exp();
        orbit.target.y += (g - orbit.target.y) * k;
    }

    let mut pos = orbit.target
        + Vec3::new(
            orbit.yaw.sin() * orbit.pitch.cos(),
            orbit.pitch.sin(),
            orbit.yaw.cos() * orbit.pitch.cos(),
        ) * orbit.radius;
    if let Some(g) = terrain.ground_height(pos.x, pos.z) {
        pos.y = pos.y.max(g + 5.0); // don't dive under the terrain
    }
    cam.translation = pos;
    cam.look_at(orbit.target, Vec3::Y);
}

fn receive_chunks(mut commands: Commands, mut terrain: ResMut<Terrain>, mut meshes: ResMut<Assets<Mesh>>) {
    let t = &mut *terrain;
    let mut got = Vec::new();
    {
        let rx = t.rx.lock().unwrap();
        while got.len() < 8 {
            match rx.try_recv() {
                Ok(b) => got.push(b),
                Err(_) => break,
            }
        }
    }
    for b in got {
        t.queue.lock().unwrap().inflight.remove(&b.key);
        match b.result {
            Err(e) => {
                warn!("chunk {:?} failed: {e}", b.key);
                t.slots.insert(b.key, Slot::Failed);
            }
            Ok(None) => {
                t.slots.insert(b.key, Slot::Empty);
            }
            Ok(Some(cd)) => {
                let (ox, oz) = t.py.origin(b.key);
                let entity = commands
                    .spawn((
                        Mesh3d(meshes.add(cd.mesh)),
                        MeshMaterial3d(t.material.clone()),
                        Transform::from_xyz(ox, 0.0, oz),
                        Visibility::Hidden,
                    ))
                    .id();
                t.slots.insert(
                    b.key,
                    Slot::Ready { entity, heights: cd.heights, min_y: cd.min_y, max_y: cd.max_y, last_used: t.frame },
                );
            }
        }
    }
}

fn select_chunks(
    mut commands: Commands,
    mut terrain: ResMut<Terrain>,
    cams: Query<(&Transform, &Frustum), With<Camera3d>>,
    mut vis: Query<&mut Visibility>,
) {
    let Ok((tf, frustum)) = cams.get_single() else { return };
    let t = &mut *terrain;
    t.frame += 1;
    let frame = t.frame;

    let ctx = SelectCtx { cam: tf.translation, frustum };
    let (mut draw, mut keep, mut want) = (Vec::new(), Vec::new(), Vec::new());
    for &root in &t.roots {
        t.select(root, &ctx, &mut draw, &mut keep, &mut want);
    }

    // visibility diff
    let new: HashSet<Key> = draw.iter().copied().collect();
    for k in t.visible.iter() {
        if !new.contains(k) {
            if let Some(Slot::Ready { entity, .. }) = t.slots.get(k) {
                if let Ok(mut v) = vis.get_mut(*entity) {
                    v.set_if_neq(Visibility::Hidden);
                }
            }
        }
    }
    for k in draw.iter().chain(keep.iter()) {
        if let Some(Slot::Ready { entity, last_used, .. }) = t.slots.get_mut(k) {
            *last_used = frame;
            if new.contains(k) {
                if let Ok(mut v) = vis.get_mut(*entity) {
                    v.set_if_neq(Visibility::Visible);
                }
            }
        }
    }
    t.visible = new;

    // load requests: nearest first
    want.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    t.queue.lock().unwrap().wanted = want.into_iter().take(96).map(|w| w.1).collect();

    // LRU eviction
    if frame % 60 == 0 {
        let ready = t.slots.values().filter(|s| matches!(s, Slot::Ready { .. })).count();
        if ready > MAX_CHUNKS {
            let mut cands: Vec<(u64, Key)> = t
                .slots
                .iter()
                .filter_map(|(k, s)| match s {
                    Slot::Ready { last_used, .. } if k.l < PIN_LEVEL && *last_used + 120 < frame => {
                        Some((*last_used, *k))
                    }
                    _ => None,
                })
                .collect();
            cands.sort_by_key(|c| c.0);
            for (_, k) in cands.into_iter().take(ready - MAX_CHUNKS + 100) {
                if let Some(Slot::Ready { entity, .. }) = t.slots.remove(&k) {
                    commands.entity(entity).despawn();
                }
            }
        }
    }
}

