//! Map packages as made by the desktop R6 Map Viewer: a small `map.json` and part files
//! (`scene_00.r6p`, `geo_NN.r6p`, `tex_NN.r6p`). A part file is "R6P1", then entries:
//! u32 kind, u64 id, u32 unpacked size, u32 stored size, the bytes (raw deflate when stored < unpacked).
//! Same layout as the desktop `package.rs`; here read from bytes the browser hands over.
use serde::{Deserialize, Serialize};

pub const E_SCENE: u32 = 1;
pub const E_MESH: u32 = 2;
pub const E_TEX: u32 = 3;
pub const E_XFORM: u32 = 4;
/// bytes per vertex in a converted mesh (desktop convert.rs VERTEX_BYTES)
pub const VERTEX_BYTES: usize = 28;

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct PartInfo { pub file: String, pub bytes: u64, pub entries: u32 }

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct Manifest {
    pub format: u32,
    pub key: String,
    #[serde(default)]
    pub version: String,
    pub name: String,
    pub created: String,
    pub tex_max: u32,
    pub objects: u32,
    pub groups: u32,
    pub meshes: u32,
    pub materials: u32,
    pub textures: u32,
    pub triangles: u64,
    pub spawn: [f32; 3],
    pub spawn_yaw: f32,
    pub bounds: [[f32; 3]; 2],
    pub parts: Vec<PartInfo>,
    pub total_bytes: u64,
}

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct MatInfo {
    pub uid: String,
    #[serde(default)]
    pub name: String,
    pub slots: Vec<(u32, u32)>,
    pub base: [f32; 3],
    pub opacity: f32,
    pub tint: Option<[f32; 3]>,
    pub colors: Vec<[f32; 3]>,
    pub glass: bool,
    pub cutout: bool,
    pub soft: bool,
    pub two_layer: bool,
}

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct Group {
    pub mesh: u32,
    pub mats: Vec<u32>,
    pub tints: Vec<Option<[f32; 3]>>,
    pub first: u32,
    pub count: u32,
}

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct TexInfo { pub id: u32, pub uid: String, pub pf: u32, pub w: u32, pub h: u32, pub mips: u32, pub srgb: bool }

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct Scene {
    pub materials: Vec<MatInfo>,
    pub textures: Vec<TexInfo>,
    pub mesh_uids: Vec<String>,
    pub groups: Vec<Group>,
}

/// calls `f(kind, id, unpacked bytes)` for every entry of one part file, one at a time
pub fn for_each_entry(b: &[u8], mut f: impl FnMut(u32, u64, Vec<u8>)) -> Result<(), String> {
    if b.len() < 4 || &b[..4] != b"R6P1" { return Err("not a map part file (R6P1 header missing)".into()); }
    let mut p = 4;
    while p + 20 <= b.len() {
        let kind = u32::from_le_bytes(b[p..p + 4].try_into().unwrap());
        let id = u64::from_le_bytes(b[p + 4..p + 12].try_into().unwrap());
        let raw = u32::from_le_bytes(b[p + 12..p + 16].try_into().unwrap()) as usize;
        let st = u32::from_le_bytes(b[p + 16..p + 20].try_into().unwrap()) as usize;
        p += 20;
        if p + st > b.len() { return Err("part file cut short".into()); }
        let s = &b[p..p + st];
        p += st;
        let data = if st < raw {
            miniz_oxide::inflate::decompress_to_vec_with_limit(s, raw).map_err(|e| format!("inflate: {e:?}"))?
        } else { s.to_vec() };
        f(kind, id, data);
    }
    Ok(())
}

pub fn pf_sizes(pf: u32) -> (usize, usize) {
    match pf {
        0 => (0, 4),
        2 | 3 | 14 => (8, 0),
        7 => (0, 1),
        _ => (16, 0),
    }
}

pub fn mip_bytes(w: u32, h: u32, pf: u32) -> usize {
    let (bb, bp) = pf_sizes(pf);
    if bb > 0 { (((w.max(1) + 3) / 4) as usize) * (((h.max(1) + 3) / 4) as usize) * bb } else { (w.max(1) as usize) * (h.max(1) as usize) * bp }
}
