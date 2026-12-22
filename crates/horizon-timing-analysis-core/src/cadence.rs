//! Hook cadence, thread, domain, and default workload assumptions.

use crate::budgets::Domain;
use serde::{Deserialize, Serialize};

macro_rules! cadence_enum {
    ($($v:ident => $s:expr, $typ:expr, $heavy:expr, $basis:expr;)*) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
        #[serde(rename_all = "snake_case")]
        pub enum Cadence { $($v,)* }
        impl Cadence {
            pub const fn as_str(self) -> &'static str { match self { $(Self::$v => $s,)* } }
            pub const fn default_workload(self) -> WorkloadAssumption {
                match self { $(Self::$v => WorkloadAssumption { typical: $typ, heavy: $heavy, basis: $basis },)* }
            }
        }
    };
}

cadence_enum! {
    Startup => "startup", 0, 0, "lifecycle or rare event hook (not summed)";
    Reload => "reload", 0, 0, "lifecycle or rare event hook (not summed)";
    WorldOpen => "world_open", 0, 0, "lifecycle or rare event hook (not summed)";
    PerEvent => "per_event", 0, 0, "lifecycle or rare event hook (not summed)";
    PerTick => "per_tick", 1, 1, "once per server or client tick";
    PerFrame => "per_frame", 1, 1, "once per rendered client frame (60 Hz)";
    PerEntityTick => "per_entity_tick", 128, 2_048, "loaded ticking entities (steady/dense)";
    PerBlockEntityTick => "per_block_entity_tick", 200, 2_000, "ticking block entities (1p/20p)";
    PerRandomTick => "per_random_tick", 300, 2_400, "random block ticks per server tick";
    PerChunkLoad => "per_chunk_load", 2, 16, "chunks loaded/generated per tick";
    PerNeighborUpdate => "per_neighbor_update", 64, 1_024, "neighbor updates during cascades";
    PerBlockQuery => "per_block_query", 256, 4_096, "per-block queries (light/mesh/path)";
    PerPacket => "per_packet", 20, 200, "network packets per tick";
    Worker => "worker", 1, 4, "background worldgen/meshing worker task";
    Unknown => "unknown", 0, 0, "lifecycle or rare event hook (not summed)";
}

impl Cadence {
    pub const fn is_hot(self) -> bool {
        !matches!(
            self,
            Self::Startup | Self::Reload | Self::WorldOpen | Self::PerEvent | Self::Unknown
        )
    }

    pub const fn is_high_fanout(self) -> bool {
        use Cadence as C;
        matches!(
            self,
            C::PerEntityTick
                | C::PerBlockEntityTick
                | C::PerRandomTick
                | C::PerNeighborUpdate
                | C::PerBlockQuery
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HookThread {
    ServerMain,
    ClientRender,
    WorldgenWorker,
    IoWorker,
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkloadAssumption {
    pub typical: u64,
    pub heavy: u64,
    pub basis: &'static str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HookCadenceInfo {
    pub hook: &'static str,
    pub cadence: Cadence,
    pub domain: Domain,
    pub thread: HookThread,
    pub payload_variable: bool,
    pub has_unchanged_lever: bool,
}

macro_rules! hook_table {
    ($($hook:expr => $c:ident / $d:ident / $t:ident $([var: $pv:expr, unch: $u:expr])?;)*) => {
        &[$(HookCadenceInfo {
            hook: $hook, cadence: Cadence::$c, domain: Domain::$d, thread: HookThread::$t,
            payload_variable: false $(|| $pv)?, has_unchanged_lever: false $(|| $u)?,
        }),*]
    };
}

pub const HORIZON_HOOK_CADENCE: HookCadenceInfo = HookCadenceInfo {
    hook: "horizon_hook",
    cadence: Cadence::PerTick,
    domain: Domain::ServerTick,
    thread: HookThread::ServerMain,
    payload_variable: false,
    has_unchanged_lever: false,
};

pub const KNOWN_HOOK_CADENCES: &[HookCadenceInfo] = hook_table! {
    "block_entity_ticks" => WorldOpen / None / ServerMain;
    "add_server_reload_listeners" => Reload / None / ServerMain;
    "add_client_reload_listeners" => Reload / None / ClientRender;
    "add_pack_finders" => Startup / None / ServerMain;
    "bake_model_loader" => Reload / None / ClientRender;
    "block_entity_tick" => PerBlockEntityTick / ServerTick / ServerMain [var: true, unch: true];
    "entity_tick_pre" => PerEntityTick / ServerTick / ServerMain;
    "entity_tick_post" => PerEntityTick / ServerTick / ServerMain;
    "player_tick_pre" => PerTick / ServerTick / ServerMain;
    "player_tick_post" => PerTick / ServerTick / ServerMain;
    "server_tick_pre" => PerTick / ServerTick / ServerMain;
    "server_tick_post" => PerTick / ServerTick / ServerMain;
    "level_tick_pre" => PerTick / ServerTick / ServerMain;
    "level_tick_post" => PerTick / ServerTick / ServerMain;
    "client_tick_pre" => PerTick / ClientFrame / ClientRender;
    "client_tick_post" => PerTick / ClientFrame / ClientRender;
    "random_tick" => PerRandomTick / ServerTick / ServerMain;
    "neighbor_changed" => PerNeighborUpdate / ServerTick / ServerMain;
    "update_shape" => PerNeighborUpdate / ServerTick / ServerMain;
    "chunk_load" => PerChunkLoad / ServerTick / ServerMain;
    "chunk_unload" => PerChunkLoad / ServerTick / ServerMain;
    "add_section_geometry" => Worker / Worldgen / WorldgenWorker [var: true, unch: false];
    "render_frame_pre" => PerFrame / ClientFrame / ClientRender;
    "render_frame_post" => PerFrame / ClientFrame / ClientRender;
    "render_level_stage" => PerFrame / ClientFrame / ClientRender;
    "render_gui_layer_pre" => PerFrame / ClientFrame / ClientRender;
    "render_gui_layer_post" => PerFrame / ClientFrame / ClientRender;
    "render_hud" => PerFrame / ClientFrame / ClientRender;
    "block_entity_update_tag" => PerChunkLoad / ServerTick / ServerMain [var: true, unch: false];
    "biome_colors" => PerBlockQuery / ClientFrame / ClientRender;
    "light_emission" => PerBlockQuery / ServerTick / ServerMain;
    "block_shape" => PerBlockQuery / ServerTick / ServerMain;
    "collision_shape" => PerBlockQuery / ServerTick / ServerMain;
    "adjacent_block_path_type" => PerBlockQuery / ServerTick / ServerMain;
};

pub fn classify_hook(hook_id: &str, doc: Option<&str>, side: Option<&str>) -> HookCadenceInfo {
    let b = hook_id.strip_prefix("hook:").unwrap_or(hook_id);
    if let Some(&found) = KNOWN_HOOK_CADENCES.iter().find(|x| x.hook == b) {
        return found;
    }
    let dl = doc.unwrap_or("").to_ascii_lowercase();
    let cli = side.is_some_and(|s| s.eq_ignore_ascii_case("client"))
        || b.starts_with("client_")
        || b.starts_with("render_");
    let (dom, thr) = if cli {
        (Domain::ClientFrame, HookThread::ClientRender)
    } else {
        (Domain::ServerTick, HookThread::ServerMain)
    };
    let doc_has = |p: &str| p.split('|').any(|k| dl.contains(k));
    let (cadence, domain, thread, pv, unch) = if b.contains("world_open")
        || doc_has("when a world opens|world open")
    {
        (Cadence::WorldOpen, Domain::None, thr, false, false)
    } else if b.contains("reload") || doc_has("once per reload|on resource reload|on data reload") {
        (Cadence::Reload, Domain::None, thr, false, false)
    } else if b.starts_with("register_") || b.contains("startup") || b.contains("pack_finder") {
        (
            Cadence::Startup,
            Domain::None,
            HookThread::ServerMain,
            false,
            false,
        )
    } else if b.starts_with("render_") || doc_has("every frame|each frame") {
        (
            Cadence::PerFrame,
            Domain::ClientFrame,
            HookThread::ClientRender,
            false,
            false,
        )
    } else if b.ends_with("_tick")
        || b.ends_with("_tick_pre")
        || b.ends_with("_tick_post")
        || doc_has("every tick|each tick")
    {
        let c = if b.contains("block_entity") {
            Cadence::PerBlockEntityTick
        } else if b.contains("entity") || b.contains("mob") || b.contains("living") {
            Cadence::PerEntityTick
        } else {
            Cadence::PerTick
        };
        (
            c,
            dom,
            thr,
            b.contains("block_entity"),
            b == "block_entity_tick",
        )
    } else if b.contains("worldgen") || b.contains("carve") || b.contains("biome_source") {
        (
            Cadence::Worker,
            Domain::Worldgen,
            HookThread::WorldgenWorker,
            false,
            false,
        )
    } else if b.contains("packet") || b.contains("network") {
        (Cadence::PerPacket, dom, thr, true, false)
    } else {
        (
            Cadence::Unknown,
            Domain::None,
            HookThread::Unknown,
            false,
            false,
        )
    };
    HookCadenceInfo {
        hook: "",
        cadence,
        domain,
        thread,
        payload_variable: pv,
        has_unchanged_lever: unch,
    }
}
