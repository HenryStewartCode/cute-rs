// SPDX-License-Identifier: MIT OR Apache-2.0

//! What `reference/gen_sched.py` records of CuTe DSL's tile schedulers, asked of cute-rs's.
//!
//! A `grid` line is host arithmetic: the grid [`StaticPersistentTileScheduler::get_grid_shape`]
//! gives and the params' cluster layout. A `tiles` line (one-CTA clusters) or `ctiles` line
//! (clusters of the shape given) is the kernel `gen_sched.py` runs on the GPU, run here in
//! cute-rs's simulator: each CTA walks its work tiles and writes their coordinates.
//!
//! `clc_grid` and `clc_tiles` lines are the same of the cluster launch control scheduler (the
//! grid, and the tile each CTA of it starts on), and `grouped` lines the grouped GEMM's
//! scheduler walking its groups. Their second field names the CuTe DSL copy that answered
//! (`cutlass.utils` or the examples' helpers); cute-rs's answer is the same for both.

use cute_rs::prelude::*;
use cute_rs::utils::{
    ClcDynamicPersistentTileScheduler, ClcDynamicPersistentTileSchedulerOptions,
    ClcDynamicPersistentTileSchedulerParams, PersistentTileSchedulerOptions, PersistentTileSchedulerParams,
    StaticPersistentGroupTileScheduler, StaticPersistentTileScheduler, create_initial_search_state,
};

fn ints(s: &str) -> Vec<usize> {
    let inner = s.strip_prefix('(').and_then(|s| s.strip_suffix(')')).unwrap_or_else(|| panic!("unreadable {s}"));
    inner.split(',').map(|e| e.parse().unwrap_or_else(|e| panic!("unreadable {s}: {e}"))).collect()
}

fn flag(s: &str) -> bool {
    match s {
        "true" => true,
        "false" => false,
        _ => panic!("unreadable flag {s}"),
    }
}

fn params(
    problem: &[usize],
    cluster: [usize; 2],
    swizzle_size: usize,
    raster_along_m: bool,
) -> PersistentTileSchedulerParams {
    PersistentTileSchedulerParams::new(
        (problem[0], problem[1], problem[2]),
        [cluster[0], cluster[1], 1],
        PersistentTileSchedulerOptions { swizzle_size, raster_along_m },
    )
}

/// The tiles each CTA of a schedule in clusters of `cluster` CTAs is given, from cute-rs's
/// simulator.
fn tiles(
    problem: &[usize],
    cluster: [usize; 2],
    swizzle_size: usize,
    raster_along_m: bool,
    max_clusters: usize,
) -> String {
    let p = params(problem, cluster, swizzle_size, raster_along_m);
    let grid = p.get_grid_shape(max_clusters as u32);
    // As `gen_sched.py`'s output tensor: (CTAs, total, 3), row-major.
    let ctas = max_clusters * cluster[0] * cluster[1];
    let total = (problem[0] + cluster[0] * 4) * (problem[1] + cluster[1] * 4) * problem[2];
    let kernel = Kernel::builder("sched_kernel").block_dim([1, 1, 1]).build(move || {
        let out = global_parameter_tensor::<i32>("out", Layout::col_major(ctas * total * 3));
        let (b, g) = (block_idx(), grid_dim());
        let cta = b.x + g.x * (b.y + g.y * b.z);
        let sched = StaticPersistentTileScheduler::create(&p, block_idx(), grid_dim());
        let work = sched.initial_work_tile_info();
        while_carry(
            (work, sched, Int32::from(0)),
            |(work, _, _)| work.is_valid_tile(),
            |(work, mut sched, it)| {
                let base = (cta * total as i32 + it) * 3;
                for (j, c) in work.tile_idx().into_iter().enumerate() {
                    out.store(base + j as i32, c);
                }
                sched.advance_to_next_work();
                (sched.get_current_work(), sched, it + 1)
            },
        );
    });
    let mut args = vec![KernelArg::i32(vec![-1; ctas * total * 3])];
    let cfg = LaunchConfig::new(grid, [1, 1, 1]);
    let cfg = if cluster == [1, 1] { cfg } else { cfg.with_cluster([cluster[0] as u32, cluster[1] as u32, 1]) };
    kernel.simulate(cfg, &mut args).unwrap_or_else(|e| panic!("simulator: {e}"));
    let out = args[0].as_i32();
    let ctas: Vec<String> = (0..ctas)
        .map(|c| {
            let tiles: Vec<String> = (0..total)
                .map(|t| &out[(c * total + t) * 3..(c * total + t) * 3 + 3])
                .filter(|t| t[0] >= 0)
                .map(|t| format!("({},{},{})", t[0], t[1], t[2]))
                .collect();
            format!("({})", tiles.join(","))
        })
        .collect();
    ctas.join(";")
}

fn clc_params(
    problem: &[usize],
    cluster: &[usize],
    swizzle_size: usize,
    raster_along_m: bool,
) -> ClcDynamicPersistentTileSchedulerParams {
    let options = ClcDynamicPersistentTileSchedulerOptions { swizzle_size, raster_along_m, ..Default::default() };
    ClcDynamicPersistentTileSchedulerParams::new(
        (problem[0], problem[1], problem[2]),
        [cluster[0], cluster[1], 1],
        options,
    )
}

/// The tile `initial_work_tile_info` gives each CTA of the CLC scheduler's grid, from cute-rs's
/// simulator, launched without clusters as `gen_sched.py` launches it.
fn clc_tiles(problem: &[usize], cluster: &[usize], swizzle_size: usize, raster_along_m: bool) -> String {
    let p = clc_params(problem, cluster, swizzle_size, raster_along_m);
    let grid = p.get_grid_shape();
    let ctas = grid.iter().map(|&g| g as usize).product::<usize>();
    let kernel = Kernel::builder("clc_kernel").block_dim([1, 1, 1]).build(move || {
        let out = global_parameter_tensor::<i32>("out", Layout::col_major(ctas * 3));
        let (b, g) = (block_idx(), grid_dim());
        let cta = b.x + g.x * (b.y + g.y * b.z);
        let response = make_smem_tensor_aligned::<i32>(Layout::col_major(4), 16);
        let sched = ClcDynamicPersistentTileScheduler::create(&p, block_idx(), grid_dim(), &response.ptr(), true);
        for (j, c) in sched.initial_work_tile_info().tile_idx().into_iter().enumerate() {
            out.store(cta * 3 + j as i32, c);
        }
    });
    let mut args = vec![KernelArg::i32(vec![-1; ctas * 3])];
    kernel.simulate(LaunchConfig::new(grid, [1, 1, 1]), &mut args).unwrap_or_else(|e| panic!("simulator: {e}"));
    let out = args[0].as_i32();
    (0..ctas).map(|c| format!("({},{},{})", out[c * 3], out[c * 3 + 1], out[c * 3 + 2])).collect::<Vec<_>>().join(";")
}

/// A flat tuple of tuples of integers: `((1,2),(3,4))`.
fn int_rows(s: &str) -> Vec<Vec<usize>> {
    let inner = s.strip_prefix('(').and_then(|s| s.strip_suffix(')')).unwrap_or_else(|| panic!("unreadable {s}"));
    inner.split("),(").map(|r| ints(&format!("({})", r.trim_start_matches('(').trim_end_matches(')')))).collect()
}

/// The tiles each CTA of a grouped GEMM's schedule walks, from cute-rs's simulator: one warp
/// per CTA, lane 0 writing `(tile_idx, group, m, n, problem_m, problem_n, problem_k, k_tiles)`.
fn grouped(groups: &[Vec<usize>], cluster: &[usize], tile: &[usize], max_clusters: usize, cached: bool) -> String {
    let ct = [tile[0] * cluster[0], tile[1] * cluster[1], tile[2]];
    let clusters: usize = groups.iter().map(|g| g[0].div_ceil(ct[0]) * g[1].div_ceil(ct[1])).sum();
    let count = groups.len();
    let p = PersistentTileSchedulerParams::new(
        (cluster[0], cluster[1], clusters),
        [cluster[0], cluster[1], 1],
        PersistentTileSchedulerOptions::default(),
    );
    let grid = p.get_grid_shape(max_clusters as u32);
    let ctas = max_clusters * cluster[0] * cluster[1];
    let rows = clusters + 1;
    let kernel = Kernel::builder("grouped_kernel").block_dim([32, 1, 1]).build(move || {
        let shapes = global_parameter_tensor::<i32>("shapes", Layout::new((count, 4), (4, 1)));
        let out = global_parameter_tensor::<i32>("out", Layout::col_major(ctas * rows * 10));
        let (b, g) = (block_idx(), grid_dim());
        let cta = b.x + g.x * (b.y + g.y * b.z);
        let mut sched = StaticPersistentGroupTileScheduler::create(
            &p,
            block_idx(),
            grid_dim(),
            ct,
            create_initial_search_state(),
            count,
            &shapes,
            cached,
        );
        sched.prefetch_problem_shapes();
        let work = sched.initial_work_tile_info();
        while_carry(
            (work, sched, Int32::from(0)),
            |(work, _, _)| work.is_valid_tile(),
            |(work, mut sched, it)| {
                let r = work.group_search_result();
                let [m, n, l] = work.tile_idx();
                let fields = [
                    m,
                    n,
                    l,
                    r.group_idx,
                    r.cta_tile_idx_m,
                    r.cta_tile_idx_n,
                    r.problem_shape_m,
                    r.problem_shape_n,
                    r.problem_shape_k,
                    r.cta_tile_count_k,
                ];
                if_(lane_idx().eq(0), || {
                    let base = (cta * rows as i32 + it) * 10;
                    for (j, f) in fields.into_iter().enumerate() {
                        out.store(base + j as i32, f);
                    }
                });
                sched.advance_to_next_work();
                (sched.get_current_work(), sched, it + 1)
            },
        );
    });
    let flat: Vec<i32> = groups.iter().flat_map(|g| g.iter().map(|&e| e as i32)).collect();
    let mut args = vec![KernelArg::i32(flat), KernelArg::i32(vec![-1; ctas * rows * 10])];
    kernel.simulate(LaunchConfig::new(grid, [32, 1, 1]), &mut args).unwrap_or_else(|e| panic!("simulator: {e}"));
    let out = args[1].as_i32();
    (0..ctas)
        .map(|c| {
            let tiles: Vec<String> = (0..rows)
                .map(|t| &out[(c * rows + t) * 10..(c * rows + t + 1) * 10])
                .filter(|t| t[3] >= 0 || t[0] >= 0)
                .map(|t| {
                    format!(
                        "(({},{},{}),{},{},{},{},{},{},{})",
                        t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], t[8], t[9]
                    )
                })
                .collect();
            format!("({})", tiles.join(","))
        })
        .collect::<Vec<_>>()
        .join(";")
}

/// cute-rs's answer to one recorded line, as `gen_sched.py` writes CuTe DSL's.
pub fn answer(op: &str, a: &[&str]) -> String {
    match op {
        "grid" => {
            let c = ints(a[1]);
            let p = params(&ints(a[0]), [c[0], c[1]], a[2].parse().expect("a swizzle size"), flag(a[3]));
            let [x, y, z] = p.get_grid_shape(a[4].parse().expect("a cluster count"));
            format!("({x},{y},{z});{}", p.problem_layout_ncluster_mnl()).replace(' ', "")
        }
        "tiles" => tiles(
            &ints(a[0]),
            [1, 1],
            a[1].parse().expect("a swizzle size"),
            flag(a[2]),
            a[3].parse().expect("a count"),
        ),
        "ctiles" => {
            let c = ints(a[1]);
            tiles(
                &ints(a[0]),
                [c[0], c[1]],
                a[2].parse().expect("a swizzle size"),
                flag(a[3]),
                a[4].parse().expect("a count"),
            )
        }
        // `a[0]` names the CuTe DSL copy that answered.
        "clc_grid" => {
            let p = clc_params(&ints(a[1]), &ints(a[2]), a[3].parse().expect("a swizzle size"), flag(a[4]));
            let [x, y, z] = p.get_grid_shape();
            format!("({x},{y},{z});{}", p.schedule().problem_layout_ncluster_mnl()).replace(' ', "")
        }
        "clc_tiles" => clc_tiles(&ints(a[1]), &ints(a[2]), a[3].parse().expect("a swizzle size"), flag(a[4])),
        "grouped" => {
            grouped(&int_rows(a[1]), &ints(a[2]), &ints(a[3]), a[4].parse().expect("a cluster count"), flag(a[5]))
        }
        _ => panic!("unknown operation {op}"),
    }
}
