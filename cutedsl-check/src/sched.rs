// SPDX-License-Identifier: MIT OR Apache-2.0

//! What `reference/gen_sched.py` records of CuTe DSL's static persistent tile scheduler, asked
//! of cute-rs's.
//!
//! A `grid` line is host arithmetic: the grid [`StaticPersistentTileScheduler::get_grid_shape`]
//! gives and the params' cluster layout. A `tiles` line (one-CTA clusters) or `ctiles` line
//! (clusters of the shape given) is the kernel `gen_sched.py` runs on the GPU, run here in
//! cute-rs's simulator: each CTA walks its work tiles and writes their coordinates.

use cute::prelude::*;
use cute::utils::{PersistentTileSchedulerOptions, PersistentTileSchedulerParams, StaticPersistentTileScheduler};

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
        let out = param_tensor::<i32>("out", Layout::col_major(ctas * total * 3));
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
        _ => panic!("unknown operation {op}"),
    }
}
