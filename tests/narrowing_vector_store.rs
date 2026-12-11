//! Vector stores of converted values to shared memory keep their proven alignment, and the
//! PTX keeps the conversions.
//!
//! LLVM 21 miscompiles a store of `fptrunc <8 x float> to <8 x half>` (or `bfloat`) whose
//! alignment is 2 or 4: the store is split into 16-bit pieces of the unconverted Float32 bits,
//! some at offsets past the vector. Its SLP vectorizer forms that `fptrunc` from per-element
//! conversions of a loaded vector (a `tcgen05.ld`, say), and `convert-gpu-to-nvvm` used to
//! give every `vector.store` to workgroup memory the element's alignment. LLVM 22 and 23
//! compile the same IR correctly. Skipped (with a note) when no `mlir-opt` is installed.

#![allow(dead_code)]

#[path = "../examples/blackwell_fp16_gemm.rs"]
mod blackwell_fp16_gemm;

use cute_rs::prelude::*;

fn toolchain() -> Option<Toolchain> {
    let tc = Toolchain::discover();
    if tc.is_none() {
        eprintln!("skipping: no mlir-opt found (set CUTE_MLIR_OPT)");
    }
    tc
}

fn compile(kernel: &Kernel, tc: &Toolchain) -> CompiledKernel {
    // Kept files go to a temporary folder, not the working directory.
    let dir = std::env::temp_dir().join(format!("cute-rs-narrowing-{}-{}", std::process::id(), kernel.name()));
    let options = CompileOptions::new().gpu_arch(Arch::Sm100a).keep(Artifact::Llvm, true).dump_dir(&dir);
    kernel.compile_with(tc, &options).unwrap_or_else(|e| panic!("{}: {e}", kernel.name()))
}

/// Each thread converts its row of `cols` Float32s to Float16 and stores it with
/// `autovec_copy` into a shared tile whose row stride is a runtime multiple of 8, which the
/// builder proves keeps 16-byte vectors aligned but LLVM cannot.
fn converted_row_to_shared(cols: usize) -> Kernel {
    Kernel::builder(format!("converted_row_to_shared_{cols}")).block_dim([32, 1, 1]).build(move || {
        let x = global_parameter_tensor::<f32>("x", Layout::row_major((32usize, cols)));
        let y = global_parameter_tensor::<F16>("y", Layout::row_major((32usize, cols)));
        let t = thread_idx().x;
        let row = local_tile(&x, (1usize, cols), (t, 0));
        let acc = make_fragment_like::<f32, f32>(&row);
        autovec_copy(&row, &acc);
        let half = make_fragment_like::<F16, f32>(&row);
        half.store_ssa(&acc.load_ssa().to::<F16>());
        let k = param_extent("k", 8);
        let s = make_shared_memory_tensor::<F16>(Layout::row_major((64usize, cols)));
        let strided = make_tensor(&s.ptr(), Layout::with_strides((32usize, cols), (k, 1)));
        autovec_copy(&half, &strided.slice((t, ..)));
        sync_threads();
        autovec_copy(&s.slice((t, ..)), &y.slice((t, ..)));
    })
}

#[test]
fn shared_vector_stores_keep_their_alignment() {
    let Some(tc) = toolchain() else { return };
    for cols in [8, 64] {
        let compiled = compile(&converted_row_to_shared(cols), &tc);
        let llvm = compiled.llvm().expect("the LLVM dialect is kept");
        let stores: Vec<&str> =
            llvm.lines().filter(|l| l.contains("llvm.store") && l.contains("!llvm.ptr<3>")).collect();
        assert_eq!(stores.len(), cols / 8, "{cols}: {stores:#?}");
        for s in &stores {
            assert!(s.contains("{alignment = 16 : i64} : vector<8xf16>"), "{cols}: {s}");
        }
        let ptx = compiled.ptx();
        assert_eq!(ptx.matches("cvt.rn.f16x2.f32").count(), cols / 2, "{cols}:\n{ptx}");
        assert_eq!(ptx.matches("st.shared.v4.b32").count(), cols / 8, "{cols}:\n{ptx}");
        assert_eq!(ptx.matches("st.shared.b16").count(), 0, "{cols}:\n{ptx}");
    }
}

/// The tutorial GEMM with the TMA-store epilogue: each subtile's 32 accumulators of a
/// `tcgen05.ld.32x32b.x32` are converted to Float16 and stored to shared memory as four
/// 16-byte vectors (`epilogue_tma_store`'s `autovec_copy`). With element alignment, LLVM 21
/// stored the unconverted bits of all but the first subtile.
#[test]
fn tutorial_gemm_epilogue_converts_every_value() {
    let Some(tc) = toolchain() else { return };
    let compiled = compile(&blackwell_fp16_gemm::FP16_GEMM_3.build(), &tc);
    let ptx = compiled.ptx();
    let loads = ptx.matches("tcgen05.ld.sync.aligned.32x32b.x32.b32").count();
    assert!(loads > 0, "no TMEM loads:\n{ptx}");
    assert_eq!(ptx.matches("cvt.rn.f16x2.f32").count(), 16 * loads, "a conversion per pair of accumulators");
    assert_eq!(ptx.matches("st.shared.v4.b32").count(), 4 * loads, "four 16-byte stores per TMEM load");
    assert_eq!(ptx.matches("st.shared.b16").count(), 0, "no 16-bit pieces");
}
