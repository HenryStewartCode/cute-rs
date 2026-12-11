//! Float32 `math::erf`: a plain-Rust mirror of its operations, held to the
//! simulator's bits, and its error.
//!
//! `erf_f32_mirror` repeats, in host f32 arithmetic, the operations
//! `src/math/erf.rs` (`erf_f32`) builds, in the same order, with `mul_add`
//! exactly where the kernel has an `fma`. `mirror_matches_the_simulator`
//! checks that both modes give the mirror's bits on a sample that includes
//! every range boundary; the other tests measure the mirror against the f64
//! `erf` of the host's libm.
//!
//! The exhaustive sweep (all 2^32 arguments, a minute or so on 8 cores):
//!
//! ```text
//! cargo test --release --test erf_f32 -- --ignored --nocapture
//! ```
//!
//! Its result on 2026-11-30: precise mode at most 1.143 ulp (at
//! 1.0172323, 0x3f8234ab), 514 arguments above 1 ulp (257 of each sign, all
//! between 1 and 1.06); fast mode, with `ex2.approx`'s result anywhere
//! within 2 ulp of the correctly rounded `2^L`, at most 1.629 ulp.

use cute_rs::prelude::*;

unsafe extern "C" {
    #[link_name = "erf"]
    fn libm_erf(x: f64) -> f64;
}

const SMALL: [u32; 7] = [0x3e0375d4, 0xbec0939f, 0x3de71673, 0xbcdbfb8d, 0x3ba9f912, 0xba51a8af, 0x38a3b8fe];
const TAIL: [u32; 7] = [0xba05c352, 0xbfd01ff5, 0xbf6bb73d, 0xbe183826, 0x3d00da9a, 0xbb8af7b7, 0x398c5d6e];
const EXP2: [u32; 7] = [0x3f800000, 0x3f317218, 0x3e75fdee, 0x3d6357be, 0x3c1d96f0, 0x3aaf8418, 0x3920b5a4];
const SPLIT: f32 = 1.0;
const CLAMP: f32 = 3.95;

/// The precise-mode bound, in ulps, that the exhaustive sweep supports.
const BOUND: f64 = 1.15;
/// The fast-mode bound, with `ex2.approx` within 2 ulp.
const FAST_BOUND: f64 = 1.7;

fn horner(x: f32, c: &[u32]) -> f32 {
    let (last, rest) = c.split_last().unwrap();
    rest.iter().rev().fold(f32::from_bits(*last), |acc, &k| acc.mul_add(x, f32::from_bits(k)))
}

/// How the mirror takes `2^L`.
#[derive(Clone, Copy)]
enum Exp2 {
    /// Precise mode's polynomial.
    Poly,
    /// The correctly rounded `2^L` moved by this many ulps (fast mode:
    /// the simulator's `ex2.approx` is correctly rounded, a GPU's within 2
    /// ulp).
    Rounded(i32),
}

/// The kernel's operations in host f32 arithmetic.
fn erf_f32_mirror(x: f32, exp2: Exp2) -> f32 {
    let sign = x.to_bits() & 0x8000_0000;
    let ax = f32::from_bits(x.to_bits() & 0x7fff_ffff);
    let z = x * x;
    let small = ax.mul_add(horner(z, &SMALL), ax);
    let l = horner(ax.min(CLAMP), &TAIL);
    let e = match exp2 {
        Exp2::Poly => {
            let s = l + 12_582_912.0;
            let n = s - 12_582_912.0;
            let p = horner(l - n, &EXP2);
            f32::from_bits(p.to_bits().wrapping_add(s.to_bits() << 23))
        }
        Exp2::Rounded(d) => f32::from_bits(((l as f64).exp2() as f32).to_bits().wrapping_add_signed(d)),
    };
    let tail = 1.0 - e;
    let r = if ax >= SPLIT { tail } else { small };
    let r = f32::from_bits(r.to_bits() | sign);
    if r.is_nan() { f32::NAN } else { r }
}

/// The error of `got` in ulps of the f64 reference (f32's subnormal ulp
/// below 2^-126); zero for matching NaNs and infinities.
fn ulp_error(x: f32, got: f32) -> f64 {
    let want = unsafe { libm_erf(x as f64) };
    if want.is_nan() {
        return if got.is_nan() { 0.0 } else { f64::INFINITY };
    }
    if want == 0.0 {
        return if got == 0.0 && got.is_sign_negative() == want.is_sign_negative() { 0.0 } else { f64::INFINITY };
    }
    let e = (want.abs().log2().floor() as i32).max(-126);
    (got as f64 - want).abs() / 2f64.powi(e - 23)
}

/// Arguments for the simulator and the bound test: signed zeros,
/// infinities, NaNs, subnormals, the neighbours of the split (1), of the
/// clamp (3.95) and of where `erf` rounds to 1 (3.9192 to 3.9197), points where the
/// exponential's integer part changes, the largest error the exhaustive
/// sweep found, an even spread over all bit
/// patterns, and a fine grid on [-4, 4].
fn sample() -> Vec<f32> {
    let mut xs: Vec<u32> = vec![
        0,
        0x8000_0000,
        0x7f80_0000,
        0xff80_0000,
        0x7fc0_0000,
        0xffc0_0001,
        0x7f80_0001,
        1,
        0x8000_0001,
        0x007f_ffff,
        0x0080_0000,
        0x7f7f_ffff,
        0x3f82_34ab,
        0xbf82_34ab,
    ];
    for centre in [1.0f32, 3.95, 3.9192, 3.9197, 0.5, 2.0] {
        let b = centre.to_bits();
        xs.extend((b - 64..=b + 64).flat_map(|b| [b, b | 0x8000_0000]));
    }
    // Where L(t) crosses n + 1/2, the exponential's reduction changes n.
    let mut t = 1.0f32;
    let mut prev = horner(t, &TAIL).round();
    while t < CLAMP {
        let next = f32::from_bits(t.to_bits() + 64);
        let n = horner(next, &TAIL).round();
        if n != prev {
            let mut b = t.to_bits();
            while horner(f32::from_bits(b), &TAIL).round() == prev {
                b += 1;
            }
            xs.extend(b - 8..b + 8);
            prev = n;
        }
        t = next;
    }
    xs.extend((0..1u64 << 16).map(|i| (i * 65537) as u32));
    xs.extend((0..1 << 16).map(|i| (-4.0 + 8.0 * i as f64 / 65536.0) as f32).map(f32::to_bits));
    xs.into_iter().map(f32::from_bits).collect()
}

fn run(xs: &[f32], fast: bool) -> Vec<f32> {
    const BLOCK: usize = 128;
    let n = xs.len();
    let kernel = Kernel::builder(format!("erf_f32_{fast}")).block_dim([BLOCK as u32, 1, 1]).build(move || {
        let x = global_parameter_tensor::<f32>("x", Layout::col_major(n));
        let y = global_parameter_tensor::<f32>("y", Layout::col_major(n));
        let i = block_idx().x * BLOCK as i32 + thread_idx().x;
        if_(i.lt(n as i32), || y.store(i, math::erf(x.load(i), fast)));
    });
    let mut args = vec![KernelArg::buffer(xs), KernelArg::buffer(&vec![0f32; n])];
    let launch = LaunchConfig::new([n.div_ceil(BLOCK) as u32, 1, 1], [BLOCK as u32, 1, 1]);
    kernel.simulate(launch, &mut args).unwrap_or_else(|e| panic!("{e}"));
    args[1].to_vec::<f32>()
}

#[test]
fn mirror_matches_the_simulator() {
    let xs = sample();
    for (fast, exp2) in [(false, Exp2::Poly), (true, Exp2::Rounded(0))] {
        let got = run(&xs, fast);
        for (&x, &g) in xs.iter().zip(&got) {
            let m = erf_f32_mirror(x, exp2);
            assert_eq!(
                g.to_bits(),
                m.to_bits(),
                "erf({x:e} = {:#x}), fast {fast}: simulator {g:e}, mirror {m:e}",
                x.to_bits()
            );
        }
    }
}

#[test]
fn special_values() {
    let cases: [(f32, f32); 6] = [
        (0.0, 0.0),
        (-0.0, -0.0),
        (f32::INFINITY, 1.0),
        (f32::NEG_INFINITY, -1.0),
        // The result reaches 1 at 0x407adca2 (3.9197164); the correctly
        // rounded erf does at 0x407ad445 (3.9192059).
        (f32::from_bits(0x407a_dca1), 0.99999994),
        (f32::from_bits(0x407a_dca2), 1.0),
    ];
    for exp2 in [Exp2::Poly, Exp2::Rounded(0)] {
        for (x, want) in cases {
            assert_eq!(erf_f32_mirror(x, exp2).to_bits(), want.to_bits(), "erf({x:e})");
            assert_eq!(erf_f32_mirror(-x, exp2).to_bits(), (-want).to_bits(), "erf({:e})", -x);
        }
        for nan in [f32::NAN, -f32::NAN, f32::from_bits(0x7f80_0001)] {
            assert_eq!(erf_f32_mirror(nan, exp2).to_bits(), f32::NAN.to_bits());
        }
    }
    // Subnormal arguments: x + x * (2/sqrt(pi) - 1) in one rounding.
    for b in [1u32, 2, 3, 0x1234, 0x7f_ffff] {
        let x = f32::from_bits(b);
        assert!(ulp_error(x, erf_f32_mirror(x, Exp2::Poly)) <= 0.5, "erf({x:e})");
    }
}

/// The measured bounds, on the sample (and, below 1, within half an ulp
/// more of the largest error found there by the exhaustive sweep).
#[test]
fn error_bound_on_a_sample() {
    let xs = sample();
    let worst =
        |exp2: Exp2| xs.iter().map(|&x| (ulp_error(x, erf_f32_mirror(x, exp2)), x)).fold((0.0, 0.0), max_by_err);
    let (e, at) = worst(Exp2::Poly);
    assert!(e <= BOUND, "precise: {e} ulp at {at:e}");
    assert!(e > 1.0, "precise: the sample should reach the errors above 1 ulp near 1, found {e}");
    for d in -2..=2 {
        let (e, at) = worst(Exp2::Rounded(d));
        assert!(e <= FAST_BOUND, "fast, ex2 moved {d} ulp: {e} ulp at {at:e}");
    }
    // The largest error found by the sweep, exactly.
    let x = f32::from_bits(0x3f82_34ab);
    let e = ulp_error(x, erf_f32_mirror(x, Exp2::Poly));
    assert!((e - 1.1429).abs() < 1e-3, "erf({x:e}): {e} ulp");
}

fn max_by_err(a: (f64, f32), b: (f64, f32)) -> (f64, f32) {
    if b.0 > a.0 { b } else { a }
}

/// Every Float32 argument, in both modes (fast mode with `2^L` moved by -2
/// to 2 ulp from the correctly rounded value).
#[test]
#[ignore = "exhaustive: 2^32 arguments, about a minute in release mode on 8 cores"]
fn erf_f32_exhaustive() {
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get()) as u64;
    let modes =
        [Exp2::Poly, Exp2::Rounded(-2), Exp2::Rounded(-1), Exp2::Rounded(0), Exp2::Rounded(1), Exp2::Rounded(2)];
    for exp2 in modes {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                std::thread::spawn(move || {
                    let (mut worst, mut hist) = ((0.0f64, 0.0f32), [0u64; 4]);
                    let mut b = t;
                    while b < 1 << 32 {
                        let x = f32::from_bits(b as u32);
                        let e = ulp_error(x, erf_f32_mirror(x, exp2));
                        worst = max_by_err(worst, (e, x));
                        hist[if e <= 0.5 {
                            0
                        } else if e <= 1.0 {
                            1
                        } else if e <= 1.5 {
                            2
                        } else {
                            3
                        }] += 1;
                        b += threads;
                    }
                    (worst, hist)
                })
            })
            .collect();
        let (mut worst, mut hist) = ((0.0f64, 0.0f32), [0u64; 4]);
        for h in handles {
            let (w, hh) = h.join().unwrap();
            worst = max_by_err(worst, w);
            hist.iter_mut().zip(hh).for_each(|(a, b)| *a += b);
        }
        let name = match exp2 {
            Exp2::Poly => "precise".to_string(),
            Exp2::Rounded(d) => format!("fast, ex2 moved {d} ulp"),
        };
        eprintln!(
            "{name}: max {:.4} ulp at {:e} ({:#010x}); <= 0.5: {}, (0.5, 1]: {}, (1, 1.5]: {}, > 1.5: {}",
            worst.0,
            worst.1,
            worst.1.to_bits(),
            hist[0],
            hist[1],
            hist[2],
            hist[3]
        );
        let bound = if matches!(exp2, Exp2::Poly) { BOUND } else { FAST_BOUND };
        assert!(worst.0 <= bound, "{name}: {} ulp at {:e}", worst.0, worst.1);
    }
    // Where erf rounds to 1: the smallest such argument.
    let mut b = 3.9f32.to_bits();
    while erf_f32_mirror(f32::from_bits(b), Exp2::Poly) != 1.0 {
        b += 1;
    }
    eprintln!("erf(x) = 1 from x = {:e} ({b:#010x})", f32::from_bits(b));
}
