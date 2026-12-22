//! GGML K-quants. Each 256-weight block has a shared fp16 factor and
//! smaller groups with integer scales. The GGUF reader checks the shapes.
use rayon::prelude::*;

const Q4_K: u32 = 12;
const Q6_K: u32 = 14;

#[inline]
fn half(pair: &[u8]) -> f32 {
    let h = u16::from_le_bytes([pair[0], pair[1]]) as u32;
    let sign = (h & 0x8000) << 16;
    let frac = h & 0x3ff;
    match (h >> 10) & 31 {
        0 => f32::from_bits(sign | (frac as f32 * 2.0f32.powi(-24)).to_bits()),
        31 => f32::from_bits(sign | 0x7f800000 | (frac << 13)),
        exp => f32::from_bits(sign | ((exp + 112) << 23) | (frac << 13)),
    }
}

// Q4_K packs eight 6-bit scales and eight 6-bit minima into 12 bytes.
#[inline]
fn scale_min(s: &[u8], g: usize) -> (u8, u8) {
    if g < 4 {
        (s[g] & 63, s[g + 4] & 63)
    } else {
        let low = s[g + 4];
        (
            (low & 15) | ((s[g - 4] >> 6) << 4),
            (low >> 4) | ((s[g] >> 6) << 4),
        )
    }
}

fn block_size(kind: u32) -> usize {
    match kind {
        Q4_K => 144,
        Q6_K => 210,
        _ => unreachable!("unsupported K-quant type"),
    }
}

pub(super) fn decode_row(kind: u32, row: &[u8], out: &mut [f32]) {
    for (w, y) in row
        .chunks_exact(block_size(kind))
        .zip(out.chunks_exact_mut(256))
    {
        if kind == Q4_K {
            let d = half(w);
            let m = half(&w[2..]);
            for (g, group) in y.chunks_exact_mut(32).enumerate() {
                let (scale, min) = scale_min(&w[4..16], g);
                let packed = &w[16 + 32 * (g / 2)..];
                for (v, q) in group.iter_mut().zip(packed) {
                    let value = (q >> (4 * (g % 2))) & 15;
                    *v = d * scale as f32 * value as f32 - m * min as f32;
                }
            }
        } else {
            let d = half(&w[208..]);
            for (i, v) in y.iter_mut().enumerate() {
                // Each 128-value half stores two sets of 64 nibbles
                // and four sets of 32 two-bit high parts.
                let lo = w[64 * (i / 128) + i % 64] >> (4 * ((i / 64) % 2));
                let hi = w[128 + 32 * (i / 128) + i % 32] >> (2 * ((i / 32) % 4));
                let value = ((lo & 15) | ((hi & 3) << 4)) as i8 - 32;
                *v = d * (w[192 + i / 16] as i8) as f32 * value as f32;
            }
        }
    }
}

pub(super) fn matvec(kind: u32, weights: &[u8], input: &[f32], out: &mut [f32]) {
    project_rows(kind, weights, input, out, 1);
}

/// Project a batch of prompt tokens. Input and output are token-major.
pub(super) fn matmul(kind: u32, weights: &[u8], input: &[f32], out: &mut [f32], batch: usize) {
    if batch == 1 {
        return matvec(kind, weights, input, out);
    }
    assert!((2..=8).contains(&batch));
    // Each worker owns complete output rows for the entire batch. The
    // transpose is small compared with re-reading the matrix for each token.
    let mut by_row = vec![0.0; out.len()];
    project_rows(kind, weights, input, &mut by_row, batch);
    for (t, token) in out.chunks_exact_mut(out.len() / batch).enumerate() {
        for (v, row) in token.iter_mut().zip(by_row.chunks_exact(batch)) {
            *v = row[t];
        }
    }
}

fn project_rows(kind: u32, weights: &[u8], input: &[f32], out: &mut [f32], batch: usize) {
    assert_eq!(input.len() % (batch * 256), 0);
    assert_eq!(out.len() % batch, 0);
    let blocks = input.len() / (batch * 256);
    let stride = blocks * block_size(kind);
    assert_eq!(weights.len(), out.len() / batch * stride);
    #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
    let input = &neon::prepare(input);
    out.par_chunks_mut(batch)
        .with_min_len(16)
        .enumerate()
        .for_each(|(i, y)| {
            let row = &weights[i * stride..][..stride];
            y.fill(-0.0); // Same identity as sum::<f32>().
            #[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
            {
                // SAFETY: the compile-time dotprod feature implies NEON.
                unsafe { neon::dot(kind, row, input, y) };
            }
            #[cfg(not(all(target_arch = "aarch64", target_feature = "dotprod")))]
            {
                let mut block = [0.0; 256];
                let x = input.as_chunks::<256>().0;
                for (b, w) in row.chunks_exact(block_size(kind)).enumerate() {
                    decode_row(kind, w, &mut block);
                    for (t, v) in y.iter_mut().enumerate() {
                        let mut acc = [0.0; 8];
                        for (i, (&a, &b)) in block.iter().zip(&x[t * blocks + b]).enumerate() {
                            acc[i % 8] += a * b;
                        }
                        *v += acc.iter().sum::<f32>();
                    }
                }
            }
        });
}

#[cfg(all(target_arch = "aarch64", target_feature = "dotprod"))]
mod neon {
    use super::{Q4_K, half};
    use std::arch::{aarch64::*, asm};

    // Quantize activations only once per matrix. Separate 32-value scales
    // limit the effect of outliers on the rest of the activation vector.
    pub(super) struct Block {
        q: [[int8x16_t; 2]; 8],
        d: [f32; 8],
        sums: [f32; 8],
    }

    pub(super) fn prepare(input: &[f32]) -> Vec<Block> {
        input
            .as_chunks::<256>()
            .0
            .iter()
            .map(|chunk| {
                let mut d = [0.0; 8];
                let mut sums = [0.0; 8];
                let q = std::array::from_fn(|g| {
                    let x = &chunk.as_chunks::<32>().0[g];
                    let max = x.iter().fold(0f32, |m, t| m.max(t.abs()));
                    let inv = if max == 0.0 { 0.0 } else { 127.0 / max };
                    let v = x.map(|t| (t * inv).round_ties_even() as i8);
                    d[g] = max / 127.0;
                    sums[g] = v.iter().map(|&t| t as i32).sum::<i32>() as f32 * d[g];
                    // SAFETY: the two 16-byte vectors exactly cover the 32 i8s.
                    unsafe { [vld1q_s8(v.as_ptr()), vld1q_s8(v[16..].as_ptr())] }
                });
                Block { q, d, sums }
            })
            .collect()
    }

    #[inline]
    fn load(w: &[u8; 16]) -> uint8x16_t {
        // SAFETY: vld1q reads 16 bytes with no alignment requirement.
        unsafe { vld1q_u8(w.as_ptr()) }
    }

    #[inline]
    fn load_four(x: &[f32; 8], h: usize) -> float32x4_t {
        let values = &x.as_chunks::<4>().0[h];
        // SAFETY: vld1q reads four f32s with no alignment requirement.
        unsafe { vld1q_f32(values.as_ptr()) }
    }

    #[inline]
    fn sdot(mut acc: int32x4_t, w: uint8x16_t, x: int8x16_t) -> int32x4_t {
        // SAFETY: this module requires dotprod. The corresponding Rust
        // intrinsic is unstable. SDOT touches only these vector registers.
        unsafe {
            asm!("sdot {acc:v}.4s, {w:v}.16b, {x:v}.16b",
                acc = inout(vreg) acc, w = in(vreg) w, x = in(vreg) x,
                options(pure, nomem, nostack, preserves_flags));
        }
        acc
    }

    // Each output lane holds the sum of one SDOT accumulator.
    #[inline]
    #[target_feature(enable = "neon")]
    fn horizontal_sums(dots: &[int32x4_t]) -> int32x4_t {
        vpaddq_s32(vpaddq_s32(dots[0], dots[1]), vpaddq_s32(dots[2], dots[3]))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn q4(w: &[u8; 144], x: &Block) -> f32 {
        // As in scale_min, unpacking four groups at a time.
        // Each u64 contains four scales followed by four minima.
        let head = u64::from_le_bytes(w[4..12].try_into().unwrap());
        let tail = u32::from_le_bytes(w[12..16].try_into().unwrap()) as u64;
        let fields = [
            head & 0x3f3f3f3f_3f3f3f3f,
            ((head >> 2) & 0x30303030_30303030) | (tail & 0x0f0f0f0f) | ((tail & 0xf0f0f0f0) << 28),
        ];
        let packed = w[16..].as_chunks::<16>().0;
        let mut scaled = vdupq_n_f32(0.);
        let mut offset = vdupq_n_f32(0.);
        for (h, field) in fields.into_iter().enumerate() {
            let mut dots = [vdupq_n_s32(0); 4];
            for p in 0..2 {
                let i = 4 * h + 2 * p;
                let a = load(&packed[i]);
                let b = load(&packed[i + 1]);
                let mask = vdupq_n_u8(15);
                let nibbles = [
                    (vandq_u8(a, mask), vandq_u8(b, mask)),
                    (vshrq_n_u8::<4>(a), vshrq_n_u8::<4>(b)),
                ];
                for (k, (l, r)) in nibbles.into_iter().enumerate() {
                    let t = x.q[i + k];
                    dots[2 * p + k] = sdot(sdot(vdupq_n_s32(0), l, t[0]), r, t[1]);
                }
            }
            let dots = horizontal_sums(&dots);
            let sm = vmovl_u8(vcreate_u8(field));
            let scales = vcvtq_f32_u32(vmovl_u16(vget_low_u16(sm)));
            let minima = vcvtq_f32_u32(vmovl_u16(vget_high_u16(sm)));
            let d = load_four(&x.d, h);
            let sums = load_four(&x.sums, h);
            scaled = vfmaq_f32(scaled, vcvtq_f32_s32(dots), vmulq_f32(d, scales));
            offset = vfmaq_f32(offset, sums, minima);
        }
        half(w) * vaddvq_f32(scaled) - half(&w[2..]) * vaddvq_f32(offset)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn q6(w: &[u8; 210], x: &Block) -> f32 {
        let packed = w[..192].as_chunks::<16>().0;
        let mut scaled = vdupq_n_f32(0.);
        for h in 0..2 {
            let mut dots = [vdupq_n_s32(0); 8];
            for (i, dot) in dots.iter_mut().enumerate() {
                let mut lo = load(&packed[4 * h + i % 4]);
                if i >= 4 {
                    lo = vshrq_n_u8::<4>(lo);
                }
                let hi = load(&packed[8 + 2 * h + i % 2]);
                let hi = vshlq_u8(hi, vdupq_n_s8(4 - 2 * (i / 2) as i8));
                let q = vorrq_u8(vandq_u8(lo, vdupq_n_u8(15)), vandq_u8(hi, vdupq_n_u8(48)));
                *dot = sdot(
                    vdupq_n_s32(0),
                    vsubq_u8(q, vdupq_n_u8(32)),
                    x.q[h * 4 + i / 2][i % 2],
                );
            }
            // Combine the eight 16-value products with their signed scales
            // before multiplying by four 32-value activation scales.
            let s = u64::from_le_bytes(w[192 + h * 8..200 + h * 8].try_into().unwrap());
            let scales = vmovl_s8(vcreate_s8(s));
            let left = vmulq_s32(vmovl_s16(vget_low_s16(scales)), horizontal_sums(&dots));
            let right = vmulq_s32(
                vmovl_s16(vget_high_s16(scales)),
                horizontal_sums(&dots[4..]),
            );
            let d = load_four(&x.d, h);
            scaled = vfmaq_f32(scaled, vcvtq_f32_s32(vpaddq_s32(left, right)), d);
        }
        half(&w[208..]) * vaddvq_f32(scaled)
    }

    #[inline(always)]
    fn accumulate<const N: usize>(
        blocks: &[[u8; N]],
        input: &[Block],
        out: &mut [f32],
        dot: impl Fn(&[u8; N], &Block) -> f32,
    ) {
        if let [v] = out {
            *v = blocks.iter().zip(input).map(|(w, x)| dot(w, x)).sum();
            return;
        }
        // The block order for each token is identical to decoding one at
        // a time. Keep the packed block hot while applying it to all tokens.
        for (b, w) in blocks.iter().enumerate() {
            for (t, v) in out.iter_mut().enumerate() {
                *v += dot(w, &input[t * blocks.len() + b]);
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) fn dot(kind: u32, row: &[u8], input: &[Block], out: &mut [f32]) {
        if kind == Q4_K {
            accumulate(row.as_chunks().0, input, out, |w, x| q4(w, x));
        } else {
            accumulate(row.as_chunks().0, input, out, |w, x| q6(w, x));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng, rngs::StdRng};

    #[test]
    fn half_values() {
        assert_eq!(half(&[0, 0xbc]), -1.);
        assert_eq!(half(&[1, 0]), 2.0f32.powi(-24));
        assert_eq!(half(&[0, 0x7c]), f32::INFINITY);
        assert!(half(&[1, 0x7c]).is_nan());
    }

    #[test]
    fn packed_k_quants() {
        let mut y = [0.0; 256];
        let mut q4 = [0; 144];
        q4[..4].copy_from_slice(&[0, 0x3c, 0, 0x38]); // d=1, m=0.5
        q4[4] = 0x82;
        q4[8] = 0x43;
        q4[12] = 0x45;
        q4[16..].fill(0xa3);
        decode_row(Q4_K, &q4, &mut y);
        assert_eq!(y[0], 2. * 3. - 3. * 0.5);
        assert_eq!(y[128], 37. * 3. - 20. * 0.5);

        let mut q6 = [0; 210];
        q6[208..].copy_from_slice(&[0, 0x3c]); // d=1
        q6[..128].fill(0xd4);
        q6[128..192].fill(0b11_10_01_00);
        q6[192..208].fill((-2i8) as u8);
        decode_row(Q6_K, &q6, &mut y);
        assert_eq!([y[0], y[32], y[64], y[96]], [56., 24., -26., -58.]);
    }

    fn random_matrix(rng: &mut StdRng, kind: u32, rows: usize, cols: usize) -> Vec<u8> {
        let mut weights = vec![0u8; cols / 256 * block_size(kind) * rows];
        rng.fill(weights.as_mut_slice());
        for w in weights.chunks_exact_mut(block_size(kind)) {
            if kind == Q4_K {
                w[..4].copy_from_slice(&[1, 0x14, 5, 0x20]);
            } else {
                w[208..].copy_from_slice(&[3, 0x8c]);
            }
        }
        weights
    }

    #[test]
    fn batched_matches_sequential_bits() {
        const ROWS: usize = 37;
        const COLS: usize = 3 * 256;
        let mut rng = StdRng::seed_from_u64(91);
        let mut input = vec![0.0f32; 8 * COLS];
        for t in &mut input[COLS..] {
            *t = rng.gen_range(-1.0..1.0);
        }
        for kind in [Q4_K, Q6_K] {
            let weights = random_matrix(&mut rng, kind, ROWS, COLS);
            let mut sequential = vec![f32::NAN; 8 * ROWS];
            for (x, y) in input
                .chunks_exact(COLS)
                .zip(sequential.chunks_exact_mut(ROWS))
            {
                matvec(kind, &weights, x, y);
            }
            for batch in 1..=8 {
                let mut actual = vec![f32::NAN; batch * ROWS];
                matmul(kind, &weights, &input[..batch * COLS], &mut actual, batch);
                for (a, b) in actual.iter().zip(&sequential) {
                    assert_eq!(a.to_bits(), b.to_bits(), "kind={kind} batch={batch}");
                }
            }
        }
    }

    #[test]
    fn matvec_compared_with_float_reference() {
        let mut rng = StdRng::seed_from_u64(42);
        let mut input = [0.0f32; 1536];
        for t in &mut input[32..] {
            *t = rng.gen_range(-1.0..1.0);
        }
        for kind in [Q4_K, Q6_K] {
            let mut result = [0.0; 128];
            let stride = input.len() / 256 * block_size(kind);
            let weights = random_matrix(&mut rng, kind, result.len(), input.len());
            matvec(kind, &weights, &input, &mut result);
            let mut decoded = [0.0; 1536];
            let mut error = 0.0;
            let mut norm = 0.0;
            for (row, y) in weights.chunks_exact(stride).zip(result) {
                decode_row(kind, row, &mut decoded);
                let reference: f32 = decoded.iter().zip(&input).map(|(a, b)| a * b).sum();
                norm += reference * reference;
                error += (y - reference).powi(2);
            }
            let relative = (error / norm).sqrt();
            eprintln!("kind={kind} relative L2 error = {relative:.6}");
            assert!(
                relative < 0.01,
                "kind={kind} relative L2 error = {relative}"
            );
        }
    }
}
