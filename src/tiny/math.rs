//! Row-major linear algebra. Parameter gradients accumulate into their destinations.

// C += op(A) @ op(B), with common dimension k.
fn gemm(a: &[f32], ta: bool, b: &[f32], tb: bool, k: usize, c: &mut [f32]) {
    let (m, n) = (a.len() / k, b.len() / k);
    assert_eq!(m * k, a.len());
    assert_eq!(n * k, b.len());
    assert_eq!(m.checked_mul(n), Some(c.len()));

    #[cfg(target_os = "macos")]
    {
        #[link(name = "Accelerate", kind = "framework")]
        unsafe extern "C" {
            fn cblas_sgemm(
                order: i32,
                trans_a: i32,
                trans_b: i32,
                m: i32,
                n: i32,
                k: i32,
                alpha: f32,
                a: *const f32,
                lda: i32,
                b: *const f32,
                ldb: i32,
                beta: f32,
                c: *mut f32,
                ldc: i32,
            );
        }
        const ROW_MAJOR: i32 = 101;
        const NORMAL: i32 = 111;
        const TRANSPOSE: i32 = 112;
        let [m, n, k] = [m, n, k].map(|x| i32::try_from(x).unwrap());
        // SAFETY: Exact matrix sizes are checked above. Leading dimensions are
        // the physical row lengths and the mutable output cannot alias the inputs.
        unsafe {
            cblas_sgemm(
                ROW_MAJOR,
                if ta { TRANSPOSE } else { NORMAL },
                if tb { TRANSPOSE } else { NORMAL },
                m,
                n,
                k,
                1.0,
                a.as_ptr(),
                if ta { m } else { k },
                b.as_ptr(),
                if tb { k } else { n },
                1.0,
                c.as_mut_ptr(),
                n,
            );
        }
    }
    #[cfg(not(target_os = "macos"))]
    portable_gemm(a, ta, b, tb, k, c);
}

#[cfg(any(not(target_os = "macos"), test))]
fn portable_gemm(a: &[f32], ta: bool, b: &[f32], tb: bool, k: usize, c: &mut [f32]) {
    let (m, n) = (a.len() / k, b.len() / k);
    for (i, row) in c.chunks_exact_mut(n).enumerate() {
        if tb {
            // Only the forward projection transposes B.
            assert!(!ta);
            for (y, w) in row.iter_mut().zip(b.chunks_exact(k)) {
                *y += dot(&a[i * k..][..k], w);
            }
        } else {
            for (p, values) in b.chunks_exact(n).enumerate() {
                add_scaled(row, values, a[if ta { p * m + i } else { i * k + p }]);
            }
        }
    }
}

// Store each output neuron's weights as a row. Y = X @ Wᵀ.
pub(super) fn linear(x: &[f32], w: &[f32], width: usize) -> Vec<f32> {
    let mut y = vec![0.0; (x.len() / width) * (w.len() / width)];
    gemm(x, false, w, true, width, &mut y);
    y
}

pub(super) fn linear_backward(
    x: &[f32],
    w: &[f32],
    dy: &[f32],
    dw: &mut [f32],
    width: usize,
) -> Vec<f32> {
    let mut dx = vec![0.0; x.len()];
    gemm(dy, false, w, false, w.len() / width, &mut dx);
    gemm(dy, true, x, false, x.len() / width, dw);
    dx
}

pub(super) fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

pub(super) fn add_scaled(dest: &mut [f32], src: &[f32], scale: f32) {
    debug_assert_eq!(dest.len(), src.len());
    for (y, x) in dest.iter_mut().zip(src) {
        *y += scale * x;
    }
}

/// Softmax in place. Keep the maximum and the shifted denominator separate
/// to avoid cancellation in cross-entropy when all logits are large.
pub(super) fn softmax(row: &mut [f32]) -> (f32, f32) {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0;
    for x in row.iter_mut() {
        *x = (*x - max).exp();
        sum += *x;
    }
    for x in row {
        *x /= sum;
    }
    (max, sum)
}

/// RMS normalization without a trainable gain.
pub(super) struct Norm {
    pub output: Vec<f32>,
    inverse_rms: Vec<f32>,
}

impl Norm {
    pub fn new(mut x: Vec<f32>, width: usize) -> Self {
        let mut inverse_rms = Vec::with_capacity(x.len() / width);
        for row in x.chunks_exact_mut(width) {
            let scale = (dot(row, row) / width as f32 + 1e-5).sqrt().recip();
            inverse_rms.push(scale);
            for v in row {
                *v *= scale;
            }
        }
        Self {
            output: x,
            inverse_rms,
        }
    }

    pub fn backward(&self, grad: &mut [f32]) {
        let d = self.output.len() / self.inverse_rms.len();
        for ((y, g), scale) in self
            .output
            .chunks_exact(d)
            .zip(grad.chunks_exact_mut(d))
            .zip(&self.inverse_rms)
        {
            let mean = dot(y, g) / d as f32;
            for (dout, out) in g.iter_mut().zip(y) {
                *dout = scale * (*dout - mean * out);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matrix_products_accumulate_in_either_backend() {
        let a = [1., 2., 3., 4., 5., 6.];
        let w = [1., -1., 2., 0., 2., 1., 1., 2., -2., 2., 1., 0.];
        let y = [5., 7., -1., 4., 11., 16., 2., 13.];
        assert_eq!(linear(&a, &w, 3), y);
        for kernel in [gemm, portable_gemm] {
            let mut output = [0.; 8];
            kernel(&a, false, &w, true, 3, &mut output);
            assert_eq!(output, y);
            let mut dx = [1.; 6];
            kernel(&[1.; 8], false, &w, false, 4, &mut dx);
            assert_eq!(dx, [5., 5., 2., 5., 5., 2.]);
            let mut dw = [1.; 12];
            kernel(&[1.; 8], true, &a, false, 2, &mut dw);
            assert_eq!(dw, [6., 8., 10.].repeat(4).as_slice());
        }
    }
}
