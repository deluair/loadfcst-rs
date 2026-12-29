//! Dense linear algebra, numerical stability primitives, factorizations, optimization,
//! and statistical special functions in pure `std`.
//!
//! All routines operate on IEEE-754 `f64` values with zero external crates and zero `unwrap()`.
//! High-cost decompositions (such as `X'X` accumulation over 43,800 hourly rows) support
//! multi-core execution via `std::thread::scope`.

use crate::error::{LoadfcstError, Result};

/// Machine epsilon for IEEE-754 double precision (`2^-52`).
pub const F64_EPS: f64 = f64::EPSILON;

/// Returns the detected logical CPU thread count via `std::thread::available_parallelism`.
#[inline]
pub fn available_threads() -> usize {
    std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
}

/// Resolves a requested thread count (`0` means auto-detect via [`available_threads`]).
#[inline]
pub fn resolve_thread_count(requested: usize) -> usize {
    if requested == 0 {
        available_threads()
    } else {
        requested
    }
}

/// Branchless Knuth TwoSum error-free transformation (`sum + x == new_sum + delta` exactly
/// in IEEE-754 round-to-nearest-even), enabling full AVX2/NEON SIMD auto-vectorization.
#[inline]
pub(crate) fn two_sum_step(sum: &mut f64, comp: &mut f64, x: f64) {
    let s = *sum;
    let t = s + x;
    let v = t - s;
    *comp += (s - (t - v)) + (x - v);
    *sum = t;
}

/// 4x-unrolled branchless TwoSum AXPY `sum[i] + comp[i] += alpha * x[i]`.
#[inline]
pub(crate) fn fast_two_sum_axpy_4x(sum: &mut [f64], comp: &mut [f64], alpha: f64, x: &[f64]) {
    debug_assert_eq!(sum.len(), comp.len());
    debug_assert_eq!(sum.len(), x.len());
    let mut sc = sum.chunks_exact_mut(4);
    let mut cc = comp.chunks_exact_mut(4);
    let mut xc = x.chunks_exact(4);
    for ((cs, ccomp), cx) in sc.by_ref().zip(cc.by_ref()).zip(xc.by_ref()) {
        for lane in 0..4 {
            let term = alpha * cx[lane];
            let s = cs[lane];
            let t = s + term;
            let v = t - s;
            ccomp[lane] += (s - (t - v)) + (term - v);
            cs[lane] = t;
        }
    }
    for ((s_i, c_i), &x_i) in sc
        .into_remainder()
        .iter_mut()
        .zip(cc.into_remainder().iter_mut())
        .zip(xc.remainder().iter())
    {
        two_sum_step(s_i, c_i, alpha * x_i);
    }
}

/// 4x-unrolled branchless TwoSum split AXPY `sum[i] + comp[i] += alpha * (x_hi[i] + x_lo[i])`.
#[inline]
pub(crate) fn fast_two_sum_axpy_split_4x(
    sum: &mut [f64],
    comp: &mut [f64],
    alpha: f64,
    x_hi: &[f64],
    x_lo: &[f64],
) {
    debug_assert_eq!(sum.len(), comp.len());
    debug_assert_eq!(sum.len(), x_hi.len());
    debug_assert_eq!(sum.len(), x_lo.len());
    let mut sc = sum.chunks_exact_mut(4);
    let mut cc = comp.chunks_exact_mut(4);
    let mut xhc = x_hi.chunks_exact(4);
    let mut xlc = x_lo.chunks_exact(4);
    for (((cs, ccomp), cxh), cxl) in sc
        .by_ref()
        .zip(cc.by_ref())
        .zip(xhc.by_ref())
        .zip(xlc.by_ref())
    {
        for lane in 0..4 {
            let term = alpha * cxh[lane];
            let s = cs[lane];
            let t = s + term;
            let v = t - s;
            ccomp[lane] += (s - (t - v)) + (term - v) + alpha * cxl[lane];
            cs[lane] = t;
        }
    }
    for (((s_i, c_i), &xh_i), &xl_i) in sc
        .into_remainder()
        .iter_mut()
        .zip(cc.into_remainder().iter_mut())
        .zip(xhc.remainder().iter())
        .zip(xlc.remainder().iter())
    {
        two_sum_step(s_i, c_i, alpha * xh_i);
        *c_i += alpha * xl_i;
    }
}

/// 4x-unrolled fused quad AXPY `y[i] += a0*x0[i] + a1*x1[i] + a2*x2[i] + a3*x3[i]` for L1-resident
/// blocked Householder trailing updates.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn fast_quad_axpy_4x(
    y: &mut [f64],
    a0: f64,
    x0: &[f64],
    a1: f64,
    x1: &[f64],
    a2: f64,
    x2: &[f64],
    a3: f64,
    x3: &[f64],
) {
    debug_assert_eq!(y.len(), x0.len());
    debug_assert_eq!(y.len(), x1.len());
    debug_assert_eq!(y.len(), x2.len());
    debug_assert_eq!(y.len(), x3.len());
    let mut yc = y.chunks_exact_mut(4);
    let mut c0 = x0.chunks_exact(4);
    let mut c1 = x1.chunks_exact(4);
    let mut c2 = x2.chunks_exact(4);
    let mut c3 = x3.chunks_exact(4);
    for ((((cy, u0), u1), u2), u3) in yc
        .by_ref()
        .zip(c0.by_ref())
        .zip(c1.by_ref())
        .zip(c2.by_ref())
        .zip(c3.by_ref())
    {
        for lane in 0..4 {
            cy[lane] += a0 * u0[lane] + a1 * u1[lane] + a2 * u2[lane] + a3 * u3[lane];
        }
    }
    for ((((yi, &u0), &u1), &u2), &u3) in yc
        .into_remainder()
        .iter_mut()
        .zip(c0.remainder().iter())
        .zip(c1.remainder().iter())
        .zip(c2.remainder().iter())
        .zip(c3.remainder().iter())
    {
        *yi += a0 * u0 + a1 * u1 + a2 * u2 + a3 * u3;
    }
}

/// 4x-unrolled inner product `a^T b` structured for NEON / AVX2 SIMD auto-vectorization.
#[inline]
pub(crate) fn fast_dot_4x(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let mut ac = a.chunks_exact(4);
    let mut bc = b.chunks_exact(4);
    for (chunk_a, chunk_b) in ac.by_ref().zip(bc.by_ref()) {
        s0 += chunk_a[0] * chunk_b[0];
        s1 += chunk_a[1] * chunk_b[1];
        s2 += chunk_a[2] * chunk_b[2];
        s3 += chunk_a[3] * chunk_b[3];
    }
    let mut tail = 0.0_f64;
    for (&ax, &bx) in ac.remainder().iter().zip(bc.remainder().iter()) {
        tail += ax * bx;
    }
    (s0 + s1) + (s2 + s3) + tail
}

/// 4x-unrolled squared L2 norm `a^T a` structured for NEON / AVX2 SIMD auto-vectorization.
#[inline]
pub(crate) fn fast_norm_sq_4x(a: &[f64]) -> f64 {
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let mut chunks = a.chunks_exact(4);
    for c in chunks.by_ref() {
        s0 += c[0] * c[0];
        s1 += c[1] * c[1];
        s2 += c[2] * c[2];
        s3 += c[3] * c[3];
    }
    let mut tail = 0.0_f64;
    for &v in chunks.remainder() {
        tail += v * v;
    }
    (s0 + s1) + (s2 + s3) + tail
}

/// 4x-unrolled in-place AXPY `y[i] += alpha * x[i]`.
#[inline]
pub(crate) fn fast_axpy_4x(y: &mut [f64], alpha: f64, x: &[f64]) {
    debug_assert_eq!(y.len(), x.len());
    let mut yc = y.chunks_exact_mut(4);
    let mut xc = x.chunks_exact(4);
    for (cy, cx) in yc.by_ref().zip(xc.by_ref()) {
        cy[0] += alpha * cx[0];
        cy[1] += alpha * cx[1];
        cy[2] += alpha * cx[2];
        cy[3] += alpha * cx[3];
    }
    for (yi, &xi) in yc.into_remainder().iter_mut().zip(xc.remainder().iter()) {
        *yi += alpha * xi;
    }
}

/// 4x-unrolled fused dual AXPY `y[i] += a1 * x1[i] + a2 * x2[i]` for SIMD auto-vectorization.
#[inline]
pub(crate) fn fast_dual_axpy_4x(y: &mut [f64], a1: f64, x1: &[f64], a2: f64, x2: &[f64]) {
    debug_assert_eq!(y.len(), x1.len());
    debug_assert_eq!(y.len(), x2.len());
    let mut yc = y.chunks_exact_mut(4);
    let mut x1c = x1.chunks_exact(4);
    let mut x2c = x2.chunks_exact(4);
    for ((cy, c1), c2) in yc.by_ref().zip(x1c.by_ref()).zip(x2c.by_ref()) {
        cy[0] += a1 * c1[0] + a2 * c2[0];
        cy[1] += a1 * c1[1] + a2 * c2[1];
        cy[2] += a1 * c1[2] + a2 * c2[2];
        cy[3] += a1 * c1[3] + a2 * c2[3];
    }
    for ((yi, &u1), &u2) in yc
        .into_remainder()
        .iter_mut()
        .zip(x1c.remainder().iter())
        .zip(x2c.remainder().iter())
    {
        *yi += a1 * u1 + a2 * u2;
    }
}

/// Fused 4x-unrolled Householder reflector column update `c[i] -= scale * v[i]` returning `||c||_2^2`.
#[inline]
pub(crate) fn fast_householder_update_4x(c_tail: &mut [f64], scale: f64, v_tail: &[f64]) -> f64 {
    debug_assert_eq!(c_tail.len(), v_tail.len());
    let mut s0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let mut cc = c_tail.chunks_exact_mut(4);
    let mut vc = v_tail.chunks_exact(4);
    for (c4, v4) in cc.by_ref().zip(vc.by_ref()) {
        let u0 = c4[0] - scale * v4[0];
        let u1 = c4[1] - scale * v4[1];
        let u2 = c4[2] - scale * v4[2];
        let u3 = c4[3] - scale * v4[3];
        c4[0] = u0;
        c4[1] = u1;
        c4[2] = u2;
        c4[3] = u3;
        s0 += u0 * u0;
        s1 += u1 * u1;
        s2 += u2 * u2;
        s3 += u3 * u3;
    }
    let mut tail = 0.0_f64;
    for (ci, &vi) in cc.into_remainder().iter_mut().zip(vc.remainder().iter()) {
        let u = *ci - scale * vi;
        *ci = u;
        tail += u * u;
    }
    (s0 + s1) + (s2 + s3) + tail
}

/// Dense row-major matrix of `f64` values.
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}

impl Matrix {
    /// Creates a `rows x cols` matrix filled with zeros.
    pub fn zeros(rows: usize, cols: usize) -> Result<Self> {
        let len = rows
            .checked_mul(cols)
            .ok_or_else(|| LoadfcstError::InvalidParameter {
                name: "dimensions".to_string(),
                reason: format!("matrix size {rows}x{cols} overflows usize"),
            })?;
        Ok(Self {
            rows,
            cols,
            data: vec![0.0; len],
        })
    }

    /// Creates a `rows x cols` matrix from an existing row-major buffer.
    pub fn from_row_major(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self> {
        let expected = rows
            .checked_mul(cols)
            .ok_or_else(|| LoadfcstError::InvalidParameter {
                name: "dimensions".to_string(),
                reason: format!("matrix size {rows}x{cols} overflows usize"),
            })?;
        if data.len() != expected {
            return Err(LoadfcstError::DimensionMismatch {
                context: "Matrix::from_row_major".to_string(),
                expected: format!("{rows}x{cols} ({expected} elements)"),
                actual: format!("{} elements", data.len()),
            });
        }
        Ok(Self { rows, cols, data })
    }

    /// Creates an `n x n` identity matrix.
    pub fn identity(n: usize) -> Result<Self> {
        let mut m = Self::zeros(n, n)?;
        for i in 0..n {
            m.set(i, i, 1.0)?;
        }
        Ok(m)
    }

    /// Returns the number of rows.
    #[inline]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Returns the number of columns.
    #[inline]
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Returns the underlying row-major slice.
    #[inline]
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    /// Returns a mutable reference to the underlying row-major slice.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f64] {
        &mut self.data
    }

    /// Returns a borrowed slice of row `row`.
    pub fn row(&self, row: usize) -> Result<&[f64]> {
        if row >= self.rows {
            return Err(LoadfcstError::DimensionMismatch {
                context: "Matrix::row".to_string(),
                expected: format!("row < {}", self.rows),
                actual: format!("row = {row}"),
            });
        }
        let start = row * self.cols;
        Ok(&self.data[start..start + self.cols])
    }

    /// Reads element `(row, col)` with bounds checking.
    #[inline]
    pub fn get(&self, row: usize, col: usize) -> Result<f64> {
        if row >= self.rows || col >= self.cols {
            return Err(LoadfcstError::DimensionMismatch {
                context: "Matrix::get".to_string(),
                expected: format!("({}, {}) in bounds {}x{}", row, col, self.rows, self.cols),
                actual: format!("out of bounds ({row}, {col})"),
            });
        }
        Ok(self.data[row * self.cols + col])
    }

    /// Sets element `(row, col)` to `value` with bounds checking.
    #[inline]
    pub fn set(&mut self, row: usize, col: usize, value: f64) -> Result<()> {
        if row >= self.rows || col >= self.cols {
            return Err(LoadfcstError::DimensionMismatch {
                context: "Matrix::set".to_string(),
                expected: format!("({}, {}) in bounds {}x{}", row, col, self.rows, self.cols),
                actual: format!("out of bounds ({row}, {col})"),
            });
        }
        self.data[row * self.cols + col] = value;
        Ok(())
    }

    /// Verifies that every element in the matrix is finite (`!NaN && !Inf`).
    pub fn validate_finite(&self, context: &str) -> Result<()> {
        if self.data.iter().any(|v| !v.is_finite()) {
            return Err(LoadfcstError::NonFiniteValue {
                context: context.to_string(),
            });
        }
        Ok(())
    }

    /// Fills all elements of the matrix with `0.0` without reallocating.
    #[inline]
    pub fn fill_zeros(&mut self) {
        self.data.fill(0.0);
    }

    /// Returns the transpose `self^T` using cache-blocked `32 x 32` tiling.
    pub fn transpose(&self) -> Result<Self> {
        let mut out = Self::zeros(self.cols, self.rows)?;
        const TILE: usize = 32;
        for r0 in (0..self.rows).step_by(TILE) {
            let r_end = (r0 + TILE).min(self.rows);
            for c0 in (0..self.cols).step_by(TILE) {
                let c_end = (c0 + TILE).min(self.cols);
                for r in r0..r_end {
                    let row_offset = r * self.cols;
                    for c in c0..c_end {
                        out.data[c * self.rows + r] = self.data[row_offset + c];
                    }
                }
            }
        }
        Ok(out)
    }

    /// Computes matrix-vector product `out = self * x` in place with compensated accumulation.
    pub fn matvec_into(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        if x.len() != self.cols || out.len() != self.rows {
            return Err(LoadfcstError::DimensionMismatch {
                context: "Matrix::matvec_into".to_string(),
                expected: format!("x len {}, out len {}", self.cols, self.rows),
                actual: format!("x len {}, out len {}", x.len(), out.len()),
            });
        }
        for (r, slot) in out.iter_mut().enumerate() {
            let row = &self.data[r * self.cols..(r + 1) * self.cols];
            *slot = dot_product(row, x)?;
        }
        Ok(())
    }

    /// Computes matrix-vector product `out = self * x` in place using 4x-unrolled SIMD reduction.
    pub fn matvec_fast_into(&self, x: &[f64], out: &mut [f64]) -> Result<()> {
        if x.len() != self.cols || out.len() != self.rows {
            return Err(LoadfcstError::DimensionMismatch {
                context: "Matrix::matvec_fast_into".to_string(),
                expected: format!("x len {}, out len {}", self.cols, self.rows),
                actual: format!("x len {}, out len {}", x.len(), out.len()),
            });
        }
        for (r, slot) in out.iter_mut().enumerate() {
            let row = &self.data[r * self.cols..(r + 1) * self.cols];
            *slot = fast_dot_4x(row, x);
        }
        Ok(())
    }

    /// Computes matrix-vector product `self * x` using Neumaier compensated accumulation.
    pub fn matvec(&self, x: &[f64]) -> Result<Vec<f64>> {
        let mut out = vec![0.0; self.rows];
        self.matvec_into(x, &mut out)?;
        Ok(out)
    }

    /// Computes dense matrix-matrix product `self * rhs`, dispatching to a cache-blocked
    /// `64 x 64 x 64` tiled `4 x 8` register micro-kernel when dense dimensions exceed `64`.
    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        if self.cols != rhs.rows {
            return Err(LoadfcstError::DimensionMismatch {
                context: "Matrix::matmul".to_string(),
                expected: format!("rhs rows == {}", self.cols),
                actual: format!("rhs rows == {}", rhs.rows),
            });
        }
        let mut out = Self::zeros(self.rows, rhs.cols)?;
        matmul_into_slices(
            &self.data,
            &rhs.data,
            &mut out.data,
            self.rows,
            self.cols,
            rhs.cols,
        );
        Ok(out)
    }

    /// Computes symmetric Gram matrix `X^T X` (multi-threaded via `std::thread::scope`,
    /// using flat contiguous worker buffers and 4x-unrolled inner updates).
    pub fn xtx(&self, n_threads: usize) -> Result<Self> {
        let p = self.cols;
        let workers = resolve_thread_count(n_threads).min(self.rows.max(1));
        if workers <= 1 || self.rows < 512 {
            let mut gram = Self::zeros(p, p)?;
            for r in 0..self.rows {
                let row = &self.data[r * p..(r + 1) * p];
                for i in 0..p {
                    let xi = row[i];
                    if xi == 0.0 {
                        continue;
                    }
                    let g_row = &mut gram.data[i * p + i..(i + 1) * p];
                    fast_axpy_4x(g_row, xi, &row[i..p]);
                }
            }
            for i in 0..p {
                for j in 0..i {
                    gram.data[i * p + j] = gram.data[j * p + i];
                }
            }
            return Ok(gram);
        }

        let chunk_rows = self.rows.div_ceil(workers);
        let actual_workers = self.rows.div_ceil(chunk_rows);
        let p2 = p * p;
        let mut partials = vec![0.0_f64; actual_workers * p2];

        std::thread::scope(|s| {
            for (w_idx, local) in partials.chunks_exact_mut(p2).enumerate() {
                let start_row = w_idx * chunk_rows;
                let end_row = (start_row + chunk_rows).min(self.rows);
                let slice = &self.data[start_row * p..end_row * p];
                s.spawn(move || {
                    for row in slice.chunks_exact(p) {
                        for i in 0..p {
                            let xi = row[i];
                            if xi == 0.0 {
                                continue;
                            }
                            let l_row = &mut local[i * p + i..(i + 1) * p];
                            fast_axpy_4x(l_row, xi, &row[i..p]);
                        }
                    }
                });
            }
        });

        let mut total = vec![0.0_f64; p2];
        for part in partials.chunks_exact(p2) {
            for i in 0..p {
                let off = i * p + i;
                fast_axpy_4x(&mut total[off..(i + 1) * p], 1.0, &part[off..(i + 1) * p]);
            }
        }
        for i in 0..p {
            for j in 0..i {
                total[i * p + j] = total[j * p + i];
            }
        }
        Self::from_row_major(p, p, total)
    }

    /// Computes weighted Gram matrix `X^T diag(w) X` in place into `gram` without allocating.
    pub fn xtwx_into(&self, weights: &[f64], gram: &mut Self) -> Result<()> {
        if weights.len() != self.rows {
            return Err(LoadfcstError::DimensionMismatch {
                context: "Matrix::xtwx_into(weights)".to_string(),
                expected: format!("weights length {}", self.rows),
                actual: format!("weights length {}", weights.len()),
            });
        }
        let p = self.cols;
        if gram.rows != p || gram.cols != p {
            return Err(LoadfcstError::DimensionMismatch {
                context: "Matrix::xtwx_into(gram)".to_string(),
                expected: format!("{p}x{p}"),
                actual: format!("{}x{}", gram.rows, gram.cols),
            });
        }
        gram.fill_zeros();
        let g = gram.as_mut_slice();
        // Fast register-resident path for small p <= 8 (e.g., HDD/CDD quadratic p = 5 in quantile IPM).
        if p <= 8 {
            let mut acc = [0.0_f64; 64];
            for (r, &w) in weights.iter().enumerate() {
                if w == 0.0 {
                    continue;
                }
                let row = &self.data[r * p..(r + 1) * p];
                for i in 0..p {
                    let wxi = w * row[i];
                    if wxi == 0.0 {
                        continue;
                    }
                    let base = i * p;
                    for j in i..p {
                        acc[base + j] += wxi * row[j];
                    }
                }
            }
            for i in 0..p {
                for j in i..p {
                    let val = acc[i * p + j];
                    g[i * p + j] = val;
                    g[j * p + i] = val;
                }
            }
            return Ok(());
        }
        // Cache-blocked path for dense p > 64.
        if p > 64 && self.rows >= 64 {
            const RB: usize = 64;
            let mut w_block = [0.0_f64; RB];
            for r0 in (0..self.rows).step_by(RB) {
                let rb = (self.rows - r0).min(RB);
                w_block[..rb].copy_from_slice(&weights[r0..r0 + rb]);
                for (r, &w) in w_block.iter().enumerate().take(rb) {
                    if w == 0.0 {
                        continue;
                    }
                    let row = &self.data[(r0 + r) * p..(r0 + r + 1) * p];
                    for i in 0..p {
                        let wxi = w * row[i];
                        if wxi == 0.0 {
                            continue;
                        }
                        fast_axpy_4x(&mut g[i * p + i..(i + 1) * p], wxi, &row[i..p]);
                    }
                }
            }
        } else {
            for (r, &w) in weights.iter().enumerate() {
                if w == 0.0 {
                    continue;
                }
                let row = &self.data[r * p..(r + 1) * p];
                for i in 0..p {
                    let wxi = w * row[i];
                    if wxi == 0.0 {
                        continue;
                    }
                    let g_row = &mut g[i * p + i..(i + 1) * p];
                    fast_axpy_4x(g_row, wxi, &row[i..p]);
                }
            }
        }
        for i in 0..p {
            for j in 0..i {
                g[i * p + j] = g[j * p + i];
            }
        }
        Ok(())
    }

    /// Computes weighted Gram matrix `X^T diag(w) X`.
    pub fn xtwx(&self, weights: &[f64]) -> Result<Self> {
        let mut gram = Self::zeros(self.cols, self.cols)?;
        self.xtwx_into(weights, &mut gram)?;
        Ok(gram)
    }

    /// Computes `out = X^T y` in place using Neumaier compensated summation (zero allocations).
    pub fn xty_into(&self, y: &[f64], out: &mut [f64]) -> Result<()> {
        if y.len() != self.rows || out.len() != self.cols {
            return Err(LoadfcstError::DimensionMismatch {
                context: "Matrix::xty_into".to_string(),
                expected: format!("y len {}, out len {}", self.rows, self.cols),
                actual: format!("y len {}, out len {}", y.len(), out.len()),
            });
        }
        out.fill(0.0);
        // Process in 64-row blocks on stack buffers (zero heap allocations for all p <= 512)
        // with SIMD-friendly accumulation + branchless TwoSum block fold.
        let p = self.cols;
        if p > 0 && p <= 512 {
            let mut block_acc = [0.0_f64; 512];
            let mut comp = [0.0_f64; 512];
            if p <= 8 {
                for chunk_start in (0..self.rows).step_by(64) {
                    let chunk_end = (chunk_start + 64).min(self.rows);
                    block_acc[..p].fill(0.0);
                    for (r, &yr) in y[chunk_start..chunk_end].iter().enumerate() {
                        if yr == 0.0 {
                            continue;
                        }
                        let row = &self.data[(chunk_start + r) * p..(chunk_start + r + 1) * p];
                        for j in 0..p {
                            block_acc[j] += yr * row[j];
                        }
                    }
                    for j in 0..p {
                        two_sum_step(&mut out[j], &mut comp[j], block_acc[j]);
                    }
                }
            } else {
                for chunk_start in (0..self.rows).step_by(64) {
                    let chunk_end = (chunk_start + 64).min(self.rows);
                    block_acc[..p].fill(0.0);
                    for (r, &yr) in y[chunk_start..chunk_end].iter().enumerate() {
                        if yr == 0.0 {
                            continue;
                        }
                        let row = &self.data[(chunk_start + r) * p..(chunk_start + r + 1) * p];
                        fast_axpy_4x(&mut block_acc[..p], yr, row);
                    }
                    for j in 0..p {
                        two_sum_step(&mut out[j], &mut comp[j], block_acc[j]);
                    }
                }
            }
            for j in 0..p {
                out[j] += comp[j];
            }
            return Ok(());
        }
        let mut comp = vec![0.0_f64; p];
        for (r, &yr) in y.iter().enumerate() {
            if yr == 0.0 {
                continue;
            }
            let row = &self.data[r * p..(r + 1) * p];
            fast_two_sum_axpy_4x(out, &mut comp, yr, row);
        }
        for j in 0..p {
            out[j] += comp[j];
        }
        Ok(())
    }

    /// Computes `X^T y` using Neumaier compensated summation.
    pub fn xty(&self, y: &[f64]) -> Result<Vec<f64>> {
        let mut sum = vec![0.0_f64; self.cols];
        self.xty_into(y, &mut sum)?;
        Ok(sum)
    }

    /// Horizontally concatenates `self` (`n x p1`) and `other` (`n x p2`) into `n x (p1 + p2)`.
    pub fn hstack(&self, other: &Self) -> Result<Self> {
        if self.rows != other.rows {
            return Err(LoadfcstError::DimensionMismatch {
                context: "Matrix::hstack".to_string(),
                expected: format!("{} rows", self.rows),
                actual: format!("{} rows", other.rows),
            });
        }
        let total_cols = self.cols + other.cols;
        let mut out = Self::zeros(self.rows, total_cols)?;
        for r in 0..self.rows {
            let dst = &mut out.data[r * total_cols..(r + 1) * total_cols];
            dst[..self.cols].copy_from_slice(&self.data[r * self.cols..(r + 1) * self.cols]);
            dst[self.cols..].copy_from_slice(&other.data[r * other.cols..(r + 1) * other.cols]);
        }
        Ok(out)
    }

    /// Vertically concatenates `self` (`n1 x p`) and `other` (`n2 x p`) into `(n1 + n2) x p`.
    pub fn vstack(&self, other: &Self) -> Result<Self> {
        if self.cols != other.cols {
            return Err(LoadfcstError::DimensionMismatch {
                context: "Matrix::vstack".to_string(),
                expected: format!("{} cols", self.cols),
                actual: format!("{} cols", other.cols),
            });
        }
        let mut data = Vec::with_capacity(self.data.len() + other.data.len());
        data.extend_from_slice(&self.data);
        data.extend_from_slice(&other.data);
        Self::from_row_major(self.rows + other.rows, self.cols, data)
    }

    /// Computes elementwise addition `self + rhs`.
    pub fn add(&self, rhs: &Self) -> Result<Self> {
        if self.rows != rhs.rows || self.cols != rhs.cols {
            return Err(LoadfcstError::DimensionMismatch {
                context: "Matrix::add".to_string(),
                expected: format!("{}x{}", self.rows, self.cols),
                actual: format!("{}x{}", rhs.rows, rhs.cols),
            });
        }
        let data = self
            .data
            .iter()
            .zip(rhs.data.iter())
            .map(|(&a, &b)| a + b)
            .collect();
        Self::from_row_major(self.rows, self.cols, data)
    }

    /// Returns a scaled copy `alpha * self`.
    pub fn scale(&self, alpha: f64) -> Result<Self> {
        if !alpha.is_finite() {
            return Err(LoadfcstError::NonFiniteValue {
                context: "Matrix::scale".to_string(),
            });
        }
        let data = self.data.iter().map(|&v| v * alpha).collect();
        Self::from_row_major(self.rows, self.cols, data)
    }

    /// Symmetrizes a square matrix in place via `0.5 * (A + A^T)`.
    pub fn symmetrize_in_place(&mut self) -> Result<()> {
        if self.rows != self.cols {
            return Err(LoadfcstError::DimensionMismatch {
                context: "Matrix::symmetrize_in_place".to_string(),
                expected: "square matrix".to_string(),
                actual: format!("{}x{}", self.rows, self.cols),
            });
        }
        let n = self.rows;
        for i in 0..n {
            for j in (i + 1)..n {
                let avg = 0.5 * (self.data[i * n + j] + self.data[j * n + i]);
                self.data[i * n + j] = avg;
                self.data[j * n + i] = avg;
            }
        }
        Ok(())
    }

    /// Computes the trace of a square matrix.
    pub fn trace(&self) -> Result<f64> {
        if self.rows != self.cols {
            return Err(LoadfcstError::DimensionMismatch {
                context: "Matrix::trace".to_string(),
                expected: "square matrix".to_string(),
                actual: format!("{}x{}", self.rows, self.cols),
            });
        }
        let diag: Vec<f64> = (0..self.rows)
            .map(|i| self.data[i * self.cols + i])
            .collect();
        Ok(neumaier_sum(&diag))
    }
}

/// Parallel row-tiled dense matrix-matrix multiplication `c = a * b` using `std::thread::scope`.
pub(crate) fn matmul_into_slices_threads(
    a: &[f64],
    b: &[f64],
    c: &mut [f64],
    m: usize,
    k: usize,
    n: usize,
    workers: usize,
) {
    if workers < 2 || m < 64 || k < 64 || n < 64 {
        matmul_into_slices(a, b, c, m, k, n);
        return;
    }
    let eff_workers = workers.min(m / 16).max(1);
    if eff_workers < 2 {
        matmul_into_slices(a, b, c, m, k, n);
        return;
    }
    let chunk_r = m.div_ceil(eff_workers);
    std::thread::scope(|s| {
        for (c_idx, c_chunk) in c.chunks_mut(chunk_r * n).enumerate() {
            let i_start = c_idx * chunk_r;
            let mb = c_chunk.len() / n;
            let a_chunk = &a[i_start * k..(i_start + mb) * k];
            s.spawn(move || {
                matmul_into_slices(a_chunk, b, c_chunk, mb, k, n);
            });
        }
    });
}

/// Dense matrix-matrix multiplication `c = a * b` (`m x k` times `k x n`) into zeroed `c`.
/// Uses a `64 x 64 x 64` cache-blocked `4 x 8` register-tiled micro-kernel with L1-packed `B`
/// panels when dense dimensions exceed `64`, and zero-skipping 4x-unrolled AXPY for smaller/skinny shapes.
pub(crate) fn matmul_into_slices(
    a: &[f64],
    b: &[f64],
    c: &mut [f64],
    m: usize,
    k: usize,
    n: usize,
) {
    if m == 0 || k == 0 || n == 0 {
        return;
    }
    if (m > 64 || k > 64 || n > 64) && m >= 32 && k >= 32 && n >= 32 {
        const MC: usize = 64;
        const KC: usize = 64;
        const NC: usize = 64;
        let mut b_pack = [0.0_f64; KC * NC];

        for j0 in (0..n).step_by(NC) {
            let jb = (n - j0).min(NC);
            for k0 in (0..k).step_by(KC) {
                let kb = (k - k0).min(KC);
                // Pack B[k0..k0+kb, j0..j0+jb] into contiguous L1-resident panel (stride jb).
                for kk in 0..kb {
                    let src = &b[(k0 + kk) * n + j0..(k0 + kk) * n + j0 + jb];
                    b_pack[kk * jb..(kk + 1) * jb].copy_from_slice(src);
                }

                for i0 in (0..m).step_by(MC) {
                    let ib = (m - i0).min(MC);
                    let mut ii = 0_usize;
                    while ii + 4 <= ib {
                        let r0 = i0 + ii;
                        let r1 = r0 + 1;
                        let r2 = r0 + 2;
                        let r3 = r0 + 3;
                        let mut jj = 0_usize;
                        while jj + 8 <= jb {
                            let mut c0 = [0.0_f64; 8];
                            let mut c1 = [0.0_f64; 8];
                            let mut c2 = [0.0_f64; 8];
                            let mut c3 = [0.0_f64; 8];
                            c0.copy_from_slice(&c[r0 * n + j0 + jj..r0 * n + j0 + jj + 8]);
                            c1.copy_from_slice(&c[r1 * n + j0 + jj..r1 * n + j0 + jj + 8]);
                            c2.copy_from_slice(&c[r2 * n + j0 + jj..r2 * n + j0 + jj + 8]);
                            c3.copy_from_slice(&c[r3 * n + j0 + jj..r3 * n + j0 + jj + 8]);

                            for kk in 0..kb {
                                let bp = &b_pack[kk * jb + jj..kk * jb + jj + 8];
                                let a0 = a[r0 * k + k0 + kk];
                                let a1 = a[r1 * k + k0 + kk];
                                let a2 = a[r2 * k + k0 + kk];
                                let a3 = a[r3 * k + k0 + kk];
                                for l in 0..8 {
                                    let bv = bp[l];
                                    c0[l] += a0 * bv;
                                    c1[l] += a1 * bv;
                                    c2[l] += a2 * bv;
                                    c3[l] += a3 * bv;
                                }
                            }
                            c[r0 * n + j0 + jj..r0 * n + j0 + jj + 8].copy_from_slice(&c0);
                            c[r1 * n + j0 + jj..r1 * n + j0 + jj + 8].copy_from_slice(&c1);
                            c[r2 * n + j0 + jj..r2 * n + j0 + jj + 8].copy_from_slice(&c2);
                            c[r3 * n + j0 + jj..r3 * n + j0 + jj + 8].copy_from_slice(&c3);
                            jj += 8;
                        }
                        if jj < jb {
                            let rem = jb - jj;
                            for r in r0..r0 + 4 {
                                let c_slice = &mut c[r * n + j0 + jj..r * n + j0 + jb];
                                for kk in 0..kb {
                                    let aik = a[r * k + k0 + kk];
                                    if aik != 0.0 {
                                        let bp = &b_pack[kk * jb + jj..kk * jb + jj + rem];
                                        for l in 0..rem {
                                            c_slice[l] += aik * bp[l];
                                        }
                                    }
                                }
                            }
                        }
                        ii += 4;
                    }
                    while ii < ib {
                        let r = i0 + ii;
                        let c_slice = &mut c[r * n + j0..r * n + j0 + jb];
                        for kk in 0..kb {
                            let aik = a[r * k + k0 + kk];
                            if aik != 0.0 {
                                fast_axpy_4x(c_slice, aik, &b_pack[kk * jb..(kk + 1) * jb]);
                            }
                        }
                        ii += 1;
                    }
                }
            }
        }
        return;
    }

    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        let c_row = &mut c[i * n..(i + 1) * n];
        for (kk, &aik) in a_row.iter().enumerate() {
            if aik == 0.0 {
                continue;
            }
            let b_row = &b[kk * n..(kk + 1) * n];
            fast_axpy_4x(c_row, aik, b_row);
        }
    }
}

/// Column-pivoted Householder QR factorization `X * Pi = Q * R`.
#[derive(Debug, Clone)]
pub struct QrDecomposition {
    /// Number of rows `n` of the original matrix.
    pub rows: usize,
    /// Number of columns `p` of the original matrix.
    pub cols: usize,
    /// Upper-triangular factor `R` (`r_rows x p`) stored densely.
    pub r_factor: Matrix,
    /// Implicit Householder reflectors stored below the diagonal.
    pub reflectors: Matrix,
    /// Householder scalar weights `beta_j = 2 / (v_j' v_j)`.
    pub tau: Vec<f64>,
    /// Column permutation vector mapping permuted index `k` to original column `perm[k]`.
    pub perm: Vec<usize>,
    /// Numerical rank determined by `|R_jj| > max(n, p) * eps * |R_00|`.
    pub rank: usize,
}

impl QrDecomposition {
    /// Applies `Q^T * b` in place using the implicit Householder reflectors without forming `Q`.
    pub fn apply_qt_vec(&self, b: &[f64]) -> Result<Vec<f64>> {
        if b.len() != self.rows {
            return Err(LoadfcstError::DimensionMismatch {
                context: "QrDecomposition::apply_qt_vec".to_string(),
                expected: format!("vector length {}", self.rows),
                actual: format!("vector length {}", b.len()),
            });
        }
        let mut qtb = b.to_vec();
        let k_max = self.tau.len();
        let p = self.cols;
        let refl = self.reflectors.as_slice();
        for k in 0..k_max {
            let tau_k = self.tau[k];
            if tau_k == 0.0 {
                continue;
            }
            // v_k has v_k[k] = 1.0 and v_k[i] = refl[i, k] for i > k.
            let mut dot = qtb[k];
            let mut c = 0.0_f64;
            for i in (k + 1)..self.rows {
                let term = refl[i * p + k] * qtb[i];
                let t = dot + term;
                if dot.abs() >= term.abs() {
                    c += (dot - t) + term;
                } else {
                    c += (term - t) + dot;
                }
                dot = t;
            }
            let scale = tau_k * (dot + c);
            qtb[k] -= scale;
            for i in (k + 1)..self.rows {
                qtb[i] -= scale * refl[i * p + k];
            }
        }
        Ok(qtb)
    }

    /// Extracts the orthonormal basis transpose `Q_1^T` (`rank x rows`) spanning the active
    /// column space of `X` using the implicit Householder reflectors.
    pub fn thin_q_transpose(&self) -> Vec<f64> {
        let n = self.rows;
        let p = self.cols;
        let r = self.rank;
        let refl = self.reflectors.as_slice();
        let mut qt = vec![0.0_f64; r * n];
        for c in 0..r {
            let col = &mut qt[c * n..(c + 1) * n];
            col[c] = 1.0;
            // Apply H_0 H_1 ... H_c e_c in reverse order k = c..=0 (H_k e_c = e_c for k > c).
            for k in (0..=c).rev() {
                let tau_k = self.tau[k];
                if tau_k == 0.0 {
                    continue;
                }
                let mut dot = col[k];
                let mut comp = 0.0_f64;
                for i in (k + 1)..n {
                    let term = refl[i * p + k] * col[i];
                    let t = dot + term;
                    if dot.abs() >= term.abs() {
                        comp += (dot - t) + term;
                    } else {
                        comp += (term - t) + dot;
                    }
                    dot = t;
                }
                let scale = tau_k * (dot + comp);
                col[k] -= scale;
                for i in (k + 1)..n {
                    col[i] -= scale * refl[i * p + k];
                }
            }
        }
        qt
    }

    /// Solves the least-squares problem `min ||X * beta - y||_2` using the active rank `r`.
    /// Dropped collinear columns receive coefficient `0.0`.
    pub fn solve_least_squares(&self, y: &[f64]) -> Result<Vec<f64>> {
        let qtb = self.apply_qt_vec(y)?;
        let r = self.rank;
        let p = self.cols;
        let mut z = vec![0.0_f64; r];
        let r_data = self.r_factor.as_slice();
        for i in (0..r).rev() {
            let mut sum = qtb[i];
            for j in (i + 1)..r {
                sum -= r_data[i * p + j] * z[j];
            }
            let diag = r_data[i * p + i];
            if diag == 0.0 || !diag.is_finite() {
                return Err(LoadfcstError::SingularMatrix {
                    context: "QrDecomposition::solve_least_squares".to_string(),
                });
            }
            z[i] = sum / diag;
        }
        let mut beta = vec![0.0_f64; p];
        for i in 0..r {
            beta[self.perm[i]] = z[i];
        }
        Ok(beta)
    }

    /// Computes `(X^T X)^{-1}` on the active full-rank column subset, placing zeros in
    /// rows and columns corresponding to dropped collinear columns.
    pub fn gram_inverse(&self) -> Result<Matrix> {
        let r = self.rank;
        let p = self.cols;
        let r_data = self.r_factor.as_slice();

        // Compute R_{11}^{-1} (r x r upper triangular).
        let mut r_inv = vec![0.0_f64; r * r];
        for i in (0..r).rev() {
            let diag = r_data[i * p + i];
            if diag == 0.0 || !diag.is_finite() {
                return Err(LoadfcstError::SingularMatrix {
                    context: "QrDecomposition::gram_inverse".to_string(),
                });
            }
            r_inv[i * r + i] = 1.0 / diag;
            for j in (i + 1)..r {
                let mut sum = 0.0_f64;
                for k in (i + 1)..=j {
                    sum += r_data[i * p + k] * r_inv[k * r + j];
                }
                r_inv[i * r + j] = -sum / diag;
            }
        }

        // (R_{11}^T R_{11})^{-1} = R_{11}^{-1} * (R_{11}^{-1})^T.
        let mut out = Matrix::zeros(p, p)?;
        let out_data = out.as_mut_slice();
        for i in 0..r {
            let orig_i = self.perm[i];
            for j in i..r {
                let orig_j = self.perm[j];
                let mut sum = 0.0_f64;
                let mut c = 0.0_f64;
                for k in j..r {
                    let term = r_inv[i * r + k] * r_inv[j * r + k];
                    let t = sum + term;
                    if sum.abs() >= term.abs() {
                        c += (sum - t) + term;
                    } else {
                        c += (term - t) + sum;
                    }
                    sum = t;
                }
                let val = sum + c;
                out_data[orig_i * p + orig_j] = val;
                out_data[orig_j * p + orig_i] = val;
            }
        }
        Ok(out)
    }
}

/// Lower-triangular Cholesky decomposition `A = L * L^T` for SPD matrices.
#[derive(Debug, Clone)]
pub struct CholeskyDecomposition {
    /// Lower-triangular factor `L` (`p x p`).
    pub lower: Matrix,
}

impl CholeskyDecomposition {
    /// Solves `L * y = b` by forward substitution.
    pub fn solve_lower(&self, b: &[f64]) -> Result<Vec<f64>> {
        let n = self.lower.rows();
        if b.len() != n {
            return Err(LoadfcstError::DimensionMismatch {
                context: "CholeskyDecomposition::solve_lower".to_string(),
                expected: format!("length {n}"),
                actual: format!("length {}", b.len()),
            });
        }
        let l = self.lower.as_slice();
        let mut y = vec![0.0_f64; n];
        for i in 0..n {
            let row = &l[i * n..i * n + i];
            let sum = b[i] - fast_dot_4x(row, &y[..i]);
            let diag = l[i * n + i];
            if diag == 0.0 || !diag.is_finite() {
                return Err(LoadfcstError::SingularMatrix {
                    context: "CholeskyDecomposition::solve_lower".to_string(),
                });
            }
            y[i] = sum / diag;
        }
        Ok(y)
    }

    /// Solves `L^T * x = y` by backward substitution.
    pub fn solve_upper_transpose(&self, y: &[f64]) -> Result<Vec<f64>> {
        let n = self.lower.rows();
        if y.len() != n {
            return Err(LoadfcstError::DimensionMismatch {
                context: "CholeskyDecomposition::solve_upper_transpose".to_string(),
                expected: format!("length {n}"),
                actual: format!("length {}", y.len()),
            });
        }
        let l = self.lower.as_slice();
        let mut x = vec![0.0_f64; n];
        for i in (0..n).rev() {
            let mut sum = y[i];
            for j in (i + 1)..n {
                sum -= l[j * n + i] * x[j];
            }
            let diag = l[i * n + i];
            if diag == 0.0 || !diag.is_finite() {
                return Err(LoadfcstError::SingularMatrix {
                    context: "CholeskyDecomposition::solve_upper_transpose".to_string(),
                });
            }
            x[i] = sum / diag;
        }
        Ok(x)
    }

    /// Solves the SPD linear system `A * x = b` in place using workspace `y_ws` (zero allocations).
    pub fn solve_into(&self, b: &[f64], y_ws: &mut [f64], x_out: &mut [f64]) -> Result<()> {
        let n = self.lower.rows();
        if b.len() != n || y_ws.len() != n || x_out.len() != n {
            return Err(LoadfcstError::DimensionMismatch {
                context: "CholeskyDecomposition::solve_into".to_string(),
                expected: format!("lengths {n}"),
                actual: format!("b={}, y_ws={}, x_out={}", b.len(), y_ws.len(), x_out.len()),
            });
        }
        let l = self.lower.as_slice();
        for i in 0..n {
            let row = &l[i * n..i * n + i];
            let sum = b[i] - fast_dot_4x(row, &y_ws[..i]);
            let diag = l[i * n + i];
            if diag == 0.0 || !diag.is_finite() {
                return Err(LoadfcstError::SingularMatrix {
                    context: "CholeskyDecomposition::solve_into(lower)".to_string(),
                });
            }
            y_ws[i] = sum / diag;
        }
        for i in (0..n).rev() {
            let mut sum = y_ws[i];
            for j in (i + 1)..n {
                sum -= l[j * n + i] * x_out[j];
            }
            let diag = l[i * n + i];
            if diag == 0.0 || !diag.is_finite() {
                return Err(LoadfcstError::SingularMatrix {
                    context: "CholeskyDecomposition::solve_into(upper)".to_string(),
                });
            }
            x_out[i] = sum / diag;
        }
        Ok(())
    }

    /// Solves the SPD linear system `A * x = b`.
    pub fn solve(&self, b: &[f64]) -> Result<Vec<f64>> {
        let y = self.solve_lower(b)?;
        self.solve_upper_transpose(&y)
    }

    /// Computes the exact symmetric inverse `A^{-1} = (L^{-1})^T L^{-1}` reusing workspaces.
    pub fn inverse(&self) -> Result<Matrix> {
        let n = self.lower.rows();
        let mut inv = Matrix::zeros(n, n)?;
        let inv_data = inv.as_mut_slice();
        let mut e = vec![0.0_f64; n];
        let mut y_ws = vec![0.0_f64; n];
        let mut x_out = vec![0.0_f64; n];
        for col in 0..n {
            e[col] = 1.0;
            self.solve_into(&e, &mut y_ws, &mut x_out)?;
            e[col] = 0.0;
            for row in 0..n {
                inv_data[row * n + col] = x_out[row];
            }
        }
        inv.symmetrize_in_place()?;
        Ok(inv)
    }

    /// Computes `log(det(A)) = 2 * sum_i ln(L_ii)`.
    pub fn log_det(&self) -> f64 {
        let n = self.lower.rows();
        let l = self.lower.as_slice();
        let terms: Vec<f64> = (0..n).map(|i| l[i * n + i].ln()).collect();
        2.0 * neumaier_sum(&terms)
    }
}

/// LU decomposition with partial pivoting `P * A = L * U`.
#[derive(Debug, Clone)]
pub struct LuDecomposition {
    /// Combined `L` (unit lower) and `U` (upper) factor matrix (`p x p`).
    pub lu: Matrix,
    /// Row pivot permutation indices.
    pub pivot: Vec<usize>,
    /// Parity of row swaps (`+1` or `-1`) for determinant sign.
    pub sign: i8,
}

impl LuDecomposition {
    /// Solves the linear system `A * x = b` in place into `x_out` (zero allocations).
    pub fn solve_into(&self, b: &[f64], x_out: &mut [f64]) -> Result<()> {
        let n = self.lu.rows();
        if b.len() != n || x_out.len() != n {
            return Err(LoadfcstError::DimensionMismatch {
                context: "LuDecomposition::solve_into".to_string(),
                expected: format!("length {n}"),
                actual: format!("b={}, x_out={}", b.len(), x_out.len()),
            });
        }
        let lu = self.lu.as_slice();
        for i in 0..n {
            x_out[i] = b[self.pivot[i]];
        }
        // Forward solve L * y = P * b (unit diagonal).
        for i in 0..n {
            let row = &lu[i * n..i * n + i];
            x_out[i] -= fast_dot_4x(row, &x_out[..i]);
        }
        // Backward solve U * x = y.
        for i in (0..n).rev() {
            let mut sum = x_out[i];
            if i + 1 < n {
                sum -= fast_dot_4x(&lu[i * n + i + 1..(i + 1) * n], &x_out[i + 1..n]);
            }
            let diag = lu[i * n + i];
            if diag == 0.0 || !diag.is_finite() {
                return Err(LoadfcstError::SingularMatrix {
                    context: "LuDecomposition::solve_into".to_string(),
                });
            }
            x_out[i] = sum / diag;
        }
        Ok(())
    }

    /// Solves the linear system `A * x = b`.
    pub fn solve(&self, b: &[f64]) -> Result<Vec<f64>> {
        let mut x = vec![0.0_f64; self.lu.rows()];
        self.solve_into(b, &mut x)?;
        Ok(x)
    }

    /// Computes the determinant `det(A)`.
    pub fn det(&self) -> f64 {
        let n = self.lu.rows();
        let lu = self.lu.as_slice();
        let mut prod = f64::from(self.sign);
        for i in 0..n {
            prod *= lu[i * n + i];
        }
        prod
    }

    /// Computes the matrix inverse `A^{-1}` reusing workspace buffers.
    pub fn inverse(&self) -> Result<Matrix> {
        let n = self.lu.rows();
        let mut inv = Matrix::zeros(n, n)?;
        let inv_data = inv.as_mut_slice();
        let mut e = vec![0.0_f64; n];
        let mut x = vec![0.0_f64; n];
        for col in 0..n {
            e[col] = 1.0;
            self.solve_into(&e, &mut x)?;
            e[col] = 0.0;
            for row in 0..n {
                inv_data[row * n + col] = x[row];
            }
        }
        Ok(inv)
    }
}

/// Symmetric eigendecomposition `A = V * diag(eigenvalues) * V^T`.
#[derive(Debug, Clone)]
pub struct EigenDecomposition {
    /// Eigenvalues sorted in descending order.
    pub eigenvalues: Vec<f64>,
    /// Orthonormal eigenvectors stored as columns of `V`.
    pub eigenvectors: Matrix,
}

/// Result of ordinary or penalized least-squares estimation.
#[derive(Debug, Clone)]
pub struct OlsSolution {
    /// Estimated regression coefficients `beta_hat` of length `p`.
    pub coefficients: Vec<f64>,
    /// Fitted values `y_hat = X * beta_hat` of length `n`.
    pub fitted: Vec<f64>,
    /// Residuals `e_hat = y - y_hat` of length `n`.
    pub residuals: Vec<f64>,
    /// Numerical rank `r <= p`.
    pub rank: usize,
    /// Residual degrees of freedom `n - r`.
    pub df_resid: usize,
    /// Unbiased residual variance `sigma^2 = RSS / (n - r)`.
    pub sigma2: f64,
    /// Residual sum of squares `sum(e_hat^2)`.
    pub rss: f64,
    /// Coefficient of determination `R^2`.
    pub r_squared: f64,
    /// Adjusted coefficient of determination.
    pub adj_r_squared: f64,
    /// Bread matrix `(X'X)^{-1}` (or generalized inverse on full-rank subset).
    pub xtx_inv: Matrix,
    /// Indices of columns dropped due to numerical collinearity.
    pub dropped_columns: Vec<usize>,
}

#[inline]
pub(crate) fn neumaier_add_step(sum: &mut f64, c: &mut f64, x: f64) {
    let t = *sum + x;
    if sum.abs() >= x.abs() {
        *c += (*sum - t) + x;
    } else {
        *c += (x - t) + *sum;
    }
    *sum = t;
}

/// Neumaier-Kahan 4x-unrolled compensated summation for IEEE-754 accuracy over long series.
#[inline]
pub fn neumaier_sum(values: &[f64]) -> f64 {
    let mut s0 = 0.0_f64;
    let mut c0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut c1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut c2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let mut c3 = 0.0_f64;

    let mut chunks = values.chunks_exact(4);
    for ch in chunks.by_ref() {
        neumaier_add_step(&mut s0, &mut c0, ch[0]);
        neumaier_add_step(&mut s1, &mut c1, ch[1]);
        neumaier_add_step(&mut s2, &mut c2, ch[2]);
        neumaier_add_step(&mut s3, &mut c3, ch[3]);
    }

    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for x in [s0, s1, s2, s3, c0, c1, c2, c3] {
        neumaier_add_step(&mut sum, &mut comp, x);
    }
    for &x in chunks.remainder() {
        neumaier_add_step(&mut sum, &mut comp, x);
    }
    sum + comp
}

/// Classic Kahan compensated summation.
#[inline]
pub fn kahan_sum(values: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    let mut c = 0.0_f64;
    for &x in values {
        let y = x - c;
        let t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
    sum
}

/// 4x-unrolled branchless TwoSum compensated inner product `a^T b`.
pub fn dot_product(a: &[f64], b: &[f64]) -> Result<f64> {
    if a.len() != b.len() {
        return Err(LoadfcstError::DimensionMismatch {
            context: "dot_product".to_string(),
            expected: format!("length {}", a.len()),
            actual: format!("length {}", b.len()),
        });
    }
    let mut s0 = 0.0_f64;
    let mut c0 = 0.0_f64;
    let mut s1 = 0.0_f64;
    let mut c1 = 0.0_f64;
    let mut s2 = 0.0_f64;
    let mut c2 = 0.0_f64;
    let mut s3 = 0.0_f64;
    let mut c3 = 0.0_f64;

    let mut ac = a.chunks_exact(4);
    let mut bc = b.chunks_exact(4);
    for (ca, cb) in ac.by_ref().zip(bc.by_ref()) {
        two_sum_step(&mut s0, &mut c0, ca[0] * cb[0]);
        two_sum_step(&mut s1, &mut c1, ca[1] * cb[1]);
        two_sum_step(&mut s2, &mut c2, ca[2] * cb[2]);
        two_sum_step(&mut s3, &mut c3, ca[3] * cb[3]);
    }

    let mut sum = 0.0_f64;
    let mut comp = 0.0_f64;
    for x in [s0, s1, s2, s3, c0, c1, c2, c3] {
        two_sum_step(&mut sum, &mut comp, x);
    }
    for (&ax, &bx) in ac.remainder().iter().zip(bc.remainder().iter()) {
        two_sum_step(&mut sum, &mut comp, ax * bx);
    }
    Ok(sum + comp)
}

/// Numerically stable `log(sum(exp(x_i)))`.
pub fn log_sum_exp(values: &[f64]) -> Result<f64> {
    if values.is_empty() {
        return Err(LoadfcstError::InsufficientObservations {
            required: 1,
            actual: 0,
        });
    }
    let mut max_val = f64::NEG_INFINITY;
    for &v in values {
        if !v.is_finite() {
            return Err(LoadfcstError::NonFiniteValue {
                context: "log_sum_exp".to_string(),
            });
        }
        if v > max_val {
            max_val = v;
        }
    }
    let mut sum = 0.0_f64;
    let mut c = 0.0_f64;
    for &v in values {
        let term = (v - max_val).exp();
        let t = sum + term;
        if sum.abs() >= term.abs() {
            c += (sum - t) + term;
        } else {
            c += (term - t) + sum;
        }
        sum = t;
    }
    Ok(max_val + (sum + c).ln())
}

/// Welford single-pass online mean and variance accumulator.
#[derive(Debug, Clone, Default)]
pub struct WelfordAccumulator {
    count: usize,
    mean: f64,
    m2: f64,
}

impl WelfordAccumulator {
    /// Creates an empty accumulator.
    pub fn new() -> Self {
        Self::default()
    }

    /// Updates the accumulator with a single observation.
    #[inline]
    pub fn push(&mut self, value: f64) -> Result<()> {
        if !value.is_finite() {
            return Err(LoadfcstError::NonFiniteValue {
                context: "WelfordAccumulator::push".to_string(),
            });
        }
        self.count += 1;
        let delta = value - self.mean;
        self.mean += delta / (self.count as f64);
        let delta2 = value - self.mean;
        self.m2 += delta * delta2;
        Ok(())
    }

    /// Returns the number of accumulated samples.
    #[inline]
    pub fn count(&self) -> usize {
        self.count
    }

    /// Returns the sample mean, or `None` if empty.
    #[inline]
    pub fn mean(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some(self.mean)
        }
    }

    /// Returns the unbiased sample variance (`M2 / (n - 1)`), or `None` if `n < 2`.
    #[inline]
    pub fn sample_variance(&self) -> Option<f64> {
        if self.count < 2 {
            None
        } else {
            Some(self.m2 / ((self.count - 1) as f64))
        }
    }

    /// Returns the population variance (`M2 / n`), or `None` if empty.
    #[inline]
    pub fn population_variance(&self) -> Option<f64> {
        if self.count == 0 {
            None
        } else {
            Some(self.m2 / (self.count as f64))
        }
    }

    /// Returns the unbiased sample standard deviation.
    #[inline]
    pub fn sample_std(&self) -> Option<f64> {
        self.sample_variance().map(f64::sqrt)
    }
}

/// Transposes row-major `x` (`n x p`) into contiguous column-major `col_data` (`p * n`) using
/// cache-blocked `32 x 32` tiles.
fn transpose_to_col_major(x_slice: &[f64], n: usize, p: usize, col_data: &mut [f64]) {
    const TILE: usize = 32;
    for r0 in (0..n).step_by(TILE) {
        let r_end = (r0 + TILE).min(n);
        for c0 in (0..p).step_by(TILE) {
            let c_end = (c0 + TILE).min(p);
            for r in r0..r_end {
                let row = &x_slice[r * p..r * p + c_end];
                for (c, &val) in row.iter().enumerate().skip(c0) {
                    col_data[c * n + r] = val;
                }
            }
        }
    }
}

#[inline]
fn swap_col_slices(col_data: &mut [f64], n: usize, c1: usize, c2: usize) {
    if c1 == c2 {
        return;
    }
    let (lo, hi) = if c1 < c2 { (c1, c2) } else { (c2, c1) };
    let (left, right) = col_data.split_at_mut(hi * n);
    left[lo * n..(lo + 1) * n].swap_with_slice(&mut right[..n]);
}

/// Computes a column-pivoted Householder QR factorization `X * Pi = Q * R` using a single
/// contiguous column-major `Vec<f64>` buffer and 4x-unrolled Householder updates.
pub fn qr_pivoted(x: &Matrix) -> Result<QrDecomposition> {
    let n = x.rows();
    let p = x.cols();
    if n == 0 || p == 0 {
        return Err(LoadfcstError::InsufficientObservations {
            required: 1,
            actual: 0,
        });
    }
    x.validate_finite("qr_pivoted")?;

    let mut col_data = vec![0.0_f64; p * n];
    transpose_to_col_major(x.as_slice(), n, p, &mut col_data);

    let mut perm: Vec<usize> = (0..p).collect();
    let mut col_norms_sq: Vec<f64> = col_data.chunks_exact(n).map(fast_norm_sq_4x).collect();
    let k_max = n.min(p);
    let mut tau = vec![0.0_f64; k_max];

    for k in 0..k_max {
        let mut pivot_col = k;
        let mut max_norm_sq = col_norms_sq[k];
        for (j, &norm_sq_j) in col_norms_sq.iter().enumerate().skip(k + 1) {
            if norm_sq_j > max_norm_sq {
                max_norm_sq = norm_sq_j;
                pivot_col = j;
            }
        }
        if pivot_col != k {
            swap_col_slices(&mut col_data, n, k, pivot_col);
            perm.swap(k, pivot_col);
            col_norms_sq.swap(k, pivot_col);
        }

        let norm_sq = fast_norm_sq_4x(&col_data[k * n + k..(k + 1) * n]);
        let norm = norm_sq.sqrt();
        if norm == 0.0 {
            tau[k] = 0.0;
            continue;
        }

        let x0 = col_data[k * n + k];
        let alpha = if x0 >= 0.0 { -norm } else { norm };
        let v0 = x0 - alpha;
        col_data[k * n + k] = alpha;

        let inv_v0 = 1.0 / v0;
        let mut tail_sq = 0.0_f64;
        for slot in &mut col_data[k * n + k + 1..(k + 1) * n] {
            let vi = *slot * inv_v0;
            *slot = vi;
            tail_sq += vi * vi;
        }
        let beta = 2.0 / (1.0 + tail_sq);
        tau[k] = beta;

        let (left_buf, right_buf) = col_data.split_at_mut((k + 1) * n);
        let v_tail = &left_buf[k * n + k + 1..(k + 1) * n];
        for (offset, col_j) in right_buf.chunks_exact_mut(n).enumerate() {
            let j = k + 1 + offset;
            let dot = col_j[k] + fast_dot_4x(v_tail, &col_j[(k + 1)..n]);
            let scale = beta * dot;
            if scale != 0.0 {
                col_j[k] -= scale;
                col_norms_sq[j] = fast_householder_update_4x(&mut col_j[(k + 1)..n], scale, v_tail);
            } else {
                let ck = col_j[k];
                let mut rem_sq = col_norms_sq[j] - ck * ck;
                if rem_sq < 0.0 {
                    rem_sq = fast_norm_sq_4x(&col_j[(k + 1)..n]);
                }
                col_norms_sq[j] = rem_sq;
            }
        }
    }

    let mut r_factor = Matrix::zeros(k_max, p)?;
    let mut reflectors = Matrix::zeros(n, p)?;
    let r_data = r_factor.as_mut_slice();
    let refl_data = reflectors.as_mut_slice();

    for c in 0..p {
        let col = &col_data[c * n..(c + 1) * n];
        let r_rows_for_c = (c + 1).min(k_max);
        for r in 0..r_rows_for_c {
            r_data[r * p + c] = col[r];
        }
        if c < k_max {
            for r in (c + 1)..n {
                refl_data[r * p + c] = col[r];
            }
        }
    }

    let r00 = r_data[0].abs();
    let rank_tol = (n.max(p) as f64) * F64_EPS * r00;
    let mut rank = 0_usize;
    if r00 > 0.0 {
        for j in 0..k_max {
            if r_data[j * p + j].abs() > rank_tol {
                rank = j + 1;
            } else {
                break;
            }
        }
    }

    Ok(QrDecomposition {
        rows: n,
        cols: p,
        r_factor,
        reflectors,
        tau,
        perm,
        rank,
    })
}

/// Unpivoted thin Householder QR on a column-major buffer `col_data` (`p * m`, `m >= p`)
/// and right-hand side `rhs` (`m`), returning upper-triangular `R` (`p x p` row-major),
/// `c = (Q^T rhs)[..p]`, and orthogonal residual sum of squares `||rhs[p..]||_2^2`.
pub fn thin_qr_factor_and_qty(x: &Matrix, y: &[f64]) -> Result<(Matrix, Vec<f64>, f64)> {
    thin_qr_factor_and_qty_with_threads(x, y, 1)
}

/// Parallel cache-tiled version of [`thin_qr_factor_and_qty`] using `std::thread::scope`.
pub(crate) fn thin_qr_factor_and_qty_with_threads(
    x: &Matrix,
    y: &[f64],
    n_threads: usize,
) -> Result<(Matrix, Vec<f64>, f64)> {
    let n = x.rows();
    let p = x.cols();
    if n < p || p == 0 {
        return Err(LoadfcstError::InsufficientObservations {
            required: p.max(1),
            actual: n,
        });
    }
    if y.len() != n {
        return Err(LoadfcstError::DimensionMismatch {
            context: "thin_qr_factor_and_qty".to_string(),
            expected: format!("y length {n}"),
            actual: format!("y length {}", y.len()),
        });
    }
    x.validate_finite("thin_qr_factor_and_qty(X)")?;
    if y.iter().any(|v| !v.is_finite()) {
        return Err(LoadfcstError::NonFiniteValue {
            context: "thin_qr_factor_and_qty(y)".to_string(),
        });
    }

    let workers = resolve_thread_count(n_threads);
    if workers >= 2 && n >= 4096 && n >= 4 * p {
        let n_chunks = workers.min(n / (2 * p).max(256)).max(2);
        let chunk_rows = n.div_ceil(n_chunks);
        let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(n_chunks);
        let mut start = 0_usize;
        while start < n {
            let mut end = (start + chunk_rows).min(n);
            if n - end < p {
                end = n;
            }
            ranges.push((start, end));
            start = end;
        }
        let x_slice = x.as_slice();
        let mut blocks: Vec<(Vec<f64>, Vec<f64>, f64, f64)> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(ranges.len());
            for &(r_start, r_end) in &ranges {
                let x_sub = &x_slice[r_start * p..r_end * p];
                let y_sub = &y[r_start..r_end];
                handles.push(s.spawn(move || {
                    tsqr_reduce_unscaled_slice_tiled(x_sub, y_sub, r_end - r_start, p)
                }));
            }
            handles.into_iter().filter_map(|h| h.join().ok()).collect()
        });
        while blocks.len() > 1 {
            let n_pairs = blocks.len() / 2;
            let odd_tail = if blocks.len() % 2 == 1 {
                blocks.pop()
            } else {
                None
            };
            let mut next_blocks = Vec::with_capacity(n_pairs + usize::from(odd_tail.is_some()));
            for pair_idx in 0..n_pairs {
                let (r_a, c_a, rss_ha, rss_la) = &blocks[2 * pair_idx];
                let (r_b, c_b, rss_hb, rss_lb) = &blocks[2 * pair_idx + 1];
                let m2 = 2 * p;
                let mut col_data = vec![0.0_f64; p * m2];
                for c in 0..p {
                    let dst = &mut col_data[c * m2..(c + 1) * m2];
                    for r in 0..=c {
                        dst[r] = r_a[r * p + c];
                        dst[p + r] = r_b[r * p + c];
                    }
                }
                let mut rhs = Vec::with_capacity(m2);
                rhs.extend_from_slice(c_a);
                rhs.extend_from_slice(c_b);
                let mut r_out = vec![0.0_f64; p * p];
                let mut c_out = vec![0.0_f64; p];
                thin_qr_col_major_into(&mut col_data, &mut rhs, m2, p, &mut r_out, &mut c_out);
                let mut rs_h = *rss_ha;
                let mut rs_l = *rss_la;
                two_sum_step(&mut rs_h, &mut rs_l, *rss_hb);
                rs_l += *rss_lb;
                for &v in &rhs[p..] {
                    two_sum_step(&mut rs_h, &mut rs_l, v * v);
                }
                next_blocks.push((r_out, c_out, rs_h, rs_l));
            }
            if let Some(tail) = odd_tail {
                next_blocks.push(tail);
            }
            blocks = next_blocks;
        }
        if let Some((r_flat, qty_top, rs_h, rs_l)) = blocks.into_iter().next() {
            let r_mat = Matrix::from_row_major(p, p, r_flat)?;
            return Ok((r_mat, qty_top, rs_h + rs_l));
        }
    }

    let (r_flat, qty_top, rs_h, rs_l) = tsqr_reduce_unscaled_slice_tiled(x.as_slice(), y, n, p);
    let r_mat = Matrix::from_row_major(p, p, r_flat)?;
    Ok((r_mat, qty_top, rs_h + rs_l))
}

/// Computes the lower-triangular Cholesky factorization `A = L * L^T` into a pre-allocated
/// matrix `lower` (zero heap allocations). Dispatches to right-looking blocked Cholesky
/// (`NB = 32` with `4 x 4` SYRK micro-kernel) when `n > 64`.
pub fn cholesky_into(a: &Matrix, lower: &mut Matrix) -> Result<()> {
    let n = a.rows();
    if n != a.cols() {
        return Err(LoadfcstError::DimensionMismatch {
            context: "cholesky_into".to_string(),
            expected: "square matrix".to_string(),
            actual: format!("{}x{}", a.rows(), a.cols()),
        });
    }
    if n == 0 {
        return Err(LoadfcstError::InsufficientObservations {
            required: 1,
            actual: 0,
        });
    }
    if lower.rows() != n || lower.cols() != n {
        return Err(LoadfcstError::DimensionMismatch {
            context: "cholesky_into(lower)".to_string(),
            expected: format!("{n}x{n}"),
            actual: format!("{}x{}", lower.rows(), lower.cols()),
        });
    }
    a.validate_finite("cholesky")?;
    lower.fill_zeros();

    let a_data = a.as_slice();
    let l_data = lower.as_mut_slice();
    let mut max_diag = 0.0_f64;
    for i in 0..n {
        max_diag = max_diag.max(a_data[i * n + i].abs());
    }
    if max_diag <= 0.0 || !max_diag.is_finite() {
        return Err(LoadfcstError::NotPositiveDefinite {
            context: "cholesky".to_string(),
            pivot_index: 0,
            pivot_value: a_data[0],
        });
    }
    let tol = 1e-15 * max_diag;

    if n > 64 {
        // Right-looking blocked Cholesky (LAPACK DPOTRF, NB = 32, zero heap allocations).
        for i in 0..n {
            l_data[i * n + i] = a_data[i * n + i];
            for j in 0..i {
                l_data[i * n + j] = 0.5 * (a_data[i * n + j] + a_data[j * n + i]);
            }
        }
        const NB: usize = 32;
        for k0 in (0..n).step_by(NB) {
            let kb = (n - k0).min(NB);
            let k1 = k0 + kb;

            // 1. Factor diagonal block L[k0..k1, k0..k1].
            for i in k0..k1 {
                for j in k0..=i {
                    let mut sum = 0.0_f64;
                    for kk in k0..j {
                        sum += l_data[i * n + kk] * l_data[j * n + kk];
                    }
                    if i == j {
                        let diag = l_data[i * n + i] - sum;
                        if diag <= tol || !diag.is_finite() {
                            return Err(LoadfcstError::NotPositiveDefinite {
                                context: "cholesky".to_string(),
                                pivot_index: i,
                                pivot_value: diag,
                            });
                        }
                        l_data[i * n + i] = diag.sqrt();
                    } else {
                        l_data[i * n + j] = (l_data[i * n + j] - sum) / l_data[j * n + j];
                    }
                }
            }

            if k1 >= n {
                break;
            }

            // 2. Panel TRSM: L[k1..n, k0..k1] *= L[k0..k1, k0..k1]^{-T}.
            for i in k1..n {
                for j in k0..k1 {
                    let mut sum = 0.0_f64;
                    for kk in k0..j {
                        sum += l_data[i * n + kk] * l_data[j * n + kk];
                    }
                    l_data[i * n + j] = (l_data[i * n + j] - sum) / l_data[j * n + j];
                }
            }

            // 3. Trailing lower-triangular SYRK: L[k1..n, k1..n] -= L[k1..n, k0..k1] * L[k1..n, k0..k1]^T
            //    using a cache-blocked 4 x 4 register micro-kernel.
            const TB: usize = 32;
            for i0 in (k1..n).step_by(TB) {
                let i_end = (i0 + TB).min(n);
                for j0 in (k1..=i0).step_by(TB) {
                    let j_end = (j0 + TB).min(n);
                    if i0 > j0 {
                        // Strict off-diagonal tile: all (i, j) are in lower triangle.
                        let mut i = i0;
                        while i + 4 <= i_end {
                            let mut j = j0;
                            while j + 4 <= j_end {
                                let mut s00 = 0.0;
                                let mut s01 = 0.0;
                                let mut s02 = 0.0;
                                let mut s03 = 0.0;
                                let mut s10 = 0.0;
                                let mut s11 = 0.0;
                                let mut s12 = 0.0;
                                let mut s13 = 0.0;
                                let mut s20 = 0.0;
                                let mut s21 = 0.0;
                                let mut s22 = 0.0;
                                let mut s23 = 0.0;
                                let mut s30 = 0.0;
                                let mut s31 = 0.0;
                                let mut s32 = 0.0;
                                let mut s33 = 0.0;
                                let ri0 = &l_data[i * n + k0..i * n + k1];
                                let ri1 = &l_data[(i + 1) * n + k0..(i + 1) * n + k1];
                                let ri2 = &l_data[(i + 2) * n + k0..(i + 2) * n + k1];
                                let ri3 = &l_data[(i + 3) * n + k0..(i + 3) * n + k1];
                                let rj0 = &l_data[j * n + k0..j * n + k1];
                                let rj1 = &l_data[(j + 1) * n + k0..(j + 1) * n + k1];
                                let rj2 = &l_data[(j + 2) * n + k0..(j + 2) * n + k1];
                                let rj3 = &l_data[(j + 3) * n + k0..(j + 3) * n + k1];
                                for kk in 0..kb {
                                    let a0 = ri0[kk];
                                    let a1 = ri1[kk];
                                    let a2 = ri2[kk];
                                    let a3 = ri3[kk];
                                    let b0 = rj0[kk];
                                    let b1 = rj1[kk];
                                    let b2 = rj2[kk];
                                    let b3 = rj3[kk];
                                    s00 += a0 * b0;
                                    s01 += a0 * b1;
                                    s02 += a0 * b2;
                                    s03 += a0 * b3;
                                    s10 += a1 * b0;
                                    s11 += a1 * b1;
                                    s12 += a1 * b2;
                                    s13 += a1 * b3;
                                    s20 += a2 * b0;
                                    s21 += a2 * b1;
                                    s22 += a2 * b2;
                                    s23 += a2 * b3;
                                    s30 += a3 * b0;
                                    s31 += a3 * b1;
                                    s32 += a3 * b2;
                                    s33 += a3 * b3;
                                }
                                l_data[i * n + j] -= s00;
                                l_data[i * n + j + 1] -= s01;
                                l_data[i * n + j + 2] -= s02;
                                l_data[i * n + j + 3] -= s03;
                                l_data[(i + 1) * n + j] -= s10;
                                l_data[(i + 1) * n + j + 1] -= s11;
                                l_data[(i + 1) * n + j + 2] -= s12;
                                l_data[(i + 1) * n + j + 3] -= s13;
                                l_data[(i + 2) * n + j] -= s20;
                                l_data[(i + 2) * n + j + 1] -= s21;
                                l_data[(i + 2) * n + j + 2] -= s22;
                                l_data[(i + 2) * n + j + 3] -= s23;
                                l_data[(i + 3) * n + j] -= s30;
                                l_data[(i + 3) * n + j + 1] -= s31;
                                l_data[(i + 3) * n + j + 2] -= s32;
                                l_data[(i + 3) * n + j + 3] -= s33;
                                j += 4;
                            }
                            while j < j_end {
                                for r in i..i + 4 {
                                    let dot = fast_dot_4x(
                                        &l_data[r * n + k0..r * n + k1],
                                        &l_data[j * n + k0..j * n + k1],
                                    );
                                    l_data[r * n + j] -= dot;
                                }
                                j += 1;
                            }
                            i += 4;
                        }
                        while i < i_end {
                            for j in j0..j_end {
                                let dot = fast_dot_4x(
                                    &l_data[i * n + k0..i * n + k1],
                                    &l_data[j * n + k0..j * n + k1],
                                );
                                l_data[i * n + j] -= dot;
                            }
                            i += 1;
                        }
                    } else {
                        // Diagonal tile (i0 == j0): update j <= i only.
                        for i in i0..i_end {
                            for j in j0..=i {
                                let dot = fast_dot_4x(
                                    &l_data[i * n + k0..i * n + k1],
                                    &l_data[j * n + k0..j * n + k1],
                                );
                                l_data[i * n + j] -= dot;
                            }
                        }
                    }
                }
            }
        }
        return Ok(());
    }

    for i in 0..n {
        for j in 0..=i {
            let acc = if j < 32 {
                let mut sum = 0.0_f64;
                for k in 0..j {
                    sum += l_data[i * n + k] * l_data[j * n + k];
                }
                sum
            } else {
                fast_dot_4x(&l_data[i * n..i * n + j], &l_data[j * n..j * n + j])
            };
            if i == j {
                let diag = a_data[i * n + i] - acc;
                if diag <= tol || !diag.is_finite() {
                    return Err(LoadfcstError::NotPositiveDefinite {
                        context: "cholesky".to_string(),
                        pivot_index: i,
                        pivot_value: diag,
                    });
                }
                l_data[i * n + i] = diag.sqrt();
            } else {
                let sym_val = 0.5 * (a_data[i * n + j] + a_data[j * n + i]);
                l_data[i * n + j] = (sym_val - acc) / l_data[j * n + j];
            }
        }
    }
    Ok(())
}

/// Computes the lower-triangular Cholesky factorization `A = L * L^T` of an SPD matrix.
pub fn cholesky(a: &Matrix) -> Result<CholeskyDecomposition> {
    let n = a.rows();
    let mut l = Matrix::zeros(n, n)?;
    cholesky_into(a, &mut l)?;
    Ok(CholeskyDecomposition { lower: l })
}

/// Computes LU factorization with partial pivoting `P * A = L * U`.
pub fn lu_decompose(a: &Matrix) -> Result<LuDecomposition> {
    let n = a.rows();
    if n != a.cols() {
        return Err(LoadfcstError::DimensionMismatch {
            context: "lu_decompose".to_string(),
            expected: "square matrix".to_string(),
            actual: format!("{}x{}", a.rows(), a.cols()),
        });
    }
    if n == 0 {
        return Err(LoadfcstError::InsufficientObservations {
            required: 1,
            actual: 0,
        });
    }
    a.validate_finite("lu_decompose")?;

    let mut lu = a.clone();
    let data = lu.as_mut_slice();
    let mut pivot: Vec<usize> = (0..n).collect();
    let mut sign: i8 = 1;

    let mut scale_norm = 0.0_f64;
    for &v in data.iter() {
        scale_norm = scale_norm.max(v.abs());
    }
    if scale_norm <= 0.0 || !scale_norm.is_finite() {
        return Err(LoadfcstError::SingularMatrix {
            context: "lu_decompose(zero matrix)".to_string(),
        });
    }
    let sing_tol = (n as f64) * F64_EPS * scale_norm;

    for k in 0..n {
        let mut piv_row = k;
        let mut max_val = data[k * n + k].abs();
        for i in (k + 1)..n {
            let v = data[i * n + k].abs();
            if v > max_val {
                max_val = v;
                piv_row = i;
            }
        }
        if max_val <= sing_tol {
            return Err(LoadfcstError::SingularMatrix {
                context: format!("lu_decompose at column {k}"),
            });
        }
        if piv_row != k {
            pivot.swap(k, piv_row);
            sign = -sign;
            swap_col_slices(data, n, k, piv_row);
        }
        let piv = data[k * n + k];
        let (top_rows, bot_rows) = data.split_at_mut((k + 1) * n);
        let pivot_tail = &top_rows[k * n + k + 1..(k + 1) * n];
        for row_i in bot_rows.chunks_exact_mut(n) {
            let factor = row_i[k] / piv;
            row_i[k] = factor;
            if factor != 0.0 {
                fast_axpy_4x(&mut row_i[(k + 1)..n], -factor, pivot_tail);
            }
        }
    }

    Ok(LuDecomposition { lu, pivot, sign })
}

/// Computes the full symmetric eigendecomposition via cyclic Jacobi rotations.
pub fn jacobi_eigen_symmetric(
    a: &Matrix,
    tol: f64,
    max_sweeps: usize,
) -> Result<EigenDecomposition> {
    let n = a.rows();
    if n != a.cols() {
        return Err(LoadfcstError::DimensionMismatch {
            context: "jacobi_eigen_symmetric".to_string(),
            expected: "square symmetric matrix".to_string(),
            actual: format!("{}x{}", a.rows(), a.cols()),
        });
    }
    if n == 0 {
        return Err(LoadfcstError::InsufficientObservations {
            required: 1,
            actual: 0,
        });
    }
    if tol <= 0.0 || !tol.is_finite() {
        return Err(LoadfcstError::InvalidParameter {
            name: "tol".to_string(),
            reason: "tolerance must be strictly positive and finite".to_string(),
        });
    }
    if max_sweeps == 0 {
        return Err(LoadfcstError::InvalidParameter {
            name: "max_sweeps".to_string(),
            reason: "max_sweeps must be >= 1".to_string(),
        });
    }
    a.validate_finite("jacobi_eigen_symmetric")?;

    let mut mat = a.clone();
    mat.symmetrize_in_place()?;
    let d = mat.as_mut_slice();
    let mut vecs = Matrix::identity(n)?;
    let v = vecs.as_mut_slice();

    let mut scale = 0.0_f64;
    for &val in d.iter() {
        scale = scale.max(val.abs());
    }
    let abs_tol = tol * scale.max(1.0);

    let mut converged = false;
    for _sweep in 0..max_sweeps {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = d[p * n + q].abs();
                if apq > max_off {
                    max_off = apq;
                }
            }
        }
        if max_off <= abs_tol {
            converged = true;
            break;
        }

        for p in 0..n {
            for q in (p + 1)..n {
                let apq = d[p * n + q];
                if apq.abs() <= abs_tol * 0.1 {
                    continue;
                }
                let app = d[p * n + p];
                let aqq = d[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                let h = t * apq;

                d[p * n + p] = app - h;
                d[q * n + q] = aqq + h;
                d[p * n + q] = 0.0;
                d[q * n + p] = 0.0;

                for k in 0..n {
                    if k == p || k == q {
                        continue;
                    }
                    let dkp = d[k * n + p];
                    let dkq = d[k * n + q];
                    let new_kp = c * dkp - s * dkq;
                    let new_kq = s * dkp + c * dkq;
                    d[k * n + p] = new_kp;
                    d[p * n + k] = new_kp;
                    d[k * n + q] = new_kq;
                    d[q * n + k] = new_kq;
                }

                for k in 0..n {
                    let vkp = v[k * n + p];
                    let vkq = v[k * n + q];
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }

    if !converged {
        // Re-check final off-diagonal norm after final sweep.
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                max_off = max_off.max(d[p * n + q].abs());
            }
        }
        if max_off > abs_tol {
            return Err(LoadfcstError::ConvergenceFailure {
                solver: "jacobi_eigen_symmetric".to_string(),
                iterations: max_sweeps,
                residual: max_off,
            });
        }
    }

    // Sort eigenvalues descending and permute eigenvector columns accordingly.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| d[j * n + j].total_cmp(&d[i * n + i]));

    let mut eigenvalues = Vec::with_capacity(n);
    let mut sorted_vecs = Matrix::zeros(n, n)?;
    let sv = sorted_vecs.as_mut_slice();
    for (new_col, &old_col) in order.iter().enumerate() {
        eigenvalues.push(d[old_col * n + old_col]);
        for row in 0..n {
            sv[row * n + new_col] = v[row * n + old_col];
        }
    }

    Ok(EigenDecomposition {
        eigenvalues,
        eigenvectors: sorted_vecs,
    })
}

/// Computes a positive-semidefinite square-root factor `R` (`r_pos x p`) satisfying `R^T R = A`
/// and returns `(R, positive_eigenvalues)`.
pub fn symmetric_psd_sqrt_factor(a: &Matrix, tol_rel: f64) -> Result<(Matrix, Vec<f64>)> {
    let eig = jacobi_eigen_symmetric(a, 1e-13, 100)?;
    let p = a.cols();
    let max_ev = eig.eigenvalues.first().copied().unwrap_or(0.0).max(0.0);
    if max_ev <= f64::MIN_POSITIVE {
        return Ok((Matrix::zeros(0, p)?, Vec::new()));
    }
    let thresh = tol_rel * max_ev;
    let pos_indices: Vec<usize> = eig
        .eigenvalues
        .iter()
        .enumerate()
        .filter_map(|(idx, &ev)| if ev > thresh { Some(idx) } else { None })
        .collect();
    let r_pos = pos_indices.len();
    let mut factor = Matrix::zeros(r_pos, p)?;
    let f_data = factor.as_mut_slice();
    let v_data = eig.eigenvectors.as_slice();
    let mut pos_evals = Vec::with_capacity(r_pos);

    for (row_idx, &eig_idx) in pos_indices.iter().enumerate() {
        let ev = eig.eigenvalues[eig_idx];
        pos_evals.push(ev);
        let root = ev.sqrt();
        for col in 0..p {
            f_data[row_idx * p + col] = root * v_data[col * p + eig_idx];
        }
    }
    Ok((factor, pos_evals))
}

/// Unpivoted thin Householder QR on a column-major buffer `col_data` (`p * m`, `m >= p`)
/// and right-hand side `rhs` (`m`), writing upper-triangular `R` (`p x p` row-major) into
/// `r_out` and `c = (Q^T rhs)[..p]` into `c_out` (zero heap allocations).
/// Uses Compact-WY blocked Householder updates (`I - V T^T V^T`, `NB = 32`, L1 row-tiled
/// `RB = 256`) when `p > 64`.
fn thin_qr_col_major_into(
    col_data: &mut [f64],
    rhs: &mut [f64],
    m: usize,
    p: usize,
    r_out: &mut [f64],
    c_out: &mut [f64],
) {
    if p > 64 && m >= p {
        const NB: usize = 32;
        const RB: usize = 256;
        let mut tau_panel = [0.0_f64; NB];
        let mut t_mat = [0.0_f64; NB * NB];
        let mut z_buf = [0.0_f64; NB];
        let mut w_batch = [[0.0_f64; NB]; 4];

        let mut k0 = 0_usize;
        while k0 < p {
            let nb = (p - k0).min(NB);
            let k1 = k0 + nb;

            // 1. Panel factorization (unblocked Householder QR on columns k0..k1 + rhs).
            for (r, tau_slot) in tau_panel.iter_mut().enumerate().take(nb) {
                let k = k0 + r;
                let norm_sq = fast_norm_sq_4x(&col_data[k * m + k..(k + 1) * m]);
                let norm = norm_sq.sqrt();
                if norm == 0.0 {
                    *tau_slot = 0.0;
                    continue;
                }
                let x0 = col_data[k * m + k];
                let alpha = if x0 >= 0.0 { -norm } else { norm };
                let v0 = x0 - alpha;
                col_data[k * m + k] = alpha;

                let inv_v0 = 1.0 / v0;
                let mut tail_sq = 0.0_f64;
                for slot in &mut col_data[k * m + k + 1..(k + 1) * m] {
                    let vi = *slot * inv_v0;
                    *slot = vi;
                    tail_sq += vi * vi;
                }
                let beta = 2.0 / (1.0 + tail_sq);
                *tau_slot = beta;

                // Apply H_k to remaining columns inside the current panel (k+1..k1) and rhs.
                let (left_buf, right_buf) = col_data.split_at_mut((k + 1) * m);
                let v_tail = &left_buf[k * m + k + 1..(k + 1) * m];
                let panel_rem = k1 - (k + 1);
                for col_j in right_buf[..panel_rem * m].chunks_exact_mut(m) {
                    let dot = col_j[k] + fast_dot_4x(v_tail, &col_j[(k + 1)..m]);
                    let scale = beta * dot;
                    if scale != 0.0 {
                        col_j[k] -= scale;
                        fast_axpy_4x(&mut col_j[(k + 1)..m], -scale, v_tail);
                    }
                }

                let dot_y = rhs[k] + fast_dot_4x(v_tail, &rhs[(k + 1)..m]);
                let scale_y = beta * dot_y;
                if scale_y != 0.0 {
                    rhs[k] -= scale_y;
                    fast_axpy_4x(&mut rhs[(k + 1)..m], -scale_y, v_tail);
                }
            }

            // 2. Trailing matrix block update A[:, k1..p] <- (I - V T^T V^T) A[:, k1..p].
            if k1 < p {
                // Build nb x nb upper-triangular Compact-WY factor T.
                t_mat.fill(0.0);
                for r in 0..nb {
                    let tau_r = tau_panel[r];
                    t_mat[r * NB + r] = tau_r;
                    if tau_r == 0.0 || r == 0 {
                        continue;
                    }
                    let kr = k0 + r;
                    let vr_tail = &col_data[kr * m + (kr + 1)..(kr + 1) * m];
                    for (q, zq) in z_buf.iter_mut().enumerate().take(r) {
                        let vq_col = &col_data[(k0 + q) * m..(k0 + q + 1) * m];
                        let dot = vq_col[kr] + fast_dot_4x(&vq_col[(kr + 1)..m], vr_tail);
                        *zq = -tau_r * dot;
                    }
                    for i in 0..r {
                        let mut sum = 0.0_f64;
                        for (q, &zq) in z_buf.iter().enumerate().take(r).skip(i) {
                            sum += t_mat[i * NB + q] * zq;
                        }
                        t_mat[i * NB + r] = sum;
                    }
                }

                let (left_buf, right_buf) = col_data.split_at_mut(k1 * m);
                let v_panel = &left_buf[k0 * m..k1 * m];
                let n_trail = p - k1;

                // Process trailing columns in batches of 4 for L1 reuse of V and A.
                let mut c0 = 0_usize;
                while c0 < n_trail {
                    let cb = (n_trail - c0).min(4);
                    let batch = &mut right_buf[c0 * m..(c0 + cb) * m];

                    // Step 2a: W = V^T * A_batch (top triangular rows k0..k1).
                    for (cc, w_col) in w_batch.iter_mut().enumerate().take(cb) {
                        let col_a = &batch[cc * m..(cc + 1) * m];
                        for (r, wr) in w_col.iter_mut().enumerate().take(nb) {
                            let vr = &v_panel[r * m..(r + 1) * m];
                            let mut s = col_a[k0 + r];
                            for i in (r + 1)..nb {
                                s += vr[k0 + i] * col_a[k0 + i];
                            }
                            *wr = s;
                        }
                    }

                    // Step 2a (continued): W += V_bot^T * A_bot tiled in L1 row blocks of RB.
                    let mut r0 = k1;
                    while r0 < m {
                        let r1 = (r0 + RB).min(m);
                        for q in 0..nb {
                            let vq = &v_panel[q * m + r0..q * m + r1];
                            for (cc, w_col) in w_batch.iter_mut().enumerate().take(cb) {
                                let a_sub = &batch[cc * m + r0..cc * m + r1];
                                w_col[q] += fast_dot_4x(vq, a_sub);
                            }
                        }
                        r0 = r1;
                    }

                    // Step 2b: W <- T^T * W in place (T upper triangular => T^T lower triangular).
                    for w_col in w_batch.iter_mut().take(cb) {
                        for r in (0..nb).rev() {
                            let mut sum = t_mat[r * NB + r] * w_col[r];
                            for q in 0..r {
                                sum += t_mat[q * NB + r] * w_col[q];
                            }
                            w_col[r] = sum;
                        }
                    }

                    // Step 2c: A_batch -= V * W (top rows k0..k1).
                    for (cc, w_col) in w_batch.iter().enumerate().take(cb) {
                        let col_a = &mut batch[cc * m..(cc + 1) * m];
                        for i in 0..nb {
                            let mut delta = w_col[i];
                            for (q, &wq) in w_col.iter().enumerate().take(i) {
                                delta += v_panel[q * m + k0 + i] * wq;
                            }
                            col_a[k0 + i] -= delta;
                        }
                    }

                    // Step 2c (continued): A_bot -= V_bot * W tiled in L1 row blocks of RB
                    // using 4-reflector fused quad AXPY.
                    let mut r0 = k1;
                    while r0 < m {
                        let r1 = (r0 + RB).min(m);
                        for (cc, w_col) in w_batch.iter().enumerate().take(cb) {
                            let a_sub = &mut batch[cc * m + r0..cc * m + r1];
                            let mut q = 0_usize;
                            while q + 4 <= nb {
                                let v0 = &v_panel[q * m + r0..q * m + r1];
                                let v1 = &v_panel[(q + 1) * m + r0..(q + 1) * m + r1];
                                let v2 = &v_panel[(q + 2) * m + r0..(q + 2) * m + r1];
                                let v3 = &v_panel[(q + 3) * m + r0..(q + 3) * m + r1];
                                fast_quad_axpy_4x(
                                    a_sub,
                                    -w_col[q],
                                    v0,
                                    -w_col[q + 1],
                                    v1,
                                    -w_col[q + 2],
                                    v2,
                                    -w_col[q + 3],
                                    v3,
                                );
                                q += 4;
                            }
                            while q < nb {
                                let vq = &v_panel[q * m + r0..q * m + r1];
                                fast_axpy_4x(a_sub, -w_col[q], vq);
                                q += 1;
                            }
                        }
                        r0 = r1;
                    }

                    c0 += cb;
                }
            }

            k0 = k1;
        }
    } else {
        for k in 0..p {
            let norm_sq = fast_norm_sq_4x(&col_data[k * m + k..(k + 1) * m]);
            let norm = norm_sq.sqrt();
            if norm == 0.0 {
                continue;
            }
            let x0 = col_data[k * m + k];
            let alpha = if x0 >= 0.0 { -norm } else { norm };
            let v0 = x0 - alpha;
            col_data[k * m + k] = alpha;

            let inv_v0 = 1.0 / v0;
            let mut tail_sq = 0.0_f64;
            for slot in &mut col_data[k * m + k + 1..(k + 1) * m] {
                let vi = *slot * inv_v0;
                *slot = vi;
                tail_sq += vi * vi;
            }
            let beta = 2.0 / (1.0 + tail_sq);

            let (left_buf, right_buf) = col_data.split_at_mut((k + 1) * m);
            let v_tail = &left_buf[k * m + k + 1..(k + 1) * m];
            for col_j in right_buf.chunks_exact_mut(m) {
                let dot = col_j[k] + fast_dot_4x(v_tail, &col_j[(k + 1)..m]);
                let scale = beta * dot;
                if scale != 0.0 {
                    col_j[k] -= scale;
                    fast_axpy_4x(&mut col_j[(k + 1)..m], -scale, v_tail);
                }
            }

            let dot_y = rhs[k] + fast_dot_4x(v_tail, &rhs[(k + 1)..m]);
            let scale_y = beta * dot_y;
            if scale_y != 0.0 {
                rhs[k] -= scale_y;
                fast_axpy_4x(&mut rhs[(k + 1)..m], -scale_y, v_tail);
            }
        }
    }

    r_out.fill(0.0);
    for c in 0..p {
        let col = &col_data[c * m..(c + 1) * m];
        for r in 0..=c {
            r_out[r * p + c] = col[r];
        }
    }
    c_out.copy_from_slice(&rhs[..p]);
}

/// Unpivoted thin Householder QR on a column-major buffer `col_data` (`p * m`, `m >= p`)
/// and right-hand side `rhs` (`m`), returning upper-triangular `R` (`p x p` row-major)
/// and `c = (Q^T rhs)[..p]`.
fn thin_qr_col_major_in_place(
    col_data: &mut [f64],
    rhs: &mut [f64],
    m: usize,
    p: usize,
) -> (Vec<f64>, Vec<f64>) {
    let mut r_mat = vec![0.0_f64; p * p];
    let mut c_top = vec![0.0_f64; p];
    thin_qr_col_major_into(col_data, rhs, m, p, &mut r_mat, &mut c_top);
    (r_mat, c_top)
}

/// Pre-allocated scratch buffers for cache-tiled sequential TSQR reduction inside a worker
/// (eliminates all per-tile heap allocations and bounds L2/L3 working set to `tile_rows * p`).
struct TsqrWorkerScratch {
    col_buf: Vec<f64>,
    rhs_buf: Vec<f64>,
    r_acc: Vec<f64>,
    c_acc: Vec<f64>,
    r_tmp: Vec<f64>,
    c_tmp: Vec<f64>,
    merge_col: Vec<f64>,
    merge_rhs: Vec<f64>,
}

impl TsqrWorkerScratch {
    fn new(max_tile_rows: usize, p: usize) -> Self {
        Self {
            col_buf: vec![0.0_f64; p * max_tile_rows],
            rhs_buf: vec![0.0_f64; max_tile_rows],
            r_acc: vec![0.0_f64; p * p],
            c_acc: vec![0.0_f64; p],
            r_tmp: vec![0.0_f64; p * p],
            c_tmp: vec![0.0_f64; p],
            merge_col: vec![0.0_f64; p * 2 * p],
            merge_rhs: vec![0.0_f64; 2 * p],
        }
    }
}

/// Reduces an unscaled row slice `x_sub` (`m_total x p`) + `y_sub` (`m_total`) into
/// `(R, c, rss_orth_hi, rss_orth_lo)` using L2-resident row tiles with zero inner allocations.
fn tsqr_reduce_unscaled_slice_tiled(
    x_sub: &[f64],
    y_sub: &[f64],
    m_total: usize,
    p: usize,
) -> (Vec<f64>, Vec<f64>, f64, f64) {
    let l2_tile = ((256 * 1024) / (p * 8).max(1)).max(4 * p);
    let max_tile = if m_total <= l2_tile + p {
        m_total
    } else {
        l2_tile
    };
    let mut ws = TsqrWorkerScratch::new(max_tile + p, p);
    let mut has_acc = false;
    let mut rss_hi = 0.0_f64;
    let mut rss_lo = 0.0_f64;
    let mut start = 0_usize;
    while start < m_total {
        let mut end = (start + max_tile).min(m_total);
        if m_total - end < p {
            end = m_total;
        }
        let m = end - start;
        let col_slice = &mut ws.col_buf[..p * m];
        transpose_to_col_major(&x_sub[start * p..end * p], m, p, col_slice);
        let rhs_slice = &mut ws.rhs_buf[..m];
        rhs_slice.copy_from_slice(&y_sub[start..end]);

        if !has_acc {
            thin_qr_col_major_into(col_slice, rhs_slice, m, p, &mut ws.r_acc, &mut ws.c_acc);
            for &v in &rhs_slice[p..] {
                two_sum_step(&mut rss_hi, &mut rss_lo, v * v);
            }
            has_acc = true;
        } else {
            thin_qr_col_major_into(col_slice, rhs_slice, m, p, &mut ws.r_tmp, &mut ws.c_tmp);
            for &v in &rhs_slice[p..] {
                two_sum_step(&mut rss_hi, &mut rss_lo, v * v);
            }
            let m2 = 2 * p;
            ws.merge_col.fill(0.0);
            for c in 0..p {
                let dst = &mut ws.merge_col[c * m2..(c + 1) * m2];
                for r in 0..=c {
                    dst[r] = ws.r_acc[r * p + c];
                    dst[p + r] = ws.r_tmp[r * p + c];
                }
            }
            ws.merge_rhs[..p].copy_from_slice(&ws.c_acc);
            ws.merge_rhs[p..m2].copy_from_slice(&ws.c_tmp);
            thin_qr_col_major_into(
                &mut ws.merge_col,
                &mut ws.merge_rhs,
                m2,
                p,
                &mut ws.r_acc,
                &mut ws.c_acc,
            );
            for &v in &ws.merge_rhs[p..m2] {
                two_sum_step(&mut rss_hi, &mut rss_lo, v * v);
            }
        }
        start = end;
    }
    (ws.r_acc, ws.c_acc, rss_hi, rss_lo)
}

/// Reduces a row slice `x_sub` (`m_total x p`) + `y_sub` (`m_total`) into a single `(R, c)`
/// using L2/L3 cache-sized row tiles and Compact-WY blocked Householder QR with zero inner allocs.
fn tsqr_reduce_slice_tiled(
    x_sub: &[f64],
    y_sub: &[f64],
    m_total: usize,
    p: usize,
    inv_scales: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    // Choose tile rows so `p * tile_rows * 8` stays cache-friendly (~256 KB L2 target when small p).
    let target_tile = ((256 * 1024) / (p * 8).max(1)).max(4 * p);
    let max_tile = if m_total <= target_tile + p {
        m_total
    } else {
        target_tile
    };
    let mut ws = TsqrWorkerScratch::new(max_tile + p, p);

    let mut has_acc = false;
    let mut start = 0_usize;
    while start < m_total {
        let mut end = (start + max_tile).min(m_total);
        if m_total - end < p {
            end = m_total;
        }
        let m = end - start;
        let col_slice = &mut ws.col_buf[..p * m];
        transpose_to_col_major(&x_sub[start * p..end * p], m, p, col_slice);
        for (j, col) in col_slice.chunks_exact_mut(m).enumerate() {
            let inv_sc = inv_scales[j];
            if inv_sc != 0.0 {
                for v in col.iter_mut() {
                    *v *= inv_sc;
                }
            } else {
                col.fill(0.0);
            }
        }
        let rhs_slice = &mut ws.rhs_buf[..m];
        rhs_slice.copy_from_slice(&y_sub[start..end]);

        if !has_acc {
            thin_qr_col_major_into(col_slice, rhs_slice, m, p, &mut ws.r_acc, &mut ws.c_acc);
            has_acc = true;
        } else {
            thin_qr_col_major_into(col_slice, rhs_slice, m, p, &mut ws.r_tmp, &mut ws.c_tmp);
            let m2 = 2 * p;
            ws.merge_col.fill(0.0);
            for c in 0..p {
                let dst = &mut ws.merge_col[c * m2..(c + 1) * m2];
                for r in 0..=c {
                    dst[r] = ws.r_acc[r * p + c];
                    dst[p + r] = ws.r_tmp[r * p + c];
                }
            }
            ws.merge_rhs[..p].copy_from_slice(&ws.c_acc);
            ws.merge_rhs[p..m2].copy_from_slice(&ws.c_tmp);
            thin_qr_col_major_into(
                &mut ws.merge_col,
                &mut ws.merge_rhs,
                m2,
                p,
                &mut ws.r_acc,
                &mut ws.c_acc,
            );
        }
        start = end;
    }

    (ws.r_acc, ws.c_acc)
}

/// Communication-avoiding cache-tiled binary-tree Tall-Skinny QR (TSQR, Demmel et al. 2012)
/// over row chunks of column-scaled `X * D^{-1}` and `y`, returning a single `(R_root, c_root)`
/// (`p x p` + `p`) for both single-threaded (`workers == 1`) and multi-threaded execution.
fn tsqr_reduce_scaled(
    x_slice: &[f64],
    y: &[f64],
    n: usize,
    p: usize,
    inv_scales: &[f64],
    workers: usize,
) -> (Vec<f64>, Vec<f64>) {
    if workers <= 1 {
        return tsqr_reduce_slice_tiled(x_slice, y, n, p, inv_scales);
    }
    let n_chunks = workers.min(n / (2 * p)).max(2);
    let chunk_rows = n.div_ceil(n_chunks);
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(n_chunks);
    let mut start = 0_usize;
    while start < n {
        let mut end = (start + chunk_rows).min(n);
        if n - end < p {
            end = n;
        }
        ranges.push((start, end));
        start = end;
    }

    // Leaf phase: parallel cache-tiled Compact-WY thin Householder QR on each worker slice.
    let mut blocks: Vec<(Vec<f64>, Vec<f64>)> = std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(ranges.len());
        for &(r_start, r_end) in &ranges {
            let x_sub = &x_slice[r_start * p..r_end * p];
            let y_sub = &y[r_start..r_end];
            handles.push(s.spawn(move || {
                tsqr_reduce_slice_tiled(x_sub, y_sub, r_end - r_start, p, inv_scales)
            }));
        }
        handles.into_iter().filter_map(|h| h.join().ok()).collect()
    });

    // Binary-tree reduction phase: merge pairs of (p x p) upper-triangular factors in parallel.
    while blocks.len() > 1 {
        let n_pairs = blocks.len() / 2;
        let has_odd = blocks.len() % 2 == 1;
        let odd_tail = if has_odd { blocks.pop() } else { None };

        let mut next_blocks: Vec<(Vec<f64>, Vec<f64>)> = if n_pairs == 1 {
            let (r_a, c_a) = &blocks[0];
            let (r_b, c_b) = &blocks[1];
            let m2 = 2 * p;
            let mut col_data = vec![0.0_f64; p * m2];
            for c in 0..p {
                let dst = &mut col_data[c * m2..(c + 1) * m2];
                for r in 0..=c {
                    dst[r] = r_a[r * p + c];
                    dst[p + r] = r_b[r * p + c];
                }
            }
            let mut rhs = Vec::with_capacity(m2);
            rhs.extend_from_slice(c_a);
            rhs.extend_from_slice(c_b);
            vec![thin_qr_col_major_in_place(&mut col_data, &mut rhs, m2, p)]
        } else {
            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(n_pairs);
                for pair_idx in 0..n_pairs {
                    let (r_a, c_a) = &blocks[2 * pair_idx];
                    let (r_b, c_b) = &blocks[2 * pair_idx + 1];
                    handles.push(s.spawn(move || {
                        let m2 = 2 * p;
                        let mut col_data = vec![0.0_f64; p * m2];
                        for c in 0..p {
                            let dst = &mut col_data[c * m2..(c + 1) * m2];
                            for r in 0..=c {
                                dst[r] = r_a[r * p + c];
                                dst[p + r] = r_b[r * p + c];
                            }
                        }
                        let mut rhs = Vec::with_capacity(m2);
                        rhs.extend_from_slice(c_a);
                        rhs.extend_from_slice(c_b);
                        thin_qr_col_major_in_place(&mut col_data, &mut rhs, m2, p)
                    }));
                }
                handles.into_iter().filter_map(|h| h.join().ok()).collect()
            })
        };

        if let Some(tail) = odd_tail {
            next_blocks.push(tail);
        }
        blocks = next_blocks;
    }

    blocks
        .into_iter()
        .next()
        .unwrap_or_else(|| (vec![0.0; p * p], vec![0.0; p]))
}

/// Solves ordinary least squares `min ||y - X beta||_2^2` via column-scaled, column-pivoted
/// Householder QR on a flat column-major buffer, using cache-tiled Compact-WY TSQR
/// (`std::thread::scope`) for tall-skinny matrices (`n >= 4*p`, `p >= 16`).
pub fn solve_ols_qr_with_threads(x: &Matrix, y: &[f64], n_threads: usize) -> Result<OlsSolution> {
    let n = x.rows();
    let p = x.cols();
    if n != y.len() {
        return Err(LoadfcstError::DimensionMismatch {
            context: "solve_ols_qr".to_string(),
            expected: format!("y length {n}"),
            actual: format!("y length {}", y.len()),
        });
    }
    if n <= p {
        return Err(LoadfcstError::InsufficientObservations {
            required: p + 1,
            actual: n,
        });
    }
    x.validate_finite("solve_ols_qr(X)")?;
    if y.iter().any(|v| !v.is_finite()) {
        return Err(LoadfcstError::NonFiniteValue {
            context: "solve_ols_qr(y)".to_string(),
        });
    }

    let workers = resolve_thread_count(n_threads);
    // Use cache-tiled Compact-WY TSQR for both multi-threaded tall-skinny AND single-threaded
    // dense tall-skinny matrices (p > 64) to keep working sets L2/L3-cache resident.
    let use_tsqr = (workers >= 2 && p >= 16 && n >= 4 * p) || (p > 64 && n >= 4 * p);

    let (scales, m_piv, mut col_data, mut qtb, mut col_norms_sq) = if use_tsqr {
        // Compute column L2 norms across row chunks (parallel when workers >= 2).
        let x_slice = x.as_slice();
        let mut scales = vec![0.0_f64; p];
        let mut inv_scales = vec![0.0_f64; p];
        if workers >= 2 {
            let n_chunks = workers.min(n / 256).max(1);
            let chunk_rows = n.div_ceil(n_chunks);
            let actual_chunks = n.div_ceil(chunk_rows);
            let mut partial_sq = vec![0.0_f64; actual_chunks * p];
            std::thread::scope(|s| {
                for (c_idx, part) in partial_sq.chunks_exact_mut(p).enumerate() {
                    let r0 = c_idx * chunk_rows;
                    let r1 = (r0 + chunk_rows).min(n);
                    let sub = &x_slice[r0 * p..r1 * p];
                    s.spawn(move || {
                        for row in sub.chunks_exact(p) {
                            for j in 0..p {
                                part[j] += row[j] * row[j];
                            }
                        }
                    });
                }
            });
            for part in partial_sq.chunks_exact(p) {
                fast_axpy_4x(&mut scales, 1.0, part);
            }
        } else {
            for row in x_slice.chunks_exact(p) {
                for j in 0..p {
                    scales[j] += row[j] * row[j];
                }
            }
        }
        for j in 0..p {
            let sc = scales[j].sqrt();
            scales[j] = sc;
            if sc > 0.0 {
                inv_scales[j] = 1.0 / sc;
            }
        }

        let (r_root, c_root) = tsqr_reduce_scaled(x_slice, y, n, p, &inv_scales, workers);
        let mut cd = vec![0.0_f64; p * p];
        transpose_to_col_major(&r_root, p, p, &mut cd);
        let norms: Vec<f64> = cd.chunks_exact(p).map(fast_norm_sq_4x).collect();
        (scales, p, cd, c_root, norms)
    } else {
        // Single cache-blocked transpose into column-major buffer + column L2 scaling in place.
        let mut cd = vec![0.0_f64; p * n];
        transpose_to_col_major(x.as_slice(), n, p, &mut cd);

        let mut scales = vec![0.0_f64; p];
        let mut norms = vec![0.0_f64; p];
        for (j, col) in cd.chunks_exact_mut(n).enumerate() {
            let sq = fast_norm_sq_4x(col);
            let sc = sq.sqrt();
            scales[j] = sc;
            if sc > 0.0 {
                let inv_sc = 1.0 / sc;
                for v in col.iter_mut() {
                    *v *= inv_sc;
                }
                norms[j] = 1.0;
            }
        }
        (scales, n, cd, y.to_vec(), norms)
    };

    let mut perm: Vec<usize> = (0..p).collect();
    let k_max = m_piv.min(p);

    for k in 0..k_max {
        let mut pivot_col = k;
        let mut max_norm_sq = col_norms_sq[k];
        for (j, &norm_sq_j) in col_norms_sq.iter().enumerate().skip(k + 1) {
            if norm_sq_j > max_norm_sq {
                max_norm_sq = norm_sq_j;
                pivot_col = j;
            }
        }
        if pivot_col != k {
            swap_col_slices(&mut col_data, m_piv, k, pivot_col);
            perm.swap(k, pivot_col);
            col_norms_sq.swap(k, pivot_col);
        }

        let norm_sq = fast_norm_sq_4x(&col_data[k * m_piv + k..(k + 1) * m_piv]);
        let norm = norm_sq.sqrt();
        if norm == 0.0 {
            continue;
        }

        let x0 = col_data[k * m_piv + k];
        let alpha = if x0 >= 0.0 { -norm } else { norm };
        let v0 = x0 - alpha;
        col_data[k * m_piv + k] = alpha;

        let inv_v0 = 1.0 / v0;
        let mut tail_sq = 0.0_f64;
        for slot in &mut col_data[k * m_piv + k + 1..(k + 1) * m_piv] {
            let vi = *slot * inv_v0;
            *slot = vi;
            tail_sq += vi * vi;
        }
        let beta = 2.0 / (1.0 + tail_sq);

        let (left_buf, right_buf) = col_data.split_at_mut((k + 1) * m_piv);
        let v_tail = &left_buf[k * m_piv + k + 1..(k + 1) * m_piv];

        let dot_y = qtb[k] + dot_product(v_tail, &qtb[(k + 1)..m_piv])?;
        let scale_y = beta * dot_y;
        if scale_y != 0.0 {
            qtb[k] -= scale_y;
            fast_axpy_4x(&mut qtb[(k + 1)..m_piv], -scale_y, v_tail);
        }

        for (offset, col_j) in right_buf.chunks_exact_mut(m_piv).enumerate() {
            let j = k + 1 + offset;
            let dot = col_j[k] + fast_dot_4x(v_tail, &col_j[(k + 1)..m_piv]);
            let scale = beta * dot;
            if scale != 0.0 {
                col_j[k] -= scale;
                col_norms_sq[j] =
                    fast_householder_update_4x(&mut col_j[(k + 1)..m_piv], scale, v_tail);
            } else {
                let ck = col_j[k];
                let mut rem_sq = col_norms_sq[j] - ck * ck;
                if rem_sq < 0.0 {
                    rem_sq = fast_norm_sq_4x(&col_j[(k + 1)..m_piv]);
                }
                col_norms_sq[j] = rem_sq;
            }
        }
    }

    // Extract upper-triangular R (k_max x p) and determine numerical rank.
    let mut r_factor = Matrix::zeros(k_max, p)?;
    let r_data = r_factor.as_mut_slice();
    for c in 0..p {
        let col = &col_data[c * m_piv..(c + 1) * m_piv];
        let r_rows_for_c = (c + 1).min(k_max);
        for r in 0..r_rows_for_c {
            r_data[r * p + c] = col[r];
        }
    }
    drop(col_data);

    let r00 = r_data[0].abs();
    let rank_tol = (n.max(p) as f64) * F64_EPS * r00;
    let mut rank = 0_usize;
    if r00 > 0.0 {
        for j in 0..k_max {
            if r_data[j * p + j].abs() > rank_tol {
                rank = j + 1;
            } else {
                break;
            }
        }
    }

    // Back-substitution on R_{11} * z = qtb[..rank].
    let mut z = vec![0.0_f64; rank];
    for i in (0..rank).rev() {
        let mut sum = qtb[i];
        for j in (i + 1)..rank {
            sum -= r_data[i * p + j] * z[j];
        }
        let diag = r_data[i * p + i];
        if diag == 0.0 || !diag.is_finite() {
            return Err(LoadfcstError::SingularMatrix {
                context: "solve_ols_qr(back_substitution)".to_string(),
            });
        }
        z[i] = sum / diag;
    }
    let mut coefficients = vec![0.0_f64; p];
    for i in 0..rank {
        let orig_j = perm[i];
        if scales[orig_j] > 0.0 {
            coefficients[orig_j] = z[i] / scales[orig_j];
        }
    }

    // Corrected Semi-Normal Equations (Bjorck 1996, Section 2.9.2) iterative refinement on
    // the active full-rank subset so both direct QR and multi-core TSQR match LAPACK/SciPy
    // and each other to sub-1e-10 absolute tolerance even on cubic-interaction designs.
    let compute_resid_and_xtr = |beta_vec: &[f64], xtr_out: &mut [f64]| -> Result<()> {
        let x_slice = x.as_slice();
        let accum_chunk = |sub_x: &[f64], sub_y: &[f64], phi: &mut [f64], plo: &mut [f64]| {
            let mut blk = vec![0.0_f64; p];
            for (blk_start, y_blk) in sub_y.chunks(64).enumerate() {
                blk.fill(0.0);
                let base_r = blk_start * 64;
                for (off, &yi) in y_blk.iter().enumerate() {
                    let row = &sub_x[(base_r + off) * p..(base_r + off + 1) * p];
                    let mut ps = 0.0_f64;
                    let mut pc = 0.0_f64;
                    for (xj, &bj) in row.iter().zip(beta_vec.iter()) {
                        let xval = *xj;
                        if xval != 0.0 {
                            two_sum_step(&mut ps, &mut pc, xval * bj);
                        }
                    }
                    let ri = (yi - ps) - pc;
                    if ri != 0.0 {
                        fast_axpy_4x(&mut blk, ri, row);
                    }
                }
                for j in 0..p {
                    two_sum_step(&mut phi[j], &mut plo[j], blk[j]);
                }
            }
        };

        xtr_out.fill(0.0);
        if workers >= 2 && n >= 4096 && p >= 32 {
            let n_chunks = workers.min(n / 1024).max(1);
            let chunk_rows = n.div_ceil(n_chunks);
            let actual_chunks = n.div_ceil(chunk_rows);
            let mut partial_hi = vec![0.0_f64; actual_chunks * p];
            let mut partial_lo = vec![0.0_f64; actual_chunks * p];
            std::thread::scope(|s| {
                for (c_idx, (phi, plo)) in partial_hi
                    .chunks_exact_mut(p)
                    .zip(partial_lo.chunks_exact_mut(p))
                    .enumerate()
                {
                    let r0 = c_idx * chunk_rows;
                    let r1 = (r0 + chunk_rows).min(n);
                    let sub_x = &x_slice[r0 * p..r1 * p];
                    let sub_y = &y[r0..r1];
                    s.spawn(move || accum_chunk(sub_x, sub_y, phi, plo));
                }
            });
            let mut comp = vec![0.0_f64; p];
            for (phi, plo) in partial_hi.chunks_exact(p).zip(partial_lo.chunks_exact(p)) {
                for j in 0..p {
                    two_sum_step(&mut xtr_out[j], &mut comp[j], phi[j]);
                    comp[j] += plo[j];
                }
            }
            for j in 0..p {
                xtr_out[j] += comp[j];
            }
            Ok(())
        } else {
            let mut comp = vec![0.0_f64; p];
            accum_chunk(x_slice, y, xtr_out, &mut comp);
            for j in 0..p {
                xtr_out[j] += comp[j];
            }
            Ok(())
        }
    };

    if rank > 0 && p >= 16 {
        let mut xtr = vec![0.0_f64; p];
        let mut w_ref = vec![0.0_f64; rank];
        let mut dz = vec![0.0_f64; rank];
        let mut cand = vec![0.0_f64; p];

        let scaled_grad_norm_sq = |g: &[f64]| -> f64 {
            let mut acc = 0.0_f64;
            for &orig_i in perm.iter().take(rank) {
                let sc = scales[orig_i];
                if sc > 0.0 {
                    let v = g[orig_i] / sc;
                    acc += v * v;
                }
            }
            acc
        };

        compute_resid_and_xtr(&coefficients, &mut xtr)?;
        let mut cur_g_sq = scaled_grad_norm_sq(&xtr);

        for _step in 0..2 {
            // Forward solve R_{11}^T * w = D_1^{-1} P_1^T (X^T r).
            let mut ref_ok = true;
            for i in 0..rank {
                let orig_i = perm[i];
                let sc = scales[orig_i];
                if sc <= 0.0 {
                    ref_ok = false;
                    break;
                }
                let mut sum = xtr[orig_i] / sc;
                for k_idx in 0..i {
                    sum -= r_data[k_idx * p + i] * w_ref[k_idx];
                }
                let diag = r_data[i * p + i];
                if diag == 0.0 || !diag.is_finite() {
                    ref_ok = false;
                    break;
                }
                w_ref[i] = sum / diag;
            }
            if !ref_ok {
                break;
            }
            // Backward solve R_{11} * dz = w.
            for i in (0..rank).rev() {
                let mut sum = w_ref[i];
                for j in (i + 1)..rank {
                    sum -= r_data[i * p + j] * dz[j];
                }
                dz[i] = sum / r_data[i * p + i];
            }
            if !dz.iter().all(|v| v.is_finite()) {
                break;
            }
            cand.copy_from_slice(&coefficients);
            for i in 0..rank {
                let orig_j = perm[i];
                if scales[orig_j] > 0.0 {
                    cand[orig_j] += dz[i] / scales[orig_j];
                }
            }
            compute_resid_and_xtr(&cand, &mut xtr)?;
            let new_g_sq = scaled_grad_norm_sq(&xtr);
            if new_g_sq.is_finite() && new_g_sq < cur_g_sq {
                coefficients.copy_from_slice(&cand);
                cur_g_sq = new_g_sq;
            } else {
                break;
            }
        }
    }

    let mut dropped_columns: Vec<usize> = perm[rank..].to_vec();
    dropped_columns.sort_unstable();

    // Compute upper-triangular R_{11}^{-1} with contiguous row-wise AXPY (zero strided column reads).
    let mut r_inv = vec![0.0_f64; rank * rank];
    for i in (0..rank).rev() {
        let diag = r_data[i * p + i];
        if diag == 0.0 || !diag.is_finite() {
            return Err(LoadfcstError::SingularMatrix {
                context: "solve_ols_qr(gram_inverse)".to_string(),
            });
        }
        let inv_diag = 1.0 / diag;
        r_inv[i * rank + i] = inv_diag;
        if i + 1 < rank {
            let (top_r, bot_r) = r_inv.split_at_mut((i + 1) * rank);
            let row_i = &mut top_r[i * rank..(i + 1) * rank];
            for k_idx in (i + 1)..rank {
                let r_ik = r_data[i * p + k_idx];
                if r_ik == 0.0 {
                    continue;
                }
                let factor = -r_ik * inv_diag;
                let row_k = &bot_r[(k_idx - (i + 1)) * rank..(k_idx - i) * rank];
                fast_axpy_4x(&mut row_i[k_idx..rank], factor, &row_k[k_idx..rank]);
            }
        }
    }

    let mut xtx_inv = Matrix::zeros(p, p)?;
    let inv_data = xtx_inv.as_mut_slice();
    if workers >= 2 && rank > 64 {
        // Compute upper-triangular gram blocks G_{ij} = row_i[j..rank] . row_j[j..rank] in parallel.
        let mut gram_perm = vec![0.0_f64; rank * rank];
        let chunk_r = rank.div_ceil(workers);
        std::thread::scope(|s| {
            let r_inv_ref = &r_inv;
            for (c_idx, out_rows) in gram_perm.chunks_mut(chunk_r * rank).enumerate() {
                let i_start = c_idx * chunk_r;
                let n_local = out_rows.len() / rank;
                s.spawn(move || {
                    for local_i in 0..n_local {
                        let i = i_start + local_i;
                        let row_i = &r_inv_ref[i * rank..(i + 1) * rank];
                        let out_row = &mut out_rows[local_i * rank..(local_i + 1) * rank];
                        for j in i..rank {
                            let row_j = &r_inv_ref[j * rank..(j + 1) * rank];
                            out_row[j] =
                                dot_product(&row_i[j..rank], &row_j[j..rank]).unwrap_or(0.0);
                        }
                    }
                });
            }
        });
        for i in 0..rank {
            let orig_i = perm[i];
            if scales[orig_i] == 0.0 {
                continue;
            }
            let inv_si = 1.0 / scales[orig_i];
            for j in i..rank {
                let orig_j = perm[j];
                if scales[orig_j] == 0.0 {
                    continue;
                }
                let val = gram_perm[i * rank + j] * inv_si / scales[orig_j];
                inv_data[orig_i * p + orig_j] = val;
                inv_data[orig_j * p + orig_i] = val;
            }
        }
    } else {
        for i in 0..rank {
            let orig_i = perm[i];
            if scales[orig_i] == 0.0 {
                continue;
            }
            let inv_si = 1.0 / scales[orig_i];
            let row_i = &r_inv[i * rank..(i + 1) * rank];
            for j in i..rank {
                let orig_j = perm[j];
                if scales[orig_j] == 0.0 {
                    continue;
                }
                let val = dot_product(&row_i[j..rank], &r_inv[j * rank + j..(j + 1) * rank])?
                    * inv_si
                    / scales[orig_j];
                inv_data[orig_i * p + orig_j] = val;
                inv_data[orig_j * p + orig_i] = val;
            }
        }
    }

    let mut fitted = vec![0.0_f64; n];
    x.matvec_fast_into(&coefficients, &mut fitted)?;
    let mut residuals = vec![0.0_f64; n];
    let mut rss_sum = 0.0_f64;
    let mut rss_comp = 0.0_f64;
    for i in 0..n {
        let e = y[i] - fitted[i];
        residuals[i] = e;
        neumaier_add_step(&mut rss_sum, &mut rss_comp, e * e);
    }
    let rss = rss_sum + rss_comp;
    let df_resid = n.saturating_sub(rank);
    if df_resid == 0 {
        return Err(LoadfcstError::InsufficientObservations {
            required: rank + 1,
            actual: n,
        });
    }
    let sigma2 = rss / (df_resid as f64);

    let y_mean = neumaier_sum(y) / (n as f64);
    let mut tss_sum = 0.0_f64;
    let mut tss_comp = 0.0_f64;
    for &yi in y {
        let d = yi - y_mean;
        neumaier_add_step(&mut tss_sum, &mut tss_comp, d * d);
    }
    let tss = tss_sum + tss_comp;
    let r_squared = if tss > F64_EPS {
        1.0 - rss / tss
    } else {
        f64::NAN
    };
    let adj_r_squared = if tss > F64_EPS && n > 1 && df_resid > 0 {
        1.0 - (rss / (df_resid as f64)) / (tss / ((n - 1) as f64))
    } else {
        f64::NAN
    };

    Ok(OlsSolution {
        coefficients,
        fitted,
        residuals,
        rank,
        df_resid,
        sigma2,
        rss,
        r_squared,
        adj_r_squared,
        xtx_inv,
        dropped_columns,
    })
}

/// Solves ordinary least squares `min ||y - X beta||_2^2` via column-scaled, column-pivoted QR.
pub fn solve_ols_qr(x: &Matrix, y: &[f64]) -> Result<OlsSolution> {
    solve_ols_qr_with_threads(x, y, 1)
}

/// Compact flat CSR matrix (`n_rows x n_cols`) avoiding massive zero-filled dense buffers
/// for structured sparse regression designs (e.g., Tao Hong 285-col with <= 15 nnz/row).
#[derive(Debug, Clone)]
pub(crate) struct SparseCsrRows {
    pub(crate) rows: usize,
    pub(crate) cols: usize,
    pub(crate) row_ptr: Vec<usize>,
    pub(crate) col_ind: Vec<usize>,
    pub(crate) values: Vec<f64>,
}

impl SparseCsrRows {
    /// Converts to a dense row-major [`Matrix`] (used only on ill-conditioned QR fallback).
    pub(crate) fn to_dense_matrix(&self) -> Result<Matrix> {
        let mut mat = Matrix::zeros(self.rows, self.cols)?;
        let data = mat.as_mut_slice();
        for r in 0..self.rows {
            let row_off = r * self.cols;
            let start = self.row_ptr[r];
            let end = self.row_ptr[r + 1];
            for idx in start..end {
                data[row_off + self.col_ind[idx]] = self.values[idx];
            }
        }
        Ok(mat)
    }

    /// Computes column L2 norms in parallel across row chunks.
    pub(crate) fn col_norms(&self, workers: usize) -> Vec<f64> {
        let p = self.cols;
        let n = self.rows;
        let mut sq = vec![0.0_f64; p];
        if workers >= 2 && n >= 2048 {
            let n_chunks = workers.min(n / 512).max(1);
            let chunk_rows = n.div_ceil(n_chunks);
            let actual = n.div_ceil(chunk_rows);
            let mut partials = vec![0.0_f64; actual * p];
            std::thread::scope(|s| {
                for (c_idx, part) in partials.chunks_exact_mut(p).enumerate() {
                    let r0 = c_idx * chunk_rows;
                    let r1 = (r0 + chunk_rows).min(n);
                    s.spawn(move || {
                        for r in r0..r1 {
                            let st = self.row_ptr[r];
                            let en = self.row_ptr[r + 1];
                            for k in st..en {
                                let v = self.values[k];
                                part[self.col_ind[k]] += v * v;
                            }
                        }
                    });
                }
            });
            for part in partials.chunks_exact(p) {
                fast_axpy_4x(&mut sq, 1.0, part);
            }
        } else {
            for r in 0..n {
                let st = self.row_ptr[r];
                let en = self.row_ptr[r + 1];
                for k in st..en {
                    let v = self.values[k];
                    sq[self.col_ind[k]] += v * v;
                }
            }
        }
        for s in &mut sq {
            *s = s.sqrt();
        }
        sq
    }

    /// Computes `out = X * beta` in place from sparse rows.
    pub(crate) fn matvec_into(&self, beta: &[f64], out: &mut [f64]) {
        for (r, slot) in out.iter_mut().enumerate().take(self.rows) {
            let st = self.row_ptr[r];
            let en = self.row_ptr[r + 1];
            let mut s = 0.0_f64;
            let mut c = 0.0_f64;
            for k in st..en {
                two_sum_step(&mut s, &mut c, self.values[k] * beta[self.col_ind[k]]);
            }
            *slot = s + c;
        }
    }

    /// Computes `xtr_out = (X * D^{-1})^T (y - X * beta)` in one compensated pass.
    pub(crate) fn resid_xtr_scaled_into(
        &self,
        y: &[f64],
        beta: &[f64],
        inv_scales: &[f64],
        xtr_out: &mut [f64],
        workers: usize,
    ) {
        let n = self.rows;
        let p = self.cols;
        let accum_range = |r0: usize, r1: usize, hi: &mut [f64], lo: &mut [f64]| {
            for (r, &yi) in y.iter().enumerate().take(r1).skip(r0) {
                let st = self.row_ptr[r];
                let en = self.row_ptr[r + 1];
                let mut ps = 0.0_f64;
                let mut pc = 0.0_f64;
                for k in st..en {
                    two_sum_step(&mut ps, &mut pc, self.values[k] * beta[self.col_ind[k]]);
                }
                let ri = (yi - ps) - pc;
                if ri != 0.0 {
                    for k in st..en {
                        let col = self.col_ind[k];
                        two_sum_step(&mut hi[col], &mut lo[col], ri * self.values[k]);
                    }
                }
            }
        };
        let mut hi = vec![0.0_f64; p];
        let mut lo = vec![0.0_f64; p];
        if workers >= 2 && n >= 4096 {
            let n_chunks = workers.min(n / 1024).max(1);
            let chunk_rows = n.div_ceil(n_chunks);
            let actual = n.div_ceil(chunk_rows);
            let mut p_hi = vec![0.0_f64; actual * p];
            let mut p_lo = vec![0.0_f64; actual * p];
            std::thread::scope(|s| {
                for (c_idx, (l_hi, l_lo)) in p_hi
                    .chunks_exact_mut(p)
                    .zip(p_lo.chunks_exact_mut(p))
                    .enumerate()
                {
                    let r0 = c_idx * chunk_rows;
                    let r1 = (r0 + chunk_rows).min(n);
                    let f_ref = &accum_range;
                    s.spawn(move || f_ref(r0, r1, l_hi, l_lo));
                }
            });
            for (l_hi, l_lo) in p_hi.chunks_exact(p).zip(p_lo.chunks_exact(p)) {
                for j in 0..p {
                    two_sum_step(&mut hi[j], &mut lo[j], l_hi[j]);
                    lo[j] += l_lo[j];
                }
            }
        } else {
            accum_range(0, n, &mut hi, &mut lo);
        }
        for j in 0..p {
            xtr_out[j] = (hi[j] + lo[j]) * inv_scales[j];
        }
    }
}

/// Exact error-free product `a * b == p + err` via Veltkamp/Dekker splitting (pure safe IEEE-754 `f64`).
#[inline]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    const SPLIT: f64 = 134_217_729.0; // (1 << 27) + 1
    let p = a * b;
    let ca = SPLIT * a;
    let a_hi = ca - (ca - a);
    let a_lo = a - a_hi;
    let cb = SPLIT * b;
    let b_hi = cb - (cb - b);
    let b_lo = b - b_hi;
    let err = ((a_hi * b_hi - p) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo;
    (p, err)
}

/// Computes scaled Gram matrix `G = (X * D^{-1})^T (X * D^{-1})` in exact double-double `(hi, lo)`
/// precision using sparse rows and TwoSum-compensated accumulation across threads.
impl SparseCsrRows {
    pub(crate) fn xtx_scaled_dd(
        &self,
        inv_scales: &[f64],
        workers: usize,
    ) -> Result<(Vec<f64>, Vec<f64>)> {
        let n = self.rows;
        let p = self.cols;
        let p2 = p * p;

        let accum_range = |r0: usize, r1: usize, hi: &mut [f64], lo: &mut [f64]| {
            for r in r0..r1 {
                let st = self.row_ptr[r];
                let en = self.row_ptr[r + 1];
                for a in st..en {
                    let i = self.col_ind[a];
                    let vi = self.values[a];
                    let row_off = i * p;
                    for b in a..en {
                        let j = self.col_ind[b];
                        let (ph, pl) = two_prod(vi, self.values[b]);
                        let idx = row_off + j;
                        two_sum_step(&mut hi[idx], &mut lo[idx], ph);
                        lo[idx] += pl;
                    }
                }
            }
        };

        let mut g_hi = vec![0.0_f64; p2];
        let mut g_lo = vec![0.0_f64; p2];
        if workers >= 2 && n >= 2048 {
            let n_chunks = workers.min(n / 512).max(1);
            let chunk_rows = n.div_ceil(n_chunks);
            let actual = n.div_ceil(chunk_rows);
            let mut p_hi = vec![0.0_f64; actual * p2];
            let mut p_lo = vec![0.0_f64; actual * p2];
            std::thread::scope(|s| {
                for (c_idx, (l_hi, l_lo)) in p_hi
                    .chunks_exact_mut(p2)
                    .zip(p_lo.chunks_exact_mut(p2))
                    .enumerate()
                {
                    let r0 = c_idx * chunk_rows;
                    let r1 = (r0 + chunk_rows).min(n);
                    let f_ref = &accum_range;
                    s.spawn(move || f_ref(r0, r1, l_hi, l_lo));
                }
            });
            for (l_hi, l_lo) in p_hi.chunks_exact(p2).zip(p_lo.chunks_exact(p2)) {
                for i in 0..p {
                    let off = i * p + i;
                    let end = (i + 1) * p;
                    for idx in off..end {
                        two_sum_step(&mut g_hi[idx], &mut g_lo[idx], l_hi[idx]);
                        g_lo[idx] += l_lo[idx];
                    }
                }
            }
        } else {
            accum_range(0, n, &mut g_hi, &mut g_lo);
        }

        let mut out_hi = vec![0.0_f64; p2];
        let mut out_lo = vec![0.0_f64; p2];
        for i in 0..p {
            let si = inv_scales[i];
            for j in i..p {
                let idx = i * p + j;
                let (s_ph, s_pl) = two_prod(si, inv_scales[j]);
                let (t1h, t1l) = two_prod(g_hi[idx], s_ph);
                let extra = g_hi[idx] * s_pl + g_lo[idx] * s_ph;
                let mut h = t1h;
                let mut l = t1l;
                two_sum_step(&mut h, &mut l, extra);
                // Re-normalize (h, l) so |l| <= 0.5 ulp(h).
                let s = h + l;
                let l_norm = l - (s - h);
                out_hi[idx] = s;
                out_lo[idx] = l_norm;
                out_hi[j * p + i] = s;
                out_lo[j * p + i] = l_norm;
            }
        }
        Ok((out_hi, out_lo))
    }
}

/// Fast sparse normal-equations Cholesky OLS with double-double Gram accumulation, exact
/// double-double `G^{-1}` Newton-Schulz refinement, VIF/pivot conditioning guards, and 2-step
/// compensated residual refinement. Returns `Ok(None)` to fall back to pivoted QR whenever
/// rank-deficient or ill-conditioned.
pub(crate) fn solve_ols_sparse_cholesky(
    csr: &SparseCsrRows,
    y: &[f64],
    n_threads: usize,
) -> Result<Option<OlsSolution>> {
    let n = csr.rows;
    let p = csr.cols;
    if n <= p || p == 0 || y.len() != n {
        return Ok(None);
    }
    let workers = resolve_thread_count(n_threads);
    let scales = csr.col_norms(workers);
    if scales.iter().any(|&s| s <= 0.0 || !s.is_finite()) {
        return Ok(None);
    }
    let inv_scales: Vec<f64> = scales.iter().map(|&s| 1.0 / s).collect();

    let (gram_hi, gram_lo) = csr.xtx_scaled_dd(&inv_scales, workers)?;
    let gram = Matrix::from_row_major(p, p, gram_hi.clone())?;
    let mut lower = Matrix::zeros(p, p)?;
    if cholesky_into(&gram, &mut lower).is_err() {
        return Ok(None);
    }
    let l_data = lower.as_slice();
    let mut min_diag = f64::INFINITY;
    for i in 0..p {
        min_diag = min_diag.min(l_data[i * p + i]);
    }
    if min_diag < 1e-3 || !min_diag.is_finite() {
        return Ok(None);
    }

    // Invert lower-triangular L via contiguous row-wise AXPY: L_inv * L = I.
    let mut l_inv = vec![0.0_f64; p * p];
    for i in 0..p {
        let diag = l_data[i * p + i];
        let inv_diag = 1.0 / diag;
        l_inv[i * p + i] = inv_diag;
        let (top, bot) = l_inv.split_at_mut(i * p);
        let row_i = &mut bot[..p];
        for k in 0..i {
            let l_ik = l_data[i * p + k];
            if l_ik == 0.0 {
                continue;
            }
            let factor = -l_ik * inv_diag;
            fast_axpy_4x(&mut row_i[..=k], factor, &top[k * p..k * p + k + 1]);
        }
    }

    // Compute initial G_inv = L_inv^T * L_inv (symmetric).
    let mut l_inv_t = vec![0.0_f64; p * p];
    transpose_to_col_major(&l_inv, p, p, &mut l_inv_t);
    let mut g_inv = vec![0.0_f64; p * p];
    let compute_ginv_row = |i: usize, out_row: &mut [f64]| {
        let row_i = &l_inv_t[i * p..(i + 1) * p];
        for j in i..p {
            let row_j = &l_inv_t[j * p..(j + 1) * p];
            out_row[j] = dot_product(&row_i[j..p], &row_j[j..p]).unwrap_or(0.0);
        }
    };
    if workers >= 2 && p >= 64 {
        let chunk_r = p.div_ceil(workers);
        std::thread::scope(|s| {
            let lt_ref = &l_inv_t;
            for (c_idx, out_rows) in g_inv.chunks_mut(chunk_r * p).enumerate() {
                let i_start = c_idx * chunk_r;
                let n_local = out_rows.len() / p;
                s.spawn(move || {
                    for local_i in 0..n_local {
                        let i = i_start + local_i;
                        let row_i = &lt_ref[i * p..(i + 1) * p];
                        let out_row = &mut out_rows[local_i * p..(local_i + 1) * p];
                        for j in i..p {
                            let row_j = &lt_ref[j * p..(j + 1) * p];
                            out_row[j] = dot_product(&row_i[j..p], &row_j[j..p]).unwrap_or(0.0);
                        }
                    }
                });
            }
        });
    } else {
        for i in 0..p {
            let row_slice = &mut g_inv[i * p..(i + 1) * p];
            compute_ginv_row(i, row_slice);
        }
    }
    for i in 0..p {
        for j in 0..i {
            g_inv[i * p + j] = g_inv[j * p + i];
        }
    }
    let mut max_diag_ginv = 0.0_f64;
    for i in 0..p {
        let d = g_inv[i * p + i];
        if !d.is_finite() || d <= 0.0 {
            return Ok(None);
        }
        max_diag_ginv = max_diag_ginv.max(d);
    }
    // Exact VIF guard: ensure cond^2 stays well within double-precision parity tolerance.
    if max_diag_ginv > 2.0e6 {
        return Ok(None);
    }

    // One exact double-double residual refinement step on G_inv:
    //   R = I - G_dd * G_inv,   G_inv <- G_inv + G_inv * R
    // Eliminates cond(X_s)^2 rounding error in the Gram inverse down to ~1e-15 relative precision.
    // Cache-blocked over (k, j) with hoisted Veltkamp splitting of `a` (285^3 -> 285^2 splits)
    // and L1-resident panels of `g_inv`.
    let mut res_mat = vec![0.0_f64; p * p];
    let compute_res_rows = |i_start: usize, out_rows: &mut [f64]| {
        const SPLIT: f64 = 134_217_729.0; // (1 << 27) + 1
        const JB: usize = 64;
        const KB: usize = 32;
        let n_local = out_rows.len() / p;
        let mut s_tile = [0.0_f64; JB];
        let mut c_tile = [0.0_f64; JB];
        for local_i in 0..n_local {
            let i = i_start + local_i;
            let gh_row = &gram_hi[i * p..(i + 1) * p];
            let gl_row = &gram_lo[i * p..(i + 1) * p];
            let out_row = &mut out_rows[local_i * p..(local_i + 1) * p];
            for j0 in (0..p).step_by(JB) {
                let jb = (p - j0).min(JB);
                s_tile[..jb].fill(0.0);
                c_tile[..jb].fill(0.0);
                for k0 in (0..p).step_by(KB) {
                    let kb = (p - k0).min(KB);
                    for kk in 0..kb {
                        let k = k0 + kk;
                        let ah = gh_row[k];
                        let al = gl_row[k];
                        let ca = SPLIT * ah;
                        let a_hi = ca - (ca - ah);
                        let a_lo = ah - a_hi;
                        let b_slice = &g_inv[k * p + j0..k * p + j0 + jb];
                        for l in 0..jb {
                            let bj = b_slice[l];
                            let prod = ah * bj;
                            let cb = SPLIT * bj;
                            let b_hi = cb - (cb - bj);
                            let b_lo = bj - b_hi;
                            let p_err =
                                ((a_hi * b_hi - prod) + a_hi * b_lo + a_lo * b_hi) + a_lo * b_lo;
                            let s = s_tile[l];
                            let t = s + prod;
                            let v = t - s;
                            c_tile[l] += ((s - (t - v)) + (prod - v)) + p_err + al * bj;
                            s_tile[l] = t;
                        }
                    }
                }
                for l in 0..jb {
                    let j = j0 + l;
                    let eye = if i == j { 1.0 } else { 0.0 };
                    out_row[j] = (eye - s_tile[l]) - c_tile[l];
                }
            }
        }
    };
    if workers >= 2 && p >= 64 {
        let chunk_r = p.div_ceil(workers);
        std::thread::scope(|s| {
            let fn_ref = &compute_res_rows;
            for (c_idx, out_chunk) in res_mat.chunks_mut(chunk_r * p).enumerate() {
                let i_start = c_idx * chunk_r;
                s.spawn(move || fn_ref(i_start, out_chunk));
            }
        });
    } else {
        compute_res_rows(0, &mut res_mat);
    }

    let mut delta_inv = vec![0.0_f64; p * p];
    matmul_into_slices_threads(&g_inv, &res_mat, &mut delta_inv, p, p, p, workers);
    for i in 0..p {
        for j in i..p {
            let v = g_inv[i * p + j] + 0.5 * (delta_inv[i * p + j] + delta_inv[j * p + i]);
            g_inv[i * p + j] = v;
            g_inv[j * p + i] = v;
        }
    }

    let chol = CholeskyDecomposition { lower };
    let mut rhs = vec![0.0_f64; p];
    let zeros_beta = vec![0.0_f64; p];
    csr.resid_xtr_scaled_into(y, &zeros_beta, &inv_scales, &mut rhs, workers);

    let mut chol_ws = vec![0.0_f64; p];
    let mut beta_s = vec![0.0_f64; p];
    chol.solve_into(&rhs, &mut chol_ws, &mut beta_s)?;
    let mut coefficients = vec![0.0_f64; p];
    for j in 0..p {
        coefficients[j] = beta_s[j] * inv_scales[j];
    }

    // 2 steps of compensated residual iterative refinement in original coordinates.
    let mut xtr = vec![0.0_f64; p];
    let mut dz = vec![0.0_f64; p];
    let mut cand = vec![0.0_f64; p];
    csr.resid_xtr_scaled_into(y, &coefficients, &inv_scales, &mut xtr, workers);
    let mut cur_norm_sq = fast_norm_sq_4x(&xtr);
    for _ in 0..2 {
        if chol.solve_into(&xtr, &mut chol_ws, &mut dz).is_err() {
            break;
        }
        if !dz.iter().all(|v| v.is_finite()) {
            break;
        }
        for j in 0..p {
            cand[j] = coefficients[j] + dz[j] * inv_scales[j];
        }
        csr.resid_xtr_scaled_into(y, &cand, &inv_scales, &mut xtr, workers);
        let new_norm_sq = fast_norm_sq_4x(&xtr);
        if new_norm_sq.is_finite() && new_norm_sq < cur_norm_sq {
            coefficients.copy_from_slice(&cand);
            cur_norm_sq = new_norm_sq;
        } else {
            break;
        }
    }

    // Unscale symmetric (X^T X)^{-1}.
    let mut xtx_inv = Matrix::zeros(p, p)?;
    let inv_data = xtx_inv.as_mut_slice();
    for i in 0..p {
        let si = inv_scales[i];
        for j in i..p {
            let val = g_inv[i * p + j] * si * inv_scales[j];
            inv_data[i * p + j] = val;
            inv_data[j * p + i] = val;
        }
    }

    let mut fitted = vec![0.0_f64; n];
    csr.matvec_into(&coefficients, &mut fitted);
    let mut residuals = vec![0.0_f64; n];
    let mut rss_sum = 0.0_f64;
    let mut rss_comp = 0.0_f64;
    for i in 0..n {
        let e = y[i] - fitted[i];
        residuals[i] = e;
        neumaier_add_step(&mut rss_sum, &mut rss_comp, e * e);
    }
    let rss = rss_sum + rss_comp;
    let df_resid = n - p;
    let sigma2 = rss / (df_resid as f64);

    let y_mean = neumaier_sum(y) / (n as f64);
    let mut tss_sum = 0.0_f64;
    let mut tss_comp = 0.0_f64;
    for &yi in y {
        let d = yi - y_mean;
        neumaier_add_step(&mut tss_sum, &mut tss_comp, d * d);
    }
    let tss = tss_sum + tss_comp;
    let r_squared = if tss > F64_EPS {
        1.0 - rss / tss
    } else {
        f64::NAN
    };
    let adj_r_squared = if tss > F64_EPS && n > 1 {
        1.0 - (rss / (df_resid as f64)) / (tss / ((n - 1) as f64))
    } else {
        f64::NAN
    };

    Ok(Some(OlsSolution {
        coefficients,
        fitted,
        residuals,
        rank: p,
        df_resid,
        sigma2,
        rss,
        r_squared,
        adj_r_squared,
        xtx_inv,
        dropped_columns: Vec::new(),
    }))
}

/// Solves penalized least squares `min ||y - X theta||_2^2 + lambda * theta^T P theta`.
pub fn solve_penalized_ls(
    x: &Matrix,
    y: &[f64],
    penalty: &Matrix,
    lambda: f64,
) -> Result<OlsSolution> {
    let n = x.rows();
    let p = x.cols();
    if n != y.len() {
        return Err(LoadfcstError::DimensionMismatch {
            context: "solve_penalized_ls".to_string(),
            expected: format!("y length {n}"),
            actual: format!("y length {}", y.len()),
        });
    }
    if penalty.rows() != p || penalty.cols() != p {
        return Err(LoadfcstError::DimensionMismatch {
            context: "solve_penalized_ls(penalty)".to_string(),
            expected: format!("{p}x{p}"),
            actual: format!("{}x{}", penalty.rows(), penalty.cols()),
        });
    }
    if lambda < 0.0 || !lambda.is_finite() {
        return Err(LoadfcstError::InvalidParameter {
            name: "lambda".to_string(),
            reason: "smoothing parameter must be finite and >= 0".to_string(),
        });
    }
    x.validate_finite("solve_penalized_ls(X)")?;
    penalty.validate_finite("solve_penalized_ls(P)")?;
    if y.iter().any(|v| !v.is_finite()) {
        return Err(LoadfcstError::NonFiniteValue {
            context: "solve_penalized_ls(y)".to_string(),
        });
    }

    if lambda == 0.0 {
        return solve_ols_qr(x, y);
    }

    let (r_p, _pos_evals) = symmetric_psd_sqrt_factor(penalty, 1e-12)?;
    let r_rows = r_p.rows();
    let aug_x = if r_rows > 0 {
        let scaled_rp = r_p.scale(lambda.sqrt())?;
        x.vstack(&scaled_rp)?
    } else {
        x.clone()
    };
    let mut aug_y = Vec::with_capacity(n + r_rows);
    aug_y.extend_from_slice(y);
    aug_y.resize(n + r_rows, 0.0);

    // Column-scaled pivoted QR on the augmented system [X; sqrt(lambda) R_P].
    let aug_n = aug_x.rows();
    let mut scales = vec![0.0_f64; p];
    let ax_data = aug_x.as_slice();
    for r in 0..aug_n {
        let row = &ax_data[r * p..(r + 1) * p];
        for j in 0..p {
            scales[j] += row[j] * row[j];
        }
    }
    for s in &mut scales {
        *s = s.sqrt();
    }
    let mut ax_scaled = Matrix::zeros(aug_n, p)?;
    let axs_data = ax_scaled.as_mut_slice();
    for r in 0..aug_n {
        let src = &ax_data[r * p..(r + 1) * p];
        let dst = &mut axs_data[r * p..(r + 1) * p];
        for j in 0..p {
            if scales[j] > 0.0 {
                dst[j] = src[j] / scales[j];
            }
        }
    }

    let qr = qr_pivoted(&ax_scaled)?;
    let rank = qr.rank;
    let beta_scaled = qr.solve_least_squares(&aug_y)?;
    let mut coefficients = vec![0.0_f64; p];
    for j in 0..p {
        if scales[j] > 0.0 {
            coefficients[j] = beta_scaled[j] / scales[j];
        }
    }
    let mut dropped_columns: Vec<usize> = qr.perm[rank..].to_vec();
    dropped_columns.sort_unstable();

    let inv_scaled = qr.gram_inverse()?;
    let inv_s_data = inv_scaled.as_slice();
    let mut h_lambda = Matrix::zeros(p, p)?;
    let h_data = h_lambda.as_mut_slice();
    for i in 0..p {
        if scales[i] == 0.0 {
            continue;
        }
        let inv_si = 1.0 / scales[i];
        for j in 0..p {
            if scales[j] == 0.0 {
                continue;
            }
            h_data[i * p + j] = inv_s_data[i * p + j] * inv_si / scales[j];
        }
    }

    let mut fitted = vec![0.0_f64; n];
    x.matvec_fast_into(&coefficients, &mut fitted)?;
    let mut residuals = vec![0.0_f64; n];
    let mut rss_sum = 0.0_f64;
    let mut rss_comp = 0.0_f64;
    for i in 0..n {
        let e = y[i] - fitted[i];
        residuals[i] = e;
        neumaier_add_step(&mut rss_sum, &mut rss_comp, e * e);
    }
    let rss = rss_sum + rss_comp;
    let df_resid = n.saturating_sub(rank);
    if df_resid == 0 {
        return Err(LoadfcstError::InsufficientObservations {
            required: rank + 1,
            actual: n,
        });
    }
    let sigma2 = rss / (df_resid as f64);

    let y_mean = neumaier_sum(y) / (n as f64);
    let mut tss_sum = 0.0_f64;
    let mut tss_comp = 0.0_f64;
    for &yi in y {
        let d = yi - y_mean;
        neumaier_add_step(&mut tss_sum, &mut tss_comp, d * d);
    }
    let tss = tss_sum + tss_comp;
    let r_squared = if tss > F64_EPS {
        1.0 - rss / tss
    } else {
        f64::NAN
    };
    let adj_r_squared = if tss > F64_EPS && n > 1 {
        1.0 - (rss / (df_resid as f64)) / (tss / ((n - 1) as f64))
    } else {
        f64::NAN
    };

    Ok(OlsSolution {
        coefficients,
        fitted,
        residuals,
        rank,
        df_resid,
        sigma2,
        rss,
        r_squared,
        adj_r_squared,
        xtx_inv: h_lambda,
        dropped_columns,
    })
}

/// Computes empirical quantile `q in [0, 1]` using Hyndman-Fan Type 7 linear interpolation.
pub fn empirical_quantile_type7(values: &[f64], q: f64) -> Result<f64> {
    if values.is_empty() {
        return Err(LoadfcstError::InsufficientObservations {
            required: 1,
            actual: 0,
        });
    }
    if !(0.0..=1.0).contains(&q) || !q.is_finite() {
        return Err(LoadfcstError::InvalidParameter {
            name: "q".to_string(),
            reason: format!("quantile must lie in [0, 1], got {q}"),
        });
    }
    if values.iter().any(|v| !v.is_finite()) {
        return Err(LoadfcstError::NonFiniteValue {
            context: "empirical_quantile_type7".to_string(),
        });
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    Ok(empirical_quantile_type7_sorted(&sorted, q))
}

/// Computes Hyndman-Fan Type 7 quantile from an already sorted finite slice.
pub fn empirical_quantile_type7_sorted(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let pos = q * ((n - 1) as f64);
    let lo = (pos.floor() as usize).min(n - 1);
    let hi = (pos.ceil() as usize).min(n - 1);
    let frac = pos - (lo as f64);
    sorted[lo] + frac * (sorted[hi] - sorted[lo])
}

/// Computes `ln(Gamma(x))` for `x > 0` via the Lanczos approximation (`g = 7`, 9 coefficients),
/// accurate to ~`1e-15` relative precision.
pub fn ln_gamma(x: f64) -> Result<f64> {
    if !x.is_finite() || x <= 0.0 {
        return Err(LoadfcstError::InvalidParameter {
            name: "x".to_string(),
            reason: format!("ln_gamma requires finite x > 0, got {x}"),
        });
    }
    const COEFFS: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        let sin_term = (std::f64::consts::PI * x).sin();
        return Ok(std::f64::consts::PI.ln() - sin_term.ln() - ln_gamma(1.0 - x)?);
    }
    let z = x - 1.0;
    let mut acc = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        acc += c / (z + (i as f64));
    }
    let t = z + 7.5;
    let half_ln_2pi = 0.5 * (2.0 * std::f64::consts::PI).ln();
    Ok(half_ln_2pi + (z + 0.5) * t.ln() - t + acc.ln())
}

/// Computes the regularized incomplete beta function `I_x(a, b)` for `x in [0, 1]`, `a > 0`, `b > 0`
/// using symmetry transformation and Lentz's modified continued fraction to `1e-14`.
pub fn regularized_incomplete_beta(x: f64, a: f64, b: f64) -> Result<f64> {
    if !x.is_finite() || !(0.0..=1.0).contains(&x) {
        return Err(LoadfcstError::InvalidParameter {
            name: "x".to_string(),
            reason: format!("x must lie in [0, 1], got {x}"),
        });
    }
    if !a.is_finite() || a <= 0.0 || !b.is_finite() || b <= 0.0 {
        return Err(LoadfcstError::InvalidParameter {
            name: "a,b".to_string(),
            reason: format!("beta shape parameters must be > 0, got ({a}, {b})"),
        });
    }
    if x == 0.0 {
        return Ok(0.0);
    }
    if x == 1.0 {
        return Ok(1.0);
    }
    let ln_bt = ln_gamma(a + b)? - ln_gamma(a)? - ln_gamma(b)? + a * x.ln() + b * (-x).ln_1p();
    let bt = ln_bt.exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        Ok((bt * betacf(a, b, x)? / a).clamp(0.0, 1.0))
    } else {
        Ok((1.0 - bt * betacf(b, a, 1.0 - x)? / b).clamp(0.0, 1.0))
    }
}

fn betacf(a: f64, b: f64, x: f64) -> Result<f64> {
    const MAX_ITER: usize = 500;
    const EPS: f64 = 1e-14;
    const FPMIN: f64 = 1e-300;

    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;

    let mut c = 1.0_f64;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;

    for m in 1..=MAX_ITER {
        let mf = m as f64;
        let m2 = 2.0 * mf;
        // Even step.
        let aa_even = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa_even * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa_even / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;

        // Odd step.
        let aa_odd = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa_odd * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa_odd / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < EPS {
            return Ok(h);
        }
    }

    Err(LoadfcstError::ConvergenceFailure {
        solver: "betacf".to_string(),
        iterations: MAX_ITER,
        residual: EPS,
    })
}

/// Computes the regularized lower incomplete gamma function `P(a, x)` for `a > 0, x >= 0`.
pub fn regularized_lower_gamma(a: f64, x: f64) -> Result<f64> {
    if !a.is_finite() || a <= 0.0 || !x.is_finite() || x < 0.0 {
        return Err(LoadfcstError::InvalidParameter {
            name: "a,x".to_string(),
            reason: format!("expected a > 0 and x >= 0, got ({a}, {x})"),
        });
    }
    if x == 0.0 {
        return Ok(0.0);
    }
    if x < a + 1.0 {
        // Series representation.
        let gln = ln_gamma(a)?;
        let mut ap = a;
        let mut sum = 1.0 / a;
        let mut del = sum;
        for _ in 0..500 {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if del.abs() < sum.abs() * 1e-15 {
                let res = sum * (-x + a * x.ln() - gln).exp();
                return Ok(res.clamp(0.0, 1.0));
            }
        }
        Err(LoadfcstError::ConvergenceFailure {
            solver: "regularized_lower_gamma(series)".to_string(),
            iterations: 500,
            residual: del.abs(),
        })
    } else {
        Ok(1.0 - regularized_upper_gamma(a, x)?)
    }
}

/// Computes the regularized upper incomplete gamma function `Q(a, x) = 1 - P(a, x)`.
pub fn regularized_upper_gamma(a: f64, x: f64) -> Result<f64> {
    if !a.is_finite() || a <= 0.0 || !x.is_finite() || x < 0.0 {
        return Err(LoadfcstError::InvalidParameter {
            name: "a,x".to_string(),
            reason: format!("expected a > 0 and x >= 0, got ({a}, {x})"),
        });
    }
    if x == 0.0 {
        return Ok(1.0);
    }
    if x < a + 1.0 {
        return Ok(1.0 - regularized_lower_gamma(a, x)?);
    }
    const FPMIN: f64 = 1e-300;
    let gln = ln_gamma(a)?;
    let mut b = x + 1.0 - a;
    let mut c = 1.0 / FPMIN;
    let mut d = 1.0 / b;
    let mut h = d;
    for i in 1..=500 {
        let an = -(i as f64) * ((i as f64) - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = b + an / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < 1e-15 {
            let res = (-x + a * x.ln() - gln).exp() * h;
            return Ok(res.clamp(0.0, 1.0));
        }
    }
    Err(LoadfcstError::ConvergenceFailure {
        solver: "regularized_upper_gamma(cf)".to_string(),
        iterations: 500,
        residual: 1e-15,
    })
}

/// Complementary error function `erfc(x)` accurate to ~`1e-15` across IEEE-754 `f64`
/// (Cody 1969 rational Chebyshev approximation).
#[allow(clippy::excessive_precision)]
pub fn erfc_exact(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x.is_infinite() {
        return if x.is_sign_positive() { 0.0 } else { 2.0 };
    }
    let ax = x.abs();
    if ax < 0.46875 {
        let z = ax * ax;
        const A: [f64; 5] = [
            3.161_123_743_870_565_6e0,
            1.138_641_541_510_501_6e2,
            3.774_852_376_853_020_2e2,
            3.209_377_589_138_469_5e3,
            1.857_777_061_846_031_5e-1,
        ];
        const B: [f64; 4] = [
            2.360_129_095_234_412_1e1,
            2.440_246_379_344_441_7e2,
            1.282_616_526_077_372_3e3,
            2.844_236_833_439_170_6e3,
        ];
        let mut num = A[4] * z;
        let mut den = z;
        for i in 0..3 {
            num = (num + A[i]) * z;
            den = (den + B[i]) * z;
        }
        let erf_val = x * (num + A[3]) / (den + B[3]);
        return 1.0 - erf_val;
    }

    let res = if ax <= 4.0 {
        const C: [f64; 9] = [
            5.641_884_969_886_700_9e-1,
            8.883_149_794_388_375_9e0,
            6.611_919_063_714_162_9e1,
            2.986_351_381_974_001_3e2,
            8.819_522_212_417_690_9e2,
            1.712_047_612_634_070_6e3,
            2.051_078_377_826_071_5e3,
            1.230_339_354_797_997_2e3,
            2.153_115_354_744_038_5e-8,
        ];
        const D: [f64; 8] = [
            1.574_492_611_070_983_5e1,
            1.176_939_508_913_124_9e2,
            5.371_811_018_620_098_6e2,
            1.621_389_574_566_690_2e3,
            3.290_799_235_733_459_6e3,
            4.362_619_090_143_247_2e3,
            3.439_367_674_143_721_6e3,
            1.230_339_354_803_749_4e3,
        ];
        let mut num = C[8] * ax;
        let mut den = ax;
        for i in 0..7 {
            num = (num + C[i]) * ax;
            den = (den + D[i]) * ax;
        }
        let ratio = (num + C[7]) / (den + D[7]);
        let ysq = (ax * 16.0).floor() / 16.0;
        let del = (ax - ysq) * (ax + ysq);
        (-ysq * ysq).exp() * (-del).exp() * ratio
    } else if ax < 26.543 {
        const P: [f64; 6] = [
            3.053_266_349_612_323_4e-1,
            3.603_448_999_498_044_4e-1,
            1.257_817_261_112_292_5e-1,
            1.608_378_514_874_227_7e-2,
            6.587_491_615_298_378_0e-4,
            1.631_538_713_730_209_8e-2,
        ];
        const Q: [f64; 5] = [
            2.568_520_192_289_822_4e0,
            1.872_952_849_923_460_5e0,
            5.279_051_029_514_284_1e-1,
            6.051_834_131_244_131_9e-2,
            2.335_204_976_268_691_9e-3,
        ];
        let z = 1.0 / (ax * ax);
        let mut num = P[5] * z;
        let mut den = z;
        for i in 0..4 {
            num = (num + P[i]) * z;
            den = (den + Q[i]) * z;
        }
        let ratio = z * (num + P[4]) / (den + Q[4]);
        const ONE_OVER_SQRT_PI: f64 = 0.564_189_583_547_756_3;
        let frac = (ONE_OVER_SQRT_PI - ratio) / ax;
        let ysq = (ax * 16.0).floor() / 16.0;
        let del = (ax - ysq) * (ax + ysq);
        (-ysq * ysq).exp() * (-del).exp() * frac
    } else {
        0.0
    };

    if x < 0.0 {
        2.0 - res
    } else {
        res
    }
}

/// Error function `erf(x)` accurate to ~`1e-15` across IEEE-754 `f64` without small-`x` cancellation.
#[allow(clippy::excessive_precision)]
pub fn erf_exact(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x.is_infinite() {
        return if x.is_sign_positive() { 1.0 } else { -1.0 };
    }
    let ax = x.abs();
    if ax < 0.46875 {
        let z = ax * ax;
        const A: [f64; 5] = [
            3.161_123_743_870_565_6e0,
            1.138_641_541_510_501_6e2,
            3.774_852_376_853_020_2e2,
            3.209_377_589_138_469_5e3,
            1.857_777_061_846_031_5e-1,
        ];
        const B: [f64; 4] = [
            2.360_129_095_234_412_1e1,
            2.440_246_379_344_441_7e2,
            1.282_616_526_077_372_3e3,
            2.844_236_833_439_170_6e3,
        ];
        let mut num = A[4] * z;
        let mut den = z;
        for i in 0..3 {
            num = (num + A[i]) * z;
            den = (den + B[i]) * z;
        }
        return x * (num + A[3]) / (den + B[3]);
    }
    let tail = erfc_exact(ax);
    if x >= 0.0 {
        1.0 - tail
    } else {
        tail - 1.0
    }
}

/// Evaluates `Gamma(x)` for `x > 0` via Lanczos `ln_gamma`.
pub fn gamma_fn(x: f64) -> Result<f64> {
    Ok(ln_gamma(x)?.exp())
}

/// Evaluates `ln(B(a, b)) = ln(Gamma(a)) + ln(Gamma(b)) - ln(Gamma(a + b))` for `a > 0, b > 0`.
pub fn ln_beta(a: f64, b: f64) -> Result<f64> {
    Ok(ln_gamma(a)? + ln_gamma(b)? - ln_gamma(a + b)?)
}

/// Evaluates Euler's Beta function `B(a, b)` for `a > 0, b > 0`.
pub fn beta_fn(a: f64, b: f64) -> Result<f64> {
    Ok(ln_beta(a, b)?.exp())
}

/// Standard normal probability density function `phi(z) = exp(-z^2 / 2) / sqrt(2 * pi)`.
#[inline]
pub fn normal_pdf(z: f64) -> f64 {
    const INV_SQRT_2PI: f64 = 0.398_942_280_401_432_7;
    INV_SQRT_2PI * (-0.5 * z * z).exp()
}

/// Standard normal cumulative distribution function `Phi(z)`.
#[inline]
pub fn normal_cdf(z: f64) -> f64 {
    0.5 * erfc_exact(-z * std::f64::consts::FRAC_1_SQRT_2)
}

/// Standard bivariate normal cumulative distribution function `Phi_2(h, k; rho)`
/// for `(h, k) in R^2` and `rho in [-1, 1]`, accurate to `~1e-15` via two-panel 20-point
/// Gauss-Legendre quadrature with Plackett-Genz (2004) boundary singularity removal.
pub fn bivariate_normal_cdf(h: f64, k: f64, rho: f64) -> Result<f64> {
    if !h.is_finite() || !k.is_finite() || !rho.is_finite() {
        return Err(LoadfcstError::NonFiniteValue {
            context: "bivariate_normal_cdf".to_string(),
        });
    }
    if !(-1.0..=1.0).contains(&rho) {
        return Err(LoadfcstError::InvalidParameter {
            name: "rho".to_string(),
            reason: format!("correlation rho must lie in [-1, 1], got {rho}"),
        });
    }

    // Positive half of 20-point Gauss-Legendre nodes and weights on [-1, 1].
    const GL20_X: [f64; 10] = [
        0.076_526_521_133_497_34,
        0.227_785_851_141_645_07,
        0.373_706_088_715_419_55,
        0.510_867_001_950_827_1,
        0.636_053_680_726_515,
        0.746_331_906_460_150_8,
        0.839_116_971_822_218_8,
        0.912_234_428_251_326,
        0.963_971_927_277_913_8,
        0.993_128_599_185_095,
    ];
    const GL20_W: [f64; 10] = [
        0.152_753_387_130_726_28,
        0.149_172_986_472_604_24,
        0.142_096_109_318_382_4,
        0.131_688_638_449_176_9,
        0.118_194_531_961_518_6,
        0.101_930_119_817_240_7,
        0.083_276_741_576_704_71,
        0.062_672_048_334_108_79,
        0.040_601_429_800_386_446,
        0.017_614_007_139_150_893,
    ];

    let gl_two_panels = |a: f64, b: f64, f: &dyn Fn(f64) -> f64| -> f64 {
        let mut total = 0.0_f64;
        for panel in 0..2 {
            let lo = a + (b - a) * (panel as f64) * 0.5;
            let hi = a + (b - a) * ((panel + 1) as f64) * 0.5;
            let mid = 0.5 * (lo + hi);
            let half = 0.5 * (hi - lo);
            let mut sum = 0.0_f64;
            for i in 0..10 {
                let dx = half * GL20_X[i];
                sum += GL20_W[i] * (f(mid - dx) + f(mid + dx));
            }
            total += half * sum;
        }
        total
    };

    if rho.abs() < 0.925 {
        let prod = normal_cdf(h) * normal_cdf(k);
        if rho == 0.0 {
            return Ok(prod);
        }
        let th_max = rho.asin();
        let h2_k2 = h * h + k * k;
        let two_hk = 2.0 * h * k;
        let integral = gl_two_panels(0.0, th_max, &|th| {
            let st = th.sin();
            let ct = th.cos();
            let denom = 2.0 * ct * ct;
            if denom <= 1e-30 {
                0.0
            } else {
                (-(h2_k2 - two_hk * st) / denom).exp()
            }
        });
        Ok((prod + integral / (2.0 * std::f64::consts::PI)).clamp(0.0, 1.0))
    } else {
        let s = if rho >= 0.0 { 1.0 } else { -1.0 };
        let ks = s * k;
        let base = if s > 0.0 {
            normal_cdf(h.min(k))
        } else if h + k > 0.0 {
            (normal_cdf(h) - normal_cdf(-k)).max(0.0)
        } else {
            0.0
        };
        if rho.abs() >= 1.0 {
            return Ok(base.clamp(0.0, 1.0));
        }
        let psi_max = rho.abs().acos();
        let diff2 = (h - ks) * (h - ks);
        let h_ks = h * ks;
        // Quadratic change of variable psi = psi_max * u^2 (dpsi = 2 * psi_max * u du)
        // concentrates quadrature nodes near psi = 0 where exp(-diff2 / (2 sin^2 psi))
        // exhibits a sharp boundary layer for small |h - s*k| and |rho| -> 1.
        let gl_four_panels = |f: &dyn Fn(f64) -> f64| -> f64 {
            let mut total = 0.0_f64;
            for panel in 0..4 {
                let lo = (panel as f64) * 0.25;
                let hi = ((panel + 1) as f64) * 0.25;
                let mid = 0.5 * (lo + hi);
                let half = 0.5 * (hi - lo);
                let mut sum = 0.0_f64;
                for i in 0..10 {
                    let dx = half * GL20_X[i];
                    sum += GL20_W[i] * (f(mid - dx) + f(mid + dx));
                }
                total += half * sum;
            }
            total
        };
        let integral = gl_four_panels(&|u| {
            let psi = psi_max * u * u;
            let jac = 2.0 * psi_max * u;
            let s_psi = psi.sin();
            let c_half = (0.5 * psi).cos();
            let s2 = 2.0 * s_psi * s_psi;
            let c2 = 2.0 * c_half * c_half;
            if s2 <= 1e-30 {
                if diff2 == 0.0 {
                    jac * (-h_ks / c2).exp()
                } else {
                    0.0
                }
            } else {
                jac * (-diff2 / s2 - h_ks / c2).exp()
            }
        });
        Ok((base - s * integral / (2.0 * std::f64::consts::PI)).clamp(0.0, 1.0))
    }
}

/// Standard normal quantile function `Phi^{-1}(p)` for `p in (0, 1)` accurate to ~`1e-15`
/// (Acklam rational approximation refined by two tail-safe Halley steps).
#[allow(clippy::excessive_precision)]
pub fn normal_inv_cdf(p: f64) -> Result<f64> {
    if !p.is_finite() || !(p > 0.0 && p < 1.0) {
        return Err(LoadfcstError::InvalidParameter {
            name: "p".to_string(),
            reason: format!("probability must lie in (0, 1), got {p}"),
        });
    }
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_690e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239e0,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838e0,
        -2.549_732_539_343_734e0,
        4.374_664_141_464_968e0,
        2.938_163_982_698_783e0,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996e0,
        3.754_408_661_907_416e0,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    let mut x = if p < P_LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };

    // Two tail-preserving Halley steps for full IEEE-754 double precision even as p -> 0 or 1.
    for _ in 0..2 {
        let err = if p <= 0.5 {
            0.5 * erfc_exact(-x * std::f64::consts::FRAC_1_SQRT_2) - p
        } else {
            (1.0 - p) - 0.5 * erfc_exact(x * std::f64::consts::FRAC_1_SQRT_2)
        };
        let pdf = normal_pdf(x);
        if pdf > 0.0 {
            let u = err / pdf;
            x -= u / (1.0 + 0.5 * x * u);
        }
    }
    Ok(x)
}

/// Student-`t` two-sided p-value `P(|T_df| >= |t|) = I_{df / (df + t^2)}(df/2, 1/2)`.
pub fn student_t_two_sided_p(t_stat: f64, df: f64) -> Result<f64> {
    if !t_stat.is_finite() {
        return Err(LoadfcstError::NonFiniteValue {
            context: "student_t_two_sided_p(t_stat)".to_string(),
        });
    }
    if !df.is_finite() || df <= 0.0 {
        return Err(LoadfcstError::InvalidParameter {
            name: "df".to_string(),
            reason: format!("df must be finite and > 0, got {df}"),
        });
    }
    let t2 = t_stat * t_stat;
    let x = if t2.is_finite() && (df + t2).is_finite() {
        df / (df + t2)
    } else {
        let r = t_stat.abs() / df.sqrt();
        let r2 = r * r;
        if r2.is_finite() {
            1.0 / (1.0 + r2)
        } else {
            0.0
        }
    };
    regularized_incomplete_beta(x, 0.5 * df, 0.5)
}

/// Student-`t` cumulative distribution function `P(T_df <= t)`.
pub fn student_t_cdf(t_stat: f64, df: f64) -> Result<f64> {
    let two_sided = student_t_two_sided_p(t_stat, df)?;
    if t_stat >= 0.0 {
        Ok(1.0 - 0.5 * two_sided)
    } else {
        Ok(0.5 * two_sided)
    }
}

/// Student-`t` inverse CDF (quantile) for `p in (0, 1)` and `df > 0`, accurate to `1e-12`.
pub fn student_t_inv_cdf(p: f64, df: f64) -> Result<f64> {
    if !p.is_finite() || !(p > 0.0 && p < 1.0) {
        return Err(LoadfcstError::InvalidParameter {
            name: "p".to_string(),
            reason: format!("p must lie in (0, 1), got {p}"),
        });
    }
    if !df.is_finite() || df <= 0.0 {
        return Err(LoadfcstError::InvalidParameter {
            name: "df".to_string(),
            reason: format!("df must be finite and > 0, got {df}"),
        });
    }
    if (p - 0.5).abs() <= F64_EPS {
        return Ok(0.0);
    }
    let sign = if p > 0.5 { 1.0 } else { -1.0 };
    let target_upper = if p > 0.5 { p } else { 1.0 - p };
    let z = normal_inv_cdf(target_upper)?;
    // Cornish-Fisher initial guess for upper tail.
    let mut x = z + (z * z * z + z) / (4.0 * df);
    let log_norm =
        ln_gamma(0.5 * (df + 1.0))? - ln_gamma(0.5 * df)? - 0.5 * (df * std::f64::consts::PI).ln();

    // Safeguarded Newton-bisection bracket using upper-tail survival probability to prevent cancellation.
    let q_tail = 1.0 - target_upper;
    let mut lo = 0.0_f64;
    let mut hi = x.max(1.0) * 2.0;
    while 0.5 * student_t_two_sided_p(hi, df)? > q_tail {
        hi *= 2.0;
        if !hi.is_finite() {
            return Err(LoadfcstError::ConvergenceFailure {
                solver: "student_t_inv_cdf".to_string(),
                iterations: 64,
                residual: 1.0,
            });
        }
    }
    if x <= lo || x >= hi {
        x = 0.5 * (lo + hi);
    }
    for _ in 0..80 {
        let fx = q_tail - 0.5 * student_t_two_sided_p(x, df)?;
        if fx.abs() < 1e-14 * q_tail.max(1e-30) {
            return Ok(sign * x);
        }
        if fx < 0.0 {
            lo = x;
        } else {
            hi = x;
        }
        let pdf = (log_norm - 0.5 * (df + 1.0) * (1.0 + x * x / df).ln()).exp();
        let next = if pdf > 1e-300 {
            x - fx / pdf
        } else {
            0.5 * (lo + hi)
        };
        if next > lo && next < hi {
            x = next;
        } else {
            x = 0.5 * (lo + hi);
        }
        if (hi - lo).abs() <= 1e-14 * (1.0 + x.abs()) {
            return Ok(sign * x);
        }
    }
    Ok(sign * 0.5 * (lo + hi))
}

/// Chi-square cumulative distribution function `P(chi2_df <= x)`.
pub fn chi2_cdf(x: f64, df: f64) -> Result<f64> {
    if !x.is_finite() || !df.is_finite() || df <= 0.0 {
        return Err(LoadfcstError::InvalidParameter {
            name: "chi2_cdf".to_string(),
            reason: format!("invalid arguments x={x}, df={df}"),
        });
    }
    if x <= 0.0 {
        return Ok(0.0);
    }
    regularized_lower_gamma(0.5 * df, 0.5 * x)
}

/// Chi-square survival function `P(chi2_df >= x)`.
pub fn chi2_sf(x: f64, df: f64) -> Result<f64> {
    if !x.is_finite() || !df.is_finite() || df <= 0.0 {
        return Err(LoadfcstError::InvalidParameter {
            name: "chi2_sf".to_string(),
            reason: format!("invalid arguments x={x}, df={df}"),
        });
    }
    if x <= 0.0 {
        return Ok(1.0);
    }
    regularized_upper_gamma(0.5 * df, 0.5 * x)
}

/// Chi-square inverse CDF (quantile) `P(chi2_df <= x) = p` for `p in (0, 1)`, accurate to `~1e-13`.
pub fn chi2_inv_cdf(p: f64, df: f64) -> Result<f64> {
    if !p.is_finite() || !(p > 0.0 && p < 1.0) {
        return Err(LoadfcstError::InvalidParameter {
            name: "p".to_string(),
            reason: format!("p must lie in (0, 1), got {p}"),
        });
    }
    if !df.is_finite() || df <= 0.0 {
        return Err(LoadfcstError::InvalidParameter {
            name: "df".to_string(),
            reason: format!("df must be finite and > 0, got {df}"),
        });
    }
    let z = normal_inv_cdf(p)?;
    let wh_term = 1.0 - 2.0 / (9.0 * df) + z * (2.0 / (9.0 * df)).sqrt();
    let mut x = if wh_term > 0.1 {
        df * wh_term.powi(3)
    } else {
        (df * 0.5).max(1e-6)
    };

    let a = 0.5 * df;
    let gln = ln_gamma(a)?;
    let mut lo = 0.0_f64;
    let mut hi = x.max(df + 10.0) * 2.0;
    while chi2_cdf(hi, df)? < p {
        hi *= 2.0;
        if !hi.is_finite() {
            return Err(LoadfcstError::ConvergenceFailure {
                solver: "chi2_inv_cdf".to_string(),
                iterations: 64,
                residual: 1.0,
            });
        }
    }
    if x <= lo || x >= hi {
        x = 0.5 * (lo + hi);
    }

    for _ in 0..80 {
        let fx = if p <= 0.5 {
            regularized_lower_gamma(a, 0.5 * x)? - p
        } else {
            (1.0 - p) - regularized_upper_gamma(a, 0.5 * x)?
        };
        if fx.abs() <= 1e-14 * p.min(1.0 - p).max(1e-30) {
            return Ok(x);
        }
        if fx < 0.0 {
            lo = x;
        } else {
            hi = x;
        }
        let log_pdf = (a - 1.0) * (0.5 * x).ln() - 0.5 * x - gln - std::f64::consts::LN_2;
        let pdf = log_pdf.exp();
        let next = if pdf > 1e-300 {
            x - fx / pdf
        } else {
            0.5 * (lo + hi)
        };
        x = if next > lo && next < hi {
            next
        } else {
            0.5 * (lo + hi)
        };
        if (hi - lo).abs() <= 1e-14 * (1.0 + x.abs()) {
            return Ok(x);
        }
    }
    Ok(0.5 * (lo + hi))
}

/// Fisher `F` cumulative distribution function `P(F_{df1, df2} <= x)`.
pub fn f_cdf(x: f64, df1: f64, df2: f64) -> Result<f64> {
    if !x.is_finite() || !df1.is_finite() || !df2.is_finite() || df1 <= 0.0 || df2 <= 0.0 {
        return Err(LoadfcstError::InvalidParameter {
            name: "f_cdf".to_string(),
            reason: format!("invalid arguments x={x}, df1={df1}, df2={df2}"),
        });
    }
    if x <= 0.0 {
        return Ok(0.0);
    }
    let num = df1 * x;
    if !num.is_finite() || !(num + df2).is_finite() {
        return Ok(1.0);
    }
    let z = num / (num + df2);
    regularized_incomplete_beta(z, 0.5 * df1, 0.5 * df2)
}

/// Fisher `F` upper-tail survival function `P(F_{df1, df2} >= x)` without upper-tail cancellation.
pub fn f_sf(x: f64, df1: f64, df2: f64) -> Result<f64> {
    if !x.is_finite() || !df1.is_finite() || !df2.is_finite() || df1 <= 0.0 || df2 <= 0.0 {
        return Err(LoadfcstError::InvalidParameter {
            name: "f_sf".to_string(),
            reason: format!("invalid arguments x={x}, df1={df1}, df2={df2}"),
        });
    }
    if x <= 0.0 {
        return Ok(1.0);
    }
    let prod = df1 * x;
    if !prod.is_finite() || !(prod + df2).is_finite() {
        return Ok(0.0);
    }
    let z = df2 / (prod + df2);
    regularized_incomplete_beta(z, 0.5 * df2, 0.5 * df1)
}

/// Fisher `F` inverse CDF (quantile) `P(F_{df1, df2} <= x) = p` for `p in (0, 1)`, accurate to `~1e-13`.
pub fn f_inv_cdf(p: f64, df1: f64, df2: f64) -> Result<f64> {
    if !p.is_finite() || !(p > 0.0 && p < 1.0) {
        return Err(LoadfcstError::InvalidParameter {
            name: "p".to_string(),
            reason: format!("p must lie in (0, 1), got {p}"),
        });
    }
    if !df1.is_finite() || !df2.is_finite() || df1 <= 0.0 || df2 <= 0.0 {
        return Err(LoadfcstError::InvalidParameter {
            name: "f_inv_cdf".to_string(),
            reason: format!("invalid df1={df1}, df2={df2}"),
        });
    }
    let a = 0.5 * df1;
    let b = 0.5 * df2;
    let log_b = ln_beta(a, b)?;

    // Solve I_u(a, b) = p on u in (0, 1), then x = df2 * u / (df1 * (1 - u)).
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    let mut u = a / (a + b);
    for _ in 0..90 {
        let fx = if p <= 0.5 {
            regularized_incomplete_beta(u, a, b)? - p
        } else {
            (1.0 - p) - regularized_incomplete_beta(1.0 - u, b, a)?
        };
        if fx.abs() <= 1e-14 * p.min(1.0 - p).max(1e-30) {
            break;
        }
        if fx < 0.0 {
            lo = u;
        } else {
            hi = u;
        }
        let pdf = ((a - 1.0) * u.ln() + (b - 1.0) * (1.0 - u).ln() - log_b).exp();
        let next = if pdf > 1e-300 {
            u - fx / pdf
        } else {
            0.5 * (lo + hi)
        };
        u = if next > lo && next < hi {
            next
        } else {
            0.5 * (lo + hi)
        };
        if (hi - lo).abs() <= 1e-15 {
            break;
        }
    }
    Ok((df2 * u) / (df1 * (1.0 - u).max(1e-300)))
}

/// Brent's 1D derivative-free minimization on `[ax, bx]` combining golden-section search and
/// parabolic interpolation. Returns `(x_min, f(x_min))`.
pub fn brent_minimize<F>(
    mut f: F,
    ax: f64,
    bx: f64,
    tol: f64,
    max_iter: usize,
) -> Result<(f64, f64)>
where
    F: FnMut(f64) -> Result<f64>,
{
    if !ax.is_finite() || !bx.is_finite() || ax >= bx {
        return Err(LoadfcstError::InvalidParameter {
            name: "bracket".to_string(),
            reason: format!("expected finite ax < bx, got [{ax}, {bx}]"),
        });
    }
    if !tol.is_finite() || tol <= 0.0 {
        return Err(LoadfcstError::InvalidParameter {
            name: "tol".to_string(),
            reason: format!("brent_minimize tol must be finite and > 0, got {tol}"),
        });
    }
    if max_iter == 0 {
        return Err(LoadfcstError::InvalidParameter {
            name: "max_iter".to_string(),
            reason: "brent_minimize max_iter must be >= 1".to_string(),
        });
    }
    const CGOLD: f64 = 0.381_966_011_250_105_1;
    const ZEPS: f64 = 1e-12;

    let mut a = ax;
    let mut b = bx;
    let mut x = a + CGOLD * (b - a);
    let mut w = x;
    let mut v = x;
    let mut fx = f(x)?;
    let mut fw = fx;
    let mut fv = fx;
    let mut d = 0.0_f64;
    let mut e = 0.0_f64;

    for _ in 0..max_iter {
        let xm = 0.5 * (a + b);
        let tol1 = tol * x.abs() + ZEPS;
        let tol2 = 2.0 * tol1;
        if (x - xm).abs() <= tol2 - 0.5 * (b - a) {
            return Ok((x, fx));
        }
        let mut use_golden = true;
        if e.abs() > tol1 {
            let r = (x - w) * (fx - fv);
            let mut q = (x - v) * (fx - fw);
            let mut p = (x - v) * q - (x - w) * r;
            q = 2.0 * (q - r);
            if q > 0.0 {
                p = -p;
            }
            q = q.abs();
            let etemp = e;
            e = d;
            if p.abs() < (0.5 * q * etemp).abs() && p > q * (a - x) && p < q * (b - x) {
                d = p / q;
                let u = x + d;
                if (u - a) < tol2 || (b - u) < tol2 {
                    d = if xm >= x { tol1 } else { -tol1 };
                }
                use_golden = false;
            }
        }
        if use_golden {
            e = if x >= xm { a - x } else { b - x };
            d = CGOLD * e;
        }
        let u = if d.abs() >= tol1 {
            x + d
        } else if d > 0.0 {
            x + tol1
        } else {
            x - tol1
        };
        let fu = f(u)?;
        if fu <= fx {
            if u >= x {
                a = x;
            } else {
                b = x;
            }
            v = w;
            fv = fw;
            w = x;
            fw = fx;
            x = u;
            fx = fu;
        } else {
            if u < x {
                a = u;
            } else {
                b = u;
            }
            if fu <= fw || (w - x).abs() <= F64_EPS {
                v = w;
                fv = fw;
                w = u;
                fw = fu;
            } else if fu <= fv || (v - x).abs() <= F64_EPS || (v - w).abs() <= F64_EPS {
                v = u;
                fv = fu;
            }
        }
    }

    Ok((x, fx))
}

/// Dimension-adaptive Nelder-Mead simplex optimizer (Gao & Han 2012) for unconstrained
/// minimization in `R^d`. Returns `(best_x, best_f, n_evals)`.
pub fn nelder_mead_minimize<F>(
    mut f: F,
    x0: &[f64],
    initial_step: f64,
    max_iter: usize,
    tol: f64,
) -> Result<(Vec<f64>, f64, usize)>
where
    F: FnMut(&[f64]) -> f64,
{
    let d = x0.len();
    if d == 0 {
        return Err(LoadfcstError::InvalidParameter {
            name: "x0".to_string(),
            reason: "initial point cannot be empty".to_string(),
        });
    }
    if !initial_step.is_finite() || initial_step <= 0.0 {
        return Err(LoadfcstError::InvalidParameter {
            name: "initial_step".to_string(),
            reason: format!("initial_step must be finite and > 0, got {initial_step}"),
        });
    }
    if !tol.is_finite() || tol <= 0.0 {
        return Err(LoadfcstError::InvalidParameter {
            name: "tol".to_string(),
            reason: format!("tol must be finite and > 0, got {tol}"),
        });
    }
    if max_iter == 0 {
        return Err(LoadfcstError::InvalidParameter {
            name: "max_iter".to_string(),
            reason: "max_iter must be >= 1".to_string(),
        });
    }
    let df = d as f64;
    let alpha = 1.0_f64;
    let gamma = 1.0 + 2.0 / df;
    let rho = 0.75 - 1.0 / (2.0 * df);
    let sigma = 1.0 - 1.0 / df;

    let mut vertices = vec![0.0_f64; (d + 1) * d];
    let mut f_vals = vec![0.0_f64; d + 1];
    let mut order: Vec<usize> = (0..=d).collect();
    let mut n_evals = 0_usize;

    vertices[..d].copy_from_slice(x0);
    f_vals[0] = f(x0);
    n_evals += 1;
    for i in 0..d {
        let off = (i + 1) * d;
        vertices[off..off + d].copy_from_slice(x0);
        vertices[off + i] += if x0[i].abs() > 1e-6 {
            initial_step * x0[i].abs().max(1.0)
        } else {
            initial_step
        };
        f_vals[i + 1] = f(&vertices[off..off + d]);
        n_evals += 1;
    }

    let mut centroid = vec![0.0_f64; d];
    let mut xr = vec![0.0_f64; d];
    let mut xe = vec![0.0_f64; d];
    let mut xc = vec![0.0_f64; d];

    for _iter in 0..max_iter {
        order.sort_by(|&ia, &ib| f_vals[ia].total_cmp(&f_vals[ib]));
        let idx_best = order[0];
        let idx_second = order[d - 1];
        let idx_worst = order[d];
        let f_best = f_vals[idx_best];
        let f_second = f_vals[idx_second];
        let f_worst = f_vals[idx_worst];

        if f_best.is_finite() && f_worst.is_finite() {
            let spread = (f_worst - f_best).abs() / (1.0 + f_best.abs());
            let mut max_coord_diff = 0.0_f64;
            let best_v = &vertices[idx_best * d..(idx_best + 1) * d];
            for &vi in order.iter().skip(1) {
                let v = &vertices[vi * d..(vi + 1) * d];
                for j in 0..d {
                    max_coord_diff = max_coord_diff.max((v[j] - best_v[j]).abs());
                }
            }
            if spread < tol && max_coord_diff < tol.sqrt() {
                break;
            }
        }

        centroid.fill(0.0);
        for &vi in order.iter().take(d) {
            let v = &vertices[vi * d..(vi + 1) * d];
            for (c, &vj) in centroid.iter_mut().zip(v.iter()) {
                *c += vj;
            }
        }
        for c in &mut centroid {
            *c /= df;
        }

        // Reflection.
        {
            let worst_v = &vertices[idx_worst * d..(idx_worst + 1) * d];
            for j in 0..d {
                xr[j] = centroid[j] + alpha * (centroid[j] - worst_v[j]);
            }
        }
        let fr = f(&xr);
        n_evals += 1;

        if fr < f_best {
            // Expansion.
            for j in 0..d {
                xe[j] = centroid[j] + gamma * (xr[j] - centroid[j]);
            }
            let fe = f(&xe);
            n_evals += 1;
            let dst = &mut vertices[idx_worst * d..(idx_worst + 1) * d];
            if fe < fr {
                dst.copy_from_slice(&xe);
                f_vals[idx_worst] = fe;
            } else {
                dst.copy_from_slice(&xr);
                f_vals[idx_worst] = fr;
            }
        } else if fr < f_second {
            vertices[idx_worst * d..(idx_worst + 1) * d].copy_from_slice(&xr);
            f_vals[idx_worst] = fr;
        } else {
            // Contraction (outside or inside).
            if fr < f_worst {
                for j in 0..d {
                    xc[j] = centroid[j] + rho * (xr[j] - centroid[j]);
                }
                let fc = f(&xc);
                n_evals += 1;
                if fc <= fr {
                    vertices[idx_worst * d..(idx_worst + 1) * d].copy_from_slice(&xc);
                    f_vals[idx_worst] = fc;
                    continue;
                }
            } else {
                let worst_v = &vertices[idx_worst * d..(idx_worst + 1) * d];
                for j in 0..d {
                    xc[j] = centroid[j] - rho * (centroid[j] - worst_v[j]);
                }
                let fc = f(&xc);
                n_evals += 1;
                if fc < f_worst {
                    vertices[idx_worst * d..(idx_worst + 1) * d].copy_from_slice(&xc);
                    f_vals[idx_worst] = fc;
                    continue;
                }
            }
            // Shrink toward best vertex using xc as scratch copy of best vertex.
            xc.copy_from_slice(&vertices[idx_best * d..(idx_best + 1) * d]);
            for &vi in order.iter().skip(1) {
                let v = &mut vertices[vi * d..(vi + 1) * d];
                for (vj, &bx) in v.iter_mut().zip(xc.iter()) {
                    *vj = bx + sigma * (*vj - bx);
                }
                f_vals[vi] = f(v);
                n_evals += 1;
            }
        }
    }

    order.sort_by(|&ia, &ib| f_vals[ia].total_cmp(&f_vals[ib]));
    let best_idx = order[0];
    Ok((
        vertices[best_idx * d..(best_idx + 1) * d].to_vec(),
        f_vals[best_idx],
        n_evals,
    ))
}

/// Compressed Sparse Row (CSR) sparse matrix in pure `std` for fast indicator, B-spline,
/// and fixed-effects matrix-vector products.
#[derive(Debug, Clone, PartialEq)]
pub struct CsrMatrix {
    rows: usize,
    cols: usize,
    row_ptr: Vec<usize>,
    col_ind: Vec<usize>,
    values: Vec<f64>,
}

impl CsrMatrix {
    /// Converts a dense [`Matrix`] into CSR layout, omitting entries with `|v| <= drop_tol`.
    pub fn from_dense(dense: &Matrix, drop_tol: f64) -> Self {
        let rows = dense.rows();
        let cols = dense.cols();
        let mut row_ptr = Vec::with_capacity(rows + 1);
        let mut col_ind = Vec::new();
        let mut values = Vec::new();
        row_ptr.push(0);
        let slice = dense.as_slice();
        for r in 0..rows {
            let row = &slice[r * cols..(r + 1) * cols];
            for (c, &val) in row.iter().enumerate() {
                if val.abs() > drop_tol {
                    col_ind.push(c);
                    values.push(val);
                }
            }
            row_ptr.push(values.len());
        }
        Self {
            rows,
            cols,
            row_ptr,
            col_ind,
            values,
        }
    }

    /// Builds a CSR matrix from `(row, col, value)` triplets, summing duplicate entries using
    /// a flat contiguous sort buffer (zero nested `Vec`s).
    pub fn from_triplets(
        rows: usize,
        cols: usize,
        triplets: &[(usize, usize, f64)],
    ) -> Result<Self> {
        let mut flat: Vec<(usize, usize, f64)> = Vec::with_capacity(triplets.len());
        for &(r, c, val) in triplets {
            if r >= rows || c >= cols {
                return Err(LoadfcstError::DimensionMismatch {
                    context: "CsrMatrix::from_triplets".to_string(),
                    expected: format!("({r}, {c}) within {rows}x{cols}"),
                    actual: format!("out of bounds ({r}, {c})"),
                });
            }
            if !val.is_finite() {
                return Err(LoadfcstError::NonFiniteValue {
                    context: "CsrMatrix::from_triplets".to_string(),
                });
            }
            if val != 0.0 {
                flat.push((r, c, val));
            }
        }
        flat.sort_by_key(|&(r, c, _)| (r, c));

        let mut row_ptr = vec![0_usize; rows + 1];
        let mut col_ind = Vec::with_capacity(flat.len());
        let mut values = Vec::with_capacity(flat.len());

        let mut idx = 0_usize;
        let mut cur_row = 0_usize;
        while idx < flat.len() {
            let (r, c, mut sum) = flat[idx];
            while cur_row < r {
                cur_row += 1;
                row_ptr[cur_row] = values.len();
            }
            idx += 1;
            while idx < flat.len() && flat[idx].0 == r && flat[idx].1 == c {
                sum += flat[idx].2;
                idx += 1;
            }
            if sum != 0.0 {
                col_ind.push(c);
                values.push(sum);
            }
        }
        while cur_row < rows {
            cur_row += 1;
            row_ptr[cur_row] = values.len();
        }

        Ok(Self {
            rows,
            cols,
            row_ptr,
            col_ind,
            values,
        })
    }

    /// Number of rows.
    #[inline]
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns.
    #[inline]
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Number of stored non-zero entries.
    #[inline]
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Computes sparse matrix-vector product `y = A * x` with Neumaier compensated accumulation.
    pub fn matvec(&self, x: &[f64]) -> Result<Vec<f64>> {
        if x.len() != self.cols {
            return Err(LoadfcstError::DimensionMismatch {
                context: "CsrMatrix::matvec".to_string(),
                expected: format!("length {}", self.cols),
                actual: format!("length {}", x.len()),
            });
        }
        let mut out = vec![0.0_f64; self.rows];
        for (r, slot) in out.iter_mut().enumerate() {
            let start = self.row_ptr[r];
            let end = self.row_ptr[r + 1];
            let mut sum = 0.0_f64;
            let mut comp = 0.0_f64;
            for k in start..end {
                let term = self.values[k] * x[self.col_ind[k]];
                let t = sum + term;
                if sum.abs() >= term.abs() {
                    comp += (sum - t) + term;
                } else {
                    comp += (term - t) + sum;
                }
                sum = t;
            }
            *slot = sum + comp;
        }
        Ok(out)
    }

    /// Computes transposed sparse matrix-vector product `y = A^T * x`.
    pub fn transpose_matvec(&self, x: &[f64]) -> Result<Vec<f64>> {
        if x.len() != self.rows {
            return Err(LoadfcstError::DimensionMismatch {
                context: "CsrMatrix::transpose_matvec".to_string(),
                expected: format!("length {}", self.rows),
                actual: format!("length {}", x.len()),
            });
        }
        let mut sum = vec![0.0_f64; self.cols];
        let mut comp = vec![0.0_f64; self.cols];
        for (r, &xr) in x.iter().enumerate() {
            if xr == 0.0 {
                continue;
            }
            let start = self.row_ptr[r];
            let end = self.row_ptr[r + 1];
            for k in start..end {
                let c = self.col_ind[k];
                let term = self.values[k] * xr;
                let t = sum[c] + term;
                if sum[c].abs() >= term.abs() {
                    comp[c] += (sum[c] - t) + term;
                } else {
                    comp[c] += (term - t) + sum[c];
                }
                sum[c] = t;
            }
        }
        for c in 0..self.cols {
            sum[c] += comp[c];
        }
        Ok(sum)
    }
}

/// Computes the top `k` eigenpairs of a symmetric matrix `A` via Lanczos iteration with full
/// modified Gram-Schmidt reorthogonalization.
pub fn lanczos_top_eigenpairs(
    a: &Matrix,
    k: usize,
    max_steps: usize,
) -> Result<EigenDecomposition> {
    let n = a.rows();
    if n != a.cols() {
        return Err(LoadfcstError::DimensionMismatch {
            context: "lanczos_top_eigenpairs".to_string(),
            expected: "square symmetric matrix".to_string(),
            actual: format!("{}x{}", a.rows(), a.cols()),
        });
    }
    if n == 0 || k == 0 || k > n {
        return Err(LoadfcstError::InvalidParameter {
            name: "k".to_string(),
            reason: format!("expected 1 <= k <= {n}, got {k}"),
        });
    }
    a.validate_finite("lanczos_top_eigenpairs")?;

    let m = max_steps.max((2 * k + 8).min(n)).min(n);
    let mut q_basis = vec![0.0_f64; m * n];
    for (i, slot) in q_basis.iter_mut().enumerate().take(n) {
        *slot = 1.0 + 0.371_390_676_354_103_7 * ((i + 1) as f64).sin();
    }
    let norm0 = dot_product(&q_basis[..n], &q_basis[..n])?.sqrt();
    for v in &mut q_basis[..n] {
        *v /= norm0;
    }

    let mut alphas: Vec<f64> = Vec::with_capacity(m);
    let mut betas: Vec<f64> = Vec::with_capacity(m);
    let mut w = vec![0.0_f64; n];

    for j in 0..m {
        a.matvec_into(&q_basis[j * n..(j + 1) * n], &mut w)?;
        if j > 0 {
            fast_axpy_4x(&mut w, -betas[j - 1], &q_basis[(j - 1) * n..j * n]);
        }
        let alpha_j = dot_product(&q_basis[j * n..(j + 1) * n], &w)?;
        fast_axpy_4x(&mut w, -alpha_j, &q_basis[j * n..(j + 1) * n]);

        // Full two-pass modified Gram-Schmidt reorthogonalization for 1e-14 orthogonality.
        for _pass in 0..2 {
            for p_idx in 0..=j {
                let q_prev = &q_basis[p_idx * n..(p_idx + 1) * n];
                let proj = dot_product(q_prev, &w)?;
                fast_axpy_4x(&mut w, -proj, q_prev);
            }
        }
        alphas.push(alpha_j);
        let beta_j = dot_product(&w, &w)?.sqrt();
        if j + 1 == m || beta_j <= 1e-14 {
            break;
        }
        betas.push(beta_j);
        let inv_beta = 1.0 / beta_j;
        let q_next = &mut q_basis[(j + 1) * n..(j + 2) * n];
        for (dst, &wi) in q_next.iter_mut().zip(w.iter()) {
            *dst = wi * inv_beta;
        }
    }

    let steps_done = alphas.len();
    let mut tridiag = Matrix::zeros(steps_done, steps_done)?;
    for i in 0..steps_done {
        tridiag.set(i, i, alphas[i])?;
        if i < betas.len() && i + 1 < steps_done {
            tridiag.set(i, i + 1, betas[i])?;
            tridiag.set(i + 1, i, betas[i])?;
        }
    }
    let tri_eig = jacobi_eigen_symmetric(&tridiag, 1e-14, 120)?;
    let keep = k.min(steps_done);
    let eigenvalues = tri_eig.eigenvalues[..keep].to_vec();

    // Ritz vectors V_n = Q_m * Y_{m x keep}.
    let mut ritz = Matrix::zeros(n, keep)?;
    let ritz_data = ritz.as_mut_slice();
    for col in 0..keep {
        for j in 0..steps_done {
            let y_jc = tri_eig.eigenvectors.get(j, col)?;
            let qj = &q_basis[j * n..(j + 1) * n];
            for (row, &qjr) in qj.iter().enumerate() {
                ritz_data[row * keep + col] += y_jc * qjr;
            }
        }
    }
    Ok(EigenDecomposition {
        eigenvalues,
        eigenvectors: ritz,
    })
}

/// Result of quasi-Newton BFGS smooth unconstrained optimization.
#[derive(Debug, Clone)]
pub struct BfgsResult {
    /// Minimizer `x*`.
    pub minimizer: Vec<f64>,
    /// Minimum objective value `f(x*)`.
    pub objective: f64,
    /// Infinity norm of gradient at `x*`.
    pub grad_inf_norm: f64,
    /// Number of BFGS iterations executed.
    pub iterations: usize,
    /// Whether `grad_inf_norm <= grad_tol` was achieved.
    pub converged: bool,
}

/// Minimizes a smooth objective `f_and_grad(x) -> Result<(f(x), grad(x))>` via damped BFGS
/// inverse-Hessian updates with Armijo backtracking line search.
pub fn bfgs_minimize<F>(
    mut f_and_grad: F,
    x0: &[f64],
    grad_tol: f64,
    max_iter: usize,
) -> Result<BfgsResult>
where
    F: FnMut(&[f64]) -> Result<(f64, Vec<f64>)>,
{
    let d = x0.len();
    if d == 0 {
        return Err(LoadfcstError::InvalidParameter {
            name: "x0".to_string(),
            reason: "BFGS initial vector cannot be empty".to_string(),
        });
    }
    if !grad_tol.is_finite() || grad_tol <= 0.0 {
        return Err(LoadfcstError::InvalidParameter {
            name: "grad_tol".to_string(),
            reason: "grad_tol must be finite and > 0".to_string(),
        });
    }

    let mut x = x0.to_vec();
    let (mut fx, mut grad) = f_and_grad(&x)?;
    if grad.len() != d {
        return Err(LoadfcstError::DimensionMismatch {
            context: "bfgs_minimize(grad)".to_string(),
            expected: format!("length {d}"),
            actual: format!("length {}", grad.len()),
        });
    }

    let mut h_inv = Matrix::identity(d)?;
    let mut has_scaled_h0 = false;
    let mut iterations = 0_usize;
    let mut converged = false;

    // Reusable workspace buffers across BFGS iterations.
    let mut dir = vec![0.0_f64; d];
    let mut s_vec = vec![0.0_f64; d];
    let mut y_vec = vec![0.0_f64; d];
    let mut hy = vec![0.0_f64; d];

    for iter in 1..=max_iter {
        let g_inf = grad.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        if g_inf <= grad_tol {
            converged = true;
            break;
        }
        iterations = iter;

        // Search direction p = -H * grad.
        h_inv.matvec_into(&grad, &mut dir)?;
        for v in &mut dir {
            *v = -*v;
        }
        let mut gtd = dot_product(&grad, &dir)?;
        if !gtd.is_finite() || gtd >= 0.0 {
            // Reset inverse Hessian to identity if numerical drift breaks descent.
            h_inv.fill_zeros();
            for i in 0..d {
                h_inv.set(i, i, 1.0)?;
            }
            has_scaled_h0 = false;
            for j in 0..d {
                dir[j] = -grad[j];
            }
            gtd = -dot_product(&grad, &grad)?;
        }

        // Strong Wolfe line search (Nocedal & Wright 2006, Algorithms 3.5 & 3.6).
        const C1: f64 = 1e-4;
        const C2: f64 = 0.9;

        let mut eval_at = |alpha: f64| -> Result<(Vec<f64>, f64, Vec<f64>, f64)> {
            let mut xn = vec![0.0_f64; d];
            for j in 0..d {
                xn[j] = x[j] + alpha * dir[j];
            }
            let (fn_val, gn_vec) = f_and_grad(&xn)?;
            let gd = dot_product(&gn_vec, &dir)?;
            Ok((xn, fn_val, gn_vec, gd))
        };

        let mut alpha_prev = 0.0_f64;
        let mut f_prev = fx;
        let mut alpha = 1.0_f64;
        let mut chosen: Option<(Vec<f64>, f64, Vec<f64>)> = None;
        let mut zoom_bracket: Option<(f64, f64, f64)> = None;

        for ls in 0..30 {
            let (xn, fn_val, gn, gnd) = eval_at(alpha)?;
            if !fn_val.is_finite() {
                alpha *= 0.5;
                continue;
            }
            if fn_val > fx + C1 * alpha * gtd || (ls > 0 && fn_val >= f_prev) {
                zoom_bracket = Some((alpha_prev, f_prev, alpha));
                break;
            }
            if gnd.abs() <= -C2 * gtd {
                chosen = Some((xn, fn_val, gn));
                break;
            }
            if gnd >= 0.0 {
                zoom_bracket = Some((alpha, fn_val, alpha_prev));
                break;
            }
            alpha_prev = alpha;
            f_prev = fn_val;
            alpha = (alpha * 2.0).min(64.0);
            if alpha >= 64.0 {
                chosen = Some((xn, fn_val, gn));
                break;
            }
        }

        if let Some((mut lo, mut f_lo, mut hi)) = zoom_bracket {
            let mut best: Option<(Vec<f64>, f64, Vec<f64>)> = None;
            for _ in 0..40 {
                let mid = 0.5 * (lo + hi);
                if (hi - lo).abs() <= 1e-14 * (1.0 + mid.abs()) {
                    break;
                }
                let (xm, fm, gm, gmd) = eval_at(mid)?;
                if !fm.is_finite() || fm > fx + C1 * mid * gtd || fm >= f_lo {
                    hi = mid;
                } else {
                    if gmd.abs() <= -C2 * gtd {
                        best = Some((xm, fm, gm));
                        break;
                    }
                    best = Some((xm, fm, gm));
                    if gmd * (hi - lo) >= 0.0 {
                        hi = lo;
                    }
                    lo = mid;
                    f_lo = fm;
                }
            }
            chosen = best;
        }

        // Fallback Armijo backtracking if zoom exhausted bracket without Wolfe satisfaction.
        let (x_next, f_next, g_next) = if let Some(res) = chosen {
            res
        } else {
            let mut step = 1.0_f64;
            let mut fallback = None;
            for _ in 0..50 {
                let (xn, fn_val, gn, _) = eval_at(step)?;
                if fn_val.is_finite() && fn_val <= fx + C1 * step * gtd {
                    fallback = Some((xn, fn_val, gn));
                    break;
                }
                step *= 0.5;
            }
            match fallback {
                Some(res) => res,
                None => break,
            }
        };

        for j in 0..d {
            s_vec[j] = x_next[j] - x[j];
            y_vec[j] = g_next[j] - grad[j];
        }
        let sty = dot_product(&s_vec, &y_vec)?;
        let s_norm = dot_product(&s_vec, &s_vec)?.sqrt();
        let y_norm = dot_product(&y_vec, &y_vec)?.sqrt();

        // Curvature guard before rank-2 BFGS update: H_{k+1} = (I - rho s y') H (I - rho y s') + rho s s'.
        if sty > 1e-12 * s_norm * y_norm {
            if !has_scaled_h0 && y_norm > F64_EPS {
                // Nocedal & Wright (2006) eq. (6.20) initial inverse-Hessian scale.
                let gamma0 = sty / (y_norm * y_norm);
                h_inv.fill_zeros();
                for i in 0..d {
                    h_inv.set(i, i, gamma0)?;
                }
                has_scaled_h0 = true;
            }
            let rho = 1.0 / sty;
            h_inv.matvec_into(&y_vec, &mut hy)?;
            let ythy = dot_product(&y_vec, &hy)?;
            let scale_ss = rho * (1.0 + rho * ythy);
            let h_data = h_inv.as_mut_slice();
            for i in 0..d {
                let a1 = scale_ss * s_vec[i] - rho * hy[i];
                let a2 = -rho * s_vec[i];
                fast_dual_axpy_4x(&mut h_data[i * d..(i + 1) * d], a1, &s_vec, a2, &hy);
            }
        }

        x = x_next;
        fx = f_next;
        grad = g_next;
    }

    let grad_inf_norm = grad.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    if grad_inf_norm <= grad_tol {
        converged = true;
    }
    Ok(BfgsResult {
        minimizer: x,
        objective: fx,
        grad_inf_norm,
        iterations,
        converged,
    })
}

/// Solution trajectory of an adaptive Dormand-Prince RK45 ODE integration.
#[derive(Debug, Clone)]
pub struct Rk45Solution {
    /// Accepted evaluation timestamps `t_0 < t_1 < ... < t_m = t_end`.
    pub times: Vec<f64>,
    /// Accepted state vectors `y(t_k)` corresponding to `times`.
    pub states: Vec<Vec<f64>>,
    /// Number of rejected step attempts due to local truncation error control.
    pub rejected_steps: usize,
}

/// Integrates the ODE system `dy/dt = rhs(t, y)` over `[t0, t_end]` using the adaptive
/// 5th/4th-order Dormand-Prince (1980) Runge-Kutta scheme (`RK45`).
pub fn rk45_dormand_prince<F>(
    mut rhs: F,
    t0: f64,
    t_end: f64,
    y0: &[f64],
    rtol: f64,
    atol: f64,
    max_steps: usize,
) -> Result<Rk45Solution>
where
    F: FnMut(f64, &[f64]) -> Result<Vec<f64>>,
{
    if !t0.is_finite() || !t_end.is_finite() || t_end < t0 {
        return Err(LoadfcstError::InvalidParameter {
            name: "t_span".to_string(),
            reason: format!("expected finite t0 <= t_end, got [{t0}, {t_end}]"),
        });
    }
    if y0.is_empty() || y0.iter().any(|v| !v.is_finite()) {
        return Err(LoadfcstError::InvalidParameter {
            name: "y0".to_string(),
            reason: "initial ODE state must be non-empty and finite".to_string(),
        });
    }
    if rtol <= 0.0 || atol <= 0.0 || !rtol.is_finite() || !atol.is_finite() {
        return Err(LoadfcstError::InvalidParameter {
            name: "tol".to_string(),
            reason: "rtol and atol must be strictly positive and finite".to_string(),
        });
    }

    let d = y0.len();
    let mut times = vec![t0];
    let mut states = vec![y0.to_vec()];
    if (t_end - t0).abs() <= F64_EPS {
        return Ok(Rk45Solution {
            times,
            states,
            rejected_steps: 0,
        });
    }

    // Dormand-Prince 5(4) Butcher tableau coefficients.
    const C2: f64 = 1.0 / 5.0;
    const C3: f64 = 3.0 / 10.0;
    const C4: f64 = 4.0 / 5.0;
    const C5: f64 = 8.0 / 9.0;

    const A21: f64 = 1.0 / 5.0;
    const A31: f64 = 3.0 / 40.0;
    const A32: f64 = 9.0 / 40.0;
    const A41: f64 = 44.0 / 45.0;
    const A42: f64 = -56.0 / 15.0;
    const A43: f64 = 32.0 / 9.0;
    const A51: f64 = 19_372.0 / 6_561.0;
    const A52: f64 = -25_360.0 / 2_187.0;
    const A53: f64 = 64_448.0 / 6_561.0;
    const A54: f64 = -212.0 / 729.0;
    const A61: f64 = 9_017.0 / 3_168.0;
    const A62: f64 = -355.0 / 33.0;
    const A63: f64 = 46_732.0 / 5_247.0;
    const A64: f64 = 49.0 / 176.0;
    const A65: f64 = -5_103.0 / 18_656.0;

    // 5th-order solution weights (FSAL: same as A7*).
    const B1: f64 = 35.0 / 384.0;
    const B3: f64 = 500.0 / 1_113.0;
    const B4: f64 = 125.0 / 192.0;
    const B5: f64 = -2_187.0 / 6_784.0;
    const B6: f64 = 11.0 / 84.0;

    // Error weights e_i = b_i - b*_i.
    const E1: f64 = 71.0 / 57_600.0;
    const E3: f64 = -71.0 / 16_695.0;
    const E4: f64 = 71.0 / 1_920.0;
    const E5: f64 = -17_253.0 / 339_200.0;
    const E6: f64 = 22.0 / 525.0;
    const E7: f64 = -1.0 / 40.0;

    let mut t = t0;
    let mut y = y0.to_vec();
    let mut k1 = rhs(t, &y)?;
    let mut h = ((t_end - t0) * 0.02).max(1e-6);
    let mut rejected_steps = 0_usize;
    let mut yt = vec![0.0_f64; d];
    let mut y_next = vec![0.0_f64; d];

    for _step in 0..max_steps {
        if t >= t_end - 1e-15 * (1.0 + t_end.abs()) {
            break;
        }
        if t + h > t_end {
            h = t_end - t;
        }

        for i in 0..d {
            yt[i] = y[i] + h * A21 * k1[i];
        }
        let k2 = rhs(t + C2 * h, &yt)?;

        for i in 0..d {
            yt[i] = y[i] + h * (A31 * k1[i] + A32 * k2[i]);
        }
        let k3 = rhs(t + C3 * h, &yt)?;

        for i in 0..d {
            yt[i] = y[i] + h * (A41 * k1[i] + A42 * k2[i] + A43 * k3[i]);
        }
        let k4 = rhs(t + C4 * h, &yt)?;

        for i in 0..d {
            yt[i] = y[i] + h * (A51 * k1[i] + A52 * k2[i] + A53 * k3[i] + A54 * k4[i]);
        }
        let k5 = rhs(t + C5 * h, &yt)?;

        for i in 0..d {
            yt[i] =
                y[i] + h * (A61 * k1[i] + A62 * k2[i] + A63 * k3[i] + A64 * k4[i] + A65 * k5[i]);
        }
        let k6 = rhs(t + h, &yt)?;

        for i in 0..d {
            y_next[i] = y[i] + h * (B1 * k1[i] + B3 * k3[i] + B4 * k4[i] + B5 * k5[i] + B6 * k6[i]);
        }
        let k7 = rhs(t + h, &y_next)?;

        let mut err_sq = 0.0_f64;
        for i in 0..d {
            let err_i =
                h * (E1 * k1[i] + E3 * k3[i] + E4 * k4[i] + E5 * k5[i] + E6 * k6[i] + E7 * k7[i]);
            let sc = atol + rtol * y[i].abs().max(y_next[i].abs());
            let ratio = err_i / sc;
            err_sq += ratio * ratio;
        }
        let err_norm = (err_sq / (d as f64)).sqrt();

        if err_norm <= 1.0 {
            t += h;
            y.copy_from_slice(&y_next);
            k1 = k7; // FSAL reuse
            times.push(t);
            states.push(y.clone());
            let factor = if err_norm <= 1e-16 {
                5.0
            } else {
                (0.9 * err_norm.powf(-0.2)).clamp(0.2, 5.0)
            };
            h *= factor;
        } else {
            rejected_steps += 1;
            let factor = (0.9 * err_norm.powf(-0.25)).clamp(0.1, 0.5);
            h *= factor;
            if h <= 1e-15 * (1.0 + t.abs()) {
                return Err(LoadfcstError::ConvergenceFailure {
                    solver: "rk45_dormand_prince(step underflow)".to_string(),
                    iterations: times.len(),
                    residual: err_norm,
                });
            }
        }
    }

    if (t_end - t).abs() > 1e-10 * (1.0 + t_end.abs()) {
        return Err(LoadfcstError::ConvergenceFailure {
            solver: "rk45_dormand_prince(max_steps)".to_string(),
            iterations: max_steps,
            residual: t_end - t,
        });
    }

    Ok(Rk45Solution {
        times,
        states,
        rejected_steps,
    })
}

/// Solution of a standard-form Linear Program `min c^T x  s.t. A x = b, x >= 0`.
#[derive(Debug, Clone)]
pub struct StandardLpSolution {
    /// Optimal primal vector `x >= 0` (`len == n`).
    pub x: Vec<f64>,
    /// Optimal equality dual multipliers `y` (`len == m`).
    pub dual_y: Vec<f64>,
    /// Optimal dual slack vector `s = c - A^T y >= 0` (`len == n`).
    pub dual_slack: Vec<f64>,
    /// Optimal primal objective value `c^T x`.
    pub objective: f64,
    /// Relative duality gap at termination.
    pub relative_gap: f64,
    /// Number of Mehrotra predictor-corrector iterations executed.
    pub iterations: usize,
}

/// Solves a standard-form Linear Program `min c^T x  s.t. A x = b, x >= 0` via Mehrotra
/// predictor-corrector primal-dual interior-point method.
pub fn solve_standard_lp_ipm(
    c: &[f64],
    a_eq: &Matrix,
    b_eq: &[f64],
    tol: f64,
    max_iter: usize,
) -> Result<StandardLpSolution> {
    let m = a_eq.rows();
    let n = a_eq.cols();
    if c.len() != n || b_eq.len() != m {
        return Err(LoadfcstError::DimensionMismatch {
            context: "solve_standard_lp_ipm".to_string(),
            expected: format!("c len {n}, b_eq len {m}"),
            actual: format!("c len {}, b_eq len {}", c.len(), b_eq.len()),
        });
    }
    if m == 0 || n == 0 || m > n {
        return Err(LoadfcstError::InvalidParameter {
            name: "dimensions".to_string(),
            reason: format!("expected 1 <= m <= n, got m={m}, n={n}"),
        });
    }
    if !tol.is_finite() || tol <= 0.0 {
        return Err(LoadfcstError::InvalidParameter {
            name: "tol".to_string(),
            reason: format!("LP tolerance must be finite and > 0, got {tol}"),
        });
    }
    if max_iter == 0 {
        return Err(LoadfcstError::InvalidParameter {
            name: "max_iter".to_string(),
            reason: "LP max_iter must be >= 1".to_string(),
        });
    }
    a_eq.validate_finite("solve_standard_lp_ipm(A)")?;
    if c.iter().any(|v| !v.is_finite()) || b_eq.iter().any(|v| !v.is_finite()) {
        return Err(LoadfcstError::NonFiniteValue {
            context: "solve_standard_lp_ipm(c, b)".to_string(),
        });
    }

    let a_t = a_eq.transpose()?;
    let b_norm = b_eq.iter().map(|v| v * v).sum::<f64>().sqrt();
    let c_norm = c.iter().map(|v| v * v).sum::<f64>().sqrt();

    // Mehrotra (1992) minimum-norm least-squares starting heuristic.
    let aat = a_t.xtx(1)?;
    let chol0 = cholesky(&aat)?;
    let x_ls = a_t.matvec(&chol0.solve(b_eq)?)?;
    let y0 = chol0.solve(&a_eq.matvec(c)?)?;
    let ay0 = a_t.matvec(&y0)?;
    let s_ls: Vec<f64> = c
        .iter()
        .zip(ay0.iter())
        .map(|(&ci, &ayi)| ci - ayi)
        .collect();

    let dx_shift = (-1.5 * x_ls.iter().copied().fold(0.0_f64, f64::min)).max(0.0);
    let ds_shift = (-1.5 * s_ls.iter().copied().fold(0.0_f64, f64::min)).max(0.0);
    let mut x: Vec<f64> = x_ls.iter().map(|&v| (v + dx_shift).max(1.0)).collect();
    let mut y = y0;
    let mut s: Vec<f64> = s_ls.iter().map(|&v| (v + ds_shift).max(1.0)).collect();

    let mut rel_gap = f64::INFINITY;
    let mut iterations = 0_usize;

    // Pre-allocated workspace buffers reused across all Mehrotra IPM iterations (zero inner-loop allocations).
    let mut ax = vec![0.0_f64; m];
    let mut aty = vec![0.0_f64; n];
    let mut r_b = vec![0.0_f64; m];
    let mut r_c = vec![0.0_f64; n];
    let mut d_weights = vec![0.0_f64; n];
    let mut m_mat = Matrix::zeros(m, m)?;
    let mut chol_dec = CholeskyDecomposition {
        lower: Matrix::zeros(m, m)?,
    };
    let mut chol_ws = vec![0.0_f64; m];
    let mut tmp = vec![0.0_f64; n];
    let mut a_tmp = vec![0.0_f64; m];
    let mut rhs_vec = vec![0.0_f64; m];
    let mut dy_aff = vec![0.0_f64; m];
    let mut at_dy_aff = vec![0.0_f64; n];
    let mut ds_aff = vec![0.0_f64; n];
    let mut dx_aff = vec![0.0_f64; n];
    let mut r_xs = vec![0.0_f64; n];
    let mut dy = vec![0.0_f64; m];
    let mut at_dy = vec![0.0_f64; n];
    let mut ds = vec![0.0_f64; n];
    let mut dx = vec![0.0_f64; n];

    for iter in 1..=max_iter {
        iterations = iter;
        a_eq.matvec_into(&x, &mut ax)?;
        a_t.matvec_into(&y, &mut aty)?;

        for i in 0..m {
            r_b[i] = b_eq[i] - ax[i];
        }
        for i in 0..n {
            r_c[i] = c[i] - aty[i] - s[i];
        }

        let p_obj = dot_product(c, &x)?;
        let d_obj = dot_product(b_eq, &y)?;
        let p_err = fast_norm_sq_4x(&r_b).sqrt() / (1.0 + b_norm);
        let d_err = fast_norm_sq_4x(&r_c).sqrt() / (1.0 + c_norm);
        let gap = dot_product(&x, &s)?;
        rel_gap = (p_obj - d_obj).abs().max(gap) / (1.0 + p_obj.abs() + d_obj.abs());

        if p_err <= tol && d_err <= tol && rel_gap <= tol {
            return Ok(StandardLpSolution {
                x,
                dual_y: y,
                dual_slack: s,
                objective: p_obj,
                relative_gap: rel_gap,
                iterations,
            });
        }

        let mu = gap / (n as f64);
        for i in 0..n {
            d_weights[i] = (x[i] / s[i]).clamp(1e-16, 1e16);
        }

        // Normal equations matrix M = A * diag(x / s) * A^T = A^T's weighted Gram matrix.
        a_t.xtwx_into(&d_weights, &mut m_mat)?;
        if cholesky_into(&m_mat, &mut chol_dec.lower).is_err() {
            let mut max_d = 0.0_f64;
            for i in 0..m {
                max_d = max_d.max(m_mat.get(i, i)?.abs());
            }
            let jitter = 1e-11 * max_d.max(1.0);
            for i in 0..m {
                let cur = m_mat.get(i, i)?;
                m_mat.set(i, i, cur + jitter)?;
            }
            cholesky_into(&m_mat, &mut chol_dec.lower)?;
        }

        // Affine predictor step: M * dy_aff = r_b + A * (d_weights * r_c + x).
        for i in 0..n {
            tmp[i] = d_weights[i] * r_c[i] + x[i];
        }
        a_eq.matvec_into(&tmp, &mut a_tmp)?;
        for i in 0..m {
            rhs_vec[i] = r_b[i] + a_tmp[i];
        }
        chol_dec.solve_into(&rhs_vec, &mut chol_ws, &mut dy_aff)?;
        a_t.matvec_into(&dy_aff, &mut at_dy_aff)?;

        let mut alpha_p_aff = 1.0_f64;
        let mut alpha_d_aff = 1.0_f64;
        for i in 0..n {
            ds_aff[i] = r_c[i] - at_dy_aff[i];
            dx_aff[i] = -x[i] - d_weights[i] * ds_aff[i];
            if dx_aff[i] < 0.0 {
                alpha_p_aff = alpha_p_aff.min(-x[i] / dx_aff[i]);
            }
            if ds_aff[i] < 0.0 {
                alpha_d_aff = alpha_d_aff.min(-s[i] / ds_aff[i]);
            }
        }

        let mut mu_aff = 0.0_f64;
        for i in 0..n {
            mu_aff += (x[i] + alpha_p_aff * dx_aff[i]) * (s[i] + alpha_d_aff * ds_aff[i]);
        }
        mu_aff /= n as f64;
        let sigma = (mu_aff / mu.max(1e-30)).clamp(0.0, 1.0).powi(3);

        // Corrector + centering step reusing `chol_dec`: M * dy = r_b + A * (d_weights * r_c - r_xs / s).
        for i in 0..n {
            r_xs[i] = -x[i] * s[i] - dx_aff[i] * ds_aff[i] + sigma * mu;
            tmp[i] = d_weights[i] * r_c[i] - r_xs[i] / s[i];
        }
        a_eq.matvec_into(&tmp, &mut a_tmp)?;
        for i in 0..m {
            rhs_vec[i] = r_b[i] + a_tmp[i];
        }
        chol_dec.solve_into(&rhs_vec, &mut chol_ws, &mut dy)?;
        a_t.matvec_into(&dy, &mut at_dy)?;

        let mut alpha_p = 1.0_f64;
        let mut alpha_d = 1.0_f64;
        for i in 0..n {
            ds[i] = r_c[i] - at_dy[i];
            dx[i] = r_xs[i] / s[i] - d_weights[i] * ds[i];
            if dx[i] < 0.0 {
                alpha_p = alpha_p.min(-x[i] / dx[i]);
            }
            if ds[i] < 0.0 {
                alpha_d = alpha_d.min(-s[i] / ds[i]);
            }
        }

        let step_p = (0.9995 * alpha_p).min(1.0);
        let step_d = (0.9995 * alpha_d).min(1.0);
        for i in 0..n {
            x[i] = (x[i] + step_p * dx[i]).max(1e-18);
            s[i] = (s[i] + step_d * ds[i]).max(1e-18);
        }
        for j in 0..m {
            y[j] += step_d * dy[j];
        }
    }

    Err(LoadfcstError::ConvergenceFailure {
        solver: "solve_standard_lp_ipm".to_string(),
        iterations,
        residual: rel_gap,
    })
}
