#[derive(Clone, Debug, PartialEq)]
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}

impl Matrix {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self { rows, cols, data: vec![0.0; rows * cols] }
    }

    pub fn from_vec(rows: usize, cols: usize, data: Vec<f64>) -> Self {
        // sanity check
        assert_eq!(data.len(), rows * cols, "matrix data length mismatch");

        Self { rows, cols, data }
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> f64 {
        self.data[r * self.cols + c]
    }

    #[inline]
    pub fn set(&mut self, r: usize, c: usize, val: f64) {
        self.data[r * self.cols + c] = val;
    }

    pub fn matmul_into(&self, rhs: &Matrix, out: &mut Matrix) {
        // sanity checks
        assert_eq!(out.cols, rhs.cols, "matmul output col mismatch");
        assert_eq!(out.rows, self.rows, "matmul output row mismatch");
        assert_eq!(
            self.cols, rhs.rows,
            "matmul dimension mismatch: ({}x{}) * ({}x{})",
            self.rows, self.cols, rhs.rows, rhs.cols
        );
        assert_eq!(self.data.len(), self.rows * self.cols, "lhs data length mismatch");
        assert_eq!(rhs.data.len(), rhs.rows * rhs.cols, "rhs data length mismatch");
        assert_eq!(out.data.len(), out.rows * out.cols, "out data length mismatch");

        if self.rows == 0 || rhs.cols == 0 {
            return;
        }

        if self.cols == 0 {
            out.data.fill(0.0);
            return;
        }

        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: Dimensions and slice lengths were asserted above; AVX2 and FMA were checked
            // at runtime
            unsafe {
                matmul_avx2_fma(
                    self.rows,
                    self.cols,
                    rhs.cols,
                    self.data.as_ptr(),
                    rhs.data.as_ptr(),
                    out.data.as_mut_ptr(),
                );
            }

            return;
        }

        out.data.fill(0.0);

        for (a_row, c_row) in
            self.data.chunks_exact(self.cols).zip(out.data.chunks_exact_mut(rhs.cols))
        {
            for (&a, b_row) in a_row.iter().zip(rhs.data.chunks_exact(rhs.cols)) {
                for (c, &b) in c_row.iter_mut().zip(b_row.iter()) {
                    *c += a * b;
                }
            }
        }
    }

    pub fn matmul(&self, rhs: &Matrix) -> Matrix {
        assert_eq!(
            self.cols, rhs.rows,
            "matmul dimension mismatch: ({}x{}) * ({}x{})",
            self.rows, self.cols, rhs.rows, rhs.cols
        );

        let mut out = Matrix::zeros(self.rows, rhs.cols);
        self.matmul_into(rhs, &mut out);

        out
    }

    pub fn transpose_into(&self, out: &mut Matrix) {
        assert_eq!(out.rows, self.cols, "transpose_into output row mismatch");
        assert_eq!(out.cols, self.rows, "transpose_into output col mismatch");
        assert_eq!(self.data.len(), self.rows * self.cols, "src data length mismatch");
        assert_eq!(out.data.len(), out.rows * out.cols, "out data length mismatch");

        for r in 0..self.rows {
            for c in 0..self.cols {
                out.data[c * self.rows + r] = self.data[r * self.cols + c];
            }
        }
    }

    pub fn transpose(&self) -> Matrix {
        let mut out = Matrix::zeros(self.cols, self.rows);
        self.transpose_into(&mut out);

        out
    }

    #[allow(dead_code)]
    pub fn add(&self, rhs: &Matrix) -> Matrix {
        // sanity check
        assert_eq!(self.rows, rhs.rows, "add row mismatch");
        assert_eq!(self.cols, rhs.cols, "add col mismatch");

        let data = self.data.iter().zip(rhs.data.iter()).map(|(a, b)| a + b).collect();

        Matrix::from_vec(self.rows, self.cols, data)
    }

    pub fn sub(&self, rhs: &Matrix) -> Matrix {
        // sanity check
        assert_eq!(self.rows, rhs.rows, "sub row mismatch");
        assert_eq!(self.cols, rhs.cols, "sub col mismatch");

        let data = self.data.iter().zip(rhs.data.iter()).map(|(a, b)| a - b).collect();

        Matrix::from_vec(self.rows, self.cols, data)
    }

    pub fn hadamard(&self, rhs: &Matrix) -> Matrix {
        // sanity check
        assert_eq!(self.rows, rhs.rows, "hadamard row mismatch");
        assert_eq!(self.cols, rhs.cols, "hadamard col mismatch");

        let data = self.data.iter().zip(rhs.data.iter()).map(|(a, b)| a * b).collect();

        Matrix::from_vec(self.rows, self.cols, data)
    }

    pub fn add_col_broadcast(&self, col_vec: &Matrix) -> Matrix {
        // sanity check
        assert_eq!(self.rows, col_vec.rows, "broadcast row mismatch");
        assert_eq!(col_vec.cols, 1, "broadcast vector must have 1 column");

        let mut out = Matrix::zeros(self.rows, self.cols);
        for r in 0..self.rows {
            let b = col_vec.get(r, 0);
            for c in 0..self.cols {
                out.set(r, c, self.get(r, c) + b);
            }
        }

        out
    }

    pub fn sum_cols(&self) -> Matrix {
        let mut out = Matrix::zeros(self.rows, 1);
        for r in 0..self.rows {
            let mut sum = 0.0;
            for c in 0..self.cols {
                sum += self.get(r, c);
            }

            out.set(r, 0, sum);
        }

        out
    }

    pub fn map<F: Fn(f64) -> f64>(&self, f: F) -> Matrix {
        let data = self.data.iter().map(|&x| f(x)).collect();
        Matrix::from_vec(self.rows, self.cols, data)
    }
}

/// Computes a 4*8 output tile of `C = A * B` using AVX2 + FMA registers
///
/// ## Safety
///
/// Caller must ensure AVX2 and FMA are supported, and that `a`, `b`, `c` are valid for reads/writes
/// across `k_len` steps with the given strides
#[target_feature(enable = "avx2", enable = "fma")]
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn microkernel_4x8(
    k_len: usize,
    a: *const f64,
    a_stride: usize,
    b: *const f64,
    b_stride: usize,
    c: *mut f64,
    c_stride: usize,
) {
    use std::arch::x86_64::*;

    unsafe {
        let mut c00 = _mm256_setzero_pd();
        let mut c01 = _mm256_setzero_pd();
        let mut c10 = _mm256_setzero_pd();
        let mut c11 = _mm256_setzero_pd();
        let mut c20 = _mm256_setzero_pd();
        let mut c21 = _mm256_setzero_pd();
        let mut c30 = _mm256_setzero_pd();
        let mut c31 = _mm256_setzero_pd();

        for kk in 0..k_len {
            let b_ptr = b.add(kk * b_stride);
            let b0 = _mm256_loadu_pd(b_ptr);
            let b1 = _mm256_loadu_pd(b_ptr.add(4));

            let a0 = _mm256_set1_pd(*a.add(kk));
            c00 = _mm256_fmadd_pd(a0, b0, c00);
            c01 = _mm256_fmadd_pd(a0, b1, c01);

            let a1 = _mm256_set1_pd(*a.add(a_stride + kk));
            c10 = _mm256_fmadd_pd(a1, b0, c10);
            c11 = _mm256_fmadd_pd(a1, b1, c11);

            let a2 = _mm256_set1_pd(*a.add(2 * a_stride + kk));
            c20 = _mm256_fmadd_pd(a2, b0, c20);
            c21 = _mm256_fmadd_pd(a2, b1, c21);

            let a3 = _mm256_set1_pd(*a.add(3 * a_stride + kk));
            c30 = _mm256_fmadd_pd(a3, b0, c30);
            c31 = _mm256_fmadd_pd(a3, b1, c31);
        }

        _mm256_storeu_pd(c, c00);
        _mm256_storeu_pd(c.add(4), c01);
        _mm256_storeu_pd(c.add(c_stride), c10);
        _mm256_storeu_pd(c.add(c_stride + 4), c11);
        _mm256_storeu_pd(c.add(2 * c_stride), c20);
        _mm256_storeu_pd(c.add(2 * c_stride + 4), c21);
        _mm256_storeu_pd(c.add(3 * c_stride), c30);
        _mm256_storeu_pd(c.add(3 * c_stride + 4), c31);
    }
}

/// Computes `c = a * b` for `(m x k) * (k x n)` using AVX2 + FMA register blocking
///
/// ## Safety
///
/// Caller must ensure AVX2 and FMA are supported, `a` has `m * k` elements, `b` has `k * n`
/// elements, and `c` has `m * n` writable elements
#[target_feature(enable = "avx2", enable = "fma")]
#[cfg(target_arch = "x86_64")]
unsafe fn matmul_avx2_fma(m: usize, k: usize, n: usize, a: *const f64, b: *const f64, c: *mut f64) {
    if (m <= 0x40 && k <= 0x40 && n <= 0x40)
        || m.saturating_mul(k).saturating_mul(n) <= 0x40 * 0x40 * 0x40
    {
        unsafe { matmul_avx2_fma_small(m, k, n, a, b, c) };
    } else {
        unsafe { matmul_avx2_fma_blocked(m, k, n, a, b, c) };
    }
}

/// Computes `c = a * b` for small `(m x k) * (k x n)` matrices directly without packing overhead
///
/// ## Safety
///
/// Caller must ensure AVX2 and FMA are supported, `a` has `m * k` elements, `b` has `k * n`
/// elements, and `c` has `m * n` writable elements
#[target_feature(enable = "avx2", enable = "fma")]
#[cfg(target_arch = "x86_64")]
unsafe fn matmul_avx2_fma_small(
    m: usize,
    k: usize,
    n: usize,
    a: *const f64,
    b: *const f64,
    c: *mut f64,
) {
    use std::arch::x86_64::*;

    let m_4 = m - (m % 4);
    let n_8 = n - (n % 8);

    unsafe {
        // Main 4x8 tiled region.
        for i in (0..m_4).step_by(4) {
            for j in (0..n_8).step_by(8) {
                microkernel_4x8(k, a.add(i * k), k, b.add(j), n, c.add(i * n + j), n);
            }
        }

        // Row remainder 1x8 region.
        for i in m_4..m {
            for j in (0..n_8).step_by(8) {
                let mut c0 = _mm256_setzero_pd();
                let mut c1 = _mm256_setzero_pd();

                let a_row = a.add(i * k);
                for kk in 0..k {
                    let ar = _mm256_set1_pd(*a_row.add(kk));
                    let b_ptr = b.add(kk * n + j);

                    let b0 = _mm256_loadu_pd(b_ptr);
                    let b1 = _mm256_loadu_pd(b_ptr.add(4));

                    c0 = _mm256_fmadd_pd(ar, b0, c0);
                    c1 = _mm256_fmadd_pd(ar, b1, c1);
                }

                let c_ptr = c.add(i * n + j);
                _mm256_storeu_pd(c_ptr, c0);
                _mm256_storeu_pd(c_ptr.add(4), c1);
            }
        }

        // Column remainder scalar FMA region
        for i in 0..m {
            for j in n_8..n {
                let mut acc = 0.0;
                for kk in 0..k {
                    acc = (*a.add(i * k + kk)).mul_add(*b.add(kk * n + j), acc);
                }

                *c.add(i * n + j) = acc;
            }
        }
    }
}

/// Computes a 4*8 output tile of `C` using packed `a_panel` (kc x 4) and `b_panel` (kc x 8)
///
/// ## Safety
///
/// Caller must ensure AVX2 and FMA are supported, `a_panel` has `kc * 4` readable elements,
/// `b_panel` has `kc * 8` readable elements, and `c` has `4` rows of `8` elements at `c_stride`
#[target_feature(enable = "avx2", enable = "fma")]
#[cfg(target_arch = "x86_64")]
#[inline(never)]
unsafe fn microkernel_4x8_packed(
    kc: usize,
    a_panel: *const f64,
    b_panel: *const f64,
    c: *mut f64,
    c_stride: usize,
    zero_init: bool,
) {
    use std::arch::x86_64::*;

    unsafe {
        let (mut c00, mut c01, mut c10, mut c11, mut c20, mut c21, mut c30, mut c31) = if zero_init
        {
            (
                _mm256_setzero_pd(),
                _mm256_setzero_pd(),
                _mm256_setzero_pd(),
                _mm256_setzero_pd(),
                _mm256_setzero_pd(),
                _mm256_setzero_pd(),
                _mm256_setzero_pd(),
                _mm256_setzero_pd(),
            )
        } else {
            (
                _mm256_loadu_pd(c),
                _mm256_loadu_pd(c.add(4)),
                _mm256_loadu_pd(c.add(c_stride)),
                _mm256_loadu_pd(c.add(c_stride + 4)),
                _mm256_loadu_pd(c.add(2 * c_stride)),
                _mm256_loadu_pd(c.add(2 * c_stride + 4)),
                _mm256_loadu_pd(c.add(3 * c_stride)),
                _mm256_loadu_pd(c.add(3 * c_stride + 4)),
            )
        };

        for p in 0..kc {
            let b_ptr = b_panel.add(p * 8);
            let b0 = _mm256_loadu_pd(b_ptr);
            let b1 = _mm256_loadu_pd(b_ptr.add(4));

            let a_ptr = a_panel.add(p * 4);
            let a0 = _mm256_set1_pd(*a_ptr);
            c00 = _mm256_fmadd_pd(a0, b0, c00);
            c01 = _mm256_fmadd_pd(a0, b1, c01);

            let a1 = _mm256_set1_pd(*a_ptr.add(1));
            c10 = _mm256_fmadd_pd(a1, b0, c10);
            c11 = _mm256_fmadd_pd(a1, b1, c11);

            let a2 = _mm256_set1_pd(*a_ptr.add(2));
            c20 = _mm256_fmadd_pd(a2, b0, c20);
            c21 = _mm256_fmadd_pd(a2, b1, c21);

            let a3 = _mm256_set1_pd(*a_ptr.add(3));
            c30 = _mm256_fmadd_pd(a3, b0, c30);
            c31 = _mm256_fmadd_pd(a3, b1, c31);
        }

        _mm256_storeu_pd(c, c00);
        _mm256_storeu_pd(c.add(4), c01);
        _mm256_storeu_pd(c.add(c_stride), c10);
        _mm256_storeu_pd(c.add(c_stride + 4), c11);
        _mm256_storeu_pd(c.add(2 * c_stride), c20);
        _mm256_storeu_pd(c.add(2 * c_stride + 4), c21);
        _mm256_storeu_pd(c.add(3 * c_stride), c30);
        _mm256_storeu_pd(c.add(3 * c_stride + 4), c31);
    }
}

/// Computes `c = a * b` for `(m x k) * (k x n)` using BLIS-style cache blocking and panel packing
///
/// ## Safety
///
/// Caller must ensure AVX2 and FMA are supported, `a` has `m * k` elements, `b` has `k * n`
/// elements, and `c` has `m * n` writable elements
#[target_feature(enable = "avx2", enable = "fma")]
#[cfg(target_arch = "x86_64")]
unsafe fn matmul_avx2_fma_blocked(
    m: usize,
    k: usize,
    n: usize,
    a: *const f64,
    b: *const f64,
    c: *mut f64,
) {
    const MR: usize = 4;
    const NR: usize = 8;
    const MC: usize = 0x40;
    const KC: usize = 0x80;
    const NC: usize = 0x100;

    thread_local! {
        static A_PACK: std::cell::RefCell<Vec<f64>> = std::cell::RefCell::new(vec![0.0; MC * KC]);
        static B_PACK: std::cell::RefCell<Vec<f64>> = std::cell::RefCell::new(vec![0.0; KC * NC]);
    }

    A_PACK.with(|a_cell| {
        B_PACK.with(|b_cell| {
            let mut a_pack = a_cell.borrow_mut();
            let mut b_pack = b_cell.borrow_mut();

            let a_pack_ptr = a_pack.as_mut_ptr();
            let b_pack_ptr = b_pack.as_mut_ptr();

            for jc in (0..n).step_by(NC) {
                let nc = (n - jc).min(NC);

                for pc in (0..k).step_by(KC) {
                    let kc = (k - pc).min(KC);

                    // Pack B[pc..pc+kc, jc..jc+nc] into consecutive kc x 8 row-major micro-panels
                    for jr in (0..nc).step_by(NR) {
                        let nr = (nc - jr).min(NR);
                        let b_dst = unsafe { b_pack_ptr.add(jr * kc) };

                        for p in 0..kc {
                            let b_src = unsafe { b.add((pc + p) * n + (jc + jr)) };
                            let dst_row = unsafe { b_dst.add(p * NR) };

                            if nr == NR {
                                unsafe { std::ptr::copy_nonoverlapping(b_src, dst_row, NR) };
                            } else {
                                unsafe {
                                    std::ptr::copy_nonoverlapping(b_src, dst_row, nr);

                                    for col in nr..NR {
                                        *dst_row.add(col) = 0.0;
                                    }
                                }
                            }
                        }
                    }

                    for ic in (0..m).step_by(MC) {
                        let mc = (m - ic).min(MC);

                        // Pack A[ic..ic+mc, pc..pc+kc] into consecutive kc x 4 column-major
                        // micro-panels
                        for ir in (0..mc).step_by(MR) {
                            let mr = (mc - ir).min(MR);
                            let a_dst = unsafe { a_pack_ptr.add(ir * kc) };

                            for p in 0..kc {
                                let dst_col = unsafe { a_dst.add(p * MR) };
                                for r in 0..mr {
                                    unsafe {
                                        *dst_col.add(r) = *a.add((ic + ir + r) * k + (pc + p));
                                    }
                                }

                                for r in mr..MR {
                                    unsafe { *dst_col.add(r) = 0.0 };
                                }
                            }
                        }

                        for jr in (0..nc).step_by(NR) {
                            let nr = (nc - jr).min(NR);
                            let b_panel = unsafe { b_pack_ptr.add(jr * kc) };

                            for ir in (0..mc).step_by(MR) {
                                let mr = (mc - ir).min(MR);
                                let a_panel = unsafe { a_pack_ptr.add(ir * kc) };
                                let c_ptr = unsafe { c.add((ic + ir) * n + (jc + jr)) };

                                if mr == MR && nr == NR {
                                    unsafe {
                                        microkernel_4x8_packed(
                                            kc,
                                            a_panel,
                                            b_panel,
                                            c_ptr,
                                            n,
                                            pc == 0,
                                        );
                                    }
                                } else {
                                    let mut c_tmp = [0.0f64; 0x20];
                                    if pc > 0 {
                                        for r in 0..mr {
                                            for col in 0..nr {
                                                c_tmp[r * NR + col] =
                                                    unsafe { *c_ptr.add(r * n + col) };
                                            }
                                        }
                                    }

                                    unsafe {
                                        microkernel_4x8_packed(
                                            kc,
                                            a_panel,
                                            b_panel,
                                            c_tmp.as_mut_ptr(),
                                            NR,
                                            pc == 0,
                                        );
                                    }

                                    for r in 0..mr {
                                        for col in 0..nr {
                                            unsafe {
                                                *c_ptr.add(r * n + col) = c_tmp[r * NR + col];
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        });
    });
}

#[cfg(test)]
mod tests {
    use super::Matrix;

    #[test]
    fn test_zeros_and_empty() {
        let z = Matrix::zeros(2, 3);
        assert_eq!(z.rows, 2);
        assert_eq!(z.cols, 3);
        assert_eq!(z.data, vec![0.0; 6]);

        let empty = Matrix::zeros(0, 3);
        assert_eq!(empty.rows, 0);
        assert_eq!(empty.cols, 3);
        assert!(empty.data.is_empty());
    }

    #[test]
    fn test_from_vec_and_get_set() {
        let mut m = Matrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(m.get(0, 0), 1.0);
        assert_eq!(m.get(0, 2), 3.0);
        assert_eq!(m.get(1, 1), 5.0);

        m.set(1, 2, -9.5);
        assert_eq!(m.get(1, 2), -9.5);
    }

    #[test]
    #[should_panic(expected = "matrix data length mismatch")]
    fn test_from_vec_length_mismatch_panics() {
        Matrix::from_vec(2, 3, vec![1.0, 2.0, 3.0]);
    }

    #[test]
    #[should_panic]
    fn test_get_out_of_bounds_panics() {
        let m = Matrix::zeros(2, 2);
        m.get(2, 0);
    }

    #[test]
    fn test_matmul_rectangular_and_identity() {
        let a = Matrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let b = Matrix::from_vec(3, 2, vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
        assert_eq!(a.matmul(&b), Matrix::from_vec(2, 2, vec![58.0, 64.0, 139.0, 154.0]));

        let id3 = Matrix::from_vec(3, 3, vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
        assert_eq!(a.matmul(&id3), a);

        let s1 = Matrix::from_vec(1, 1, vec![3.0]);
        let s2 = Matrix::from_vec(1, 1, vec![-4.0]);
        assert_eq!(s1.matmul(&s2), Matrix::from_vec(1, 1, vec![-12.0]));
    }

    #[test]
    #[should_panic(expected = "matmul dimension mismatch")]
    fn test_matmul_dimension_mismatch_panics() {
        let a = Matrix::zeros(2, 3);
        let b = Matrix::zeros(2, 3);
        a.matmul(&b);
    }

    #[test]
    fn test_transpose() {
        let a = Matrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let t = a.transpose();
        assert_eq!(t, Matrix::from_vec(3, 2, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]));
        assert_eq!(t.transpose(), a);

        let row = Matrix::from_vec(1, 3, vec![1.0, -2.0, 3.5]);
        assert_eq!(row.transpose(), Matrix::from_vec(3, 1, vec![1.0, -2.0, 3.5]));
    }

    #[test]
    fn test_elementwise_add_sub_hadamard() {
        let a = Matrix::from_vec(2, 2, vec![1.0, -2.0, 0.0, 4.5]);
        let b = Matrix::from_vec(2, 2, vec![3.0, 2.0, -1.5, 2.0]);

        assert_eq!(a.add(&b), Matrix::from_vec(2, 2, vec![4.0, 0.0, -1.5, 6.5]));
        assert_eq!(a.sub(&b), Matrix::from_vec(2, 2, vec![-2.0, -4.0, 1.5, 2.5]));
        assert_eq!(a.sub(&a), Matrix::zeros(2, 2));
        assert_eq!(a.hadamard(&b), Matrix::from_vec(2, 2, vec![3.0, -4.0, 0.0, 9.0]));
    }

    #[test]
    #[should_panic(expected = "add row mismatch")]
    fn test_add_row_mismatch_panics() {
        Matrix::zeros(2, 2).add(&Matrix::zeros(3, 2));
    }

    #[test]
    #[should_panic(expected = "add col mismatch")]
    fn test_add_col_mismatch_panics() {
        Matrix::zeros(2, 2).add(&Matrix::zeros(2, 3));
    }

    #[test]
    #[should_panic(expected = "sub row mismatch")]
    fn test_sub_row_mismatch_panics() {
        Matrix::zeros(2, 2).sub(&Matrix::zeros(3, 2));
    }

    #[test]
    #[should_panic(expected = "sub col mismatch")]
    fn test_sub_col_mismatch_panics() {
        Matrix::zeros(2, 2).sub(&Matrix::zeros(2, 3));
    }

    #[test]
    #[should_panic(expected = "hadamard row mismatch")]
    fn test_hadamard_row_mismatch_panics() {
        Matrix::zeros(2, 2).hadamard(&Matrix::zeros(3, 2));
    }

    #[test]
    #[should_panic(expected = "hadamard col mismatch")]
    fn test_hadamard_col_mismatch_panics() {
        Matrix::zeros(2, 2).hadamard(&Matrix::zeros(2, 3));
    }

    #[test]
    fn test_add_col_broadcast() {
        let a = Matrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let bias = Matrix::from_vec(2, 1, vec![10.0, -5.0]);
        assert_eq!(
            a.add_col_broadcast(&bias),
            Matrix::from_vec(2, 3, vec![11.0, 12.0, 13.0, -1.0, 0.0, 1.0])
        );

        let single_col = Matrix::from_vec(2, 1, vec![1.5, 2.5]);
        assert_eq!(single_col.add_col_broadcast(&bias), Matrix::from_vec(2, 1, vec![11.5, -2.5]));
    }

    #[test]
    #[should_panic(expected = "broadcast row mismatch")]
    fn test_add_col_broadcast_row_mismatch_panics() {
        Matrix::zeros(2, 3).add_col_broadcast(&Matrix::zeros(3, 1));
    }

    #[test]
    #[should_panic(expected = "broadcast vector must have 1 column")]
    fn test_add_col_broadcast_non_col_vec_panics() {
        Matrix::zeros(2, 3).add_col_broadcast(&Matrix::zeros(2, 2));
    }

    #[test]
    fn test_sum_cols() {
        let a = Matrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(a.sum_cols(), Matrix::from_vec(2, 1, vec![6.0, 15.0]));

        let col = Matrix::from_vec(3, 1, vec![2.0, -3.0, 4.0]);
        assert_eq!(col.sum_cols(), col);

        let zero_cols = Matrix::zeros(2, 0);
        assert_eq!(zero_cols.sum_cols(), Matrix::zeros(2, 1));
    }

    #[test]
    fn test_map() {
        let a = Matrix::from_vec(2, 2, vec![-2.0, 0.0, 1.0, 3.0]);
        assert_eq!(a.map(|x| x * x), Matrix::from_vec(2, 2, vec![4.0, 0.0, 1.0, 9.0]));
        let mapped_tanh = a.map(f64::tanh);
        assert_eq!(mapped_tanh.rows, 2);
        assert_eq!(mapped_tanh.cols, 2);
        assert!((mapped_tanh.get(0, 1) - 0.0).abs() < 1e-12);
        assert!((mapped_tanh.get(1, 0) - 1.0_f64.tanh()).abs() < 1e-12);
    }

    fn naive_matmul(lhs: &Matrix, rhs: &Matrix) -> Matrix {
        assert_eq!(lhs.cols, rhs.rows);

        let mut out = Matrix::zeros(lhs.rows, rhs.cols);
        for i in 0..lhs.rows {
            for k in 0..lhs.cols {
                let a = lhs.get(i, k);
                for j in 0..rhs.cols {
                    let idx = i * rhs.cols + j;
                    out.data[idx] += a * rhs.get(k, j);
                }
            }
        }

        out
    }

    #[test]
    fn test_matmul_matches_naive_reference() {
        let shapes = [
            (7, 0x0B, 5), // rectangular
            (1, 9, 6),    // 1xN * NxM
            (6, 9, 1),    // MxN * Nx1
            (1, 8, 1),    // 1xN * Nx1
            (8, 1, 5),    // Nx1 * 1xM
            (0, 4, 3),    // empty lhs rows
            (3, 0, 4),    // empty inner dim
            (4, 0, 8),    // empty inner dim with non-empty out
            (3, 4, 0),    // empty rhs cols
            (0, 0, 0),    // all zero
            // Exact multiples
            (4, 5, 8),
            (0x10, 0x10, 0x20),
            (0x10, 0x20, 0x10),
            // Row remainders
            (1, 0x10, 0x20),
            (3, 7, 0x10),
            (5, 4, 8),
            // Col remainders
            (4, 5, 1),
            (4, 5, 7),
            (8, 6, 0x0D),
            // Both remainders
            (1, 1, 1),
            (3, 3, 3),
            (7, 9, 0x0B),
            (0x0D, 0x11, 0x13),
            // Large blocked shapes & edge remainders
            (0x80, 0x80, 0x80),
            (0x82, 0x83, 0x81),
            (0x101, 0x82, 0x103),
        ];

        for &(m, k, n) in &shapes {
            let a_data: Vec<f64> =
                (0..m * k).map(|idx| ((idx as f64) * 0.37).sin() * 2.5).collect();
            let b_data: Vec<f64> =
                (0..k * n).map(|idx| ((idx as f64) * 0.53).cos() * 1.75).collect();
            let a = Matrix::from_vec(m, k, a_data);
            let b = Matrix::from_vec(k, n, b_data);

            let expected = naive_matmul(&a, &b);
            let actual = a.matmul(&b);
            assert_eq!(actual.rows, expected.rows);
            assert_eq!(actual.cols, expected.cols);
            for (act, exp) in actual.data.iter().zip(expected.data.iter()) {
                assert!(
                    (act - exp).abs() < 1e-12,
                    "shape ({m}, {k}, {n}): actual={act}, expected={exp}"
                );
            }

            let mut reused = Matrix::from_vec(m, n, vec![999.0; m * n]);
            a.matmul_into(&b, &mut reused);
            for (act, exp) in reused.data.iter().zip(expected.data.iter()) {
                assert!(
                    (act - exp).abs() < 1e-12,
                    "matmul_into shape ({m}, {k}, {n}): actual={act}, expected={exp}"
                );
            }
        }
    }

    #[test]
    fn test_transpose_into() {
        let m = Matrix::from_vec(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let expected = m.transpose();
        let mut out = Matrix::from_vec(3, 2, vec![999.0; 6]);
        m.transpose_into(&mut out);
        assert_eq!(out.rows, expected.rows);
        assert_eq!(out.cols, expected.cols);
        assert_eq!(out.data, expected.data);
    }
}
