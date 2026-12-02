#[derive(Clone, Debug, PartialEq)]
pub struct Matrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f64>,
}

impl Matrix {
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        }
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
        assert_eq!(
            self.data.len(),
            self.rows * self.cols,
            "lhs data length mismatch"
        );
        assert_eq!(
            rhs.data.len(),
            rhs.rows * rhs.cols,
            "rhs data length mismatch"
        );
        assert_eq!(
            out.data.len(),
            out.rows * out.cols,
            "out data length mismatch"
        );

        out.data.fill(0.0);

        if self.rows == 0 || self.cols == 0 || rhs.cols == 0 {
            return;
        }

        for (a_row, c_row) in self
            .data
            .chunks_exact(self.cols)
            .zip(out.data.chunks_exact_mut(rhs.cols))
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

    pub fn transpose(&self) -> Matrix {
        let mut out = Matrix::zeros(self.cols, self.rows);
        for r in 0..self.rows {
            for c in 0..self.cols {
                out.set(c, r, self.get(r, c));
            }
        }

        out
    }

    #[allow(dead_code)]
    pub fn add(&self, rhs: &Matrix) -> Matrix {
        // sanity check
        assert_eq!(self.rows, rhs.rows, "add row mismatch");
        assert_eq!(self.cols, rhs.cols, "add col mismatch");

        let data = self
            .data
            .iter()
            .zip(rhs.data.iter())
            .map(|(a, b)| a + b)
            .collect();

        Matrix::from_vec(self.rows, self.cols, data)
    }

    pub fn sub(&self, rhs: &Matrix) -> Matrix {
        // sanity check
        assert_eq!(self.rows, rhs.rows, "sub row mismatch");
        assert_eq!(self.cols, rhs.cols, "sub col mismatch");

        let data = self
            .data
            .iter()
            .zip(rhs.data.iter())
            .map(|(a, b)| a - b)
            .collect();

        Matrix::from_vec(self.rows, self.cols, data)
    }

    pub fn hadamard(&self, rhs: &Matrix) -> Matrix {
        // sanity check
        assert_eq!(self.rows, rhs.rows, "hadamard row mismatch");
        assert_eq!(self.cols, rhs.cols, "hadamard col mismatch");

        let data = self
            .data
            .iter()
            .zip(rhs.data.iter())
            .map(|(a, b)| a * b)
            .collect();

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
        assert_eq!(
            a.matmul(&b),
            Matrix::from_vec(2, 2, vec![58.0, 64.0, 139.0, 154.0])
        );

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
        assert_eq!(
            t,
            Matrix::from_vec(3, 2, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0])
        );
        assert_eq!(t.transpose(), a);

        let row = Matrix::from_vec(1, 3, vec![1.0, -2.0, 3.5]);
        assert_eq!(
            row.transpose(),
            Matrix::from_vec(3, 1, vec![1.0, -2.0, 3.5])
        );
    }

    #[test]
    fn test_elementwise_add_sub_hadamard() {
        let a = Matrix::from_vec(2, 2, vec![1.0, -2.0, 0.0, 4.5]);
        let b = Matrix::from_vec(2, 2, vec![3.0, 2.0, -1.5, 2.0]);

        assert_eq!(a.add(&b), Matrix::from_vec(2, 2, vec![4.0, 0.0, -1.5, 6.5]));
        assert_eq!(
            a.sub(&b),
            Matrix::from_vec(2, 2, vec![-2.0, -4.0, 1.5, 2.5])
        );
        assert_eq!(a.sub(&a), Matrix::zeros(2, 2));
        assert_eq!(
            a.hadamard(&b),
            Matrix::from_vec(2, 2, vec![3.0, -4.0, 0.0, 9.0])
        );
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
        assert_eq!(
            single_col.add_col_broadcast(&bias),
            Matrix::from_vec(2, 1, vec![11.5, -2.5])
        );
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
        assert_eq!(
            a.map(|x| x * x),
            Matrix::from_vec(2, 2, vec![4.0, 0.0, 1.0, 9.0])
        );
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
            (7, 11, 5), // rectangular
            (1, 9, 6),  // 1xN * NxM
            (6, 9, 1),  // MxN * Nx1
            (1, 8, 1),  // 1xN * Nx1
            (8, 1, 5),  // Nx1 * 1xM
            (0, 4, 3),  // empty lhs rows
            (3, 0, 4),  // empty inner dim
            (3, 4, 0),  // empty rhs cols
            (0, 0, 0),  // all zero
        ];

        for &(m, k, n) in &shapes {
            let a_data: Vec<f64> = (0..m * k)
                .map(|idx| ((idx as f64) * 0.37).sin() * 2.5)
                .collect();
            let b_data: Vec<f64> = (0..k * n)
                .map(|idx| ((idx as f64) * 0.53).cos() * 1.75)
                .collect();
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
}
