mod matrix;

use matrix::Matrix;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{RngExt, SeedableRng};

#[derive(Clone, Debug)]
struct Sample {
    raw_x: i32,
    raw_y: i32,
    true_deg: f64,
    x1: f64,
    x2: f64,
    y_true: f64,
}

struct Mlp {
    w1: Matrix,
    b1: Matrix,
    w2: Matrix,
    b2: Matrix,
    w3: Matrix,
    b3: Matrix,
}

struct Gradients {
    dw1: Matrix,
    db1: Matrix,
    dw2: Matrix,
    db2: Matrix,
    dw3: Matrix,
    db3: Matrix,
}

fn xavier_uniform(rows: usize, cols: usize, rng: &mut StdRng) -> Matrix {
    let a = (6.0 / (rows + cols) as f64).sqrt();

    let mut data = Vec::with_capacity(rows * cols);
    for _ in 0..(rows * cols) {
        data.push(rng.random_range(-a..=a));
    }

    Matrix::from_vec(rows, cols, data)
}

impl Mlp {
    fn new(rng: &mut StdRng) -> Self {
        Self {
            w1: xavier_uniform(0x10, 2, rng),
            b1: Matrix::zeros(0x10, 1),
            w2: xavier_uniform(0x10, 0x10, rng),
            b2: Matrix::zeros(0x10, 1),
            w3: xavier_uniform(1, 0x10, rng),
            b3: Matrix::zeros(1, 1),
        }
    }

    fn forward(&self, x: &Matrix) -> (Matrix, Matrix, Matrix) {
        let z1 = self.w1.matmul(x).add_col_broadcast(&self.b1);
        let a1 = z1.map(f64::tanh);

        let z2 = self.w2.matmul(&a1).add_col_broadcast(&self.b2);
        let a2 = z2.map(f64::tanh);

        let y_hat = self.w3.matmul(&a2).add_col_broadcast(&self.b3);
        (a1, a2, y_hat)
    }

    fn half_mse(y_hat: &Matrix, y: &Matrix) -> f64 {
        let diff = y_hat.sub(y);
        let sq_sum: f64 = diff.data.iter().map(|&d| d * d).sum();

        sq_sum / (2.0 * y.cols as f64)
    }

    fn backward(
        &self,
        x: &Matrix,
        y: &Matrix,
        a1: &Matrix,
        a2: &Matrix,
        y_hat: &Matrix,
    ) -> Gradients {
        let n = y.cols as f64;

        let dz3 = y_hat.sub(y);
        let dw3 = dz3.matmul(&a2.transpose()).map(|v| v / n);
        let db3 = dz3.sum_cols().map(|v| v / n);

        let da2_tanh_deriv = a2.map(|a| 1.0 - a * a);
        let dz2 = self.w3.transpose().matmul(&dz3).hadamard(&da2_tanh_deriv);
        let dw2 = dz2.matmul(&a1.transpose()).map(|v| v / n);
        let db2 = dz2.sum_cols().map(|v| v / n);

        let da1_tanh_deriv = a1.map(|a| 1.0 - a * a);
        let dz1 = self.w2.transpose().matmul(&dz2).hadamard(&da1_tanh_deriv);
        let dw1 = dz1.matmul(&x.transpose()).map(|v| v / n);
        let db1 = dz1.sum_cols().map(|v| v / n);

        Gradients {
            dw1,
            db1,
            dw2,
            db2,
            dw3,
            db3,
        }
    }

}

struct Adam {
    m_w1: Matrix,
    v_w1: Matrix,
    m_b1: Matrix,
    v_b1: Matrix,
    m_w2: Matrix,
    v_w2: Matrix,
    m_b2: Matrix,
    v_b2: Matrix,
    m_w3: Matrix,
    v_w3: Matrix,
    m_b3: Matrix,
    v_b3: Matrix,
    t: u64,
    beta1: f64,
    beta2: f64,
    eps: f64,
}

impl Adam {
    fn new(mlp: &Mlp, beta1: f64, beta2: f64, eps: f64) -> Self {
        Self {
            m_w1: Matrix::zeros(mlp.w1.rows, mlp.w1.cols),
            v_w1: Matrix::zeros(mlp.w1.rows, mlp.w1.cols),
            m_b1: Matrix::zeros(mlp.b1.rows, mlp.b1.cols),
            v_b1: Matrix::zeros(mlp.b1.rows, mlp.b1.cols),
            m_w2: Matrix::zeros(mlp.w2.rows, mlp.w2.cols),
            v_w2: Matrix::zeros(mlp.w2.rows, mlp.w2.cols),
            m_b2: Matrix::zeros(mlp.b2.rows, mlp.b2.cols),
            v_b2: Matrix::zeros(mlp.b2.rows, mlp.b2.cols),
            m_w3: Matrix::zeros(mlp.w3.rows, mlp.w3.cols),
            v_w3: Matrix::zeros(mlp.w3.rows, mlp.w3.cols),
            m_b3: Matrix::zeros(mlp.b3.rows, mlp.b3.cols),
            v_b3: Matrix::zeros(mlp.b3.rows, mlp.b3.cols),
            t: 0,
            beta1,
            beta2,
            eps,
        }
    }

    fn step(&mut self, mlp: &mut Mlp, grads: &Gradients, lr: f64) {
        self.t += 1;
        let beta1_corr = 1.0 - self.beta1.powi(self.t as i32);
        let beta2_corr = 1.0 - self.beta2.powi(self.t as i32);

        for (p, g, m, v) in [
            (&mut mlp.w1, &grads.dw1, &mut self.m_w1, &mut self.v_w1),
            (&mut mlp.b1, &grads.db1, &mut self.m_b1, &mut self.v_b1),
            (&mut mlp.w2, &grads.dw2, &mut self.m_w2, &mut self.v_w2),
            (&mut mlp.b2, &grads.db2, &mut self.m_b2, &mut self.v_b2),
            (&mut mlp.w3, &grads.dw3, &mut self.m_w3, &mut self.v_w3),
            (&mut mlp.b3, &grads.db3, &mut self.m_b3, &mut self.v_b3),
        ] {
            for (((w, dw), m_val), v_val) in p
                .data
                .iter_mut()
                .zip(g.data.iter())
                .zip(m.data.iter_mut())
                .zip(v.data.iter_mut())
            {
                *m_val = self.beta1 * *m_val + (1.0 - self.beta1) * dw;
                *v_val = self.beta2 * *v_val + (1.0 - self.beta2) * dw * dw;
                let m_hat = *m_val / beta1_corr;
                let v_hat = *v_val / beta2_corr;
                *w -= lr * m_hat / (v_hat.sqrt() + self.eps);
            }
        }
    }
}

fn generate_dataset(rng: &mut StdRng) -> (Vec<Sample>, Vec<Sample>) {
    let mut samples = Vec::with_capacity(0x1900);
    for _ in 0..0x1900 {
        let raw_x = rng.random_range(0..=0xB4);
        let raw_y = rng.random_range(1..=0xB4);
        let true_deg = (raw_y as f64).atan2((raw_x - 0x5A) as f64).to_degrees();

        let x1 = (raw_x as f64 - 90.0) / 90.0;
        let x2 = (raw_y as f64 / 90.0) - 1.0;
        let y_true = (true_deg - 90.0) / 90.0;

        samples.push(Sample {
            raw_x,
            raw_y,
            true_deg,
            x1,
            x2,
            y_true,
        });
    }

    let test_data = samples.split_off(0x12C0);
    (samples, test_data)
}

fn pack_batch(batch: &[Sample]) -> (Matrix, Matrix) {
    let n = batch.len();

    let mut x = Matrix::zeros(2, n);
    let mut y = Matrix::zeros(1, n);

    for (col, s) in batch.iter().enumerate() {
        x.set(0, col, s.x1);
        x.set(1, col, s.x2);
        y.set(0, col, s.y_true);
    }

    (x, y)
}

fn raycast_hit(pred_deg: f64, raw_x: i32, raw_y: i32) -> bool {
    let rad = pred_deg.to_radians();

    let cos_r = rad.cos();
    let sin_r = rad.sin();

    let tx = raw_x as f64;
    let ty = raw_y as f64;

    let mut t = 0.0;
    loop {
        let mx = 90.0 + t * cos_r;
        let my = t * sin_r;

        if (mx - tx).abs() < 1.0 && (my - ty).abs() < 1.0 {
            return true;
        }

        if my > 180.0 || mx < 0.0 || mx > 180.0 {
            return false;
        }

        t += 0.1;
    }
}

fn eval_dataset(mlp: &Mlp, data: &[Sample]) -> (f64, f64) {
    let (x, _) = pack_batch(data);
    let (_, _, y_hat) = mlp.forward(&x);

    let mut hits = 0usize;
    let mut total_abs_err = 0.0;

    for (i, s) in data.iter().enumerate() {
        let pred_deg = y_hat.get(0, i).clamp(-1.0, 1.0) * 90.0 + 90.0;
        total_abs_err += (pred_deg - s.true_deg).abs();

        if raycast_hit(pred_deg, s.raw_x, s.raw_y) {
            hits += 1;
        }
    }

    let mae = total_abs_err / data.len() as f64;
    let hit_rate = (hits as f64 / data.len() as f64) * 100.0;
    (mae, hit_rate)
}

fn main() {
    let mut rng = StdRng::seed_from_u64(0x2A);
    let (mut train_data, test_data) = generate_dataset(&mut rng);

    let mut mlp = Mlp::new(&mut rng);
    let mut adam = Adam::new(&mlp, 0.9, 0.999, 1e-8);

    let mut lr = 0.01;
    let epochs = 0x01F4;
    let batch_size = 0x20;

    for epoch in 1..=epochs {
        train_data.shuffle(&mut rng);

        let mut epoch_loss = 0.0;
        let mut batch_count = 0;

        for batch in train_data.chunks_exact(batch_size) {
            let (x, y) = pack_batch(batch);
            let (a1, a2, y_hat) = mlp.forward(&x);

            epoch_loss += Mlp::half_mse(&y_hat, &y);
            let grads = mlp.backward(&x, &y, &a1, &a2, &y_hat);

            adam.step(&mut mlp, &grads, lr);
            batch_count += 1;
        }

        if epoch % 0x32 == 0 {
            println!(
                "Epoch {:3}/{} | Loss: {:.6} | LR: {:.6}",
                epoch,
                epochs,
                epoch_loss / batch_count as f64,
                lr
            );
        }

        if epoch % 0x64 == 0 && epoch < epochs {
            lr *= 0.5;
        }
    }

    let (train_mae, _) = eval_dataset(&mlp, &train_data);
    let (test_mae, test_hit_rate) = eval_dataset(&mlp, &test_data);

    println!("Train MAE (degrees): {:.4}", train_mae);
    println!("Test MAE (degrees): {:.4}", test_mae);
    println!("Test 1x1 Box Hit Rate: {:.2}%", test_hit_rate);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_param_grad(
        mlp: &mut Mlp,
        x: &Matrix,
        y: &Matrix,
        analytical: &Matrix,
        selector: fn(&mut Mlp) -> &mut Matrix,
        layer_name: &str,
    ) {
        let eps = 1e-6;
        let len = analytical.data.len();
        for idx in 0..len {
            let orig = selector(mlp).data[idx];

            selector(mlp).data[idx] = orig + eps;
            let (_, _, yp) = mlp.forward(x);
            let loss_plus = Mlp::half_mse(&yp, y);

            selector(mlp).data[idx] = orig - eps;
            let (_, _, ym) = mlp.forward(x);
            let loss_minus = Mlp::half_mse(&ym, y);

            selector(mlp).data[idx] = orig;

            let num_grad = (loss_plus - loss_minus) / (2.0 * eps);
            let ana_grad = analytical.data[idx];
            let diff = (num_grad - ana_grad).abs();
            assert!(
                diff < 1e-6,
                "{} grad mismatch at {}: analytical={}, numerical={}, diff={}",
                layer_name,
                idx,
                ana_grad,
                num_grad,
                diff
            );
        }
    }

    #[test]
    fn test_numerical_gradient_check() {
        let mut rng = StdRng::seed_from_u64(0x2A);
        let mut mlp = Mlp::new(&mut rng);
        // Non-zero initial biases to also test bias sensitivity cleanly.
        mlp.b1 = Matrix::from_vec(
            0x10,
            1,
            (0..0x10).map(|i| (i as f64 - 7.5) * 0.05).collect(),
        );
        mlp.b2 = Matrix::from_vec(
            0x10,
            1,
            (0..0x10).map(|i| (7.5 - i as f64) * 0.04).collect(),
        );
        mlp.b3 = Matrix::from_vec(1, 1, vec![0.12]);

        let x = Matrix::from_vec(2, 4, vec![-0.5, 0.2, 0.8, -0.1, 0.3, -0.7, 0.4, 0.9]);
        let y = Matrix::from_vec(1, 4, vec![0.4, -0.2, 0.1, 0.75]);

        let (a1, a2, y_hat) = mlp.forward(&x);
        let grads = mlp.backward(&x, &y, &a1, &a2, &y_hat);

        check_param_grad(&mut mlp, &x, &y, &grads.dw1, |m| &mut m.w1, "W1");
        check_param_grad(&mut mlp, &x, &y, &grads.db1, |m| &mut m.b1, "b1");
        check_param_grad(&mut mlp, &x, &y, &grads.dw2, |m| &mut m.w2, "W2");
        check_param_grad(&mut mlp, &x, &y, &grads.db2, |m| &mut m.b2, "b2");
        check_param_grad(&mut mlp, &x, &y, &grads.dw3, |m| &mut m.w3, "W3");
        check_param_grad(&mut mlp, &x, &y, &grads.db3, |m| &mut m.b3, "b3");
    }
}
