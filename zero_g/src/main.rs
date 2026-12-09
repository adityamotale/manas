use matrix::Matrix;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{RngExt, SeedableRng};
use std::f64::consts::PI;
use std::time::{Duration, Instant};

#[derive(Clone, Debug)]
struct Sample {
    raw_x: i32,
    raw_y: i32,
    true_deg: f64,
    x1: f64,
    x2: f64,
    y_true: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OptimizerMode {
    Adam,
    Sgd,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LrSchedule {
    Step,
    Cosine,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LossMode {
    Mse,
    DistMse,
    FlooredDistMse,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TanhMode {
    Libm,
    Pade,
}

#[derive(Clone, Debug)]
struct CliConfig {
    mode: OptimizerMode,
    hidden: usize,
    epochs: usize,
    lr_schedule: LrSchedule,
    loss_mode: LossMode,
    tanh_mode: TanhMode,
    export_weights: Option<String>,
}

struct MissedTarget {
    raw_x: i32,
    raw_y: i32,
    r: f64,
    true_deg: f64,
    pred_deg: f64,
    abs_err_deg: f64,
    lateral_miss: f64,
}

struct EvalMetrics {
    mae: f64,
    p99_err: f64,
    max_err: f64,
    hit_rate: f64,
    misses: usize,
    total: usize,
    missed_targets: Vec<MissedTarget>,
}

struct Mlp {
    w1: Matrix,
    b1: Matrix,
    w2: Matrix,
    b2: Matrix,
    w3: Matrix,
    b3: Matrix,
}

#[cfg(test)]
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
    fn new(rng: &mut StdRng, hidden: usize) -> Self {
        Self {
            w1: xavier_uniform(hidden, 2, rng),
            b1: Matrix::zeros(hidden, 1),
            w2: xavier_uniform(hidden, hidden, rng),
            b2: Matrix::zeros(hidden, 1),
            w3: xavier_uniform(1, hidden, rng),
            b3: Matrix::zeros(1, 1),
        }
    }

    fn param_count(&self) -> usize {
        self.w1.data.len()
            + self.b1.data.len()
            + self.w2.data.len()
            + self.b2.data.len()
            + self.w3.data.len()
            + self.b3.data.len()
    }

    #[cfg(test)]
    fn forward(&self, x: &Matrix) -> (Matrix, Matrix, Matrix) {
        self.forward_with(x, TanhMode::Libm)
    }

    fn forward_with(&self, x: &Matrix, tanh_mode: TanhMode) -> (Matrix, Matrix, Matrix) {
        let tanh_fn: fn(f64) -> f64 = match tanh_mode {
            TanhMode::Libm => f64::tanh,
            TanhMode::Pade => fast_tanh_pade,
        };
        let z1 = self.w1.matmul(x).add_col_broadcast(&self.b1);
        let a1 = z1.map(tanh_fn);

        let z2 = self.w2.matmul(&a1).add_col_broadcast(&self.b2);
        let a2 = z2.map(tanh_fn);

        let y_hat = self.w3.matmul(&a2).add_col_broadcast(&self.b3);
        (a1, a2, y_hat)
    }

    #[cfg(test)]
    fn half_mse(y_hat: &Matrix, y: &Matrix, weights: &Matrix) -> f64 {
        let diff = y_hat.sub(y);
        let sq_sum: f64 = diff.data.iter().zip(weights.data.iter()).map(|(&d, &w)| w * d * d).sum();

        sq_sum / (2.0 * y.cols as f64)
    }

    #[cfg(test)]
    fn backward(
        &self,
        x: &Matrix,
        y: &Matrix,
        a1: &Matrix,
        a2: &Matrix,
        y_hat: &Matrix,
        weights: &Matrix,
    ) -> Gradients {
        let n = y.cols as f64;

        let dz3 = y_hat.sub(y).hadamard(weights);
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

        Gradients { dw1, db1, dw2, db2, dw3, db3 }
    }

    fn sgd_step_slices(
        &mut self,
        dw1: &Matrix,
        db1: &Matrix,
        dw2: &Matrix,
        db2: &Matrix,
        dw3: &Matrix,
        db3: &Matrix,
        lr: f64,
    ) {
        for (p, g) in [
            (&mut self.w1, dw1),
            (&mut self.b1, db1),
            (&mut self.w2, dw2),
            (&mut self.b2, db2),
            (&mut self.w3, dw3),
            (&mut self.b3, db3),
        ] {
            for (w, dw) in p.data.iter_mut().zip(g.data.iter()) {
                *w -= lr * dw;
            }
        }
    }
}

struct TrainWorkspace {
    x: Matrix,
    y: Matrix,
    weights: Matrix,
    a1: Matrix,
    a2: Matrix,
    y_hat: Matrix,
    dz3: Matrix,
    dw3: Matrix,
    db3: Matrix,
    dz2: Matrix,
    dw2: Matrix,
    db2: Matrix,
    dz1: Matrix,
    dw1: Matrix,
    db1: Matrix,
    a2_t: Matrix,
    a1_t: Matrix,
    x_t: Matrix,
    w3_t: Matrix,
    w2_t: Matrix,
}

#[inline(always)]
fn fast_tanh_pade(x: f64) -> f64 {
    let x = x.clamp(-4.97, 4.97);
    let x2 = x * x;
    let num = x * (135135.0 + x2 * (17325.0 + x2 * (378.0 + x2)));
    let den = 135135.0 + x2 * (62370.0 + x2 * (3150.0 + x2 * 28.0));
    (num / den).clamp(-1.0, 1.0)
}

#[inline(always)]
fn add_bias_tanh_loop(mat: &mut Matrix, bias: &Matrix, tanh_fn: impl Fn(f64) -> f64) {
    let cols = mat.cols;
    for (r, row) in mat.data.chunks_exact_mut(cols).enumerate() {
        let b = bias.data[r];
        for v in row.iter_mut() {
            *v = tanh_fn(*v + b);
        }
    }
}

fn add_bias_tanh(mat: &mut Matrix, bias: &Matrix, tanh_mode: TanhMode) {
    match tanh_mode {
        TanhMode::Libm => add_bias_tanh_loop(mat, bias, f64::tanh),
        TanhMode::Pade => add_bias_tanh_loop(mat, bias, fast_tanh_pade),
    }
}

fn add_bias(mat: &mut Matrix, bias: &Matrix) {
    let cols = mat.cols;
    for (r, row) in mat.data.chunks_exact_mut(cols).enumerate() {
        let b = bias.data[r];
        for v in row.iter_mut() {
            *v += b;
        }
    }
}

fn output_error_and_loss(y_hat: &Matrix, y: &Matrix, weights: &Matrix, dz3: &mut Matrix) -> f64 {
    let mut sq_sum = 0.0;
    for (((&yh, &yt), &w), dz) in
        y_hat.data.iter().zip(y.data.iter()).zip(weights.data.iter()).zip(dz3.data.iter_mut())
    {
        let d = yh - yt;
        *dz = w * d;
        sq_sum += w * d * d;
    }
    sq_sum / (2.0 * y.cols as f64)
}

fn scale_in_place(mat: &mut Matrix, scale: f64) {
    for v in mat.data.iter_mut() {
        *v *= scale;
    }
}

fn sum_cols_scaled_into(src: &Matrix, out: &mut Matrix, scale: f64) {
    let cols = src.cols;
    for (r, row) in src.data.chunks_exact(cols).enumerate() {
        let sum: f64 = row.iter().sum();
        out.data[r] = sum * scale;
    }
}

fn hadamard_tanh_deriv_in_place(dz: &mut Matrix, a: &Matrix) {
    for (z, &act) in dz.data.iter_mut().zip(a.data.iter()) {
        *z *= 1.0 - act * act;
    }
}

#[derive(Default)]
struct TrainProfile {
    matmul: Duration,
    tanh: Duration,
}

impl TrainWorkspace {
    fn new(hidden: usize, batch_size: usize) -> Self {
        Self {
            x: Matrix::zeros(2, batch_size),
            y: Matrix::zeros(1, batch_size),
            weights: Matrix::zeros(1, batch_size),
            a1: Matrix::zeros(hidden, batch_size),
            a2: Matrix::zeros(hidden, batch_size),
            y_hat: Matrix::zeros(1, batch_size),
            dz3: Matrix::zeros(1, batch_size),
            dw3: Matrix::zeros(1, hidden),
            db3: Matrix::zeros(1, 1),
            dz2: Matrix::zeros(hidden, batch_size),
            dw2: Matrix::zeros(hidden, hidden),
            db2: Matrix::zeros(hidden, 1),
            dz1: Matrix::zeros(hidden, batch_size),
            dw1: Matrix::zeros(hidden, 2),
            db1: Matrix::zeros(hidden, 1),
            a2_t: Matrix::zeros(batch_size, hidden),
            a1_t: Matrix::zeros(batch_size, hidden),
            x_t: Matrix::zeros(batch_size, 2),
            w3_t: Matrix::zeros(hidden, 1),
            w2_t: Matrix::zeros(hidden, hidden),
        }
    }

    fn fill_batch(&mut self, batch: &[Sample], loss_mode: LossMode) {
        let cols = batch.len();
        debug_assert_eq!(cols, self.x.cols);
        for (col, s) in batch.iter().enumerate() {
            self.x.data[col] = s.x1;
            self.x.data[cols + col] = s.x2;
            self.y.data[col] = s.y_true;
            self.weights.data[col] = match loss_mode {
                LossMode::Mse => 1.0,
                LossMode::DistMse => {
                    let r = ((s.raw_x - 0x5A) as f64).hypot(s.raw_y as f64);
                    (r / 100.0).powi(2)
                }
                LossMode::FlooredDistMse => {
                    let r = ((s.raw_x - 0x5A) as f64).hypot(s.raw_y as f64);
                    1.0 + (r / 100.0).powi(2)
                }
            };
        }
    }

    fn train_batch(
        &mut self,
        mlp: &Mlp,
        batch: &[Sample],
        loss_mode: LossMode,
        tanh_mode: TanhMode,
        prof: &mut TrainProfile,
    ) -> f64 {
        self.fill_batch(batch, loss_mode);

        let t = Instant::now();
        mlp.w1.matmul_into(&self.x, &mut self.a1);
        prof.matmul += t.elapsed();
        let t = Instant::now();
        add_bias_tanh(&mut self.a1, &mlp.b1, tanh_mode);
        prof.tanh += t.elapsed();

        let t = Instant::now();
        mlp.w2.matmul_into(&self.a1, &mut self.a2);
        prof.matmul += t.elapsed();
        let t = Instant::now();
        add_bias_tanh(&mut self.a2, &mlp.b2, tanh_mode);
        prof.tanh += t.elapsed();

        let t = Instant::now();
        mlp.w3.matmul_into(&self.a2, &mut self.y_hat);
        prof.matmul += t.elapsed();
        add_bias(&mut self.y_hat, &mlp.b3);

        let loss = output_error_and_loss(&self.y_hat, &self.y, &self.weights, &mut self.dz3);
        let inv_n = 1.0 / (batch.len() as f64);

        self.a2.transpose_into(&mut self.a2_t);
        let t = Instant::now();
        self.dz3.matmul_into(&self.a2_t, &mut self.dw3);
        prof.matmul += t.elapsed();
        scale_in_place(&mut self.dw3, inv_n);
        sum_cols_scaled_into(&self.dz3, &mut self.db3, inv_n);

        mlp.w3.transpose_into(&mut self.w3_t);
        let t = Instant::now();
        self.w3_t.matmul_into(&self.dz3, &mut self.dz2);
        prof.matmul += t.elapsed();
        hadamard_tanh_deriv_in_place(&mut self.dz2, &self.a2);
        self.a1.transpose_into(&mut self.a1_t);
        let t = Instant::now();
        self.dz2.matmul_into(&self.a1_t, &mut self.dw2);
        prof.matmul += t.elapsed();
        scale_in_place(&mut self.dw2, inv_n);
        sum_cols_scaled_into(&self.dz2, &mut self.db2, inv_n);

        mlp.w2.transpose_into(&mut self.w2_t);
        let t = Instant::now();
        self.w2_t.matmul_into(&self.dz2, &mut self.dz1);
        prof.matmul += t.elapsed();
        hadamard_tanh_deriv_in_place(&mut self.dz1, &self.a1);
        self.x.transpose_into(&mut self.x_t);
        let t = Instant::now();
        self.dz1.matmul_into(&self.x_t, &mut self.dw1);
        prof.matmul += t.elapsed();
        scale_in_place(&mut self.dw1, inv_n);
        sum_cols_scaled_into(&self.dz1, &mut self.db1, inv_n);

        loss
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

    fn step_ws(&mut self, mlp: &mut Mlp, ws: &TrainWorkspace, lr: f64) {
        self.t += 1;
        let beta1_corr = 1.0 - self.beta1.powi(self.t as i32);
        let beta2_corr = 1.0 - self.beta2.powi(self.t as i32);
        let one_minus_beta1 = 1.0 - self.beta1;
        let one_minus_beta2 = 1.0 - self.beta2;

        for (p, g, m, v) in [
            (&mut mlp.w1, &ws.dw1, &mut self.m_w1, &mut self.v_w1),
            (&mut mlp.b1, &ws.db1, &mut self.m_b1, &mut self.v_b1),
            (&mut mlp.w2, &ws.dw2, &mut self.m_w2, &mut self.v_w2),
            (&mut mlp.b2, &ws.db2, &mut self.m_b2, &mut self.v_b2),
            (&mut mlp.w3, &ws.dw3, &mut self.m_w3, &mut self.v_w3),
            (&mut mlp.b3, &ws.db3, &mut self.m_b3, &mut self.v_b3),
        ] {
            for (((w, dw), m_val), v_val) in
                p.data.iter_mut().zip(g.data.iter()).zip(m.data.iter_mut()).zip(v.data.iter_mut())
            {
                *m_val = self.beta1 * *m_val + one_minus_beta1 * dw;
                *v_val = self.beta2 * *v_val + one_minus_beta2 * dw * dw;
                let m_hat = *m_val / beta1_corr;
                let v_hat = *v_val / beta2_corr;
                *w -= lr * m_hat / (v_hat.sqrt() + self.eps);
            }
        }
    }
}

fn make_sample(raw_x: i32, raw_y: i32) -> Sample {
    let true_deg = (raw_y as f64).atan2((raw_x - 0x5A) as f64).to_degrees();
    let x1 = (raw_x as f64 - 90.0) / 90.0;
    let x2 = (raw_y as f64 / 90.0) - 1.0;
    let y_true = (true_deg - 90.0) / 90.0;
    Sample { raw_x, raw_y, true_deg, x1, x2, y_true }
}

fn generate_dataset(rng: &mut StdRng) -> (Vec<Sample>, Vec<Sample>) {
    let mut samples = Vec::with_capacity(0x1900);
    for _ in 0..0x1900 {
        let raw_x = rng.random_range(0..=0xB4);
        let raw_y = rng.random_range(1..=0xB4);
        samples.push(make_sample(raw_x, raw_y));
    }

    let test_data = samples.split_off(0x12C0);
    (samples, test_data)
}

fn generate_full_grid() -> Vec<Sample> {
    let mut grid = Vec::with_capacity(181 * 180);
    for raw_x in 0..=0xB4 {
        for raw_y in 1..=0xB4 {
            grid.push(make_sample(raw_x, raw_y));
        }
    }
    grid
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

fn evaluate(mlp: &Mlp, data: &[Sample], collect_misses: bool, tanh_mode: TanhMode) -> EvalMetrics {
    let (x, _) = pack_batch(data);
    let (_, _, y_hat) = mlp.forward_with(&x, tanh_mode);

    let total = data.len();
    let mut hits = 0usize;
    let mut total_abs_err = 0.0;
    let mut abs_errs = Vec::with_capacity(total);
    let mut missed_targets = Vec::new();

    for (i, s) in data.iter().enumerate() {
        let pred_deg = y_hat.get(0, i).clamp(-1.0, 1.0) * 90.0 + 90.0;
        let abs_err_deg = (pred_deg - s.true_deg).abs();
        total_abs_err += abs_err_deg;
        abs_errs.push(abs_err_deg);

        if raycast_hit(pred_deg, s.raw_x, s.raw_y) {
            hits += 1;
        } else if collect_misses {
            let dx = (s.raw_x - 0x5A) as f64;
            let dy = s.raw_y as f64;
            let r = (dx * dx + dy * dy).sqrt();
            let lateral_miss = r * abs_err_deg.to_radians();
            missed_targets.push(MissedTarget {
                raw_x: s.raw_x,
                raw_y: s.raw_y,
                r,
                true_deg: s.true_deg,
                pred_deg,
                abs_err_deg,
                lateral_miss,
            });
        }
    }

    abs_errs.sort_by(|a, b| a.total_cmp(b));
    let p99_idx = ((total as f64 * 0.99).ceil() as usize).saturating_sub(1).min(total - 1);
    let p99_err = abs_errs[p99_idx];
    let max_err = *abs_errs.last().unwrap_or(&0.0);

    if collect_misses {
        missed_targets.sort_by(|a, b| b.lateral_miss.total_cmp(&a.lateral_miss));
    }

    let misses = total - hits;
    let mae = total_abs_err / total as f64;
    let hit_rate = (hits as f64 / total as f64) * 100.0;

    EvalMetrics { mae, p99_err, max_err, hit_rate, misses, total, missed_targets }
}

fn parse_args() -> CliConfig {
    let mut mode = OptimizerMode::Adam;
    let mut hidden: usize = 0x10;
    let mut epochs: usize = 0x01F4;
    let mut lr_schedule = LrSchedule::Step;
    let mut loss_mode = LossMode::Mse;
    let mut tanh_mode = TanhMode::Libm;
    let mut export_weights: Option<String> = None;
    let mut args = std::env::args().skip(1);

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--adam" => mode = OptimizerMode::Adam,
            "--sgd" => mode = OptimizerMode::Sgd,
            "--hidden" => {
                let Some(val) = args.next() else {
                    eprintln!("Missing value for --hidden <usize>.");
                    std::process::exit(1);
                };
                hidden = match val.parse::<usize>() {
                    Ok(h) if h > 0 => h,
                    _ => {
                        eprintln!("Invalid --hidden value '{}': expected positive integer.", val);
                        std::process::exit(1);
                    }
                };
            }
            "--epochs" => {
                let Some(val) = args.next() else {
                    eprintln!("Missing value for --epochs <usize>.");
                    std::process::exit(1);
                };
                epochs = match val.parse::<usize>() {
                    Ok(e) if e > 0 => e,
                    _ => {
                        eprintln!("Invalid --epochs value '{}': expected positive integer.", val);
                        std::process::exit(1);
                    }
                };
            }
            "--lr-schedule" => {
                let Some(val) = args.next() else {
                    eprintln!("Missing value for --lr-schedule <step|cosine>.");
                    std::process::exit(1);
                };
                lr_schedule = match val.as_str() {
                    "step" => LrSchedule::Step,
                    "cosine" => LrSchedule::Cosine,
                    _ => {
                        eprintln!(
                            "Invalid --lr-schedule value '{}': expected 'step' or 'cosine'.",
                            val
                        );
                        std::process::exit(1);
                    }
                };
            }
            "--loss" => {
                let Some(val) = args.next() else {
                    eprintln!("Missing value for --loss <mse|dist-mse|floored-dist-mse>.");
                    std::process::exit(1);
                };
                loss_mode = match val.as_str() {
                    "mse" => LossMode::Mse,
                    "dist-mse" => LossMode::DistMse,
                    "floored-dist-mse" => LossMode::FlooredDistMse,
                    _ => {
                        eprintln!(
                            "Invalid --loss value '{}': expected 'mse', 'dist-mse', or 'floored-dist-mse'.",
                            val
                        );
                        std::process::exit(1);
                    }
                };
            }
            "--tanh" => {
                let Some(val) = args.next() else {
                    eprintln!("Missing value for --tanh <libm|pade>.");
                    std::process::exit(1);
                };
                tanh_mode = match val.as_str() {
                    "libm" => TanhMode::Libm,
                    "pade" => TanhMode::Pade,
                    _ => {
                        eprintln!("Invalid --tanh value '{}': expected 'libm' or 'pade'.", val);
                        std::process::exit(1);
                    }
                };
            }
            "--export-weights" => {
                let Some(val) = args.next() else {
                    eprintln!("Missing value for --export-weights <path>.");
                    std::process::exit(1);
                };
                export_weights = Some(val);
            }
            other => {
                eprintln!(
                    "Unknown argument: {}. Use --adam, --sgd, --hidden <usize>, --epochs <usize>, --lr-schedule <step|cosine>, --loss <mse|dist-mse|floored-dist-mse>, --tanh <libm|pade>, or --export-weights <path>.",
                    other
                );
                std::process::exit(1);
            }
        }
    }

    CliConfig { mode, hidden, epochs, lr_schedule, loss_mode, tanh_mode, export_weights }
}

fn format_milestone(epoch: Option<usize>) -> String {
    match epoch {
        Some(e) => format!("Epoch {}", e),
        None => "N/A".to_string(),
    }
}

fn print_missed_table(targets: &[MissedTarget], limit: usize) {
    println!(
        "{:>8} | {:>7} | {:>8} | {:>8} | {:>11} | {:>12}",
        "(X, Y)", "r", "true_deg", "pred_deg", "abs_err_deg", "lateral_miss"
    );
    for m in targets.iter().take(limit) {
        println!(
            "({:>3},{:>3}) | {:>7.2} | {:>8.4} | {:>8.4} | {:>11.4} | {:>12.4}",
            m.raw_x, m.raw_y, m.r, m.true_deg, m.pred_deg, m.abs_err_deg, m.lateral_miss
        );
    }
}

fn print_scoreboard(
    cfg: &CliConfig,
    param_count: usize,
    train_metrics: &EvalMetrics,
    test_metrics: &EvalMetrics,
    grid_metrics: &EvalMetrics,
    milestone_95: Option<usize>,
    milestone_99: Option<usize>,
) {
    let opt_name = match (cfg.mode, cfg.lr_schedule) {
        (OptimizerMode::Adam, LrSchedule::Step) => "Adam + Step LR",
        (OptimizerMode::Adam, LrSchedule::Cosine) => "Adam + Cosine LR",
        (OptimizerMode::Sgd, LrSchedule::Step) => "Vanilla SGD (lr=0.05)",
        (OptimizerMode::Sgd, LrSchedule::Cosine) => "SGD + Cosine LR",
    };

    let loss_name = match cfg.loss_mode {
        LossMode::Mse => "MSE",
        LossMode::DistMse => "Dist-MSE",
        LossMode::FlooredDistMse => "Floored-Dist-MSE",
    };

    println!(
        "\n=== Unified Scoreboard ({} | {} | {} ep | 2->{}->{}->1 | {} params) ===",
        opt_name, loss_name, cfg.epochs, cfg.hidden, cfg.hidden, param_count
    );
    println!("Train MAE (deg):            {:.4}", train_metrics.mae);
    println!("Test MAE (deg):             {:.4}", test_metrics.mae);
    println!("Test P99 Error (deg):       {:.4}", test_metrics.p99_err);
    println!("Test Max Error (deg):       {:.4}", test_metrics.max_err);
    println!(
        "Test 1x1 Box Hit Rate:      {:.2}% (misses: {}/{})",
        test_metrics.hit_rate, test_metrics.misses, test_metrics.total
    );
    println!(
        "Full-Grid 1x1 Box Hit Rate: {:.2}% (misses: {}/{})",
        grid_metrics.hit_rate, grid_metrics.misses, grid_metrics.total
    );
    println!("Full-Grid MAE (deg):        {:.4}", grid_metrics.mae);
    println!("Full-Grid Max Error (deg):  {:.4}", grid_metrics.max_err);
    println!("Milestone Test >= 95%:      {}", format_milestone(milestone_95));
    println!("Milestone Test >= 99%:      {}", format_milestone(milestone_99));

    println!(
        "\n=== Error Forensics (Missed Test Targets: {}, showing top 15 by lateral miss) ===",
        test_metrics.misses
    );
    if test_metrics.missed_targets.is_empty() {
        println!("None (100% test hit rate).");
    } else {
        print_missed_table(&test_metrics.missed_targets, 0x0F);
    }

    if !grid_metrics.missed_targets.is_empty() {
        println!(
            "\n=== Full-Grid Error Forensics (Missed Grid Targets: {}, showing top 10 by lateral miss) ===",
            grid_metrics.misses
        );
        print_missed_table(&grid_metrics.missed_targets, 0x0A);
    }
}

fn main() {
    let total_start = Instant::now();
    let cfg = parse_args();

    let mut rng = StdRng::seed_from_u64(0x2A);
    let (mut train_data, test_data) = generate_dataset(&mut rng);

    let mut mlp = Mlp::new(&mut rng, cfg.hidden);
    let mut adam = Adam::new(&mlp, 0.9, 0.999, 1e-8);

    let mut lr = match cfg.mode {
        OptimizerMode::Adam => 0.01,
        OptimizerMode::Sgd => 0.05,
    };
    let epochs = cfg.epochs;
    let lr_max = 0.01;
    let lr_min = 1e-5;
    let batch_size = 0x20;
    let mut ws = TrainWorkspace::new(cfg.hidden, batch_size);

    let mut milestone_95: Option<usize> = None;
    let mut milestone_99: Option<usize> = None;

    let mut train_loop_time = Duration::ZERO;
    let mut milestone_eval_time = Duration::ZERO;
    let mut train_prof = TrainProfile::default();
    let mut opt_time = Duration::ZERO;

    for epoch in 1..=epochs {
        let epoch_train_start = Instant::now();
        if cfg.lr_schedule == LrSchedule::Cosine {
            let denom = (epochs - 1).max(1) as f64;
            lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + (PI * (epoch - 1) as f64 / denom).cos());
        }

        train_data.shuffle(&mut rng);

        let mut epoch_loss = 0.0;
        let mut batch_count = 0;

        for batch in train_data.chunks_exact(batch_size) {
            epoch_loss +=
                ws.train_batch(&mlp, batch, cfg.loss_mode, cfg.tanh_mode, &mut train_prof);

            let opt_start = Instant::now();
            match cfg.mode {
                OptimizerMode::Adam => adam.step_ws(&mut mlp, &ws, lr),
                OptimizerMode::Sgd => {
                    mlp.sgd_step_slices(&ws.dw1, &ws.db1, &ws.dw2, &ws.db2, &ws.dw3, &ws.db3, lr)
                }
            }
            opt_time += opt_start.elapsed();
            batch_count += 1;
        }
        train_loop_time += epoch_train_start.elapsed();

        if epoch % 0x0A == 0 && (milestone_95.is_none() || milestone_99.is_none()) {
            let eval_start = Instant::now();
            let eval = evaluate(&mlp, &test_data, false, cfg.tanh_mode);
            if milestone_95.is_none() && eval.hit_rate >= 95.0 {
                milestone_95 = Some(epoch);
            }
            if milestone_99.is_none() && eval.hit_rate >= 99.0 {
                milestone_99 = Some(epoch);
            }
            milestone_eval_time += eval_start.elapsed();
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

        if cfg.lr_schedule == LrSchedule::Step
            && cfg.mode == OptimizerMode::Adam
            && epoch % 0x64 == 0
            && epoch < epochs
        {
            lr *= 0.5;
        }
    }

    let final_eval_start = Instant::now();
    let full_grid = generate_full_grid();
    let train_metrics = evaluate(&mlp, &train_data, false, cfg.tanh_mode);
    let test_metrics = evaluate(&mlp, &test_data, true, cfg.tanh_mode);
    let grid_metrics = evaluate(&mlp, &full_grid, true, cfg.tanh_mode);
    let final_eval_time = final_eval_start.elapsed();

    print_scoreboard(
        &cfg,
        mlp.param_count(),
        &train_metrics,
        &test_metrics,
        &grid_metrics,
        milestone_95,
        milestone_99,
    );

    let total_wall_time = total_start.elapsed();
    let other_time = train_loop_time.saturating_sub(train_prof.matmul + train_prof.tanh + opt_time);
    println!("\n=== Phase Timing Breakdown ===");
    println!("Train loop time:     {:.4}s", train_loop_time.as_secs_f64());
    println!("  Matmul:            {:.4}s", train_prof.matmul.as_secs_f64());
    println!("  Tanh:              {:.4}s", train_prof.tanh.as_secs_f64());
    println!("  Optimizer update:  {:.4}s", opt_time.as_secs_f64());
    println!("  Other:             {:.4}s", other_time.as_secs_f64());
    println!("Milestone eval time: {:.4}s", milestone_eval_time.as_secs_f64());
    println!("Final eval time:     {:.4}s", final_eval_time.as_secs_f64());
    println!("Total wall time:     {:.4}s", total_wall_time.as_secs_f64());

    if let Some(ref path) = cfg.export_weights {
        if let Err(err) = export_weights(path, &mlp, cfg.hidden, cfg.tanh_mode) {
            eprintln!("Failed to export weights to '{}': {}", path, err);
            std::process::exit(1);
        }
        println!("Exported weights to: {}", path);
    }
}

fn write_f64_array<W: std::io::Write>(
    w: &mut W,
    name: &str,
    values: &[f64],
) -> std::io::Result<()> {
    writeln!(w, "pub const {}: [f64; {}] = [", name, values.len())?;
    for chunk in values.chunks(4) {
        write!(w, "   ")?;
        for &v in chunk {
            write!(w, " {:?},", v)?;
        }
        writeln!(w)?;
    }
    writeln!(w, "];")
}

fn export_weights(
    path: &str,
    mlp: &Mlp,
    hidden: usize,
    tanh_mode: TanhMode,
) -> std::io::Result<()> {
    use std::io::BufWriter;
    use std::io::Write;

    let file = std::fs::File::create(path)?;
    let mut w = BufWriter::new(file);
    let use_pade = tanh_mode == TanhMode::Pade;

    writeln!(w, "pub const HIDDEN: usize = {};", hidden)?;
    writeln!(w, "pub const USE_PADE: bool = {};", use_pade)?;
    write_f64_array(&mut w, "W1", &mlp.w1.data)?;
    write_f64_array(&mut w, "B1", &mlp.b1.data)?;
    write_f64_array(&mut w, "W2", &mlp.w2.data)?;
    write_f64_array(&mut w, "B2", &mlp.b2.data)?;
    write_f64_array(&mut w, "W3", &mlp.w3.data)?;
    writeln!(w, "pub const B3: f64 = {:?};", mlp.b3.data[0])?;
    w.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_param_grad(
        mlp: &mut Mlp,
        x: &Matrix,
        y: &Matrix,
        weights: &Matrix,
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
            let loss_plus = Mlp::half_mse(&yp, y, weights);

            selector(mlp).data[idx] = orig - eps;
            let (_, _, ym) = mlp.forward(x);
            let loss_minus = Mlp::half_mse(&ym, y, weights);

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
        let mut mlp = Mlp::new(&mut rng, 0x10);
        // Non-zero initial biases to also test bias sensitivity cleanly.
        mlp.b1 = Matrix::from_vec(0x10, 1, (0..0x10).map(|i| (i as f64 - 7.5) * 0.05).collect());
        mlp.b2 = Matrix::from_vec(0x10, 1, (0..0x10).map(|i| (7.5 - i as f64) * 0.04).collect());
        mlp.b3 = Matrix::from_vec(1, 1, vec![0.12]);

        let x = Matrix::from_vec(2, 4, vec![-0.5, 0.2, 0.8, -0.1, 0.3, -0.7, 0.4, 0.9]);
        let y = Matrix::from_vec(1, 4, vec![0.4, -0.2, 0.1, 0.75]);
        let weights = Matrix::from_vec(1, 4, vec![0.5, 1.2, 2.0, 0.8]);

        let (a1, a2, y_hat) = mlp.forward(&x);
        let grads = mlp.backward(&x, &y, &a1, &a2, &y_hat, &weights);

        check_param_grad(&mut mlp, &x, &y, &weights, &grads.dw1, |m| &mut m.w1, "W1");
        check_param_grad(&mut mlp, &x, &y, &weights, &grads.db1, |m| &mut m.b1, "b1");
        check_param_grad(&mut mlp, &x, &y, &weights, &grads.dw2, |m| &mut m.w2, "W2");
        check_param_grad(&mut mlp, &x, &y, &weights, &grads.db2, |m| &mut m.b2, "b2");
        check_param_grad(&mut mlp, &x, &y, &weights, &grads.dw3, |m| &mut m.w3, "W3");
        check_param_grad(&mut mlp, &x, &y, &weights, &grads.db3, |m| &mut m.b3, "b3");
    }
}
