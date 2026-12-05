use matrix::Matrix;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{RngExt, SeedableRng};
use std::f64::consts::PI;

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

#[derive(Clone, Copy, Debug)]
struct CliConfig {
    mode: OptimizerMode,
    hidden: usize,
    epochs: usize,
    lr_schedule: LrSchedule,
    loss_mode: LossMode,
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

    fn forward(&self, x: &Matrix) -> (Matrix, Matrix, Matrix) {
        let z1 = self.w1.matmul(x).add_col_broadcast(&self.b1);
        let a1 = z1.map(f64::tanh);

        let z2 = self.w2.matmul(&a1).add_col_broadcast(&self.b2);
        let a2 = z2.map(f64::tanh);

        let y_hat = self.w3.matmul(&a2).add_col_broadcast(&self.b3);
        (a1, a2, y_hat)
    }

    fn half_mse(y_hat: &Matrix, y: &Matrix, weights: &Matrix) -> f64 {
        let diff = y_hat.sub(y);
        let sq_sum: f64 =
            diff.data.iter().zip(weights.data.iter()).map(|(&d, &w)| w * d * d).sum();

        sq_sum / (2.0 * y.cols as f64)
    }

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

    fn sgd_step(&mut self, grads: &Gradients, lr: f64) {
        for (p, g) in [
            (&mut self.w1, &grads.dw1),
            (&mut self.b1, &grads.db1),
            (&mut self.w2, &grads.dw2),
            (&mut self.b2, &grads.db2),
            (&mut self.w3, &grads.dw3),
            (&mut self.b3, &grads.db3),
        ] {
            for (w, dw) in p.data.iter_mut().zip(g.data.iter()) {
                *w -= lr * dw;
            }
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
            for (((w, dw), m_val), v_val) in
                p.data.iter_mut().zip(g.data.iter()).zip(m.data.iter_mut()).zip(v.data.iter_mut())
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

fn batch_weights(batch: &[Sample], loss_mode: LossMode) -> Matrix {
    let n = batch.len();
    let mut w = Matrix::zeros(1, n);
    for (col, s) in batch.iter().enumerate() {
        let weight = match loss_mode {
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
        w.set(0, col, weight);
    }
    w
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

fn evaluate(mlp: &Mlp, data: &[Sample], collect_misses: bool) -> EvalMetrics {
    let (x, _) = pack_batch(data);
    let (_, _, y_hat) = mlp.forward(&x);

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
            other => {
                eprintln!(
                    "Unknown argument: {}. Use --adam, --sgd, --hidden <usize>, --epochs <usize>, --lr-schedule <step|cosine>, or --loss <mse|dist-mse|floored-dist-mse>.",
                    other
                );
                std::process::exit(1);
            }
        }
    }

    CliConfig { mode, hidden, epochs, lr_schedule, loss_mode }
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
    cfg: CliConfig,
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

    let mut milestone_95: Option<usize> = None;
    let mut milestone_99: Option<usize> = None;

    for epoch in 1..=epochs {
        if cfg.lr_schedule == LrSchedule::Cosine {
            let denom = (epochs - 1).max(1) as f64;
            lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + (PI * (epoch - 1) as f64 / denom).cos());
        }

        train_data.shuffle(&mut rng);

        let mut epoch_loss = 0.0;
        let mut batch_count = 0;

        for batch in train_data.chunks_exact(batch_size) {
            let (x, y) = pack_batch(batch);
            let weights = batch_weights(batch, cfg.loss_mode);
            let (a1, a2, y_hat) = mlp.forward(&x);

            epoch_loss += Mlp::half_mse(&y_hat, &y, &weights);
            let grads = mlp.backward(&x, &y, &a1, &a2, &y_hat, &weights);

            match cfg.mode {
                OptimizerMode::Adam => adam.step(&mut mlp, &grads, lr),
                OptimizerMode::Sgd => mlp.sgd_step(&grads, lr),
            }
            batch_count += 1;
        }

        if epoch % 0x0A == 0 && (milestone_95.is_none() || milestone_99.is_none()) {
            let eval = evaluate(&mlp, &test_data, false);
            if milestone_95.is_none() && eval.hit_rate >= 95.0 {
                milestone_95 = Some(epoch);
            }
            if milestone_99.is_none() && eval.hit_rate >= 99.0 {
                milestone_99 = Some(epoch);
            }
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

    let full_grid = generate_full_grid();
    let train_metrics = evaluate(&mlp, &train_data, false);
    let test_metrics = evaluate(&mlp, &test_data, true);
    let grid_metrics = evaluate(&mlp, &full_grid, true);

    print_scoreboard(
        cfg,
        mlp.param_count(),
        &train_metrics,
        &test_metrics,
        &grid_metrics,
        milestone_95,
        milestone_99,
    );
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
