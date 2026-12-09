use wasm_bindgen::prelude::*;

mod weights_adam_16;
mod weights_final_32;
mod weights_sgd_16;

const MAX_HIDDEN: usize = 32;

struct ModelWeights {
    hidden: usize,
    use_pade: bool,
    w1: &'static [f64],
    b1: &'static [f64],
    w2: &'static [f64],
    b2: &'static [f64],
    w3: &'static [f64],
    b3: f64,
}

macro_rules! model_from_mod {
    ($m:ident) => {
        ModelWeights {
            hidden: $m::HIDDEN,
            use_pade: $m::USE_PADE,
            w1: &$m::W1,
            b1: &$m::B1,
            w2: &$m::W2,
            b2: &$m::B2,
            w3: &$m::W3,
            b3: $m::B3,
        }
    };
}

fn get_model(model_id: u8) -> ModelWeights {
    match model_id {
        0 => model_from_mod!(weights_sgd_16),
        1 => model_from_mod!(weights_adam_16),
        2 => model_from_mod!(weights_final_32),
        _ => panic!("Invalid model_id {model_id}: expected 0, 1, or 2"),
    }
}

#[inline(always)]
fn fast_tanh_pade(x: f64) -> f64 {
    let x = x.clamp(-4.97, 4.97);
    let x2 = x * x;
    let num = x * (135135.0 + x2 * (17325.0 + x2 * (378.0 + x2)));
    let den = 135135.0 + x2 * (62370.0 + x2 * (3150.0 + x2 * 28.0));
    (num / den).clamp(-1.0, 1.0)
}

fn forward(m: &ModelWeights, x1: f64, x2: f64) -> f64 {
    let h = m.hidden;
    assert!(h <= MAX_HIDDEN);

    let tanh_fn: fn(f64) -> f64 = if m.use_pade { fast_tanh_pade } else { f64::tanh };

    let mut a1 = [0.0_f64; MAX_HIDDEN];
    let mut a2 = [0.0_f64; MAX_HIDDEN];

    for i in 0..h {
        let z = m.w1[i * 2] * x1 + m.w1[i * 2 + 1] * x2 + m.b1[i];
        a1[i] = tanh_fn(z);
    }

    for i in 0..h {
        let row = i * h;
        let mut z = m.b2[i];
        for j in 0..h {
            z += m.w2[row + j] * a1[j];
        }
        a2[i] = tanh_fn(z);
    }

    let mut y_hat = m.b3;
    for j in 0..h {
        y_hat += m.w3[j] * a2[j];
    }
    y_hat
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

#[wasm_bindgen]
pub fn predict_angle(model_id: u8, x: i32, y: i32) -> f64 {
    let model = get_model(model_id);
    let x1 = (x as f64 - 90.0) / 90.0;
    let x2 = (y as f64) / 90.0 - 1.0;
    let y_hat = forward(&model, x1, x2);
    y_hat.clamp(-1.0, 1.0) * 90.0 + 90.0
}

#[wasm_bindgen]
pub fn true_angle(x: i32, y: i32) -> f64 {
    (y as f64).atan2((x - 90) as f64).to_degrees()
}

#[wasm_bindgen]
pub fn simulate_hit(model_id: u8, x: i32, y: i32) -> bool {
    let pred_deg = predict_angle(model_id, x, y);
    raycast_hit(pred_deg, x, y)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn count_full_grid_misses(model_id: u8) -> usize {
        let mut misses = 0;
        for y in 1..=180 {
            for x in 0..=180 {
                if !simulate_hit(model_id, x, y) {
                    misses += 1;
                }
            }
        }
        misses
    }

    #[test]
    fn full_grid_parity() {
        assert_eq!(count_full_grid_misses(0), 15_421);
        assert_eq!(count_full_grid_misses(1), 247);
        assert_eq!(count_full_grid_misses(2), 0);
    }
}
