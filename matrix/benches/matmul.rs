use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use matrix::Matrix;
use std::hint::black_box;

fn make_matrix(rows: usize, cols: usize, seed: f64) -> Matrix {
    let data = (0..rows * cols)
        .map(|i| ((i as f64) * 0.13 + seed).sin())
        .collect();
    Matrix::from_vec(rows, cols, data)
}

fn bench_matmul(c: &mut Criterion) {
    let cases = [
        ("nn_l1_16x2x32", 0x10, 2, 0x20),
        ("nn_l2_16x16x32", 0x10, 0x10, 0x20),
        ("nn_dw2_16x32x16", 0x10, 0x20, 0x10),
        ("nn_out_1x16x32", 1, 0x10, 0x20),
        ("sq_64", 0x40, 0x40, 0x40),
        ("sq_128", 0x80, 0x80, 0x80),
        ("sq_256", 0x100, 0x100, 0x100),
        ("sq_512", 0x200, 0x200, 0x200),
    ];

    let mut group = c.benchmark_group("matmul");
    for &(name, m, k, n) in &cases {
        let a = make_matrix(m, k, 0.37);
        let b = make_matrix(k, n, 1.91);
        group.throughput(Throughput::Elements((2 * m * k * n) as u64));
        group.bench_function(name, |bencher| {
            bencher.iter(|| black_box(&a).matmul(black_box(&b)));
        });
    }

    group.finish();
}

criterion_group!(benches, bench_matmul);
criterion_main!(benches);
