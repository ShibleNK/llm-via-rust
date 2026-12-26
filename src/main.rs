use na::{DMatrix, Matrix2, Matrix3, Matrix3x2, SMatrix, Vector2};
use nalgebra as na;

fn main() {
    // Example of 2x2 Matrix and 2x1 Vector multiplication
    let a = Matrix2::new(1.0, 2.0, 3.0, 4.0);
    let b = Vector2::new(5.0, 6.0);
    let result = a * b;
    println!("Result of matrix-vector multiplication: {}", result);

    // Example of 3x3 Matrix and 3x2 Matrix multiplication
    let c = Matrix3::new(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0);
    let d = Matrix3x2::new(1.0, 2.0, 3.0, 4.0, 5.0, 6.0);

    let result_matrix = c * d;
    println!(
        "Result of matrix-matrix multiplication (3x3 * 3x2):\n{}",
        result_matrix
    );

    // Example of matrix transposition
    let transpose = c.transpose();
    println!("Transposed matrix:\n{}", transpose);

    // Element-wise multiplication (Hadamard product)
    let e = Matrix2::new(1.0, 2.0, 3.0, 4.0);
    let f = Matrix2::new(0.5, 0.2, 0.3, 0.1);
    let hadamard_product = e.component_mul(&f);
    println!(
        "Element-wise multiplication (Hadamard product):\n{}",
        hadamard_product
    );

    // Example of matrix inversion (for 2x2 matrix)
    match e.try_inverse() {
        Some(inverse) => println!("Inverse of  matrix e:\n{}", inverse),
        None => println!("Matrix e is not invertible."),
    }
    // Dot product example
    let g = Vector2::new(1.0, 2.0);
    let h = Vector2::new(3.0, 4.0);
    let dot_product = g.dot(&h);
    println!("Dot product of vectors g and h: {}", dot_product);

    // Large dynamic matrix multiplication (DMatrix for large dynamic sizes)
    let matrix1 = DMatrix::from_vec(
        4,
        4,
        vec![
            1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
        ],
    );

    let matrix2 = DMatrix::from_vec(
        4,
        4,
        vec![
            1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ],
    );
    let large_result = matrix1 * matrix2;
    println!(
        "Result of large dynamic matrix multiplication:\n{}",
        large_result
    );

    // Example of fixed size matrices (SMatrix)
    let smatrix_a = SMatrix::<f64, 2, 2>::new(1.0, 2.0, 3.0, 4.0);
    let smatrix_b = SMatrix::<f64, 2, 2>::new(5.0, 6.0, 7.0, 8.0);
    let smatrix_result = smatrix_a * smatrix_b;
    println!(
        "Result of fixed-size matrix multiplication:\n{}",
        smatrix_result
    );
}
