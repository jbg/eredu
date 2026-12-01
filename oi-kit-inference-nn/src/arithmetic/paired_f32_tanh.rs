//! Hyperbolic tangent with two-component binary32 intermediate arithmetic.
// Adapted from SLEEF xtanhf, expk2f and df.h at revision
// 5a1d179df9cf652951b59010a2d2075372d67f68. See THIRD-PARTY-NOTICES.

#[derive(Clone, Copy)]
struct Pair(f32, f32);

impl Pair {
    fn sum(self, rhs: Self) -> Self {
        let high = self.0 + rhs.0;
        let carried = high - self.0;
        let low = (self.0 - (high - carried)) + (rhs.0 - carried);
        Self(high, low + (self.1 + rhs.1))
    }
    fn ordered_sum(self, rhs: Self) -> Self {
        let high = self.0 + rhs.0;
        let error = (self.0 - high) + rhs.0;
        Self(high, (error + self.1) + rhs.1)
    }
    fn mul(self, rhs: Self) -> Self {
        let high = self.0 * rhs.0;
        let error = self.0.mul_add(rhs.0, -high);
        Self(high, self.0.mul_add(rhs.1, self.1.mul_add(rhs.0, error)))
    }
    fn square(self) -> Self {
        let high = self.0 * self.0;
        Self(
            high,
            (self.0 + self.0).mul_add(self.1, self.0.mul_add(self.0, -high)),
        )
    }
    fn reciprocal(self) -> Self {
        let high = self.0.recip();
        let error = (-self.1).mul_add(high, (-self.0).mul_add(high, 1.0));
        Self(high, high * error)
    }
    fn divide(self, rhs: Self) -> f32 {
        let inverse = rhs.0.recip();
        let quotient = self.0 * inverse;
        let quotient_error = self.0.mul_add(inverse, -quotient);
        let inverse_error = (-rhs.1).mul_add(inverse, (-rhs.0).mul_add(inverse, 1.0));
        quotient + quotient.mul_add(inverse_error, self.1.mul_add(inverse, quotient_error))
    }
}

fn paired_exp(x: f32) -> Pair {
    let exponent = (x * std::f32::consts::LOG2_E).round_ties_even() as i32;
    let multiple = exponent as f32;
    let reduced = Pair(x, 0.0)
        .sum(Pair(multiple * -0.693_145_75, 0.0))
        .sum(Pair(multiple * -1.428_606_8e-6, 0.0));
    let polynomial = 0.000_198_096_02_f32
        .mul_add(reduced.0, 0.001_394_256_5)
        .mul_add(reduced.0, 0.008_333_457)
        .mul_add(reduced.0, 0.041_666_374);
    let tail = reduced
        .mul(Pair(polynomial, 0.0))
        .sum(Pair(0.166_666_66, 0.0));
    let tail = reduced.mul(tail).sum(Pair(0.5, 0.0));
    let fraction = reduced.sum(reduced.square().mul(tail));
    let Pair(hi, lo) = Pair(1.0, 0.0).ordered_sum(fraction);
    let scale = f32::from_bits(((127 + exponent) as u32) << 23);
    Pair(hi * scale, lo * scale)
}

pub fn tanh(value: f32) -> f32 {
    if value.is_nan() {
        return value;
    }
    if value.abs() > 8.664_34 {
        return 1.0f32.copysign(value);
    }
    let exponential = paired_exp(value.abs());
    let inverse = exponential.reciprocal();
    let difference = exponential.ordered_sum(Pair(-inverse.0, -inverse.1));
    difference
        .divide(exponential.ordered_sum(inverse))
        .copysign(value)
}
