//! Contiguous support of each row in a mel filter bank.

use std::ops::Range;

pub(super) struct MelFilters {
    bands: Vec<Band>,
    weights: Vec<f32>,
}

struct Band {
    first_bin: usize,
    weights: Range<usize>,
}

impl MelFilters {
    pub(super) fn from_dense(weights: Vec<f32>, bins: usize) -> Self {
        Self::compact(weights, bins, 1)
    }

    pub(super) fn from_groups_of_four(weights: Vec<f32>, bins: usize) -> Self {
        Self::compact(weights, bins, 4)
    }

    fn compact(mut weights: Vec<f32>, bins: usize, group: usize) -> Self {
        let mut bands = Vec::with_capacity(weights.len() / bins);
        let mut write = 0;
        for offset in (0..weights.len()).step_by(bins) {
            let row = &weights[offset..offset + bins];
            let first_bin = row.iter().position(|&w| w != 0.0).unwrap_or(bins);
            let len = row[first_bin..]
                .iter()
                .rposition(|&w| w != 0.0)
                .map_or(0, |i| i + 1);
            // Keep the dense reduction's group boundaries at both ends.
            let end = (first_bin + len).next_multiple_of(group).min(bins);
            let first_bin = first_bin / group * group;
            let len = end - first_bin;
            let start = offset + first_bin;
            weights.copy_within(start..start + len, write);
            bands.push(Band {
                first_bin,
                weights: write..write + len,
            });
            write += len;
        }
        weights.truncate(write);
        weights.shrink_to_fit();
        Self { bands, weights }
    }

    pub(super) fn energies<'a>(&'a self, spectrum: &'a [f32]) -> impl Iterator<Item = f32> + 'a {
        self.project(spectrum, |weights, bins| {
            weights.iter().zip(bins).map(|(w, p)| w * p).sum()
        })
    }

    pub(super) fn grouped_energies<'a>(
        &'a self,
        spectrum: &'a [f32],
    ) -> impl Iterator<Item = f64> + 'a {
        self.project(spectrum, |weights, bins| {
            let mut weighted = weights.iter().zip(bins).map(|(w, p)| w * p);
            let mut total = 0.0f64;
            for _ in 0..weights.len() / 4 {
                let [a, b, c, d] = std::array::from_fn(|_| weighted.next().unwrap());
                total += f64::from(((a + b) + c) + d);
            }
            total + weighted.map(f64::from).sum::<f64>()
        })
    }

    fn project<'a, T: From<f32> + 'a>(
        &'a self,
        spectrum: &'a [f32],
        dot: impl Fn(&[f32], &[f32]) -> T + 'a,
    ) -> impl Iterator<Item = T> + 'a {
        // A finite PCM input can overflow during the FFT or power calculation.
        // An omitted zero times infinity or NaN contributes NaN to the dense dot.
        let nonfinite = spectrum.iter().position(|v| !v.is_finite()).map(|first| {
            (
                first,
                spectrum.iter().rposition(|v| !v.is_finite()).unwrap(),
            )
        });
        self.bands.iter().map(move |band| {
            let weights = &self.weights[band.weights.clone()];
            let end = band.first_bin + weights.len();
            if nonfinite.is_some_and(|(first, last)| first < band.first_bin || last >= end) {
                return T::from(f32::NAN);
            }
            dot(weights, &spectrum[band.first_bin..end])
        })
    }
}
