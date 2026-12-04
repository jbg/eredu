//! Shared PCM validation and log-mel feature extraction.

pub mod admission;
#[cfg(feature = "audio")]
mod mel_filters;
#[cfg(feature = "audio")]
pub mod power_mel;

#[cfg(feature = "audio-processing")]
pub mod processing;
mod resample;
pub use resample::resample_hann_sinc;
pub mod streaming;
#[cfg(feature = "system-audio")]
pub mod system;
pub mod wav;

#[cfg(feature = "audio")]
use rustfft::{num_complex::Complex32, FftPlanner};

use crate::{MediaError, ProcessedMediaDtype};

/// Memory order of a log-mel feature buffer.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum LogMelLayout {
    /// Contiguous row-major `[frames, mel_bins]` order.
    FramesMelBins,
}

/// Borrowed mono floating-point PCM waveform.
#[derive(Debug, Clone, Copy)]
pub struct AudioWaveform<'a> {
    samples: &'a [f32],
    sample_rate: u32,
}

impl<'a> AudioWaveform<'a> {
    /// Validates and creates a mono PCM waveform.
    pub fn new(samples: &'a [f32], sample_rate: u32) -> Result<Self, MediaError> {
        if samples.is_empty() {
            return Err(MediaError::invalid("audio waveform must not be empty"));
        }
        if sample_rate == 0 {
            return Err(MediaError::invalid("audio sample rate must be positive"));
        }
        if samples.iter().any(|sample| !sample.is_finite()) {
            return Err(MediaError::invalid(
                "audio waveform samples must all be finite",
            ));
        }
        Ok(Self {
            samples,
            sample_rate,
        })
    }

    /// Returns the PCM samples.
    pub fn samples(self) -> &'a [f32] {
        self.samples
    }

    /// Returns the sampling rate in hertz.
    pub fn sample_rate(self) -> u32 {
        self.sample_rate
    }
}

/// Mono PCM padded on the right to complete a caller-declared frame cadence.
#[derive(Debug, Clone, PartialEq)]
pub struct PaddedWaveform {
    /// Contiguous mono samples, including final zero padding.
    pub samples: Vec<f32>,
    /// Original samples before padding.
    pub valid_samples: usize,
}

/// Preserves waveform values and pads only its final incomplete cadence frame.
/// Resampling is a separate host operation; mismatched sample rates are rejected.
pub fn pad_waveform_to_cadence(
    waveform: AudioWaveform<'_>,
    required_sample_rate: u32,
    samples_per_frame: usize,
) -> Result<PaddedWaveform, MediaError> {
    if required_sample_rate == 0 || waveform.sample_rate() != required_sample_rate {
        return Err(MediaError::invalid(format!(
            "waveform processor requires {required_sample_rate} Hz PCM, got {} Hz",
            waveform.sample_rate()
        )));
    }
    if samples_per_frame == 0 {
        return Err(MediaError::invalid("waveform cadence must be positive"));
    }
    let valid_samples = waveform.samples().len();
    let padded = valid_samples
        .div_ceil(samples_per_frame)
        .checked_mul(samples_per_frame)
        .ok_or_else(|| MediaError::invalid("waveform padding length overflowed"))?;
    let mut samples = Vec::new();
    samples.try_reserve_exact(padded).map_err(|error| {
        MediaError::invalid(format!("waveform padding allocation failed: {error}"))
    })?;
    samples.extend_from_slice(waveform.samples());
    samples.resize(padded, 0.0);
    Ok(PaddedWaveform {
        samples,
        valid_samples,
    })
}

/// Model-independent log-mel extraction parameters.
#[derive(Debug, Clone)]
pub struct LogMelConfig {
    /// Required input sampling rate.
    pub sample_rate: u32,
    /// Analysis frame length in samples.
    pub frame_length: usize,
    /// Frame step in samples.
    pub hop_length: usize,
    /// FFT length, at least `frame_length`.
    pub fft_length: usize,
    /// Number of HTK mel filters.
    pub mel_bins: usize,
    /// Lowest filter frequency.
    pub min_frequency: f32,
    /// Highest filter frequency.
    pub max_frequency: f32,
    /// Additive floor before taking the natural logarithm.
    pub mel_floor: f32,
    /// Maximum waveform length before truncation.
    pub max_samples: usize,
    /// Waveform padding multiple.
    pub pad_to_multiple: usize,
}

/// Owned model-ready features and their valid-frame mask.
#[derive(Debug, Clone, PartialEq)]
pub struct LogMelFeatures {
    /// Row-major `[frames, mel_bins]` feature values.
    pub values: Vec<f32>,
    /// True for frames whose analysis endpoint is real audio.
    pub mask: Vec<bool>,
    /// Number of feature frames.
    pub frames: usize,
    /// Number of mel bins.
    pub mel_bins: usize,
}

impl LogMelFeatures {
    /// Scalar dtype of every feature value.
    pub const fn dtype(&self) -> ProcessedMediaDtype {
        ProcessedMediaDtype::F32
    }

    /// Explicit feature memory layout.
    pub const fn layout(&self) -> LogMelLayout {
        LogMelLayout::FramesMelBins
    }

    /// Logical `[frames, mel_bins]` shape.
    pub const fn shape(&self) -> [usize; 2] {
        [self.frames, self.mel_bins]
    }

    /// Valid-frame mask paired one-for-one with the first shape dimension.
    pub fn frame_mask(&self) -> &[bool] {
        &self.mask
    }
}

/// Model-independent leading-zero Slaney log-mel extraction parameters.
#[derive(Debug, Clone)]
pub struct LeadingSlaneyLogMelConfig {
    /// Required input sampling rate.
    pub sample_rate: u32,
    /// FFT and periodic-Hann window length.
    pub fft_length: usize,
    /// Frame step in samples.
    pub hop_length: usize,
    /// Zero-valued samples prepended before the waveform.
    pub leading_zeros: usize,
    /// Number of area-normalized Slaney mel filters.
    pub mel_bins: usize,
    /// Lowest filter frequency.
    pub min_frequency: f32,
    /// Highest filter frequency.
    pub max_frequency: f32,
    /// Energy floor before taking the base-ten logarithm.
    pub energy_floor: f32,
}

/// Floating arithmetic for semicausal magnitude analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogMelArithmetic {
    /// Use the standard FFT and add the floor before the logarithm.
    AdditiveFloor,
    /// Use radix-2 FP32 butterflies and clamp after accumulating mel groups in FP64.
    ClampedFloor,
}

/// Fully specified host log-mel feature extraction.
#[derive(Debug, Clone)]
pub enum AudioFeatureRequest {
    /// Semicausal periodic-Hann magnitude analysis with HTK mel filters.
    SemicausalHtk {
        /// Window, FFT, filter bank, and waveform geometry.
        config: LogMelConfig,
        /// Arithmetic for the transform and logarithmic floor.
        arithmetic: LogMelArithmetic,
    },
    /// Leading-zero magnitude analysis with area-normalized Slaney filters.
    LeadingSlaney(LeadingSlaneyLogMelConfig),
}

/// Executes a log-mel request on a validated mono waveform.
pub fn extract_audio_features(
    waveform: AudioWaveform<'_>,
    request: &AudioFeatureRequest,
) -> Result<LogMelFeatures, MediaError> {
    match request {
        AudioFeatureRequest::SemicausalHtk { config, arithmetic } => {
            extract_log_mel_with_arithmetic(waveform, config, *arithmetic)
        }
        AudioFeatureRequest::LeadingSlaney(config) => {
            extract_leading_slaney_log_mel(waveform, config)
        }
    }
}

/// Extracts semicausal periodic-Hann HTK log-mel features.
pub fn extract_log_mel(
    waveform: AudioWaveform<'_>,
    config: &LogMelConfig,
) -> Result<LogMelFeatures, MediaError> {
    extract_log_mel_with_arithmetic(waveform, config, LogMelArithmetic::AdditiveFloor)
}

/// Extracts semicausal periodic-Hann HTK features with explicit arithmetic.
pub fn extract_log_mel_with_arithmetic(
    waveform: AudioWaveform<'_>,
    config: &LogMelConfig,
    arithmetic: LogMelArithmetic,
) -> Result<LogMelFeatures, MediaError> {
    #[cfg(feature = "audio")]
    {
        extract_log_mel_enabled(waveform, config, arithmetic)
    }
    #[cfg(not(feature = "audio"))]
    {
        let _ = (waveform, config, arithmetic);
        Err(MediaError::invalid(
            "HTK log-mel extraction requires the `audio` feature",
        ))
    }
}

#[cfg(feature = "audio")]
fn extract_log_mel_enabled(
    waveform: AudioWaveform<'_>,
    config: &LogMelConfig,
    arithmetic: LogMelArithmetic,
) -> Result<LogMelFeatures, MediaError> {
    if waveform.sample_rate != config.sample_rate {
        return Err(MediaError::invalid(format!(
            "audio processor requires {} Hz PCM, got {} Hz",
            config.sample_rate, waveform.sample_rate
        )));
    }
    if config.frame_length == 0
        || config.hop_length == 0
        || config.fft_length < config.frame_length
        || config.fft_length < 2
        || config.mel_bins == 0
        || config.pad_to_multiple == 0
        || config.max_samples == 0
        || !config.min_frequency.is_finite()
        || !config.max_frequency.is_finite()
        || config.min_frequency < 0.0
        || config.max_frequency <= config.min_frequency
        || config.max_frequency > config.sample_rate as f32 / 2.0
        || !config.mel_floor.is_finite()
        || config.mel_floor <= 0.0
    {
        return Err(MediaError::invalid(
            "invalid log-mel processor configuration",
        ));
    }

    let real_samples = waveform.samples.len().min(config.max_samples);
    let padded_samples = real_samples
        .div_ceil(config.pad_to_multiple)
        .checked_mul(config.pad_to_multiple)
        .ok_or_else(|| MediaError::invalid("audio padding geometry overflowed"))?;
    let left_padding = config.frame_length / 2;
    let frame_span = config.frame_length + 1;
    let total = left_padding
        .checked_add(padded_samples)
        .ok_or_else(|| MediaError::invalid("audio framing geometry overflowed"))?;
    let frames = total.saturating_sub(frame_span) / config.hop_length + 1;
    let clamped = arithmetic == LogMelArithmetic::ClampedFloor;
    if clamped && !config.fft_length.is_power_of_two() {
        return Err(MediaError::invalid(
            "radix-2 log-mel analysis requires a power-of-two FFT",
        ));
    }
    let window = periodic_hann(config.frame_length);
    let mel_filters = htk_mel_filters(config, clamped);
    let twiddles = clamped.then(|| {
        (0..config.fft_length / 2)
            .map(|bin| {
                let angle = (std::f64::consts::TAU * bin as f64 / config.fft_length as f64) as f32;
                Complex32::new(angle.cos(), -angle.sin())
            })
            .collect::<Vec<_>>()
    });
    let frequency_bins = config.fft_length / 2 + 1;
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(config.fft_length);
    let mut spectrum = vec![Complex32::default(); config.fft_length];
    let mut scratch = if clamped {
        Vec::new()
    } else {
        vec![Complex32::default(); fft.get_inplace_scratch_len()]
    };
    let mut magnitudes = Vec::with_capacity(frequency_bins);
    let mut values = vec![0.0f32; frames * config.mel_bins];
    let mut mask = vec![false; frames];

    for frame in 0..frames {
        let start = frame * config.hop_length;
        window_pcm_frame(
            &waveform.samples[..real_samples],
            left_padding,
            start,
            &window,
            &mut spectrum,
        );
        if let Some(twiddles) = &twiddles {
            radix2_fft(&mut spectrum, twiddles);
        } else {
            fft.process_with_scratch(&mut spectrum, &mut scratch);
        }
        magnitudes.clear();
        magnitudes.extend(spectrum[..frequency_bins].iter().map(|value| {
            if clamped {
                value.re.mul_add(value.re, value.im * value.im).sqrt()
            } else {
                value.norm()
            }
        }));
        for (mel, filter) in mel_filters.chunks_exact(frequency_bins).enumerate() {
            let weighted = magnitudes
                .iter()
                .zip(filter)
                .map(|(value, weight)| value * weight);
            values[frame * config.mel_bins + mel] = if clamped {
                let mut weighted = weighted;
                let mut total = 0.0f64;
                for _ in 0..frequency_bins / 4 {
                    let group =
                        std::array::from_fn::<_, 4, _>(|_| weighted.next().unwrap_or_default());
                    total += f64::from(((group[0] + group[1]) + group[2]) + group[3]);
                }
                total += weighted.map(f64::from).sum::<f64>();
                total.max(f64::from(config.mel_floor)).ln() as f32
            } else {
                (weighted.sum::<f32>() + config.mel_floor).ln()
            };
        }
        let endpoint = start + frame_span - 1;
        mask[frame] = endpoint >= left_padding && endpoint < left_padding + real_samples;
        if !mask[frame] {
            values[frame * config.mel_bins..(frame + 1) * config.mel_bins].fill(0.0);
        }
    }

    Ok(LogMelFeatures {
        values,
        mask,
        frames,
        mel_bins: config.mel_bins,
    })
}

/// Extracts leading-zero periodic-Hann, magnitude, Slaney log-mel features.
pub fn extract_leading_slaney_log_mel(
    waveform: AudioWaveform<'_>,
    config: &LeadingSlaneyLogMelConfig,
) -> Result<LogMelFeatures, MediaError> {
    #[cfg(feature = "audio")]
    {
        extract_leading_slaney_log_mel_enabled(waveform, config)
    }
    #[cfg(not(feature = "audio"))]
    {
        let _ = (waveform, config);
        Err(MediaError::invalid(
            "Slaney log-mel extraction requires the `audio` feature",
        ))
    }
}

#[cfg(feature = "audio")]
fn extract_leading_slaney_log_mel_enabled(
    waveform: AudioWaveform<'_>,
    config: &LeadingSlaneyLogMelConfig,
) -> Result<LogMelFeatures, MediaError> {
    if waveform.sample_rate != config.sample_rate {
        return Err(MediaError::invalid(format!(
            "audio processor requires {} Hz PCM, got {} Hz",
            config.sample_rate, waveform.sample_rate
        )));
    }
    if config.fft_length == 0
        || config.hop_length == 0
        || config.mel_bins == 0
        || !config.min_frequency.is_finite()
        || !config.max_frequency.is_finite()
        || config.min_frequency < 0.0
        || config.max_frequency <= config.min_frequency
        || config.max_frequency > config.sample_rate as f32 / 2.0
        || !config.energy_floor.is_finite()
        || config.energy_floor <= 0.0
    {
        return Err(MediaError::invalid(
            "invalid leading Slaney log-mel configuration",
        ));
    }

    let frames = waveform.samples.len().div_ceil(config.hop_length);
    let padded_len = frames
        .checked_sub(1)
        .map_or(config.leading_zeros, |last_frame| {
            config.leading_zeros.max(
                last_frame
                    .saturating_mul(config.hop_length)
                    .saturating_add(config.fft_length),
            )
        });
    let waveform_end = config
        .leading_zeros
        .checked_add(waveform.samples.len())
        .ok_or_else(|| MediaError::invalid("audio framing geometry overflowed"))?;
    if waveform_end > padded_len {
        return Err(MediaError::invalid(
            "audio framing does not contain the waveform",
        ));
    }

    let filters = slaney_mel_filters(
        config.sample_rate,
        config.fft_length,
        config.mel_bins,
        config.min_frequency,
        config.max_frequency,
    );
    let frequency_bins = config.fft_length / 2 + 1;
    let filters = mel_filters::MelFilters::from_dense(filters, frequency_bins);
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(config.fft_length);
    let mut spectrum = vec![Complex32::default(); config.fft_length];
    let mut scratch = vec![Complex32::default(); fft.get_inplace_scratch_len()];
    let window = periodic_hann(config.fft_length);
    let mut magnitudes = vec![0.0; frequency_bins];
    let mut values = vec![0.0f32; frames * config.mel_bins];
    for frame in 0..frames {
        let start = frame * config.hop_length;
        window_pcm_frame(
            waveform.samples,
            config.leading_zeros,
            start,
            &window,
            &mut spectrum,
        );
        fft.process_with_scratch(&mut spectrum, &mut scratch);
        for (magnitude, bin) in magnitudes.iter_mut().zip(&spectrum) {
            *magnitude = bin.norm();
        }
        for (mel, energy) in filters.energies(&magnitudes).enumerate() {
            values[frame * config.mel_bins + mel] = energy.max(config.energy_floor).log10();
        }
    }
    Ok(LogMelFeatures {
        values,
        mask: vec![true; frames],
        frames,
        mel_bins: config.mel_bins,
    })
}

/// Writes one real-valued FFT input, treating samples outside the clip as zero.
#[cfg(feature = "audio")]
fn window_pcm_frame(
    samples: &[f32],
    leading_zeros: usize,
    frame_start: usize,
    window: &[f32],
    spectrum: &mut [Complex32],
) {
    let first_tap = leading_zeros.saturating_sub(frame_start).min(window.len());
    let first_sample = frame_start.saturating_sub(leading_zeros).min(samples.len());
    let count = (window.len() - first_tap).min(samples.len() - first_sample);
    let end_tap = first_tap + count;
    spectrum[..first_tap].fill(Complex32::default());
    for ((bin, sample), weight) in spectrum[first_tap..end_tap]
        .iter_mut()
        .zip(&samples[first_sample..])
        .zip(&window[first_tap..])
    {
        *bin = Complex32::new(sample * weight, 0.0);
    }
    spectrum[end_tap..].fill(Complex32::default());
}

#[cfg(feature = "audio")]
fn periodic_hann(length: usize) -> Vec<f32> {
    (0..length)
        .map(|index| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * index as f32 / length as f32).cos())
        .collect()
}

#[cfg(feature = "audio")]
fn radix2_fft(spectrum: &mut [Complex32], twiddles: &[Complex32]) {
    let size = spectrum.len();
    let bits = size.trailing_zeros();
    for index in 0..size {
        let reverse = index.reverse_bits() >> (usize::BITS - bits);
        if index < reverse {
            spectrum.swap(index, reverse);
        }
    }
    for level in 1..=bits {
        let width = 1 << level;
        let half = width / 2;
        for block in spectrum.chunks_exact_mut(width) {
            let (even, odd) = block.split_at_mut(half);
            for (bin, (even, odd)) in even.iter_mut().zip(odd).enumerate() {
                let factor = twiddles[bin * (size / width)];
                let Complex32 { re, im } = *even;
                *even = Complex32::new(
                    (-factor.im).mul_add(odd.im, factor.re.mul_add(odd.re, re)),
                    factor.im.mul_add(odd.re, factor.re.mul_add(odd.im, im)),
                );
                *odd = Complex32::new(
                    factor.im.mul_add(odd.im, (-factor.re).mul_add(odd.re, re)),
                    (-factor.im).mul_add(odd.re, (-factor.re).mul_add(odd.im, im)),
                );
            }
        }
    }
}

#[cfg(feature = "audio")]
fn htk_mel_filters(config: &LogMelConfig, clamped: bool) -> Vec<f32> {
    if clamped {
        let hertz_to_mel = |hertz: f64| 2595.0 * (1.0 + hertz / 700.0).log10();
        let mel_low = hertz_to_mel(f64::from(config.min_frequency));
        let mel_high = hertz_to_mel(f64::from(config.max_frequency));
        let centers = (0..config.mel_bins + 2)
            .map(|bin| {
                let position = bin as f64 / (config.mel_bins + 1) as f64;
                let mel = mel_low + (mel_high - mel_low) * position;
                700.0 * (10.0f64.powf(mel / 2595.0) - 1.0)
            })
            .collect::<Vec<_>>();
        let step = f64::from(config.sample_rate) / config.fft_length as f64;
        return centers
            .windows(3)
            .flat_map(|edges| {
                (0..=config.fft_length / 2).map(move |bin| {
                    let frequency = bin as f64 * step;
                    let rise = (frequency - edges[0]) / (edges[1] - edges[0]);
                    let fall = (edges[2] - frequency) / (edges[2] - edges[1]);
                    rise.min(fall).max(0.0) as f32
                })
            })
            .collect();
    }
    let frequency_bins = config.fft_length / 2 + 1;
    let hertz_to_mel = |frequency: f32| 2595.0 * (1.0 + frequency / 700.0).log10();
    let mel_to_hertz = |mel: f32| 700.0 * (10.0f32.powf(mel / 2595.0) - 1.0);
    let mel_min = hertz_to_mel(config.min_frequency);
    let mel_max = hertz_to_mel(config.max_frequency);
    let centers = (0..config.mel_bins + 2)
        .map(|index| {
            let mel = mel_min + (mel_max - mel_min) * index as f32 / (config.mel_bins + 1) as f32;
            mel_to_hertz(mel)
        })
        .collect::<Vec<_>>();
    let mut filters = vec![0.0f32; frequency_bins * config.mel_bins];
    for (filter, edges) in filters
        .chunks_exact_mut(frequency_bins)
        .zip(centers.windows(3))
    {
        for (frequency, weight) in filter.iter_mut().enumerate() {
            let hertz =
                config.sample_rate as f32 * 0.5 * frequency as f32 / (frequency_bins - 1) as f32;
            let down = (hertz - edges[0]) / (edges[1] - edges[0]);
            let up = (edges[2] - hertz) / (edges[2] - edges[1]);
            *weight = down.min(up).max(0.0);
        }
    }
    filters
}

#[cfg(feature = "audio")]
fn slaney_mel_filters(
    sample_rate: u32,
    fft_length: usize,
    mel_bins: usize,
    min_frequency: f32,
    max_frequency: f32,
) -> Vec<f32> {
    let hz_to_mel = |hz: f64| {
        if hz < 1_000.0 {
            hz / (200.0 / 3.0)
        } else {
            15.0 + (hz / 1_000.0).ln() / (6.4f64.ln() / 27.0)
        }
    };
    let mel_to_hz = |mel: f64| {
        if mel < 15.0 {
            mel * (200.0 / 3.0)
        } else {
            1_000.0 * ((mel - 15.0) * (6.4f64.ln() / 27.0)).exp()
        }
    };
    let mel_min = hz_to_mel(min_frequency as f64);
    let mel_max = hz_to_mel(max_frequency as f64);
    let edges = (0..mel_bins + 2)
        .map(|index| {
            mel_to_hz(mel_min + (mel_max - mel_min) * index as f64 / (mel_bins + 1) as f64)
        })
        .collect::<Vec<_>>();
    let frequency_bins = fft_length / 2 + 1;
    let mut filters = vec![0.0f32; mel_bins * frequency_bins];
    for mel in 0..mel_bins {
        let normalization = 2.0 / (edges[mel + 2] - edges[mel]);
        for frequency in 0..frequency_bins {
            let hz = sample_rate as f64 * frequency as f64 / fft_length as f64;
            let lower = (hz - edges[mel]) / (edges[mel + 1] - edges[mel]);
            let upper = (edges[mel + 2] - hz) / (edges[mel + 2] - edges[mel + 1]);
            filters[mel * frequency_bins + frequency] =
                (lower.min(upper).max(0.0) * normalization) as f32;
        }
    }
    filters
}

#[cfg(all(test, feature = "audio"))]
mod tests {
    use super::{
        extract_leading_slaney_log_mel, extract_log_mel, AudioWaveform, LeadingSlaneyLogMelConfig,
        LogMelConfig,
    };

    #[test]
    fn validates_waveform_and_extracts_masked_features() {
        let samples = vec![0.0f32; 16_000];
        let waveform = AudioWaveform::new(&samples, 16_000).unwrap();
        let features = extract_log_mel(
            waveform,
            &LogMelConfig {
                sample_rate: 16_000,
                frame_length: 320,
                hop_length: 160,
                fft_length: 512,
                mel_bins: 128,
                min_frequency: 0.0,
                max_frequency: 8_000.0,
                mel_floor: 1e-3,
                max_samples: 480_000,
                pad_to_multiple: 128,
            },
        )
        .unwrap();
        assert_eq!(features.frames, 99);
        assert_eq!(features.values.len(), 99 * 128);
        assert!(features.mask.iter().all(|valid| *valid));
        assert!(features.values.iter().all(|value| value.is_finite()));
        assert!(features
            .values
            .iter()
            .all(|value| (*value - 1e-3_f32.ln()).abs() < 1e-6));
    }

    #[test]
    fn nonzero_impulse_has_stable_htk_log_mel_values() {
        let samples = [1.0f32, 0.0, 0.0, 0.0];
        let features = extract_log_mel(
            AudioWaveform::new(&samples, 8).unwrap(),
            &LogMelConfig {
                sample_rate: 8,
                frame_length: 4,
                hop_length: 1,
                fft_length: 4,
                mel_bins: 1,
                min_frequency: 0.0,
                max_frequency: 4.0,
                mel_floor: 1e-6,
                max_samples: 4,
                pad_to_multiple: 4,
            },
        )
        .unwrap();
        assert_eq!(features.frames, 2);
        assert_eq!(features.mask, [true, true]);
        assert_eq!(features.values.len(), 2);
        assert!((features.values[0] - -0.001_431_296_9).abs() < 1e-6);
        assert!((features.values[1] - -0.694_577_46).abs() < 1e-6);
    }

    #[test]
    fn leading_slaney_frontend_uses_input_divided_by_hop_frames() {
        let samples = vec![0.0f32; 801];
        let features = extract_leading_slaney_log_mel(
            AudioWaveform::new(&samples, 16_000).unwrap(),
            &LeadingSlaneyLogMelConfig {
                sample_rate: 16_000,
                fft_length: 1_600,
                hop_length: 800,
                leading_zeros: 800,
                mel_bins: 80,
                min_frequency: 0.0,
                max_frequency: 8_000.0,
                energy_floor: 1e-10,
            },
        )
        .unwrap();
        assert_eq!(features.frames, 2);
        assert_eq!(features.values.len(), 2 * 80);
        assert!(features
            .values
            .iter()
            .all(|value| (*value + 10.0).abs() < 1e-6));
        assert!(features.mask.iter().all(|valid| *valid));
    }

    #[test]
    fn rejects_invalid_waveforms_and_configs() {
        assert!(AudioWaveform::new(&[], 16_000).is_err());
        assert!(AudioWaveform::new(&[0.0], 0).is_err());
        assert!(AudioWaveform::new(&[f32::NAN], 16_000).is_err());

        let waveform = AudioWaveform::new(&[0.0; 320], 8_000).unwrap();
        assert!(extract_log_mel(
            waveform,
            &LogMelConfig {
                sample_rate: 16_000,
                frame_length: 320,
                hop_length: 160,
                fft_length: 512,
                mel_bins: 128,
                min_frequency: 0.0,
                max_frequency: 8_000.0,
                mel_floor: 1e-3,
                max_samples: 480_000,
                pad_to_multiple: 128,
            }
        )
        .is_err());

        let waveform = AudioWaveform::new(&[0.0; 320], 16_000).unwrap();
        assert!(extract_leading_slaney_log_mel(
            waveform,
            &LeadingSlaneyLogMelConfig {
                sample_rate: 16_000,
                fft_length: 1_600,
                hop_length: 0,
                leading_zeros: 800,
                mel_bins: 80,
                min_frequency: 0.0,
                max_frequency: 8_000.0,
                energy_floor: 1e-10,
            }
        )
        .is_err());
    }
}
