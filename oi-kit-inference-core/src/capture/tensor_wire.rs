//! Capture-only JSON encoding; the legacy observation encoding is unchanged.

use crate::{TensorObservation, TensorObservationData};
use serde::{ser::SerializeSeq, Deserialize, Deserializer, Serialize, Serializer};

struct Floats<'a>(&'a [f32]);
impl Serialize for Floats<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut seq = serializer.serialize_seq(Some(self.0.len()))?;
        for value in self.0 {
            if value.is_nan() {
                seq.serialize_element("nan")?;
            } else if *value == f32::INFINITY {
                seq.serialize_element("+inf")?;
            } else if *value == f32::NEG_INFINITY {
                seq.serialize_element("-inf")?;
            } else {
                seq.serialize_element(value)?;
            }
        }
        seq.end()
    }
}

#[derive(Serialize)]
#[serde(tag = "dtype", content = "values", rename_all = "snake_case")]
enum Data<'a> {
    F32(Floats<'a>),
    I64(&'a [i64]),
    U64(&'a [u64]),
    Bool(&'a [bool]),
}

pub(super) fn serialize<S: Serializer>(
    tensor: &TensorObservation,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    #[derive(Serialize)]
    struct Wire<'a> {
        shape: &'a [usize],
        data: Data<'a>,
    }
    let data = match tensor.data() {
        TensorObservationData::F32(v) => Data::F32(Floats(v)),
        TensorObservationData::I64(v) => Data::I64(v),
        TensorObservationData::U64(v) => Data::U64(v),
        TensorObservationData::Bool(v) => Data::Bool(v),
    };
    Wire {
        shape: tensor.shape(),
        data,
    }
    .serialize(serializer)
}

struct Float;

impl<'de> serde::de::DeserializeSeed<'de> for Float {
    type Value = f32;

    fn deserialize<D: Deserializer<'de>>(self, deserializer: D) -> Result<f32, D::Error> {
        deserializer.deserialize_any(self)
    }
}

impl serde::de::Visitor<'_> for Float {
    type Value = f32;

    fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
        formatter.write_str("a number or a non-finite capture value")
    }

    fn visit_f64<E>(self, value: f64) -> Result<f32, E> {
        Ok(value as f32)
    }

    fn visit_i64<E>(self, value: i64) -> Result<f32, E> {
        Ok(value as f32)
    }

    fn visit_u64<E>(self, value: u64) -> Result<f32, E> {
        Ok(value as f32)
    }

    fn visit_str<E: serde::de::Error>(self, value: &str) -> Result<f32, E> {
        match value {
            "nan" => Ok(f32::NAN),
            "+inf" => Ok(f32::INFINITY),
            "-inf" => Ok(f32::NEG_INFINITY),
            _ => Err(E::custom("unknown non-finite capture value")),
        }
    }
}

fn deserialize_floats<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<f32>, D::Error> {
    struct Values;
    impl<'de> serde::de::Visitor<'de> for Values {
        type Value = Vec<f32>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
            formatter.write_str("an array of capture values")
        }

        fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<Vec<f32>, A::Error> {
            let mut values = Vec::new();
            while let Some(value) = seq.next_element_seed(Float)? {
                values.push(value);
            }
            Ok(values)
        }
    }
    deserializer.deserialize_seq(Values)
}

#[derive(Deserialize)]
#[serde(tag = "dtype", content = "values", rename_all = "snake_case")]
enum OwnedData {
    F32(#[serde(deserialize_with = "deserialize_floats")] Vec<f32>),
    I64(Vec<i64>),
    U64(Vec<u64>),
    Bool(Vec<bool>),
}

pub(super) fn deserialize<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<TensorObservation, D::Error> {
    #[derive(Deserialize)]
    struct Wire {
        shape: Vec<usize>,
        data: OwnedData,
    }
    let wire = Wire::deserialize(deserializer)?;
    let data = match wire.data {
        OwnedData::F32(v) => TensorObservationData::F32(v),
        OwnedData::I64(v) => TensorObservationData::I64(v),
        OwnedData::U64(v) => TensorObservationData::U64(v),
        OwnedData::Bool(v) => TensorObservationData::Bool(v),
    };
    TensorObservation::new(wire.shape, data).map_err(serde::de::Error::custom)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::capture::CapturePayload;
    #[test]
    fn nonfinite_preview_roundtrips_without_null_or_zero_substitution() {
        let payload = CapturePayload::Tensor(
            TensorObservation::new(
                vec![5],
                TensorObservationData::F32(vec![
                    f32::NAN,
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                    -0.0,
                    1.0,
                ]),
            )
            .unwrap(),
        );
        let json = serde_json::to_string(&payload).unwrap();
        assert!(!json.contains("null"));
        let CapturePayload::Tensor(decoded) = serde_json::from_str(&json).unwrap() else {
            panic!()
        };
        let TensorObservationData::F32(values) = decoded.data() else {
            panic!()
        };
        assert!(values[0].is_nan());
        assert_eq!(values[1], f32::INFINITY);
        assert_eq!(values[2], f32::NEG_INFINITY);
        assert_eq!(values[3].to_bits(), (-0.0f32).to_bits());
    }
}
