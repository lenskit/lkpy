// This file is part of LensKit.
// Copyright (C) 2018-2023 Boise State University.
// Copyright (C) 2023-2026 Drexel University.
// Licensed under the MIT license, see LICENSE.md for details.
// SPDX-License-Identifier: MIT

//! Accumulate unique IDs in native-width sets.

use std::collections::HashSet;
use std::hash::Hash;

use arrow::array::{
    Array, ArrayData, ArrowPrimitiveType, AsArray, BinaryArray, BinaryViewArray,
    FixedSizeBinaryBuilder, LargeBinaryArray, LargeStringArray, NullArray, PrimitiveArray,
    StringArray, StringViewArray, make_array,
};
use arrow::datatypes::{
    Int8Type, Int16Type, Int32Type, Int64Type, UInt8Type, UInt16Type, UInt32Type, UInt64Type,
};
use arrow::pyarrow::PyArrowType;
use arrow_schema::DataType;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

use crate::errors::PythonizeError;

/// Set operations over a single Arrow type.
trait ArrowSet: Send + Sync {
    fn data_type(&self) -> DataType;
    fn add(&mut self, ids: &dyn Array);
    fn len(&self) -> usize;
    fn id_array(&self) -> PyResult<ArrayData>;
}

struct PrimitiveSet<T: ArrowPrimitiveType> {
    values: HashSet<T::Native>,
}

impl<T> ArrowSet for PrimitiveSet<T>
where
    T: ArrowPrimitiveType,
    T::Native: Eq + Hash,
{
    fn data_type(&self) -> DataType {
        T::DATA_TYPE
    }

    fn add(&mut self, ids: &dyn Array) {
        for &id in ids.as_primitive::<T>().values().iter() {
            self.values.insert(id);
        }
    }

    fn len(&self) -> usize {
        self.values.len()
    }

    fn id_array(&self) -> PyResult<ArrayData> {
        Ok(PrimitiveArray::<T>::from_iter_values(self.values.iter().copied()).into_data())
    }
}

fn primitive_set<T>() -> Box<dyn ArrowSet>
where
    T: ArrowPrimitiveType,
    T::Native: Eq + Hash,
{
    Box::new(PrimitiveSet::<T> {
        values: HashSet::new(),
    })
}

// Independently valid batches can collectively exceed 32-bit Arrow offsets.
fn fits_i32_offsets(mut lengths: impl Iterator<Item = usize>) -> bool {
    lengths
        .try_fold(0usize, |total, n| {
            total.checked_add(n).filter(|sum| *sum <= i32::MAX as usize)
        })
        .is_some()
}

struct StringSet {
    data_type: DataType,
    values: HashSet<Box<str>>,
}

impl StringSet {
    fn add_values<'a>(&mut self, values: impl Iterator<Item = Option<&'a str>>) {
        for value in values.flatten() {
            // Only allocate owned storage for IDs not already in the set.
            if !self.values.contains(value) {
                self.values.insert(value.into());
            }
        }
    }
}

impl ArrowSet for StringSet {
    fn data_type(&self) -> DataType {
        self.data_type.clone()
    }

    fn add(&mut self, ids: &dyn Array) {
        match self.data_type {
            DataType::Utf8 => self.add_values(ids.as_string::<i32>().iter()),
            DataType::LargeUtf8 => self.add_values(ids.as_string::<i64>().iter()),
            DataType::Utf8View => self.add_values(ids.as_string_view().iter()),
            _ => unreachable!("StringSet initialized with non-string type"),
        }
    }

    fn len(&self) -> usize {
        self.values.len()
    }

    fn id_array(&self) -> PyResult<ArrayData> {
        let values = self.values.iter().map(|value| value.as_ref());
        Ok(match self.data_type {
            DataType::Utf8 if fits_i32_offsets(self.values.iter().map(|v| v.len())) => {
                StringArray::from_iter_values(values).into_data()
            }
            DataType::Utf8 | DataType::LargeUtf8 => {
                LargeStringArray::from_iter_values(values).into_data()
            }
            DataType::Utf8View => StringViewArray::from_iter_values(values).into_data(),
            _ => unreachable!("StringSet initialized with non-string type"),
        })
    }
}

struct BinarySet {
    data_type: DataType,
    values: HashSet<Box<[u8]>>,
}

impl BinarySet {
    fn add_values<'a>(&mut self, values: impl Iterator<Item = Option<&'a [u8]>>) {
        for value in values.flatten() {
            if !self.values.contains(value) {
                self.values.insert(value.into());
            }
        }
    }
}

impl ArrowSet for BinarySet {
    fn data_type(&self) -> DataType {
        self.data_type.clone()
    }

    fn add(&mut self, ids: &dyn Array) {
        match self.data_type {
            DataType::Binary => self.add_values(ids.as_binary::<i32>().iter()),
            DataType::LargeBinary => self.add_values(ids.as_binary::<i64>().iter()),
            DataType::BinaryView => self.add_values(ids.as_binary_view().iter()),
            DataType::FixedSizeBinary(_) => self.add_values(ids.as_fixed_size_binary().iter()),
            _ => unreachable!("BinarySet initialized with non-binary type"),
        }
    }

    fn len(&self) -> usize {
        self.values.len()
    }

    fn id_array(&self) -> PyResult<ArrayData> {
        let values = self.values.iter().map(|value| value.as_ref());
        Ok(match self.data_type {
            DataType::Binary if fits_i32_offsets(self.values.iter().map(|v| v.len())) => {
                BinaryArray::from_iter_values(values).into_data()
            }
            DataType::Binary | DataType::LargeBinary => {
                LargeBinaryArray::from_iter_values(values).into_data()
            }
            DataType::BinaryView => BinaryViewArray::from_iter_values(values).into_data(),
            DataType::FixedSizeBinary(width) => {
                let mut builder = FixedSizeBinaryBuilder::with_capacity(self.len(), width);
                for value in values {
                    builder
                        .append_value(value)
                        .pythonize_err::<_, PyValueError>("invalid binary ID")?;
                }
                builder.finish().into_data()
            }
            _ => unreachable!("BinarySet initialized with non-binary type"),
        })
    }
}

fn make_set(data_type: &DataType) -> PyResult<Box<dyn ArrowSet>> {
    Ok(match data_type {
        DataType::Int8 => primitive_set::<Int8Type>(),
        DataType::Int16 => primitive_set::<Int16Type>(),
        DataType::Int32 => primitive_set::<Int32Type>(),
        DataType::Int64 => primitive_set::<Int64Type>(),
        DataType::UInt8 => primitive_set::<UInt8Type>(),
        DataType::UInt16 => primitive_set::<UInt16Type>(),
        DataType::UInt32 => primitive_set::<UInt32Type>(),
        DataType::UInt64 => primitive_set::<UInt64Type>(),
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => Box::new(StringSet {
            data_type: data_type.clone(),
            values: HashSet::new(),
        }),
        DataType::Binary
        | DataType::LargeBinary
        | DataType::BinaryView
        | DataType::FixedSizeBinary(_) => Box::new(BinarySet {
            data_type: data_type.clone(),
            values: HashSet::new(),
        }),
        _ => {
            return Err(PyTypeError::new_err(format!(
                "unsupported ID type {data_type}"
            )));
        }
    })
}

/// Arrow-based set of IDs.
///
/// The first non-empty array determines the set's Arrow type. Subsequent
/// non-empty arrays must have that type. Empty arrays do not determine or
/// change the type, and null IDs are not supported.
#[pyclass(module = "lenskit._accel.data")]
pub struct IDSet {
    set: Option<Box<dyn ArrowSet>>,
}

#[pymethods]
impl IDSet {
    /// Construct an empty ID set.
    #[new]
    fn new() -> Self {
        Self { set: None }
    }

    /// Add the IDs in an Arrow array to the set.
    ///
    /// Incompatible types and arrays containing nulls raise an exception
    /// without changing the set.
    fn add(&mut self, ids: PyArrowType<ArrayData>) -> PyResult<()> {
        let ids = make_array(ids.0);
        if ids.is_empty() {
            return Ok(());
        }
        if ids.null_count() > 0 {
            return Err(PyValueError::new_err("ID sets do not support null values"));
        }

        if let Some(set) = self.set.as_mut() {
            let expected = set.data_type();
            if &expected != ids.data_type() {
                return Err(PyTypeError::new_err(format!(
                    "incompatible ID type {}, expected {}",
                    ids.data_type(),
                    expected
                )));
            }
            set.add(ids.as_ref());
        } else {
            let mut set = make_set(ids.data_type())?;
            set.add(ids.as_ref());
            self.set = Some(set);
        }

        Ok(())
    }

    /// Get the number of distinct IDs.
    fn __len__(&self) -> usize {
        self.set.as_ref().map_or(0, |set| set.len())
    }

    /// Get an Arrow array of the set contents in unspecified order.
    ///
    /// If independently valid string or binary batches exceed the capacity of
    /// 32-bit offsets when combined, use 64-bit offsets for the result.
    fn id_array(&self) -> PyResult<PyArrowType<ArrayData>> {
        let data = match &self.set {
            Some(set) => set.id_array()?,
            None => NullArray::new(0).into_data(),
        };
        Ok(data.into())
    }
}

#[cfg(test)]
mod tests {
    use super::{ArrowSet, BinarySet, DataType, NullArray, StringSet, fits_i32_offsets};

    // Only make_set constructs these in production. Check its internal type
    // invariant at both insertion and export without exposing invalid sets to Python.
    #[test]
    #[should_panic(expected = "StringSet initialized with non-string type")]
    fn string_set_rejects_binary_storage_on_add() {
        let mut set = StringSet {
            data_type: DataType::Binary,
            values: Default::default(),
        };
        set.add(&NullArray::new(0));
    }

    #[test]
    #[should_panic(expected = "StringSet initialized with non-string type")]
    fn string_set_rejects_binary_storage_on_export() {
        let set = StringSet {
            data_type: DataType::Binary,
            values: Default::default(),
        };
        let _ = set.id_array();
    }

    #[test]
    #[should_panic(expected = "BinarySet initialized with non-binary type")]
    fn binary_set_rejects_string_storage_on_add() {
        let mut set = BinarySet {
            data_type: DataType::Utf8,
            values: Default::default(),
        };
        set.add(&NullArray::new(0));
    }

    #[test]
    #[should_panic(expected = "BinarySet initialized with non-binary type")]
    fn binary_set_rejects_string_storage_on_export() {
        let set = BinarySet {
            data_type: DataType::Utf8,
            values: Default::default(),
        };
        let _ = set.id_array();
    }

    #[test]
    fn test_i32_offset_boundary() {
        let max = i32::MAX as usize;
        assert!(fits_i32_offsets([max - 1, 1].into_iter()));
        assert!(!fits_i32_offsets([max, 1].into_iter()));
        assert!(!fits_i32_offsets([usize::MAX, 1].into_iter()));
    }
}
