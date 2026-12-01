// This file is part of LensKit.
// Copyright (C) 2018-2023 Boise State University.
// Copyright (C) 2023-2026 Drexel University.
// Licensed under the MIT license, see LICENSE.md for details.
// SPDX-License-Identifier: MIT

//! Arrow-based ID index.

use std::sync::Arc;
use std::{convert::Infallible, hash::Hash};

use arrow::array::ArrayRef;
use arrow_schema::DataType;
use pyo3::exceptions::PyValueError;
use pyo3::types::PyInt;
use pyo3::{
    exceptions::{PyOverflowError, PyTypeError},
    prelude::*,
};

use arrow::{
    array::{Array, ArrayData, ArrowPrimitiveType, AsArray, Int32Builder, make_array},
    datatypes::{Int16Type, Int32Type, Int64Type, UInt16Type, UInt32Type, UInt64Type},
    pyarrow::PyArrowType,
};

use crate::indirect::hashing::content_int::PrimitiveContentArray;
use crate::indirect::hashing::content_string::StringContentArray;
use crate::indirect::hashing::{IndirectHashTable, PositionLookup};

/// Arrow-based ID index.
///
/// This is similar to a Pandas `Index`, but it uses an Arrow array.
#[pyclass(module = "lenskit._accel.data")]
pub struct IDIndex {
    /// The array of IDs.
    ids: Arc<dyn Array>,

    /// Lookup table.
    index: Box<dyn PositionLookup + Sync + Send>,
}

/// Helper function for primitive array tables.
fn prim_tbl<T>(arr: &dyn Array) -> PyResult<Box<IndirectHashTable<PrimitiveContentArray<T>>>>
where
    T: ArrowPrimitiveType,
    T::Native: Hash
        + for<'a, 'py> FromPyObject<'a, 'py>
        + for<'a> IntoPyObject<'a, Target = PyInt, Output = Bound<'a, PyInt>, Error = Infallible>,
{
    let arr = PrimitiveContentArray::new(arr.as_primitive::<T>().clone());
    let tbl = IndirectHashTable::from_unique(arr)?;
    Ok(Box::new(tbl))
}

impl IDIndex {
    /// Create an empty ID index.
    fn empty() -> Self {
        IDIndex {
            ids: Arc::new(Int32Builder::new().finish()),
            index: Box::new(IndirectHashTable::<PrimitiveContentArray<Int32Type>>::default()),
        }
    }

    /// Create an ID index from an array of data.
    fn from_ids(ids: ArrayRef) -> PyResult<Self> {
        let index: Box<dyn PositionLookup + Sync + Send> = match ids.data_type() {
            DataType::Null if ids.is_empty() => return Ok(Self::empty()),
            DataType::Int16 => prim_tbl::<Int16Type>(&ids)?,
            DataType::UInt16 => prim_tbl::<UInt16Type>(&ids)?,
            DataType::Int32 => prim_tbl::<Int32Type>(&ids)?,
            DataType::UInt32 => prim_tbl::<UInt32Type>(&ids)?,
            DataType::Int64 => prim_tbl::<Int64Type>(&ids)?,
            DataType::UInt64 => prim_tbl::<UInt64Type>(&ids)?,
            DataType::Utf8 => Box::new(IndirectHashTable::from_unique(StringContentArray::new(
                ids.as_string::<i32>().clone(),
            ))?),
            DataType::LargeUtf8 => Box::new(IndirectHashTable::from_unique(
                StringContentArray::new(ids.as_string::<i64>().clone()),
            )?),
            DataType::Utf8View => Box::new(IndirectHashTable::from_unique(
                StringContentArray::new(ids.as_string_view().clone()),
            )?),
            DataType::Binary => Box::new(IndirectHashTable::from_unique(StringContentArray::new(
                ids.as_binary::<i32>().clone(),
            ))?),
            DataType::LargeBinary => Box::new(IndirectHashTable::from_unique(
                StringContentArray::new(ids.as_binary::<i64>().clone()),
            )?),
            DataType::BinaryView => Box::new(IndirectHashTable::from_unique(
                StringContentArray::new(ids.as_binary_view().clone()),
            )?),
            _ => {
                return Err(PyTypeError::new_err(format!(
                    "unsupported ID type {}",
                    ids.data_type()
                )));
            }
        };

        Ok(IDIndex { ids, index })
    }
}

#[pymethods]
impl IDIndex {
    /// Construct a new ID index.
    ///
    /// The elements **must** be unique.
    #[new]
    fn new(entity_ids: Option<PyArrowType<ArrayData>>) -> PyResult<Self> {
        if let Some(data) = entity_ids {
            let ids = make_array(data.0);
            if ids.null_count() > 0 {
                return Err(PyValueError::new_err(
                    "ID indexes do not support null values",
                ));
            }
            Self::from_ids(ids)
        } else {
            Ok(Self::empty())
        }
    }

    /// Look up a single index by ID.
    fn get_index<'py>(&self, py: Python<'py>, id: Bound<'py, PyAny>) -> PyResult<Option<u32>> {
        match self.index.lookup_value(py, id) {
            Ok(w) => Ok(w),
            Err(e)
                if e.is_instance_of::<PyTypeError>(py)
                    || e.is_instance_of::<PyOverflowError>(py) =>
            {
                Ok(None)
            }
            Err(e) => Err(e),
        }
    }

    /// Look up multiple indexes by ID.
    fn get_indexes<'py>(
        &self,
        py: Python<'py>,
        ids: Bound<'py, PyAny>,
    ) -> PyResult<PyArrowType<ArrayData>> {
        self.index
            .lookup_array(py, ids)
            .map(|a| a.into_data().into())
    }

    /// Get the ID array.
    fn id_array(&self) -> PyArrowType<ArrayData> {
        self.ids.to_data().into()
    }

    /// Get the length of the array.
    fn __len__(&self) -> usize {
        self.ids.len()
    }
}
