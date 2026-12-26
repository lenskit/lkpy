// This file is part of LensKit.
// Copyright (C) 2018-2023 Boise State University.
// Copyright (C) 2023-2026 Drexel University.
// Licensed under the MIT license, see LICENSE.md for details.
// SPDX-License-Identifier: MIT

use arrow::array::{ArrayData, AsArray, downcast_integer_array, make_array};
use arrow::datatypes::DataType;
use arrow::pyarrow::PyArrowType;
use hashbrown::HashSet;
use pyo3::{
    exceptions::{PyTypeError, PyValueError},
    prelude::*,
};

use crate::indirect::hashing::{IDHasher, content_string::BytesAccess};

type ByteSet = HashSet<Box<[u8]>, IDHasher>;

fn add_bytes(set: &mut ByteSet, ids: &dyn BytesAccess) {
    for i in 0..ids.len() {
        set.get_or_insert_with(ids.value(i), |v| v.into());
    }
}

/// Streaming distinct IDs. Own only new values, never the source arrays.
#[pyclass(module = "lenskit._accel.data")]
#[derive(Default)]
pub struct IDSet {
    // A common domain for all signed and unsigned Arrow integer widths.
    integers: HashSet<i128, IDHasher>,
    strings: ByteSet,
    binary: ByteSet,
}

#[pymethods]
impl IDSet {
    #[new]
    fn new() -> Self {
        Self::default()
    }

    fn update(&mut self, ids: PyArrowType<ArrayData>) -> PyResult<()> {
        let ids = make_array(ids.0);
        let ids = ids.as_ref();
        if ids.null_count() > 0 {
            return Err(PyValueError::new_err("ID sets do not support null values"));
        }
        downcast_integer_array! {
            ids => {
                for &id in ids.values() {
                    self.integers.insert(i128::from(id));
                }
            }
            DataType::Null => (),
            DataType::Utf8 => add_bytes(&mut self.strings, ids.as_string::<i32>()),
            DataType::LargeUtf8 => add_bytes(&mut self.strings, ids.as_string::<i64>()),
            DataType::Utf8View => add_bytes(&mut self.strings, ids.as_string_view()),
            DataType::Binary => add_bytes(&mut self.binary, ids.as_binary::<i32>()),
            DataType::LargeBinary => add_bytes(&mut self.binary, ids.as_binary::<i64>()),
            DataType::BinaryView => add_bytes(&mut self.binary, ids.as_binary_view()),
            DataType::FixedSizeBinary(_) => add_bytes(&mut self.binary, ids.as_fixed_size_binary()),
            dt => return Err(PyTypeError::new_err(format!("unsupported ID type {dt}"))),
        }
        Ok(())
    }

    // A Python sequence may mix ID types that cannot share one Arrow array.
    fn update_values(&mut self, ids: &Bound<'_, PyAny>) -> PyResult<()> {
        for item in ids.try_iter()? {
            let item = item?;
            if let Ok(n) = item.extract::<i128>() {
                self.integers.insert(n);
            } else if let Ok(s) = item.extract::<&str>() {
                self.strings.get_or_insert_with(s.as_bytes(), |v| v.into());
            } else {
                self.binary
                    .get_or_insert_with(item.extract::<&[u8]>()?, |v| v.into());
            }
        }
        Ok(())
    }

    fn __len__(&self) -> usize {
        self.integers.len() + self.strings.len() + self.binary.len()
    }
}
