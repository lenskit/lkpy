// This file is part of LensKit.
// Copyright (C) 2018-2023 Boise State University.
// Copyright (C) 2023-2026 Drexel University.
// Licensed under the MIT license, see LICENSE.md for details.
// SPDX-License-Identifier: MIT

//! Support for working with IDs and ID arrays.

use std::sync::Arc;

use arrow::array::{ArrayRef, BinaryViewBuilder, FixedSizeBinaryBuilder, NullArray};
use arrow::{
    array::{ArrayData, Int32Builder, Int64Builder, StringBuilder},
    pyarrow::PyArrowType,
};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyList};
use uuid::Uuid;

use crate::errors::PythonizeError;

/// Convert a sequence of IDs into an array.
#[pyfunction]
pub fn id_array<'py>(_py: Python<'py>, ids: Bound<'py, PyAny>) -> PyResult<PyArrowType<ArrayData>> {
    let len = ids.len().unwrap_or(1024);
    let mut accum = AccumBox::with_capacity(len);
    if let Ok(list) = ids.extract::<Bound<'py, PyList>>() {
        for id in list.iter() {
            accum.append(id)?;
        }
    } else if let Ok(iter) = ids.try_iter() {
        for id in iter {
            accum.append(id?)?;
        }
    } else {
        return Err(PyTypeError::new_err("unsupported ID sequence type"));
    }
    let array = accum.finish();
    Ok(array.to_data().into())
}

/// Accumulate IDs into an array of IDs.
trait IdArrayAccumulator {
    fn append<'py>(
        &mut self,
        id: Bound<'py, PyAny>,
    ) -> PyResult<Option<Box<dyn IdArrayAccumulator>>>;
    fn finish(&mut self) -> ArrayRef;
}

struct AccumBox {
    accum: Box<dyn IdArrayAccumulator>,
}

impl AccumBox {
    fn with_capacity(size: usize) -> Self {
        let accum = EmptyAccumulator::with_capacity(size);
        Self {
            accum: Box::new(accum),
        }
    }
}

impl IdArrayAccumulator for AccumBox {
    fn append<'py>(
        &mut self,
        id: Bound<'py, PyAny>,
    ) -> PyResult<Option<Box<dyn IdArrayAccumulator>>> {
        if id.is_none() {
            return Err(PyValueError::new_err("None is not a valid ID"));
        }
        if id.is_instance_of::<PyFloat>() {
            return Err(PyTypeError::new_err(
                "floating-point values are not valid IDs",
            ));
        }
        if let Some(accum) = self.accum.append(id)? {
            self.accum = accum;
        }
        Ok(None)
    }

    fn finish(&mut self) -> ArrayRef {
        self.accum.finish()
    }
}

struct EmptyAccumulator {
    size: usize,
}

impl EmptyAccumulator {
    fn with_capacity(size: usize) -> Self {
        Self { size }
    }
}

impl IdArrayAccumulator for EmptyAccumulator {
    fn append<'py>(
        &mut self,
        id: Bound<'py, PyAny>,
    ) -> PyResult<Option<Box<dyn IdArrayAccumulator>>> {
        let accum: Box<dyn IdArrayAccumulator> = if let Ok(n) = id.extract::<i32>() {
            let mut accum = Int32Builder::with_capacity(self.size);
            accum.append_value(n);
            Box::new(Int32IdAccumulator { accum })
        } else if let Ok(n) = id.extract::<i64>() {
            let mut accum = Int64Builder::with_capacity(self.size);
            accum.append_value(n);
            Box::new(Int64IdAccumulator { accum })
        } else if let Ok(_) = id.extract::<Uuid>() {
            let mut builder = UUIDAccumulator::with_capacity(self.size);
            builder.append(id)?;
            Box::new(builder)
        } else if let Ok(s) = id.extract::<&str>() {
            let mut accum = StringBuilder::with_capacity(self.size, self.size * 16);
            accum.append_value(s);
            Box::new(StringAccumulator { accum })
        } else if let Ok(b) = id.extract::<&[u8]>() {
            let mut accum = BinaryViewBuilder::with_capacity(self.size);
            accum.append_value(b);
            Box::new(BinAccumulator { accum })
        } else {
            return Err(PyTypeError::new_err(format!(
                "unsupported type: {}",
                id.get_type()
            )));
        };
        Ok(Some(accum))
    }

    fn finish(&mut self) -> ArrayRef {
        let accum = NullArray::new(0);
        Arc::new(accum)
    }
}

struct Int32IdAccumulator {
    accum: Int32Builder,
}

impl IdArrayAccumulator for Int32IdAccumulator {
    fn append<'py>(
        &mut self,
        id: Bound<'py, PyAny>,
    ) -> PyResult<Option<Box<dyn IdArrayAccumulator>>> {
        if let Ok(n) = id.extract::<i32>() {
            self.accum.append_value(n);
            Ok(None)
        } else if let Ok(n) = id.extract::<i64>() {
            let mut accum = Int64Builder::with_capacity(self.accum.capacity());
            let current = self.accum.finish();
            for val in current.into_iter() {
                accum.append_value(val.unwrap() as i64);
            }
            accum.append_value(n);
            Ok(Some(Box::new(Int64IdAccumulator { accum })))
        } else if let Ok(s) = id.extract::<&str>() {
            let mut accum =
                StringBuilder::with_capacity(self.accum.capacity(), self.accum.capacity() * 8);
            let current = self.accum.finish();
            for val in current.into_iter() {
                accum.append_value(&val.unwrap().to_string());
            }
            accum.append_value(s);
            Ok(Some(Box::new(StringAccumulator { accum })))
        } else {
            Err(PyTypeError::new_err(format!(
                "unsupported type: {}",
                id.get_type()
            )))
        }
    }

    fn finish(&mut self) -> ArrayRef {
        Arc::new(self.accum.finish())
    }
}

struct Int64IdAccumulator {
    accum: Int64Builder,
}

impl IdArrayAccumulator for Int64IdAccumulator {
    fn append<'py>(
        &mut self,
        id: Bound<'py, PyAny>,
    ) -> PyResult<Option<Box<dyn IdArrayAccumulator>>> {
        if let Ok(n) = id.extract::<i64>() {
            self.accum.append_value(n);
            Ok(None)
        } else if let Ok(s) = id.extract::<&str>() {
            let mut accum =
                StringBuilder::with_capacity(self.accum.capacity(), self.accum.capacity() * 8);
            let current = self.accum.finish();
            for val in current.into_iter() {
                accum.append_value(&val.unwrap().to_string());
            }
            accum.append_value(s);
            Ok(Some(Box::new(StringAccumulator { accum })))
        } else {
            Err(PyTypeError::new_err(format!(
                "unsupported type: {}",
                id.get_type()
            )))
        }
    }

    fn finish(&mut self) -> ArrayRef {
        Arc::new(self.accum.finish())
    }
}

struct StringAccumulator {
    accum: StringBuilder,
}

impl IdArrayAccumulator for StringAccumulator {
    fn append<'py>(
        &mut self,
        id: Bound<'py, PyAny>,
    ) -> PyResult<Option<Box<dyn IdArrayAccumulator>>> {
        if let Ok(s) = id.extract::<&str>() {
            self.accum.append_value(s);
            Ok(None)
        } else if let Ok(bs) = id.extract::<&[u8]>() {
            let mut accum = BinaryViewBuilder::with_capacity(self.accum.values_capacity());
            let array = self.accum.finish();
            for s in array.into_iter() {
                accum.append_value(s.unwrap().as_bytes());
            }
            accum.append_value(bs);
            Ok(Some(Box::new(BinAccumulator { accum })))
        } else {
            self.accum.append_value(id.str()?.to_str()?);
            Ok(None)
        }
    }

    fn finish(&mut self) -> ArrayRef {
        Arc::new(self.accum.finish())
    }
}

struct BinAccumulator {
    accum: BinaryViewBuilder,
}

impl IdArrayAccumulator for BinAccumulator {
    fn append<'py>(
        &mut self,
        id: Bound<'py, PyAny>,
    ) -> PyResult<Option<Box<dyn IdArrayAccumulator>>> {
        if let Ok(b) = id.extract::<&[u8]>() {
            self.accum.append_value(b);
            Ok(None)
        } else if let Ok(s) = id.extract::<&str>() {
            self.accum.append_value(s.as_bytes());
            Ok(None)
        } else {
            Err(PyTypeError::new_err("unsupported mixed type"))
        }
    }

    fn finish(&mut self) -> ArrayRef {
        Arc::new(self.accum.finish())
    }
}

struct UUIDAccumulator {
    accum: FixedSizeBinaryBuilder,
}

impl UUIDAccumulator {
    fn with_capacity(size: usize) -> Self {
        let accum = FixedSizeBinaryBuilder::with_capacity(size, 16);
        Self { accum }
    }
}

impl IdArrayAccumulator for UUIDAccumulator {
    fn append<'py>(
        &mut self,
        id: Bound<'py, PyAny>,
    ) -> PyResult<Option<Box<dyn IdArrayAccumulator>>> {
        if let Ok(u) = id.extract::<Uuid>() {
            self.accum
                .append_value(&u.as_bytes())
                .pythonize_err::<_, PyRuntimeError>("invalid UUID")?;
            Ok(None)
        } else {
            let mut accum =
                StringBuilder::with_capacity(self.accum.capacity(), self.accum.capacity() * 8);
            let current = self.accum.finish();
            for val in current.into_iter() {
                let uuid = Uuid::from_slice(val.unwrap()).unwrap();
                accum.append_value(uuid.to_string());
            }
            let mut accum = StringAccumulator { accum };
            accum.append(id)?;
            Ok(Some(Box::new(accum)))
        }
    }

    fn finish(&mut self) -> ArrayRef {
        Arc::new(self.accum.finish())
    }
}
