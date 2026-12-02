use std::ffi::{CStr, CString};
use std::path::Path;
use std::ptr::NonNull;

use crate::{sys, Error, Result, FRAME_SAMPLES, SAMPLE_RATE};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelInfo {
    pub architecture: String,
    pub variant: String,
    pub head_kind: String,
    pub languages: Vec<String>,
    pub language_detection: bool,
}

/// Metadata ownership is independent of the native model and never allocates
/// tensor data. Type checks precede every GGUF getter, whose C API otherwise
/// asserts on a mismatched value type.
pub(crate) struct Gguf(NonNull<sys::gguf_context>);

impl Drop for Gguf {
    fn drop(&mut self) {
        unsafe { sys::gguf_free(self.0.as_ptr()) };
    }
}

pub(crate) fn path_string(path: &Path) -> Result<CString> {
    CString::new(path.to_str().ok_or(Error::InvalidPath)?).map_err(|_| Error::InvalidPath)
}

impl Gguf {
    pub(crate) fn open(path: &CStr) -> Result<Self> {
        let context = unsafe {
            sys::gguf_init_from_file(
                path.as_ptr(),
                sys::gguf_init_params {
                    no_alloc: true,
                    ctx: std::ptr::null_mut(),
                },
            )
        };
        NonNull::new(context)
            .map(Self)
            .ok_or_else(|| Error::Load(path.to_string_lossy().into_owned()))
    }

    fn key(&self, key: &'static str, kind: sys::gguf_type) -> Result<i64> {
        let name = CString::new(key).expect("static GGUF key has no NUL");
        let id = unsafe { sys::gguf_find_key(self.0.as_ptr(), name.as_ptr()) };
        if id < 0 {
            return Err(Error::MissingMetadata(key));
        }
        let actual = unsafe { sys::gguf_get_kv_type(self.0.as_ptr(), id) };
        if actual != kind {
            return Err(invalid(key, format!("expected value type {kind}, found {actual}")));
        }
        Ok(id)
    }

    pub(crate) fn string(&self, key: &'static str) -> Result<String> {
        let id = self.key(key, sys::gguf_type_GGUF_TYPE_STRING)?;
        let value = unsafe { sys::gguf_get_val_str(self.0.as_ptr(), id) };
        read_string(value, key)
    }

    pub(crate) fn uint(&self, key: &'static str) -> Result<u32> {
        let id = self.key(key, sys::gguf_type_GGUF_TYPE_UINT32)?;
        Ok(unsafe { sys::gguf_get_val_u32(self.0.as_ptr(), id) })
    }

    pub(crate) fn boolean(&self, key: &'static str) -> Result<bool> {
        let id = self.key(key, sys::gguf_type_GGUF_TYPE_BOOL)?;
        Ok(unsafe { sys::gguf_get_val_bool(self.0.as_ptr(), id) })
    }

    fn array(&self, key: &'static str, kind: sys::gguf_type) -> Result<(i64, usize)> {
        let id = self.key(key, sys::gguf_type_GGUF_TYPE_ARRAY)?;
        let actual = unsafe { sys::gguf_get_arr_type(self.0.as_ptr(), id) };
        if actual != kind {
            return Err(invalid(key, format!("expected array element type {kind}, found {actual}")));
        }
        Ok((id, unsafe { sys::gguf_get_arr_n(self.0.as_ptr(), id) }))
    }

    pub(crate) fn strings(&self, key: &'static str) -> Result<Vec<String>> {
        let (id, count) = self.array(key, sys::gguf_type_GGUF_TYPE_STRING)?;
        (0..count)
            .map(|index| read_string(unsafe { sys::gguf_get_arr_str(self.0.as_ptr(), id, index) }, key))
            .collect()
    }

    pub(crate) fn ints(&self, key: &'static str) -> Result<Vec<i32>> {
        let (id, count) = self.array(key, sys::gguf_type_GGUF_TYPE_INT32)?;
        if count == 0 {
            return Ok(Vec::new());
        }
        if count > isize::MAX as usize / std::mem::size_of::<i32>() {
            return Err(invalid(key, "array is too large"));
        }
        let values = unsafe { sys::gguf_get_arr_data(self.0.as_ptr(), id) }.cast::<i32>();
        if values.is_null() {
            return Err(invalid(key, "null array data"));
        }
        Ok(unsafe { std::slice::from_raw_parts(values, count) }.to_vec())
    }

    pub(crate) fn info(&self) -> Result<ModelInfo> {
        let architecture = self.expect_string("general.architecture", "gigaam")?;
        let variant = self.expect_string("stt.variant", "gigaam-v4-e2e-rnnt")?;
        let head_kind = self.expect_string("stt.gigaam.head_kind", "rnnt")?;
        self.expect_string("stt.gigaam.encoder.type", "zapformer")?;
        let languages = self.strings("general.languages")?;
        if languages.len() != 2 || !languages.iter().any(|value| value == "ru") || !languages.iter().any(|value| value == "en") {
            return Err(invalid("general.languages", "expected the validated Russian/English model"));
        }
        if self.boolean("stt.capability.lang_detect")? {
            return Err(invalid("stt.capability.lang_detect", "this model does not detect language"));
        }
        let sample_rate = self.uint("stt.frontend.sample_rate")?;
        let hop = self.uint("stt.frontend.hop_length")?;
        let subsampling = self.uint("stt.gigaam.encoder.subsampling_factor")?;
        if sample_rate != SAMPLE_RATE as u32 || hop != 160 || subsampling != 4 {
            return Err(invalid(
                "stt.frontend.sample_rate",
                format!(
                    "expected 16000 Hz and {FRAME_SAMPLES} samples per encoder frame; found {sample_rate}/{hop}/{subsampling}"
                ),
            ));
        }
        Ok(ModelInfo {
            architecture,
            variant,
            head_kind,
            languages,
            language_detection: false,
        })
    }

    fn expect_string(&self, key: &'static str, expected: &str) -> Result<String> {
        let value = self.string(key)?;
        if value != expected {
            return Err(invalid(key, format!("expected {expected:?}, found {value:?}")));
        }
        Ok(value)
    }
}

fn read_string(value: *const std::ffi::c_char, key: &'static str) -> Result<String> {
    if value.is_null() {
        return Err(invalid(key, "null string"));
    }
    unsafe { CStr::from_ptr(value) }
        .to_str()
        .map(str::to_owned)
        .map_err(|_| invalid(key, "string is not valid UTF-8"))
}

pub(crate) fn invalid(key: &'static str, message: impl Into<String>) -> Error {
    Error::InvalidMetadata {
        key,
        message: message.into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> Gguf {
        let context = Gguf(NonNull::new(unsafe { sys::gguf_init_empty() }).unwrap());
        for (key, value) in [
            ("general.architecture", "gigaam"),
            ("stt.variant", "gigaam-v4-e2e-rnnt"),
            ("stt.gigaam.head_kind", "rnnt"),
            ("stt.gigaam.encoder.type", "zapformer"),
        ] {
            set_string(&context, key, value);
        }
        let languages = [CString::new("ru").unwrap(), CString::new("en").unwrap()];
        let mut pointers = languages.iter().map(|value| value.as_ptr()).collect::<Vec<_>>();
        unsafe {
            sys::gguf_set_arr_str(
                context.0.as_ptr(),
                c"general.languages".as_ptr(),
                pointers.as_mut_ptr(),
                pointers.len(),
            );
            sys::gguf_set_val_bool(context.0.as_ptr(), c"stt.capability.lang_detect".as_ptr(), false);
            sys::gguf_set_val_u32(context.0.as_ptr(), c"stt.frontend.sample_rate".as_ptr(), 16_000);
            sys::gguf_set_val_u32(context.0.as_ptr(), c"stt.frontend.hop_length".as_ptr(), 160);
            sys::gguf_set_val_u32(context.0.as_ptr(), c"stt.gigaam.encoder.subsampling_factor".as_ptr(), 4);
        }
        context
    }

    fn set_string(context: &Gguf, key: &str, value: &str) {
        let key = CString::new(key).unwrap();
        let value = CString::new(value).unwrap();
        unsafe { sys::gguf_set_val_str(context.0.as_ptr(), key.as_ptr(), value.as_ptr()) };
    }

    #[test]
    fn reads_metadata_without_weights() {
        let info = fixture().info().unwrap();
        assert_eq!(info.variant, "gigaam-v4-e2e-rnnt");
        assert_eq!(info.languages, ["ru", "en"]);
        assert!(!info.language_detection);
    }

    #[test]
    fn rejects_unvalidated_variants_and_encoder() {
        for (key, value) in [
            ("stt.variant", "gigaam-v4-raw-rnnt"),
            ("stt.gigaam.head_kind", "ctc"),
            ("stt.gigaam.encoder.type", "conformer"),
        ] {
            let context = fixture();
            set_string(&context, key, value);
            assert!(matches!(context.info(), Err(Error::InvalidMetadata { .. })));
        }
    }

    #[test]
    fn rejects_wrong_types_before_calling_asserting_gguf_getters() {
        let context = fixture();
        unsafe { sys::gguf_set_val_u32(context.0.as_ptr(), c"stt.gigaam.head_kind".as_ptr(), 1) };
        assert!(matches!(
            context.info(),
            Err(Error::InvalidMetadata {
                key: "stt.gigaam.head_kind",
                ..
            })
        ));
        let context = fixture();
        set_string(&context, "general.languages", "ru,en");
        assert!(matches!(
            context.info(),
            Err(Error::InvalidMetadata {
                key: "general.languages",
                ..
            })
        ));
    }

    #[test]
    fn rejects_false_detection_and_timestamp_contracts() {
        let context = fixture();
        unsafe { sys::gguf_set_val_bool(context.0.as_ptr(), c"stt.capability.lang_detect".as_ptr(), true) };
        assert!(context.info().is_err());
        let context = fixture();
        unsafe { sys::gguf_set_val_u32(context.0.as_ptr(), c"stt.frontend.hop_length".as_ptr(), 80) };
        assert!(context.info().is_err());
    }
}
