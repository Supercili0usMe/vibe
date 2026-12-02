use std::any::Any;
use std::cell::Cell;
use std::ffi::{c_char, c_int, c_void, CStr};
use std::marker::PhantomData;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::ptr::NonNull;

use crate::{Error, Result, Token, FRAME_SAMPLES};

#[repr(C)]
struct RawModel {
    _private: [u8; 0],
}

#[repr(C)]
struct RawToken {
    id: i32,
    frame: i32,
}

extern "C" {
    fn vibe_gigaam_load(
        path: *const c_char,
        use_gpu: c_int,
        out: *mut *mut RawModel,
        error: *mut c_char,
        error_capacity: usize,
    ) -> c_int;
    fn vibe_gigaam_free(model: *mut RawModel);
    fn vibe_gigaam_on_gpu(model: *const RawModel) -> c_int;
    fn vibe_gigaam_run(
        model: *mut RawModel,
        samples: *const f32,
        sample_count: usize,
        threads: c_int,
        should_abort: Option<unsafe extern "C" fn(*mut c_void) -> c_int>,
        abort_data: *mut c_void,
        error: *mut c_char,
        error_capacity: usize,
    ) -> c_int;
    fn vibe_gigaam_tokens(model: *const RawModel, out: *mut *const RawToken) -> usize;
}

/// A uniquely owned native model. All inference and token copying require an
/// exclusive Rust borrow; no native pointer or borrowed token buffer escapes.
pub(crate) struct NativeModel {
    pointer: NonNull<RawModel>,
    _not_sync: PhantomData<Cell<()>>,
}

// The backend may move between threads, but it is never accessed concurrently.
// Native callbacks run serially on the thread invoking `run` and are not kept.
unsafe impl Send for NativeModel {}

impl Drop for NativeModel {
    fn drop(&mut self) {
        unsafe { vibe_gigaam_free(self.pointer.as_ptr()) };
    }
}

impl NativeModel {
    pub(crate) fn load(path: &CStr, use_gpu: bool) -> Result<Self> {
        let mut pointer = std::ptr::null_mut();
        let mut error = [0; 2048];
        let status = unsafe {
            vibe_gigaam_load(
                path.as_ptr(),
                i32::from(use_gpu),
                &mut pointer,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            if !pointer.is_null() {
                unsafe { vibe_gigaam_free(pointer) };
            }
            return Err(native_error(status, &error, true));
        }
        Ok(Self {
            pointer: NonNull::new(pointer).ok_or_else(|| Error::Internal("successful load returned a null model".into()))?,
            _not_sync: PhantomData,
        })
    }

    pub(crate) fn on_gpu(&self) -> bool {
        unsafe { vibe_gigaam_on_gpu(self.pointer.as_ptr()) != 0 }
    }

    pub(crate) fn run(&mut self, samples: &[f32], threads: i32, should_abort: &mut dyn FnMut() -> bool) -> Result<Vec<Token>> {
        let mut abort = AbortState {
            callback: should_abort,
            panic: None,
            aborted: false,
        };
        if abort.poll() {
            abort.finish()?;
        }
        let mut error = [0; 2048];
        let status = unsafe {
            vibe_gigaam_run(
                self.pointer.as_ptr(),
                samples.as_ptr(),
                samples.len(),
                threads,
                Some(check_abort),
                (&mut abort as *mut AbortState<'_>).cast(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        // A panic is resumed only after every native frame has returned. The
        // callback was never allowed to unwind through C++, including on abort.
        abort.finish()?;
        if status != 0 {
            return Err(native_error(status, &error, false));
        }

        let mut pointer = std::ptr::null();
        let count = unsafe { vibe_gigaam_tokens(self.pointer.as_ptr(), &mut pointer) };
        if count == 0 {
            return Ok(Vec::new());
        }
        if pointer.is_null() || count > isize::MAX as usize / std::mem::size_of::<RawToken>() {
            return Err(Error::Internal("native engine returned an invalid token buffer".into()));
        }
        let raw = unsafe { std::slice::from_raw_parts(pointer, count) };
        let max_frames = samples.len().div_ceil(FRAME_SAMPLES);
        let mut previous = 0;
        raw.iter()
            .map(|token| {
                let id =
                    u32::try_from(token.id).map_err(|_| Error::Internal("native engine returned a negative token id".into()))?;
                let frame = usize::try_from(token.frame)
                    .map_err(|_| Error::Internal("native engine returned a negative token frame".into()))?;
                if frame < previous || frame >= max_frames {
                    return Err(Error::Internal(
                        "native token timestamps are not monotonic or exceed the audio".into(),
                    ));
                }
                previous = frame;
                Ok(Token { id, frame })
            })
            .collect()
    }
}

struct AbortState<'a> {
    callback: &'a mut dyn FnMut() -> bool,
    panic: Option<Box<dyn Any + Send>>,
    aborted: bool,
}

impl AbortState<'_> {
    fn poll(&mut self) -> bool {
        if self.aborted {
            return true;
        }
        match catch_unwind(AssertUnwindSafe(&mut self.callback)) {
            Ok(aborted) => self.aborted = aborted,
            Err(panic) => {
                self.panic = Some(panic);
                self.aborted = true;
            }
        }
        self.aborted
    }

    fn finish(&mut self) -> Result<()> {
        if let Some(panic) = self.panic.take() {
            resume_unwind(panic);
        }
        if self.aborted {
            return Err(Error::Aborted);
        }
        Ok(())
    }
}

unsafe extern "C" fn check_abort(data: *mut c_void) -> c_int {
    // The pointer is a stack-owned AbortState, live for exactly the synchronous
    // native run. Native code calls it only on this thread, and never retains it.
    let state = &mut *data.cast::<AbortState<'_>>();
    i32::from(state.poll())
}

fn native_error(status: i32, error: &[c_char], loading: bool) -> Error {
    let bytes = error
        .iter()
        .take_while(|&&value| value != 0)
        .map(|&value| value as u8)
        .collect::<Vec<_>>();
    let message = if bytes.is_empty() {
        format!("native status {status}")
    } else {
        String::from_utf8_lossy(&bytes).into_owned()
    };
    match status {
        1 if loading => Error::InvalidMetadata { key: "native", message },
        1 => Error::InvalidAudio(message),
        2 => Error::Load(message),
        3 => Error::Backend(message),
        4 => Error::Aborted,
        _ => Error::Internal(message),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancellation_latches_without_polling_the_closure_again() {
        let mut calls = 0;
        let mut callback = || {
            calls += 1;
            true
        };
        let mut state = AbortState {
            callback: &mut callback,
            panic: None,
            aborted: false,
        };
        let pointer = (&mut state as *mut AbortState<'_>).cast();
        assert_eq!(unsafe { check_abort(pointer) }, 1);
        assert_eq!(unsafe { check_abort(pointer) }, 1);
        assert!(matches!(state.finish(), Err(Error::Aborted)));
        assert_eq!(calls, 1);
    }

    #[test]
    fn callback_panic_stays_inside_rust_until_native_has_returned() {
        let mut callback = || -> bool { panic!("callback failure") };
        let mut state = AbortState {
            callback: &mut callback,
            panic: None,
            aborted: false,
        };
        let pointer = (&mut state as *mut AbortState<'_>).cast();
        assert_eq!(unsafe { check_abort(pointer) }, 1);
        assert!(state.panic.is_some());
        assert!(catch_unwind(AssertUnwindSafe(|| state.finish())).is_err());
    }
}
