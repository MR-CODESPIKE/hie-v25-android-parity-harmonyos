//! Read-only memory map (Linux and Android), with no crates.
use std::{ffi::c_void, fs::File, io, os::fd::AsRawFd, ptr};

extern "C" {
    fn mmap(a: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: isize) -> *mut c_void;
    fn munmap(a: *mut c_void, len: usize) -> i32;
}

pub struct Map {
    ptr: *mut c_void,
    len: usize,
}

impl Map {
    pub fn open(path: &str) -> io::Result<Map> {
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        if len == 0 || len > isize::MAX as u64 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad model size"));
        }
        let len = len as usize;
        // SAFETY: PROT_READ (1) + MAP_PRIVATE (2) mapping of an open file.
        let ptr = unsafe { mmap(ptr::null_mut(), len, 1, 2, file.as_raw_fd(), 0) };
        if ptr as isize == -1 {
            return Err(io::Error::last_os_error());
        }
        Ok(Map { ptr, len })
    }

    pub fn bytes(&self) -> &[u8] {
        // SAFETY: the mapping lives as long as self.
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
    }
}

impl Drop for Map {
    fn drop(&mut self) {
        // SAFETY: ptr and len come from a successful mmap.
        unsafe { munmap(self.ptr, self.len) };
    }
}
