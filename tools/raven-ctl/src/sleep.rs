//! Aggregate sleep guard: keep system awake while any managed lane has work in flight.
pub const ES_CONTINUOUS: u32 = 0x8000_0000;
pub const ES_SYSTEM_REQUIRED: u32 = 0x0000_0001;

pub fn desired_flags(busy: bool) -> u32 {
    if busy {
        ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    } else {
        ES_CONTINUOUS
    }
}

/// Call from one long-lived thread (execution state is per-thread).
#[derive(Default)]
pub struct SleepGuard {
    last: Option<bool>,
}

impl SleepGuard {
    /// Returns flags applied, or None when unchanged.
    pub fn update(&mut self, busy: bool) -> Option<u32> {
        if self.last == Some(busy) {
            return None;
        }
        let f = desired_flags(busy);
        if !apply(f) {
            return None; // cache only successful calls so a failure is retried
        }
        self.last = Some(busy);
        Some(f)
    }
}

impl Drop for SleepGuard {
    fn drop(&mut self) {
        if self.last == Some(true) {
            apply(desired_flags(false));
        }
    }
}

#[cfg(windows)]
fn apply(f: u32) -> bool {
    unsafe { windows_sys::Win32::System::Power::SetThreadExecutionState(f) != 0 }
}
#[cfg(not(windows))]
fn apply(_f: u32) -> bool {
    true
}
