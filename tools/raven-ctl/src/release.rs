//! Immutable, space-free release registry under `<root>\releases\<version>\`.
use crate::state::atomic_write;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Manifest {
    pub version: String,
    pub python_venv: String,
    pub skillpack_exe: String,
    pub files: BTreeMap<String, String>, // rel path -> sha256
}

pub fn valid_version(v: &str) -> bool {
    // ^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$ and no `..` (also rules out `.` / `..`).
    v.len() <= 64
        && v.chars().next().map_or(false, |c| c.is_ascii_alphanumeric())
        && v.chars().all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '-' || c == '_')
        && !v.contains("..")
}

#[cfg(windows)]
fn is_reparse(md: &std::fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt;
    md.file_attributes() & 0x0400 != 0 // FILE_ATTRIBUTE_REPARSE_POINT (junctions, symlinks)
}
#[cfg(not(windows))]
fn is_reparse(_: &std::fs::Metadata) -> bool {
    false
}

/// Reject links/junctions at every component from `dir` down to `dir/rel`, then require the
/// canonical target to stay under the canonical release dir.
pub fn ensure_contained(dir: &Path, rel: &str) -> Result<PathBuf, String> {
    let chain = |p: &Path, what: &str| -> Result<(), String> {
        let md = std::fs::symlink_metadata(p).map_err(|e| format!("{what}: {e}"))?;
        if md.file_type().is_symlink() || is_reparse(&md) {
            return Err(format!("link in release: {what}"));
        }
        Ok(())
    };
    chain(dir, ".")?;
    let mut cur = dir.to_path_buf();
    if !rel.is_empty() {
        if !safe_rel(rel) {
            return Err(format!("manifest path escapes release: {rel}"));
        }
        for c in rel.split('/') {
            cur.push(c);
            chain(&cur, rel)?;
        }
    }
    let (croot, ctarget) = (
        std::fs::canonicalize(dir).map_err(|e| e.to_string())?,
        std::fs::canonicalize(&cur).map_err(|e| format!("{rel}: {e}"))?,
    );
    if !ctarget.starts_with(&croot) {
        return Err(format!("path escapes release: {rel}"));
    }
    Ok(cur)
}

/// Walk `root` -> `root/<rel>` (rel is `/`-separated, validated by the caller) rejecting every
/// symlink/reparse point (including `root` itself), then require canonical containment in the
/// canonical `root`. A symlinked `releases` dir therefore cannot redirect canonical paths together.
pub fn ensure_contained_from(root: &Path, rel: &str) -> Result<PathBuf, String> {
    let chain = |p: &Path| -> Result<(), String> {
        let md = std::fs::symlink_metadata(p).map_err(|e| format!("{}: {e}", p.display()))?;
        if md.file_type().is_symlink() || is_reparse(&md) {
            return Err(format!("link in ctl root path: {}", p.display()));
        }
        Ok(())
    };
    chain(root)?;
    let mut cur = root.to_path_buf();
    for c in rel.split('/').filter(|_| !rel.is_empty()) {
        if c.is_empty() || c == "." || c == ".." || c.contains(':') || c.contains('\\') {
            return Err(format!("unsafe path component in {rel}"));
        }
        cur.push(c);
        chain(&cur)?;
    }
    let croot = std::fs::canonicalize(root).map_err(|e| e.to_string())?;
    let ctarget = std::fs::canonicalize(&cur).map_err(|e| format!("{rel}: {e}"))?;
    if !ctarget.starts_with(&croot) {
        return Err(format!("path escapes ctl root: {rel}"));
    }
    Ok(cur)
}

pub fn release_dir(root: &Path, v: &str) -> PathBuf {
    root.join("releases").join(v)
}

fn sha_file(p: &Path) -> std::io::Result<String> {
    use std::io::Read;
    let mut r = std::io::BufReader::with_capacity(64 * 1024, std::fs::File::open(p)?);
    let (mut h, mut buf) = (Sha256::new(), vec![0u8; 64 * 1024]);
    loop {
        let n = r.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(hex::encode(h.finalize()))
}

/// Reject a link/junction at EVERY component of `p`, from the filesystem root down (so a linked
/// ancestor cannot redirect a later `canonicalize`).
pub fn walk_ancestors(p: &Path) -> Result<(), String> {
    let abs = std::path::absolute(p).map_err(|e| format!("{}: {e}", p.display()))?;
    let mut cur = PathBuf::new();
    for c in abs.components() {
        cur.push(c);
        if matches!(c, std::path::Component::Prefix(_)) {
            continue; // `C:` alone is not a path; the following RootDir component covers it
        }
        let md = std::fs::symlink_metadata(&cur).map_err(|e| format!("{}: {e}", cur.display()))?;
        if md.file_type().is_symlink() || is_reparse(&md) {
            return Err(format!("link in release source path: {}", cur.display()));
        }
    }
    Ok(())
}

/// Reject any symlink/reparse point (junctions included) in `p` (the root itself and every
/// descendant), and require every entry's canonical path to stay under the canonical root.
fn verify_source_tree(root: &Path) -> Result<(), String> {
    fn link_free(p: &Path) -> Result<std::fs::Metadata, String> {
        let md = std::fs::symlink_metadata(p).map_err(|e| format!("{}: {e}", p.display()))?;
        if md.file_type().is_symlink() || is_reparse(&md) {
            return Err(format!("refusing link in release source: {}", p.display()));
        }
        Ok(md)
    }
    fn walk(croot: &Path, dir: &Path) -> Result<(), String> {
        for e in std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))? {
            let p = e.map_err(|e| e.to_string())?.path();
            let md = link_free(&p)?;
            let c = std::fs::canonicalize(&p).map_err(|e| format!("{}: {e}", p.display()))?;
            if !c.starts_with(croot) {
                return Err(format!("release source escapes its root: {}", p.display()));
            }
            if md.is_dir() {
                walk(croot, &p)?;
            }
        }
        Ok(())
    }
    walk_ancestors(root)?;
    link_free(root)?;
    let croot = std::fs::canonicalize(root).map_err(|e| format!("{}: {e}", root.display()))?;
    walk(&croot, root)
}

/// A single source file (the skillpack exe): not a link and canonically inside its own directory.
fn verify_source_file(f: &Path) -> Result<(), String> {
    walk_ancestors(f)?;
    let md = std::fs::symlink_metadata(f).map_err(|e| format!("{}: {e}", f.display()))?;
    if md.file_type().is_symlink() || is_reparse(&md) || !md.is_file() {
        return Err(format!("refusing link or non-file in release source: {}", f.display()));
    }
    let parent = f.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let c = std::fs::canonicalize(f).map_err(|e| e.to_string())?;
    if !c.starts_with(std::fs::canonicalize(parent).map_err(|e| e.to_string())?) {
        return Err(format!("release source escapes its directory: {}", f.display()));
    }
    Ok(())
}

/// Copy into a directory that must not exist yet (`create_dir` fails if it does); files are
/// `create_new`, so nothing pre-existing at the destination is ever followed or overwritten.
/// Sources are opened no-follow and verified on the OPEN handle, so a link swapped in after
/// `verify_source_tree` can never redirect the copy.
pub fn copy_tree(src: &Path, dst: &Path) -> std::io::Result<()> {
    std::fs::create_dir(dst)?;
    copy_dir_entries(src, dst)
}

fn link_err(p: &Path) -> std::io::Error {
    std::io::Error::other(format!("refusing link in release source: {}", p.display()))
}

#[cfg(windows)]
fn open_nofollow(p: &Path, dir: bool) -> std::io::Result<std::fs::File> {
    use std::os::windows::ffi::OsStrExt;
    use std::path::{Component, Prefix};
    use windows_sys::Win32::Storage::FileSystem::*;
    let abs = std::path::absolute(p)?;
    let components: Vec<_> = abs.components().collect();
    let drive = match components.first() {
        Some(Component::Prefix(prefix)) => match prefix.kind() {
            Prefix::Disk(drive) | Prefix::VerbatimDisk(drive) => drive,
            _ => return Err(std::io::Error::new(std::io::ErrorKind::Unsupported, "release source must use a local drive")),
        },
        _ => return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "release source has no drive root")),
    };
    if components.get(1) != Some(&Component::RootDir) {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "release source must be absolute"));
    }
    let root: Vec<u16> = std::ffi::OsString::from(format!("\\\\?\\{}:\\", drive as char))
        .encode_wide().chain(Some(0)).collect();
    let handle = unsafe {
        CreateFileW(root.as_ptr(), FILE_LIST_DIRECTORY | FILE_READ_ATTRIBUTES,
            FILE_SHARE_READ | FILE_SHARE_WRITE, std::ptr::null(), OPEN_EXISTING,
            FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT, std::ptr::null_mut())
    };
    let mut current = verified_windows_handle(handle, true, p)?;
    for (i, component) in components.iter().enumerate().skip(2) {
        let Component::Normal(name) = component else {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "unsafe release source component"));
        };
        current = open_child(&current, name, i + 1 != components.len() || dir, p)?;
    }
    if components.len() == 2 && !dir {
        return Err(link_err(p));
    }
    Ok(current)
}

#[cfg(windows)]
fn verified_windows_handle(
    handle: windows_sys::Win32::Foundation::HANDLE, dir: bool, path: &Path,
) -> std::io::Result<std::fs::File> {
    use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
    use windows_sys::Win32::{Foundation::INVALID_HANDLE_VALUE, Storage::FileSystem::*};
    if handle == INVALID_HANDLE_VALUE || handle.is_null() {
        return Err(std::io::Error::last_os_error());
    }
    let owned = unsafe { OwnedHandle::from_raw_handle(handle) };
    let mut info = std::mem::MaybeUninit::<BY_HANDLE_FILE_INFORMATION>::uninit();
    if unsafe { GetFileInformationByHandle(owned.as_raw_handle(), info.as_mut_ptr()) } == 0 {
        return Err(std::io::Error::last_os_error());
    }
    let attributes = unsafe { info.assume_init() }.dwFileAttributes;
    if attributes & FILE_ATTRIBUTE_REPARSE_POINT != 0 || (attributes & FILE_ATTRIBUTE_DIRECTORY != 0) != dir {
        return Err(link_err(path));
    }
    Ok(std::fs::File::from(owned))
}

#[cfg(windows)]
fn open_child(parent: &std::fs::File, name: &std::ffi::OsStr, dir: bool, path: &Path) -> std::io::Result<std::fs::File> {
    use std::ffi::c_void;
    use std::os::windows::{ffi::OsStrExt, io::AsRawHandle};
    use windows_sys::Win32::{Foundation::HANDLE, Storage::FileSystem::*};
    #[repr(C)]
    struct UnicodeString { length: u16, maximum_length: u16, buffer: *mut u16 }
    #[repr(C)]
    struct ObjectAttributes {
        length: u32, root_directory: HANDLE, object_name: *mut UnicodeString,
        attributes: u32, security_descriptor: *mut c_void, security_quality_of_service: *mut c_void,
    }
    #[repr(C)]
    struct IoStatusBlock { status: usize, information: usize }
    #[link(name = "ntdll")]
    extern "system" {
        fn NtOpenFile(handle: *mut HANDLE, access: u32, attributes: *const ObjectAttributes,
            status: *mut IoStatusBlock, share: u32, options: u32) -> i32;
        fn RtlNtStatusToDosError(status: i32) -> u32;
    }
    let mut wide: Vec<u16> = name.encode_wide().collect();
    if wide.is_empty() || wide.iter().any(|c| matches!(*c, 0 | 47 | 58 | 92)) || name == "." || name == ".." {
        return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "unsafe release source component"));
    }
    let length = u16::try_from(wide.len() * 2).map_err(std::io::Error::other)?;
    let mut unicode = UnicodeString { length, maximum_length: length, buffer: wide.as_mut_ptr() };
    let attributes = ObjectAttributes {
        length: std::mem::size_of::<ObjectAttributes>() as u32, root_directory: parent.as_raw_handle(),
        object_name: &mut unicode, attributes: 0x40, // OBJ_CASE_INSENSITIVE
        security_descriptor: std::ptr::null_mut(), security_quality_of_service: std::ptr::null_mut(),
    };
    let mut handle = std::ptr::null_mut();
    let mut status = IoStatusBlock { status: 0, information: 0 };
    // FILE_OPEN_REPARSE_POINT plus DIRECTORY_FILE, or NON_DIRECTORY_FILE | SYNCHRONOUS_IO_NONALERT.
    let options = 0x0020_0000 | if dir { 0x1 } else { 0x40 | 0x20 };
    let access = FILE_READ_ATTRIBUTES | if dir { FILE_LIST_DIRECTORY } else { FILE_READ_DATA | 0x0010_0000 };
    let result = unsafe {
        NtOpenFile(&mut handle, access, &attributes, &mut status, FILE_SHARE_READ | FILE_SHARE_WRITE, options)
    };
    if result < 0 {
        return Err(std::io::Error::from_raw_os_error(unsafe { RtlNtStatusToDosError(result) } as i32));
    }
    verified_windows_handle(handle, dir, path)
}

#[cfg(windows)]
fn copy_dir_entries(src: &Path, dst: &Path) -> std::io::Result<()> {
    let root = open_nofollow(src, true)?;
    copy_dir_handle(&root, src, dst)
}

#[cfg(windows)]
fn copy_dir_handle(dir: &std::fs::File, path: &Path, dst: &Path) -> std::io::Result<()> {
    use std::os::windows::{ffi::OsStringExt, io::AsRawHandle};
    use windows_sys::Win32::{Foundation::ERROR_NO_MORE_FILES, Storage::FileSystem::*};
    let mut buffer = vec![0u64; 8192];
    let bytes = (buffer.len() * std::mem::size_of::<u64>()) as u32;
    let mut class = FileIdBothDirectoryRestartInfo;
    loop {
        if unsafe { GetFileInformationByHandleEx(dir.as_raw_handle(), class, buffer.as_mut_ptr().cast(), bytes) } == 0 {
            let error = std::io::Error::last_os_error();
            return if error.raw_os_error() == Some(ERROR_NO_MORE_FILES as i32) { Ok(()) } else { Err(error) };
        }
        class = FileIdBothDirectoryInfo;
        let mut offset = 0;
        loop {
            if offset + std::mem::size_of::<FILE_ID_BOTH_DIR_INFO>() > bytes as usize {
                return Err(std::io::Error::other("invalid directory entry"));
            }
            let entry = unsafe { &*buffer.as_ptr().cast::<u8>().add(offset).cast::<FILE_ID_BOTH_DIR_INFO>() };
            let name_len = entry.FileNameLength as usize;
            if name_len % 2 != 0 || offset + std::mem::offset_of!(FILE_ID_BOTH_DIR_INFO, FileName) + name_len > bytes as usize {
                return Err(std::io::Error::other("invalid directory entry name"));
            }
            let name = std::ffi::OsString::from_wide(unsafe {
                std::slice::from_raw_parts(entry.FileName.as_ptr(), name_len / 2)
            });
            if name != "." && name != ".." {
                let is_dir = entry.FileAttributes & FILE_ATTRIBUTE_DIRECTORY != 0;
                let p = path.join(&name);
                let child = open_child(dir, &name, is_dir, &p)?;
                let target = dst.join(&name);
                if is_dir {
                    std::fs::create_dir(&target)?;
                    copy_dir_handle(&child, &p, &target)?;
                } else {
                    copy_open_file(child, &target)?;
                }
            }
            let next = entry.NextEntryOffset as usize;
            if next == 0 { break; }
            if next < std::mem::size_of::<FILE_ID_BOTH_DIR_INFO>() || next % 8 != 0 || next > bytes as usize - offset {
                return Err(std::io::Error::other("invalid directory entry offset"));
            }
            offset += next;
        }
    }
}

fn copy_new(src: &Path, dst: &Path) -> std::io::Result<()> {
    copy_open_file(open_nofollow(src, false)?, dst)
}

fn copy_open_file(mut r: std::fs::File, dst: &Path) -> std::io::Result<()> {
    #[cfg(unix)]
    let mode = {
        use std::os::unix::fs::PermissionsExt;
        r.metadata()?.permissions().mode() & 0o777
    };
    let mut w = std::fs::OpenOptions::new().write(true).create_new(true).open(dst)?;
    std::io::copy(&mut r, &mut w)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        w.set_permissions(std::fs::Permissions::from_mode(mode))?;
    }
    Ok(())
}

#[cfg(unix)]
fn ancestor_dir_flags() -> libc::c_int {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        libc::O_PATH | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC
    }
    #[cfg(any(target_os = "macos", target_os = "freebsd", target_os = "netbsd"))]
    {
        libc::O_SEARCH | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC
    }
    #[cfg(not(any(target_os = "linux", target_os = "android", target_os = "macos", target_os = "freebsd", target_os = "netbsd")))]
    {
        libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC
    }
}

#[cfg(unix)]
fn open_at_flags(dirfd: libc::c_int, name: &std::ffi::CStr, dir: bool, flags: libc::c_int) -> std::io::Result<std::fs::File> {
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::io::FromRawFd;
    let fd = unsafe { libc::openat(dirfd, name.as_ptr(), flags) };
    if fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    let file = unsafe { std::fs::File::from_raw_fd(fd) };
    verified_kind(&file, dir, Path::new(std::ffi::OsStr::from_bytes(name.to_bytes())))?;
    Ok(file)
}

#[cfg(unix)]
fn open_at(dirfd: libc::c_int, name: &std::ffi::CStr, dir: bool) -> std::io::Result<std::fs::File> {
    let flags = libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_CLOEXEC | if dir { libc::O_DIRECTORY } else { libc::O_NONBLOCK };
    open_at_flags(dirfd, name, dir, flags)
}

#[cfg(unix)]
fn verified_kind(f: &std::fs::File, dir: bool, p: &Path) -> std::io::Result<()> {
    let md = f.metadata()?; // fstat on the open fd
    if (dir && md.is_dir()) || (!dir && md.is_file()) {
        Ok(())
    } else {
        Err(link_err(p))
    }
}

#[cfg(unix)]
fn open_nofollow(src: &Path, dir: bool) -> std::io::Result<std::fs::File> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::io::{AsRawFd, FromRawFd};
    use std::path::Component;
    let abs = std::path::absolute(src)?;
    let components: Vec<_> = abs.components().collect();
    let root_flags = if components.len() > 1 {
        ancestor_dir_flags()
    } else {
        libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC
    };
    let fd = unsafe { libc::open(c"/".as_ptr(), root_flags) };
    if fd < 0 { return Err(std::io::Error::last_os_error()); }
    let mut current = unsafe { std::fs::File::from_raw_fd(fd) };
    verified_kind(&current, true, src)?;
    for (i, component) in components.iter().enumerate().skip(1) {
        let Component::Normal(name) = component else {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "unsafe release source component"));
        };
        let name = CString::new(name.as_bytes()).map_err(std::io::Error::other)?;
        let is_intermediate = i + 1 != components.len();
        current = if is_intermediate {
            open_at_flags(current.as_raw_fd(), &name, true, ancestor_dir_flags())?
        } else {
            open_at(current.as_raw_fd(), &name, dir)?
        };
    }
    verified_kind(&current, dir, src)?;
    Ok(current)
}

#[cfg(unix)]
fn copy_dir_entries(src: &Path, dst: &Path) -> std::io::Result<()> {
    let root = open_nofollow(src, true)?;
    copy_dir_fd(&root, src, dst)
}

/// Walk by fd: every child is opened relative to the verified parent fd with `O_NOFOLLOW`.
#[cfg(unix)]
fn copy_dir_fd(dir: &std::fs::File, path: &Path, dst: &Path) -> std::io::Result<()> {
    use std::ffi::CStr;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::io::AsRawFd;
    let dup = unsafe { libc::dup(dir.as_raw_fd()) };
    if dup < 0 {
        return Err(std::io::Error::last_os_error());
    }
    let dp = unsafe { libc::fdopendir(dup) };
    if dp.is_null() {
        let e = std::io::Error::last_os_error();
        unsafe { libc::close(dup) };
        return Err(e);
    }
    let mut names = Vec::new();
    let mut read_error = None;
    loop {
        errno::set_errno(errno::Errno(0));
        let ent = unsafe { libc::readdir(dp) };
        if ent.is_null() {
            let error = errno::errno().0;
            if error != 0 {
                read_error = Some(std::io::Error::from_raw_os_error(error));
            }
            break;
        }
        let n = unsafe { CStr::from_ptr((*ent).d_name.as_ptr()) }.to_owned();
        if n.to_bytes() != b"." && n.to_bytes() != b".." {
            names.push(n);
        }
    }
    unsafe { libc::closedir(dp) };
    if let Some(error) = read_error { return Err(error); }
    for n in names {
        let name = std::ffi::OsStr::from_bytes(n.to_bytes());
        let (p, t) = (path.join(name), dst.join(name));
        match open_at(dir.as_raw_fd(), &n, true) {
            Ok(sub) => {
                verified_kind(&sub, true, &p)?;
                std::fs::create_dir(&t)?;
                copy_dir_fd(&sub, &p, &t)?;
            }
            Err(error) if error.raw_os_error() == Some(libc::ENOTDIR) => {
                let r = open_at(dir.as_raw_fd(), &n, false)?;
                copy_open_file(r, &t)?;
            }
            Err(error) => return Err(error),
        }
    }
    Ok(())
}

/// Atomically publish without replacing any existing entry; unsupported platforms fail closed.
pub fn claim_version_dir(stage: &Path, dir: &Path) -> std::io::Result<()> {
    #[cfg(any(target_os = "linux", target_os = "macos"))]
    {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;
        let src = CString::new(stage.as_os_str().as_bytes()).map_err(std::io::Error::other)?;
        let dst = CString::new(dir.as_os_str().as_bytes()).map_err(std::io::Error::other)?;
        #[cfg(target_os = "linux")]
        let result = unsafe { libc::syscall(libc::SYS_renameat2, libc::AT_FDCWD, src.as_ptr(), libc::AT_FDCWD, dst.as_ptr(), 1u32) };
        #[cfg(target_os = "macos")]
        let result = unsafe { libc::renamex_np(src.as_ptr(), dst.as_ptr(), libc::RENAME_EXCL) };
        if result == 0 { Ok(()) } else { Err(std::io::Error::last_os_error()) }
    }
    #[cfg(all(unix, not(any(target_os = "linux", target_os = "macos"))))]
    {
        let _ = (stage, dir);
        Err(std::io::Error::new(std::io::ErrorKind::Unsupported, "atomic no-replace directory rename unavailable"))
    }
    #[cfg(windows)]
    {
        // std's rename may replace an empty dir; MoveFileExW with flags = 0 fails if the target exists.
        use std::os::windows::ffi::OsStrExt;
        let w = |p: &Path| p.as_os_str().encode_wide().chain(Some(0)).collect::<Vec<u16>>();
        let ok = unsafe { windows_sys::Win32::Storage::FileSystem::MoveFileExW(w(stage).as_ptr(), w(dir).as_ptr(), 0) };
        if ok == 0 { Err(std::io::Error::last_os_error()) } else { Ok(()) }
    }
}

/// Claim a brand-new unique staging dir under `releases` (never reuses an existing one).
fn claim_stage(releases: &Path) -> Result<PathBuf, String> {
    for _ in 0..8 {
        let mut b = [0u8; 8];
        getrandom::fill(&mut b).map_err(|e| format!("os randomness: {e}"))?;
        let d = releases.join(format!(".stage-{}", hex::encode(b)));
        match std::fs::create_dir(&d) {
            Ok(()) => return Ok(d),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("claim staging dir: {e}")),
        }
    }
    Err("could not claim a unique staging dir".into())
}

/// Collect relative file paths (no hashing: every entry is walk-verified from the ctl root first).
fn list_tree(base: &Path, dir: &Path, out: &mut Vec<String>) -> std::io::Result<()> {
    for e in std::fs::read_dir(dir)? {
        let e = e?;
        let p = e.path();
        if e.file_type()?.is_dir() {
            list_tree(base, &p, out)?;
        } else if p.file_name().map_or(true, |n| n != "manifest.json") {
            out.push(p.strip_prefix(base).unwrap().to_string_lossy().replace('\\', "/"));
        }
    }
    Ok(())
}

/// Stage a release. Refuses existing versions (immutability) and paths containing spaces.
pub fn build(root: &Path, version: &str, venv_src: &Path, skillpack_exe: Option<&Path>) -> Result<Manifest, String> {
    build_with_manifest_writer(root, version, venv_src, skillpack_exe, |path, bytes| atomic_write(path, bytes))
}

fn build_with_manifest_writer<F>(
    root: &Path,
    version: &str,
    venv_src: &Path,
    skillpack_exe: Option<&Path>,
    write_manifest: F,
) -> Result<Manifest, String>
where
    F: FnOnce(&Path, &[u8]) -> std::io::Result<()>,
{
    if !valid_version(version) {
        return Err(format!("invalid version: {version}"));
    }
    let dir = release_dir(root, version);
    if dir.to_string_lossy().contains(' ') {
        return Err("release path must not contain spaces".into());
    }
    // Destination chain (root -> releases) is walked link-free before anything is created.
    std::fs::create_dir_all(root).map_err(|e| e.to_string())?;
    walk_ancestors(root)?;
    ensure_contained_from(root, "").map_err(|_| "ctl root is a link".to_string())?;
    let releases = root.join("releases");
    match std::fs::create_dir(&releases) {
        Ok(()) => {}
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {}
        Err(e) => return Err(e.to_string()),
    }
    ensure_contained_from(root, "releases")?;
    if dir.exists() {
        return Err(format!("release {version} already exists (immutable)"));
    }
    // Sources are verified link-free (every ancestor + every entry) BEFORE anything is copied or read.
    verify_source_tree(venv_src)?;
    if let Some(sp) = skillpack_exe {
        verify_source_file(sp)?;
    }
    // Stage files + manifest in a freshly claimed dir, then publish atomically without replace.
    let stage_dir = claim_stage(&releases)?;
    let stage_name = stage_dir
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| "invalid staging dir name".to_string())?
        .to_string();
    let fail = |e: String| {
        let _ = std::fs::remove_dir_all(&stage_dir);
        e
    };
    let stage = (|| -> std::io::Result<()> {
        copy_tree(venv_src, &stage_dir.join("venv"))?;
        if let Some(sp) = skillpack_exe {
            std::fs::create_dir(stage_dir.join("bin"))?;
            copy_new(sp, &stage_dir.join("bin").join("raven-skillpack.exe"))?;
        }
        Ok(())
    })();
    if let Err(e) = stage {
        return Err(fail(e.to_string()));
    }
    ensure_contained_from(root, &format!("releases/{stage_name}")).map_err(&fail)?;
    let mut rels = Vec::new();
    list_tree(&stage_dir, &stage_dir, &mut rels).map_err(|e| fail(e.to_string()))?;
    let mut files = BTreeMap::new();
    for rel in rels {
        // Every staged entry is walk-verified from the ctl root BEFORE it is hashed.
        let p = ensure_contained_from(root, &format!("releases/{stage_name}/{rel}")).map_err(&fail)?;
        files.insert(rel, sha_file(&p).map_err(|e| fail(e.to_string()))?);
    }
    let m = Manifest {
        version: version.into(),
        python_venv: dir.join("venv").to_string_lossy().into(),
        skillpack_exe: dir.join("bin").join("raven-skillpack.exe").to_string_lossy().into(),
        files,
    };
    let stage_manifest = stage_dir.join("manifest.json");
    write_manifest(&stage_manifest, serde_json::to_string_pretty(&m).unwrap().as_bytes())
        .map_err(|e| fail(e.to_string()))?;
    if let Err(e) = claim_version_dir(&stage_dir, &dir) {
        return Err(fail(format!("release {version} already exists or claim failed (immutable): {e}")));
    }
    let mp = dir.join("manifest.json");
    if let Ok(meta) = std::fs::metadata(&mp) {
        let mut perm = meta.permissions();
        perm.set_readonly(true);
        let _ = std::fs::set_permissions(&mp, perm);
    }
    Ok(m)
}

/// A manifest-relative path must stay inside the release dir.
fn safe_rel(rel: &str) -> bool {
    !rel.is_empty()
        && !rel.starts_with('/')
        && !rel.contains(':')
        && !rel.contains('\\')
        && rel.split('/').all(|c| !c.is_empty() && c != "." && c != "..")
}

pub fn load_manifest(root: &Path, version: &str) -> Result<Manifest, String> {
    if !valid_version(version) {
        return Err(format!("invalid version: {version}"));
    }
    let dir = release_dir(root, version);
    let mp = ensure_contained_from(root, &format!("releases/{version}/manifest.json"))
        .map_err(|e| format!("release {version}: {e}"))?;
    let t = std::fs::read_to_string(mp).map_err(|e| format!("release {version}: {e}"))?;
    let m: Manifest = serde_json::from_str(&t).map_err(|e| e.to_string())?;
    if m.version != version {
        return Err(format!("manifest version {} != {version}", m.version));
    }
    if let Some(bad) = m.files.keys().find(|k| !safe_rel(k)) {
        return Err(format!("manifest path escapes release: {bad}"));
    }
    for p in [&m.python_venv, &m.skillpack_exe] {
        if !Path::new(p).starts_with(&dir) {
            return Err(format!("manifest path outside release: {p}"));
        }
    }
    Ok(m)
}

/// Load + verify hashes (including the launcher) + reject links; run before every launch.
pub fn verify_for_launch(root: &Path, version: &str) -> Result<PathBuf, String> {
    let m = load_manifest(root, version)?;
    let dir = release_dir(root, version);
    for rel in m.files.keys() {
        ensure_contained_from(root, &format!("releases/{version}/{rel}"))?;
    }
    let bad = verify_manifest(&m, &dir);
    if !bad.is_empty() {
        return Err(format!("release {version} failed verification: {}", bad.join(",")));
    }
    Ok(dir)
}

/// Verified launcher path; the launcher must be hash-covered by the manifest.
pub fn launcher(root: &Path, version: &str) -> Result<PathBuf, String> {
    verify_for_launch(root, version)?;
    if !load_manifest(root, version)?.files.contains_key("venv/Scripts/raven.exe") {
        return Err("launcher not covered by manifest".into());
    }
    ensure_contained_from(root, &format!("releases/{version}/venv/Scripts/raven.exe"))
}

/// Re-hash every file; returns names that differ or are missing.
pub fn verify(root: &Path, version: &str) -> Result<Vec<String>, String> {
    let m = load_manifest(root, version)?;
    for rel in m.files.keys() {
        ensure_contained_from(root, &format!("releases/{version}/{rel}"))?; // links rejected before any read
    }
    Ok(verify_manifest(&m, &release_dir(root, version)))
}

/// Each manifest entry is hashed exactly once (streamed, 64 KiB buffer).
fn verify_manifest(m: &Manifest, dir: &Path) -> Vec<String> {
    m.files
        .iter()
        .filter(|(rel, h)| sha_file(&dir.join(rel)).map_or(true, |x| &x != *h))
        .map(|(r, _)| r.clone())
        .collect()
}

pub fn list(root: &Path) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(root.join("releases"))
        .map(|d| {
            d.filter_map(|e| e.ok())
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .filter(|n| valid_version(n) && root.join("releases").join(n).join("manifest.json").exists())
                .collect()
        })
        .unwrap_or_default();
    v.sort();
    v
}

/// Atomic activation pointer `current.json` (keeps `previous`).
pub fn activate(root: &Path, version: &str) -> Result<(), String> {
    load_manifest(root, version)?;
    let prev = current(root);
    let v = serde_json::json!({
        "version": version,
        "release_dir": release_dir(root, version).to_string_lossy(),
        "previous": prev,
    });
    atomic_write(&root.join("current.json"), v.to_string().as_bytes()).map_err(|e| e.to_string())
}

pub fn current(root: &Path) -> Option<String> {
    let t = std::fs::read_to_string(root.join("current.json")).ok()?;
    serde_json::from_str::<serde_json::Value>(&t).ok()?.get("version")?.as_str().map(String::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn standalone_copy_opens_every_source_component_without_following_links() {
        let t = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(t.path()).unwrap();
        let parent = root.join("real").join("nested");
        std::fs::create_dir_all(&parent).unwrap();
        let source = parent.join("skillpack");
        std::fs::write(&source, b"verified skillpack").unwrap();
        let dst = root.join("copy");
        copy_new(&source, &dst).unwrap();
        assert_eq!(std::fs::read(&dst).unwrap(), b"verified skillpack");
        let linked = root.join("linked");
        #[cfg(windows)]
        {
            let result = std::process::Command::new("cmd").args(["/C", "mklink", "/J"]).arg(&linked).arg(root.join("real")).output().unwrap();
            assert!(result.status.success());
        }
        #[cfg(unix)]
        std::os::unix::fs::symlink(root.join("real"), &linked).unwrap();
        let refused = root.join("refused");
        assert!(copy_new(&linked.join("nested").join("skillpack"), &refused).is_err());
        assert!(!refused.exists());
    }

    #[test]
    fn manifest_write_failure_does_not_claim_version_dir_and_allows_retry() {
        let t = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(t.path()).unwrap();
        let ctl = root.join("ctl");
        let src = root.join("venv");
        std::fs::create_dir_all(src.join("Scripts")).unwrap();
        std::fs::write(src.join("Scripts").join("raven.exe"), b"v1").unwrap();

        let err = build_with_manifest_writer(&ctl, "1.0", &src, None, |_, _| {
            Err(std::io::Error::other("simulated manifest write failure"))
        })
        .unwrap_err();
        assert!(err.contains("simulated manifest write failure"), "{err}");
        assert!(!release_dir(&ctl, "1.0").exists(), "failed build must not claim version dir");
        let leftovers: Vec<_> = std::fs::read_dir(ctl.join("releases"))
            .unwrap()
            .filter_map(|e| e.ok())
            .collect();
        assert!(leftovers.is_empty(), "failed build must clean up staging dir");

        #[cfg(any(windows, target_os = "linux", target_os = "macos"))]
        {
            let m = build(&ctl, "1.0", &src, None).unwrap();
            assert_eq!(m.version, "1.0");
            assert!(verify(&ctl, "1.0").unwrap().is_empty());
        }
        #[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
        {
            let e = build(&ctl, "1.0", &src, None).unwrap_err();
            assert!(e.contains("atomic no-replace directory rename unavailable"), "{e}");
        }
    }

    #[test]
    fn list_ignores_non_version_dirs_with_manifest() {
        let t = tempfile::tempdir().unwrap();
        let rel = t.path().join("releases");
        for d in [".stage-leftover", "1.0"] {
            std::fs::create_dir_all(rel.join(d)).unwrap();
            std::fs::write(rel.join(d).join("manifest.json"), b"{}").unwrap();
        }
        assert_eq!(list(t.path()), vec!["1.0"]);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn directory_read_error_is_not_treated_as_eof() {
        use std::os::unix::io::FromRawFd;
        let t = tempfile::tempdir().unwrap();
        let name = std::ffi::CString::new(t.path().as_os_str().as_encoded_bytes()).unwrap();
        // O_PATH permits fstat/fdopendir, but readdir must fail with EBADF.
        let fd = unsafe { libc::open(name.as_ptr(), libc::O_PATH | libc::O_DIRECTORY | libc::O_CLOEXEC) };
        assert!(fd >= 0);
        let dir = unsafe { std::fs::File::from_raw_fd(fd) };
        assert_eq!(copy_dir_fd(&dir, t.path(), &t.path().join("dst")).unwrap_err().raw_os_error(), Some(libc::EBADF));
    }
}
