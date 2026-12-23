// SPDX-License-Identifier: Apache-2.0
// Unit tests for `crates/onecat-ops/src/host.rs`.

use super::*;

#[test]
fn parse_host_ram_helpers_handle_meminfo_and_cgroup_limits() {
    let meminfo =
        "MemTotal:       65536000 kB\nMemFree:        12000000 kB\nMemAvailable:   33554432 kB\n";
    assert_eq!(
        parse_meminfo_available_bytes(meminfo),
        Some(32 * 1024 * 1024 * 1024)
    );
    assert_eq!(parse_meminfo_available_bytes("MemTotal: 1024 kB\n"), None);
    assert_eq!(parse_cgroup_available_bytes("max\n", "1234\n"), None);
    assert_eq!(
        parse_cgroup_available_bytes("9223372036854771712\n", "1024\n"),
        None
    );
    assert_eq!(
        parse_cgroup_available_bytes("17179869184\n", "4294967296\n"),
        Some(12 * 1024 * 1024 * 1024)
    );
}

#[test]
fn parse_numa_online_mask_handles_ranges_lists_and_invalid() {
    assert_eq!(parse_numa_online_mask("0\n"), Some(0b1));
    assert_eq!(parse_numa_online_mask("0-1\n"), Some(0b11));
    assert_eq!(parse_numa_online_mask("0,2-3\n"), Some(0b1101));
    assert_eq!(parse_numa_online_mask(""), None);
    assert_eq!(parse_numa_online_mask("3-1"), None);
    assert_eq!(parse_numa_online_mask("abc"), None);
}

#[test]
fn mmap_is_range_resident_bounds_and_touched_pages() {
    let path = std::env::temp_dir().join(format!(
        "onecat_host_mincore_test_{}.bin",
        std::process::id()
    ));
    let data = vec![0x3Cu8; 16 * 1024];
    std::fs::write(&path, &data).unwrap();
    let mmap = MmapReadOnly::open_random(&path).unwrap();
    assert!(mmap.is_range_resident(0, 0));
    assert!(!mmap.is_range_resident(data.len(), 4096));
    let sum: usize = mmap
        .as_slice()
        .iter()
        .step_by(4096)
        .map(|&b| b as usize)
        .sum();
    assert!(sum > 0);
    #[cfg(target_os = "linux")]
    assert!(mmap.is_range_resident(0, data.len()));
    #[cfg(not(target_os = "linux"))]
    assert!(!mmap.is_range_resident(0, data.len()));
    drop(mmap);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn open_ram_shared_loads_exact_bytes_and_deduplicates() {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!(
        "onecat_ram_shared_{}_{nanos}.bin",
        std::process::id()
    ));
    let payload: Vec<u8> = (0..(128 * 1024)).map(|i| (i * 31 % 251) as u8).collect();
    fs::write(&path, &payload).unwrap();
    let (m1, m2) = (
        MmapReadOnly::open_ram_shared(&path).unwrap(),
        MmapReadOnly::open_ram_shared(&path).unwrap(),
    );
    assert!(m1.is_anon_ram() && m2.is_anon_ram() && m1.as_slice() == payload.as_slice());
    assert_eq!(m1.as_slice().as_ptr(), m2.as_slice().as_ptr());
    assert_eq!(m1.sampled_residency(32), (32, 32));
    assert!(m1.is_range_resident(0, payload.len()));
    drop((m1, m2));

    let reported = std::sync::atomic::AtomicU64::new(0);
    let pinned = MmapReadOnly::open_ram_shared_with_progress(&path, true, |n| {
        reported.fetch_add(n, Ordering::Relaxed);
    })
    .unwrap();
    let ptr_addr = pinned.as_slice().as_ptr() as usize;
    assert_eq!(reported.load(Ordering::Relaxed), payload.len() as u64);
    drop(pinned); // Simulate /v1/sleep dropping all rank handles; pinned Arc must survive.
    let ptrs: Vec<usize> = thread::scope(|s| {
        let expected = payload.as_slice();
        let hs: Vec<_> = (0..4)
            .map(|_| {
                let p = &path;
                s.spawn(move || {
                    let m = MmapReadOnly::open_ram_shared(p).unwrap();
                    assert_eq!(m.as_slice(), expected);
                    m.as_slice().as_ptr() as usize
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert!(ptrs.iter().all(|&p| p == ptr_addr));
    let key = fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
    if let Some(map) = SHARED_RAM_TABLES.get() {
        let _ = map.lock().unwrap().remove(&key);
    }
    let _ = fs::remove_file(&path);
}
