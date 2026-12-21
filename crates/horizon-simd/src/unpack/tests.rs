use super::*;

fn make_u4_words(len: usize, modulus: u64, seed: u64) -> Vec<u64> {
    let mut words = vec![0u64; len.div_ceil(16)];
    let mut s = seed;
    for i in 0..len {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let nib = ((s >> 32) % modulus) & 0xF;
        words[i / 16] |= nib << ((i % 16) * 4);
    }
    // Put non-zero sentinel bits in unused padding nibbles of the final partial word so tests
    // prove padding nibbles are never read or range-checked.
    let rem = len % 16;
    if rem != 0 {
        let last = words.last_mut().unwrap();
        for slot in rem..16 {
            *last |= 0xFu64 << (slot * 4);
        }
    }
    words
}

fn make_u8_words(len: usize, seed: u64) -> Vec<u64> {
    let mut words = vec![0u64; len.div_ceil(8)];
    let mut s = seed;
    for i in 0..len {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let byte = (s >> 32) & 0xFF;
        words[i / 8] |= byte << ((i % 8) * 8);
    }
    let rem = len % 8;
    if rem != 0 {
        let last = words.last_mut().unwrap();
        for slot in rem..8 {
            *last |= 0xFFu64 << (slot * 8);
        }
    }
    words
}

#[test]
fn unpack_u4_to_u16_all_isas_bit_exact() {
    let lengths = [
        0usize, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 4096,
    ];
    for &len in &lengths {
        let words = make_u4_words(len, 16, 0xA5A5_1234_5678_9ABC ^ len as u64);
        let mut expected = vec![0xFFFFu16; len];
        unpack_u4_to_u16_with_isa(&words, &mut expected, Isa::Scalar);

        for isa in Isa::supported_list() {
            let mut got = vec![0xBEEFu16; len];
            unpack_u4_to_u16_with_isa(&words, &mut got, isa);
            assert_eq!(
                got, expected,
                "unpack_u4_to_u16 mismatch on {isa:?} len={len}"
            );
        }
    }
}

#[test]
fn unpack_u8_to_u16_all_isas_bit_exact() {
    let lengths = [0usize, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 4096];
    for &len in &lengths {
        let words = make_u8_words(len, 0xCAFE_BABE_DEAD_BEEF ^ len as u64);
        let mut expected = vec![0xFFFFu16; len];
        unpack_u8_to_u16_with_isa(&words, &mut expected, Isa::Scalar);

        for isa in Isa::supported_list() {
            let mut got = vec![0xBEEFu16; len];
            unpack_u8_to_u16_with_isa(&words, &mut got, isa);
            assert_eq!(
                got, expected,
                "unpack_u8_to_u16 mismatch on {isa:?} len={len}"
            );
        }
    }
}

#[test]
fn unpack_u4_mapped_u32_all_isas_bit_exact_and_snan_preserved() {
    let lengths = [0usize, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 4096];
    // Include signaling-NaN bit patterns (0x7F80_0001, 0xFF80_0001) to prove pure integer
    // registers never quiet sNaN bits.
    let full_map: Vec<u32> = (0..24u32)
        .map(|i| match i {
            0 => 0x7F80_0001,
            1 => 0xFF80_0001,
            2 => 0x0000_0000,
            3 => 0xFFFF_FFFF,
            _ => 0x1000_0000u32.wrapping_add(i.wrapping_mul(0x0103_070F)),
        })
        .collect();

    for map_len in (1..=16).chain([17, 24]) {
        let map = &full_map[..map_len];
        let modulus = map_len.min(16) as u64;
        for &len in &lengths {
            let words = make_u4_words(
                len,
                modulus,
                0x1357_9BDF_2468_ACE0 ^ (len as u64) ^ ((map_len as u64) << 16),
            );
            let mut expected = vec![0xDEAD_BEEFu32; len];
            unpack_u4_mapped_u32_with_isa(&words, map, &mut expected, Isa::Scalar);

            for isa in Isa::supported_list() {
                let mut got = vec![0xCAFE_BABEu32; len];
                unpack_u4_mapped_u32_with_isa(&words, map, &mut got, isa);
                assert_eq!(
                    got, expected,
                    "unpack_u4_mapped_u32 mismatch on {isa:?} map_len={map_len} len={len}"
                );
            }
        }
    }
}

#[test]
fn unpack_u4_mapped_u32_empty_out_with_empty_map_is_noop() {
    for isa in Isa::supported_list() {
        let mut out = [];
        unpack_u4_mapped_u32_with_isa(&[], &[], &mut out, isa);
    }
}

#[test]
#[should_panic(expected = "index out of bounds")]
fn unpack_u4_mapped_u32_oob_panics_on_detected_isa() {
    let mut words = vec![0u64; 256];
    // Place nibble 12 at index 3000 with a 12-entry palette (valid indices 0..11).
    words[3000 / 16] |= 12u64 << ((3000 % 16) * 4);
    let map: Vec<u32> = (0..12).collect();
    let mut out = vec![0u32; 4096];
    unpack_u4_mapped_u32(&words, &map, &mut out);
}

#[test]
fn unpack_u4_mapped_u32_oob_panics_on_every_supported_isa() {
    // Test OOB in both the SIMD vector body (index 17) and the scalar tail (index 33),
    // across `map.len()` in 0, 1, 8, 12, 15.
    for (len, bad_idx, map_len) in [
        (4096usize, 0usize, 0usize),
        (4096, 17, 1),
        (4096, 2000, 8),
        (4096, 3000, 12),
        (4096, 4095, 15),
        (35, 33, 8),
        (35, 33, 12),
    ] {
        let mut words = vec![0u64; len.div_ceil(16)];
        let bad_nibble = (map_len as u64).min(15);
        words[bad_idx / 16] |= bad_nibble << ((bad_idx % 16) * 4);
        let map: Vec<u32> = (0..map_len as u32).collect();

        let panic_msg = |isa: Isa| -> String {
            let err = std::panic::catch_unwind(|| {
                let mut out = vec![0u32; len];
                unpack_u4_mapped_u32_with_isa(&words, &map, &mut out, isa);
            })
            .expect_err(&format!(
                "expected panic on {isa:?} for len={len} bad_idx={bad_idx} map_len={map_len}"
            ));
            err.downcast_ref::<String>()
                .cloned()
                .or_else(|| err.downcast_ref::<&str>().map(|s| (*s).to_owned()))
                .unwrap_or_else(|| panic!("non-string panic payload on {isa:?}"))
        };
        let scalar_msg = panic_msg(Isa::Scalar);
        for isa in Isa::supported_list() {
            assert_eq!(
                panic_msg(isa),
                scalar_msg,
                "panic message mismatch on {isa:?} for len={len} bad_idx={bad_idx} map_len={map_len}"
            );
        }
    }
}

#[test]
fn unpack_u4_mapped_u16_all_isas_bit_exact() {
    let lengths = [0usize, 1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 4096];
    let full_map: Vec<u16> = (0..24u16)
        .map(|i| match i {
            0 => 0x0000,
            1 => 0xFFFF,
            2 => 0x8001,
            3 => 0x7FFE,
            _ => 0x1000u16.wrapping_add(i.wrapping_mul(0x037F)),
        })
        .collect();

    for map_len in (1..=16).chain([17, 24]) {
        let map = &full_map[..map_len];
        let modulus = map_len.min(16) as u64;
        for &len in &lengths {
            let words = make_u4_words(
                len,
                modulus,
                0x2468_ACE0_1357_9BDF ^ (len as u64) ^ ((map_len as u64) << 16),
            );
            let mut expected = vec![0xDEADu16; len];
            unpack_u4_mapped_u16_with_isa(&words, map, &mut expected, Isa::Scalar);

            for isa in Isa::supported_list() {
                let mut got = vec![0xBEEFu16; len];
                unpack_u4_mapped_u16_with_isa(&words, map, &mut got, isa);
                assert_eq!(
                    got, expected,
                    "unpack_u4_mapped_u16 mismatch on {isa:?} map_len={map_len} len={len}"
                );
            }
        }
    }
}

#[test]
fn unpack_u4_mapped_u16_empty_out_with_empty_map_is_noop() {
    for isa in Isa::supported_list() {
        let mut out = [];
        unpack_u4_mapped_u16_with_isa(&[], &[], &mut out, isa);
    }
}

#[test]
fn unpack_u4_mapped_u16_oob_panics_on_every_supported_isa() {
    for (len, bad_idx, map_len) in [
        (4096usize, 0usize, 0usize),
        (4096, 17, 1),
        (4096, 2000, 8),
        (4096, 3000, 12),
        (4096, 4095, 15),
        (35, 33, 8),
        (35, 33, 12),
    ] {
        let mut words = vec![0u64; len.div_ceil(16)];
        let bad_nibble = (map_len as u64).min(15);
        words[bad_idx / 16] |= bad_nibble << ((bad_idx % 16) * 4);
        let map: Vec<u16> = (0..map_len as u16).collect();

        let panic_msg = |isa: Isa| -> String {
            let err = std::panic::catch_unwind(|| {
                let mut out = vec![0u16; len];
                unpack_u4_mapped_u16_with_isa(&words, &map, &mut out, isa);
            })
            .expect_err(&format!(
                "expected panic on {isa:?} for len={len} bad_idx={bad_idx} map_len={map_len}"
            ));
            err.downcast_ref::<String>()
                .cloned()
                .or_else(|| err.downcast_ref::<&str>().map(|s| (*s).to_owned()))
                .unwrap_or_else(|| panic!("non-string panic payload on {isa:?}"))
        };
        let scalar_msg = panic_msg(Isa::Scalar);
        for isa in Isa::supported_list() {
            assert_eq!(
                panic_msg(isa),
                scalar_msg,
                "u16 panic message mismatch on {isa:?} for len={len} bad_idx={bad_idx} map_len={map_len}"
            );
        }
    }
}
