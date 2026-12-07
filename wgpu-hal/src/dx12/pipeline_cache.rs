//! Compiled shaders kept in a DX12 [`super::PipelineCache`].
//!
//! A pipeline made with a cache asks it for a shader's bytecode before compiling: the key is
//! the HLSL naga wrote, its entry point and its target (stage and shader model), the value
//! the bytes the compiler answered. The entries sit behind a mutex, since pipelines may be
//! made with one cache from several threads at once.
//!
//! The cache's data is this module's own format, inside wgpu-core's header (which checks the
//! back end, the adapter and the device's validation key): a magic, a format version, the
//! number of entries, then each entry in sorted key order — so one cache always gives the
//! same bytes — as its key's length and bytes, its bytecode's length and bytes, and a hash of
//! all of those. Data handed in is parsed defensively: every length is bounded by what is
//! left of the slice and every entry's hash is checked; anything that does not parse leaves
//! the cache empty, never an error, so no entry whose bytes were changed is ever handed to the
//! driver.
//!
//! An entry is marked used when a pipeline made with the cache finds it, compiles it, or finds
//! it in the device's own shader cache (which enters it here if it is not here yet). Data
//! read back that would pass [`MOST_BYTES`] holds only the entries used in this cache's life,
//! so entries for shaders no longer made are let go of, the stored data stays bounded, and a
//! run that reaches the bound keeps what it used. The mark never enters the data: the same
//! entries give the same bytes.
//!
//! The device's validation key hashes the compiler and its version, the flags it compiles
//! with, the highest shader model and [`FORMAT_VERSION`], so data another compiler, flag set or
//! format made is outdated and the cache starts empty.

use alloc::{collections::BTreeMap, sync::Arc, vec::Vec};

/// The version of the format below; a change to it makes all earlier data outdated.
pub(super) const FORMAT_VERSION: u32 = 1;

/// The most bytes the cache's data is let grow to before it keeps only the entries it used.
pub(super) const MOST_BYTES: usize = 64 << 20;

const MAGIC: [u8; 8] = *b"WGPUDXSH";

/// FNV-1a's 64-bit offset basis and prime.
const FNV_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// A second basis, so the validation key's two halves are two different hashes.
const FNV_BASIS_SECOND: u64 = FNV_BASIS ^ 0x5bd1_e995_9e37_79b9;

/// The compiled shaders of one pipeline cache, each under its key.
#[derive(Debug, Default)]
pub(super) struct Entries {
    map: BTreeMap<Vec<u8>, Entry>,
}

#[derive(Debug)]
struct Entry {
    /// Shared with the device's shader cache and the pipelines that use it.
    bytecode: Arc<[u8]>,
    /// Found or compiled by a pipeline made with this cache, in this cache's life.
    used: bool,
}

impl Entries {
    /// The entries the data holds, or none where there is no data or it does not parse.
    pub(super) fn read(data: Option<&[u8]>) -> Self {
        data.and_then(parse).unwrap_or_default()
    }

    /// The bytecode kept under this key, marked used.
    pub(super) fn get(&mut self, key: &[u8]) -> Option<Arc<[u8]>> {
        self.map.get_mut(key).map(|entry| {
            entry.used = true;
            Arc::clone(&entry.bytecode)
        })
    }

    /// Keeps bytecode a device just compiled under its key, marked used.
    pub(super) fn insert_compiled(&mut self, key: Vec<u8>, bytecode: Arc<[u8]>) {
        self.map.insert(
            key,
            Entry {
                bytecode,
                used: true,
            },
        );
    }

    /// Keeps bytecode the device already holds under its key, marked used. An entry already
    /// under the key keeps its bytes.
    pub(super) fn keep(&mut self, key: Vec<u8>, bytecode: Arc<[u8]>) {
        self.map
            .entry(key)
            .and_modify(|entry| entry.used = true)
            .or_insert(Entry {
                bytecode,
                used: true,
            });
    }

    /// The data that makes these entries again, within [`MOST_BYTES`].
    pub(super) fn data(&self) -> Vec<u8> {
        self.data_within(MOST_BYTES)
    }

    fn data_within(&self, most: usize) -> Vec<u8> {
        let whole = self.map.iter().fold(HEADER_BYTES, |sum, (key, entry)| {
            sum.saturating_add(entry_bytes(key, &entry.bytecode))
        });
        let keeps = |entry: &Entry| whole <= most || entry.used;
        let kept: Vec<_> = self.map.iter().filter(|(_, entry)| keeps(entry)).collect();

        let mut data = Vec::with_capacity(kept.iter().fold(HEADER_BYTES, |sum, (key, entry)| {
            sum + entry_bytes(key, &entry.bytecode)
        }));
        data.extend_from_slice(&MAGIC);
        data.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        data.extend_from_slice(&(kept.len() as u32).to_le_bytes());
        for (key, entry) in kept {
            let start = data.len();
            data.extend_from_slice(&(key.len() as u32).to_le_bytes());
            data.extend_from_slice(key);
            data.extend_from_slice(&(entry.bytecode.len() as u32).to_le_bytes());
            data.extend_from_slice(&entry.bytecode);
            let hash = fnv1a(FNV_BASIS, &data[start..]);
            data.extend_from_slice(&hash.to_le_bytes());
        }
        data
    }
}

const HEADER_BYTES: usize = MAGIC.len() + 4 + 4;

fn entry_bytes(key: &[u8], bytecode: &[u8]) -> usize {
    4 + key.len() + 4 + bytecode.len() + 8
}

/// The key a shader's bytecode is kept under: its target (stage and shader model, as the
/// compiler is handed it), its entry point and its HLSL source, each with its length.
pub(super) fn key(target: &str, entry_point: &str, source: &str) -> Vec<u8> {
    let mut key = Vec::with_capacity(12 + target.len() + entry_point.len() + source.len());
    for part in [target, entry_point, source] {
        key.extend_from_slice(&(part.len() as u32).to_le_bytes());
        key.extend_from_slice(part.as_bytes());
    }
    key
}

/// The device's validation key: the compiler's identity (which compiler, its version, its
/// flags), the highest shader model and this format's version, hashed twice.
pub(super) fn validation_key(compiler: &[u8], shader_model: &str) -> [u8; 16] {
    let mut hashed = Vec::with_capacity(12 + compiler.len() + shader_model.len());
    hashed.extend_from_slice(&(compiler.len() as u32).to_le_bytes());
    hashed.extend_from_slice(compiler);
    hashed.extend_from_slice(&(shader_model.len() as u32).to_le_bytes());
    hashed.extend_from_slice(shader_model.as_bytes());
    hashed.extend_from_slice(&FORMAT_VERSION.to_le_bytes());

    let mut key = [0; 16];
    key[..8].copy_from_slice(&fnv1a(FNV_BASIS, &hashed).to_le_bytes());
    key[8..].copy_from_slice(&fnv1a(FNV_BASIS_SECOND, &hashed).to_le_bytes());
    key
}

fn fnv1a(basis: u64, bytes: &[u8]) -> u64 {
    bytes.iter().fold(basis, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(FNV_PRIME)
    })
}

/// Reads data in the format above; `None` on anything that does not parse.
fn parse(data: &[u8]) -> Option<Entries> {
    let mut reader = Reader { data };
    if reader.take(MAGIC.len())? != MAGIC {
        return None;
    }
    if reader.u32()? != FORMAT_VERSION {
        return None;
    }
    let count = reader.u32()?;
    let mut map = BTreeMap::new();
    let mut last: Option<&[u8]> = None;
    for _ in 0..count {
        let start = reader.data;
        let key_length = reader.u32()? as usize;
        let key = reader.take(key_length)?;
        let bytecode_length = reader.u32()? as usize;
        let bytecode = reader.take(bytecode_length)?;
        let hashed = &start[..start.len() - reader.data.len()];
        if reader.u64()? != fnv1a(FNV_BASIS, hashed) {
            return None;
        }
        // Written in strictly increasing key order; anything else was not written by us.
        if last.is_some_and(|last| last >= key) {
            return None;
        }
        last = Some(key);
        map.insert(
            key.to_vec(),
            Entry {
                bytecode: Arc::from(bytecode),
                used: false,
            },
        );
    }
    if !reader.data.is_empty() {
        return None;
    }
    Some(Entries { map })
}

struct Reader<'a> {
    data: &'a [u8],
}

impl<'a> Reader<'a> {
    fn take(&mut self, length: usize) -> Option<&'a [u8]> {
        if length > self.data.len() {
            return None;
        }
        let (taken, rest) = self.data.split_at(length);
        self.data = rest;
        Some(taken)
    }

    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }

    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn two() -> Entries {
        let mut entries = Entries::default();
        entries.insert_compiled(key("ps_5_1", "fs_main", "float4 b;"), Arc::from([9; 40]));
        entries.insert_compiled(key("vs_5_1", "vs_main", "float4 a;"), Arc::from([7; 32]));
        entries
    }

    #[test]
    fn data_read_back_gives_the_same_entries_and_the_same_bytes() {
        let data = two().data();
        let mut read = Entries::read(Some(&data));
        assert_eq!(
            read.get(&key("vs_5_1", "vs_main", "float4 a;")).as_deref(),
            Some(&[7; 32][..])
        );
        assert_eq!(
            read.get(&key("ps_5_1", "fs_main", "float4 b;")).as_deref(),
            Some(&[9; 40][..])
        );
        assert_eq!(read.data(), data);
    }

    #[test]
    fn the_same_entries_inserted_in_another_order_give_the_same_bytes() {
        let mut other = Entries::default();
        other.insert_compiled(key("vs_5_1", "vs_main", "float4 a;"), Arc::from([7; 32]));
        other.insert_compiled(key("ps_5_1", "fs_main", "float4 b;"), Arc::from([9; 40]));
        assert_eq!(other.data(), two().data());
    }

    #[test]
    fn a_changed_byte_leaves_the_cache_empty() {
        let data = two().data();
        for at in 0..data.len() {
            let mut changed = data.clone();
            changed[at] ^= 0x20;
            let read = Entries::read(Some(&changed));
            assert!(read.map.is_empty(), "byte {at} changed was trusted");
        }
    }

    #[test]
    fn data_cut_short_or_grown_leaves_the_cache_empty() {
        let data = two().data();
        for length in 0..data.len() {
            assert!(Entries::read(Some(&data[..length])).map.is_empty());
        }
        let mut grown = data.clone();
        grown.push(0);
        assert!(Entries::read(Some(&grown)).map.is_empty());
    }

    #[test]
    fn a_length_past_the_data_is_refused_without_reading_it() {
        let mut data = Vec::new();
        data.extend_from_slice(&MAGIC);
        data.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
        data.extend_from_slice(&1u32.to_le_bytes());
        data.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(Entries::read(Some(&data)).map.is_empty());
    }

    #[test]
    fn past_the_most_bytes_only_what_was_used_is_kept() {
        let mut entries = Entries::read(Some(&two().data()));
        // One entry read is found, one compiled; the other entry read is not used.
        assert!(entries
            .get(&key("vs_5_1", "vs_main", "float4 a;"))
            .is_some());
        entries.insert_compiled(key("cs_5_1", "main", "uint c;"), Arc::from([3; 16]));
        let within = entries.data_within(usize::MAX);
        assert_eq!(Entries::read(Some(&within)).map.len(), 3);
        let mut bounded = Entries::read(Some(&entries.data_within(within.len() - 1)));
        assert_eq!(bounded.map.len(), 2);
        assert_eq!(
            bounded.get(&key("cs_5_1", "main", "uint c;")).as_deref(),
            Some(&[3; 16][..])
        );
        assert_eq!(
            bounded
                .get(&key("vs_5_1", "vs_main", "float4 a;"))
                .as_deref(),
            Some(&[7; 32][..])
        );
        assert_eq!(
            bounded
                .get(&key("ps_5_1", "fs_main", "float4 b;"))
                .as_deref(),
            None
        );
    }

    #[test]
    fn a_shader_kept_from_the_device_is_entered_or_marked_used() {
        let mut entries = Entries::read(Some(&two().data()));
        // Already here: marked used, its bytes kept.
        entries.keep(key("vs_5_1", "vs_main", "float4 a;"), Arc::from([1; 32]));
        // Not here yet: entered.
        entries.keep(key("cs_5_1", "main", "uint c;"), Arc::from([3; 16]));
        let within = entries.data_within(usize::MAX);
        let mut bounded = Entries::read(Some(&entries.data_within(within.len() - 1)));
        assert_eq!(bounded.map.len(), 2);
        assert_eq!(
            bounded
                .get(&key("vs_5_1", "vs_main", "float4 a;"))
                .as_deref(),
            Some(&[7; 32][..])
        );
        assert_eq!(
            bounded.get(&key("cs_5_1", "main", "uint c;")).as_deref(),
            Some(&[3; 16][..])
        );
    }

    #[test]
    fn being_used_does_not_change_the_bytes() {
        let data = two().data();
        let mut read = Entries::read(Some(&data));
        let untouched = read.data();
        assert!(read.get(&key("ps_5_1", "fs_main", "float4 b;")).is_some());
        assert_eq!(read.data(), untouched);
        assert_eq!(untouched, data);
    }

    #[test]
    fn the_validation_key_follows_the_compiler_and_the_shader_model() {
        let fxc = validation_key(b"fxc\x01", "5_1");
        assert_eq!(fxc, validation_key(b"fxc\x01", "5_1"));
        assert_ne!(fxc, validation_key(b"fxc\x02", "5_1"));
        assert_ne!(fxc, validation_key(b"fxc\x01", "6_0"));
    }
}
