use anyhow::{bail, ensure, Result};
use memmap2::MmapMut;
use std::fs::OpenOptions;
use std::path::Path;

const BITMAP_MAGIC: [u8; 4] = *b"UBMP";
const HEADER_LEN: usize = 8; // 4B magic + 4B total_chunks (u32 LE)

/// Crash-resilient memory-mapped bitset tracking confirmed L1 chunk inscriptions.
pub struct CompletedBitmap {
    mmap: MmapMut,
    total_chunks: u32,
}

impl CompletedBitmap {
    /// Opens an existing `completed.bitmap` (verifying magic & total_chunks) or creates a new one.
    pub fn open_or_create(path: &Path, total_chunks: u32) -> Result<Self> {
        ensure!(total_chunks > 0, "total_chunks must be > 0");
        let data_bytes = (total_chunks as usize).div_ceil(8);
        let file_len = HEADER_LEN + data_bytes;

        let existed = path.exists() && path.metadata()?.len() > 0;
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)?;

        if !existed {
            file.set_len(file_len as u64)?;
            let mut mmap = unsafe { MmapMut::map_mut(&file)? };
            mmap[0..4].copy_from_slice(&BITMAP_MAGIC);
            mmap[4..8].copy_from_slice(&total_chunks.to_le_bytes());
            mmap[HEADER_LEN..].fill(0);
            mmap.flush()?;
            Ok(Self { mmap, total_chunks })
        } else {
            let actual_len = file.metadata()?.len() as usize;
            if actual_len != file_len {
                bail!(
                    "bitmap {:?} size mismatch: expected {} bytes for {} chunks, found {}",
                    path,
                    file_len,
                    total_chunks,
                    actual_len
                );
            }
            let mmap = unsafe { MmapMut::map_mut(&file)? };
            if mmap[0..4] != BITMAP_MAGIC {
                bail!("invalid bitmap magic in {:?}", path);
            }
            let stored_chunks = u32::from_le_bytes(mmap[4..8].try_into().unwrap());
            if stored_chunks != total_chunks {
                bail!(
                    "bitmap {:?} chunk count mismatch: expected {}, found {}",
                    path,
                    total_chunks,
                    stored_chunks
                );
            }
            Ok(Self { mmap, total_chunks })
        }
    }

    pub fn total_chunks(&self) -> u32 {
        self.total_chunks
    }

    pub fn is_completed(&self, chunk_idx: u32) -> bool {
        if chunk_idx >= self.total_chunks {
            return false;
        }
        let byte_idx = HEADER_LEN + (chunk_idx as usize / 8);
        let bit = 1u8 << (chunk_idx % 8);
        (self.mmap[byte_idx] & bit) != 0
    }

    pub fn mark_completed(&mut self, chunk_idx: u32) -> Result<()> {
        ensure!(chunk_idx < self.total_chunks, "chunk_idx out of bounds");
        let byte_idx = HEADER_LEN + (chunk_idx as usize / 8);
        let bit = 1u8 << (chunk_idx % 8);
        self.mmap[byte_idx] |= bit;
        Ok(())
    }

    pub fn flush(&self) -> Result<()> {
        self.mmap.flush()?;
        Ok(())
    }

    pub fn completed_count(&self) -> u32 {
        let mut count = 0u32;
        for idx in 0..self.total_chunks {
            if self.is_completed(idx) {
                count += 1;
            }
        }
        count
    }

    pub fn missing_indices(&self) -> Vec<u32> {
        (0..self.total_chunks)
            .filter(|&idx| !self.is_completed(idx))
            .collect()
    }
}
