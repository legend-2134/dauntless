use crate::error::CommonError;
use rayon::prelude::*;
use sha2::{Digest, Sha256};

/// Opaque 4-byte container magic for segmented byte-plane archives (zero ASCII).
pub const ARCHIVE_MAGIC: [u8; 4] = [0x1f, 0x6b, 0x71, 0x6e];
pub const ARCHIVE_VERSION: u16 = 1;

/// Opaque 4-byte Segment 0 magic for the embedded tensor plane transposition table (zero ASCII).
pub const TPRT_MAGIC: [u8; 4] = [0x72, 0x31, 0xae, 0x2f];

/// Default uncompressed segment size (16 MiB) for parallel zstd framing.
pub const DEFAULT_SEGMENT_SIZE: usize = 16 * 1024 * 1024;

/// GGML tensor type IDs matching GGUF v3 / llama.cpp specification.
pub const GGML_TYPE_F32: u32 = 0;
pub const GGML_TYPE_F16: u32 = 1;
pub const GGML_TYPE_Q4_0: u32 = 2;
pub const GGML_TYPE_Q4_1: u32 = 3;
pub const GGML_TYPE_Q5_0: u32 = 6;
pub const GGML_TYPE_Q5_1: u32 = 7;
pub const GGML_TYPE_Q8_0: u32 = 8;
pub const GGML_TYPE_Q8_1: u32 = 9;
pub const GGML_TYPE_Q2_K: u32 = 10;
pub const GGML_TYPE_Q3_K: u32 = 11;
pub const GGML_TYPE_Q4_K: u32 = 12;
pub const GGML_TYPE_Q5_K: u32 = 13;
pub const GGML_TYPE_Q6_K: u32 = 14;
pub const GGML_TYPE_Q8_K: u32 = 15;
pub const GGML_TYPE_IQ2_XXS: u32 = 16;
pub const GGML_TYPE_IQ2_XS: u32 = 17;
pub const GGML_TYPE_IQ3_XXS: u32 = 18;
pub const GGML_TYPE_IQ1_S: u32 = 19;
pub const GGML_TYPE_IQ4_NL: u32 = 20;
pub const GGML_TYPE_IQ3_S: u32 = 21;
pub const GGML_TYPE_IQ2_S: u32 = 22;
pub const GGML_TYPE_IQ4_XS: u32 = 23;
pub const GGML_TYPE_I8: u32 = 24;
pub const GGML_TYPE_I16: u32 = 25;
pub const GGML_TYPE_I32: u32 = 26;
pub const GGML_TYPE_I64: u32 = 27;
pub const GGML_TYPE_F64: u32 = 28;
pub const GGML_TYPE_IQ1_M: u32 = 29;
pub const GGML_TYPE_BF16: u32 = 30;

/// Returns `(block_elements, block_bytes)` for GGUF tensor byte-length calculation.
pub fn ggml_type_layout(ggml_type: u32) -> Option<(u64, u64)> {
    match ggml_type {
        GGML_TYPE_F32 => Some((1, 4)),
        GGML_TYPE_F16 => Some((1, 2)),
        GGML_TYPE_Q4_0 => Some((32, 18)),
        GGML_TYPE_Q4_1 => Some((32, 20)),
        GGML_TYPE_Q5_0 => Some((32, 22)),
        GGML_TYPE_Q5_1 => Some((32, 24)),
        GGML_TYPE_Q8_0 => Some((32, 34)),
        GGML_TYPE_Q8_1 => Some((32, 36)),
        GGML_TYPE_Q2_K => Some((256, 84)),
        GGML_TYPE_Q3_K => Some((256, 110)),
        GGML_TYPE_Q4_K => Some((256, 144)),
        GGML_TYPE_Q5_K => Some((256, 176)),
        GGML_TYPE_Q6_K => Some((256, 210)),
        GGML_TYPE_Q8_K => Some((256, 292)),
        GGML_TYPE_IQ2_XXS => Some((256, 66)),
        GGML_TYPE_IQ2_XS => Some((256, 74)),
        GGML_TYPE_IQ3_XXS => Some((256, 98)),
        GGML_TYPE_IQ1_S => Some((256, 50)),
        GGML_TYPE_IQ4_NL => Some((32, 18)),
        GGML_TYPE_IQ3_S => Some((256, 110)),
        GGML_TYPE_IQ2_S => Some((256, 82)),
        GGML_TYPE_IQ4_XS => Some((256, 136)),
        GGML_TYPE_I8 => Some((1, 1)),
        GGML_TYPE_I16 => Some((1, 2)),
        GGML_TYPE_I32 => Some((1, 4)),
        GGML_TYPE_I64 => Some((1, 8)),
        GGML_TYPE_F64 => Some((1, 8)),
        GGML_TYPE_IQ1_M => Some((256, 56)),
        GGML_TYPE_BF16 => Some((1, 2)),
        _ => None,
    }
}

/// Returns the super-block byte-plane width for supported reversible plane types.
/// Unsupported/other types return `1` (identity transform, still 100% lossless).
pub fn plane_block_size(ggml_type: u32) -> usize {
    match ggml_type {
        GGML_TYPE_Q4_K => 144,
        GGML_TYPE_Q5_K => 176,
        GGML_TYPE_Q6_K => 210,
        GGML_TYPE_Q8_0 => 34,
        GGML_TYPE_F16 | GGML_TYPE_BF16 => 2,
        GGML_TYPE_F32 => 4,
        _ => 1,
    }
}

/// Embedded transposition metadata record stored in Segment 0 (20 bytes LE).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TensorPlaneEntry {
    pub data_offset: u64,
    pub n_bytes: u64,
    pub ggml_type: u32,
}

impl TensorPlaneEntry {
    pub const ENCODED_LEN: usize = 20;

    pub fn encode(&self) -> [u8; Self::ENCODED_LEN] {
        let mut out = [0u8; Self::ENCODED_LEN];
        out[0..8].copy_from_slice(&self.data_offset.to_le_bytes());
        out[8..16].copy_from_slice(&self.n_bytes.to_le_bytes());
        out[16..20].copy_from_slice(&self.ggml_type.to_le_bytes());
        out
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, CommonError> {
        if bytes.len() < Self::ENCODED_LEN {
            return Err(CommonError::InvalidArchive(
                "truncated tensor plane table entry".into(),
            ));
        }
        Ok(Self {
            data_offset: u64::from_le_bytes(bytes[0..8].try_into().unwrap()),
            n_bytes: u64::from_le_bytes(bytes[8..16].try_into().unwrap()),
            ggml_type: u32::from_le_bytes(bytes[16..20].try_into().unwrap()),
        })
    }
}

/// Forward byte-plane transpose: `(n_blocks, B) -> (B, n_blocks)`.
/// Any trailing bytes `< B` are preserved verbatim at the end.
pub fn transpose_planes_forward(data: &mut [u8], block_size: usize) {
    if block_size <= 1 || data.len() < block_size {
        return;
    }
    let n_blocks = data.len() / block_size;
    let body_len = n_blocks * block_size;
    let mut tmp = vec![0u8; body_len];
    for blk in 0..n_blocks {
        let src_row = &data[blk * block_size..(blk + 1) * block_size];
        for b in 0..block_size {
            tmp[b * n_blocks + blk] = src_row[b];
        }
    }
    data[..body_len].copy_from_slice(&tmp);
}

/// Inverse byte-plane transpose: `(B, n_blocks) -> (n_blocks, B)`.
/// Exact inverse of [`transpose_planes_forward`].
pub fn transpose_planes_inverse(data: &mut [u8], block_size: usize) {
    if block_size <= 1 || data.len() < block_size {
        return;
    }
    let n_blocks = data.len() / block_size;
    let body_len = n_blocks * block_size;
    let mut tmp = vec![0u8; body_len];
    for b in 0..block_size {
        let plane = &data[b * n_blocks..(b + 1) * n_blocks];
        for blk in 0..n_blocks {
            tmp[blk * block_size + b] = plane[blk];
        }
    }
    data[..body_len].copy_from_slice(&tmp);
}

struct ByteCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn read_exact(&mut self, n: usize) -> Result<&'a [u8], CommonError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| CommonError::InvalidGguf("offset overflow".into()))?;
        if end > self.buf.len() {
            return Err(CommonError::InvalidGguf(format!(
                "unexpected EOF at offset {} (needed {} bytes, file len {})",
                self.pos,
                n,
                self.buf.len()
            )));
        }
        let slice = &self.buf[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u32(&mut self) -> Result<u32, CommonError> {
        Ok(u32::from_le_bytes(self.read_exact(4)?.try_into().unwrap()))
    }

    fn read_u64(&mut self) -> Result<u64, CommonError> {
        Ok(u64::from_le_bytes(self.read_exact(8)?.try_into().unwrap()))
    }

    fn read_string(&mut self) -> Result<&'a str, CommonError> {
        let len = self.read_u64()? as usize;
        let bytes = self.read_exact(len)?;
        std::str::from_utf8(bytes)
            .map_err(|e| CommonError::InvalidGguf(format!("invalid UTF-8 string: {e}")))
    }

    fn skip_gguf_value(&mut self, val_type: u32) -> Result<Option<u64>, CommonError> {
        match val_type {
            0 => {
                let v = self.read_exact(1)?[0] as u64;
                Ok(Some(v))
            } // UINT8
            1 => {
                self.read_exact(1)?;
                Ok(None)
            } // INT8
            2 => {
                let v = u16::from_le_bytes(self.read_exact(2)?.try_into().unwrap()) as u64;
                Ok(Some(v))
            } // UINT16
            3 => {
                self.read_exact(2)?;
                Ok(None)
            } // INT16
            4 => Ok(Some(self.read_u32()? as u64)), // UINT32
            5 => {
                self.read_exact(4)?;
                Ok(None)
            } // INT32
            6 => {
                self.read_exact(4)?;
                Ok(None)
            } // FLOAT32
            7 => {
                self.read_exact(1)?;
                Ok(None)
            } // BOOL
            8 => {
                let len = self.read_u64()? as usize;
                self.read_exact(len)?;
                Ok(None)
            } // STRING
            9 => {
                let elem_type = self.read_u32()?;
                let count = self.read_u64()?;
                for _ in 0..count {
                    self.skip_gguf_value(elem_type)?;
                }
                Ok(None)
            } // ARRAY
            10 => Ok(Some(self.read_u64()?)), // UINT64
            11 => {
                self.read_exact(8)?;
                Ok(None)
            } // INT64
            12 => {
                self.read_exact(8)?;
                Ok(None)
            } // FLOAT64
            other => Err(CommonError::InvalidGguf(format!(
                "unknown GGUF metadata value type {other}"
            ))),
        }
    }
}

/// Parses a GGUF v2/v3 file and returns non-overlapping tensor plane entries sorted by offset.
pub fn parse_gguf_tensor_entries(gguf_bytes: &[u8]) -> Result<Vec<TensorPlaneEntry>, CommonError> {
    let mut cur = ByteCursor::new(gguf_bytes);
    let magic = cur.read_exact(4)?;
    if magic != b"GGUF" {
        return Err(CommonError::InvalidGguf(format!(
            "bad GGUF magic: {magic:?}"
        )));
    }
    let version = cur.read_u32()?;
    if version != 2 && version != 3 {
        return Err(CommonError::InvalidGguf(format!(
            "unsupported GGUF version {version}"
        )));
    }

    let tensor_count = cur.read_u64()? as usize;
    let kv_count = cur.read_u64()? as usize;

    let mut alignment: u64 = 32;
    for _ in 0..kv_count {
        let key = cur.read_string()?;
        let val_type = cur.read_u32()?;
        let maybe_uint = cur.skip_gguf_value(val_type)?;
        if key == "general.alignment" {
            if let Some(a) = maybe_uint {
                if a > 0 {
                    alignment = a;
                }
            }
        }
    }

    struct RawTensorInfo {
        n_elements: u64,
        ggml_type: u32,
        rel_offset: u64,
    }

    let mut raw_tensors = Vec::with_capacity(tensor_count);
    for _ in 0..tensor_count {
        let _name = cur.read_string()?;
        let n_dims = cur.read_u32()? as usize;
        let mut n_elements: u64 = 1;
        for _ in 0..n_dims {
            let dim = cur.read_u64()?;
            n_elements = n_elements
                .checked_mul(dim)
                .ok_or_else(|| CommonError::InvalidGguf("tensor dimension overflow".into()))?;
        }
        let ggml_type = cur.read_u32()?;
        let rel_offset = cur.read_u64()?;
        raw_tensors.push(RawTensorInfo {
            n_elements,
            ggml_type,
            rel_offset,
        });
    }

    let pos = cur.pos as u64;
    let rem = pos % alignment;
    let data_start = if rem == 0 { pos } else { pos + (alignment - rem) };

    let mut entries = Vec::with_capacity(raw_tensors.len());
    for t in raw_tensors {
        let (blk_elems, blk_bytes) = ggml_type_layout(t.ggml_type).ok_or_else(|| {
            CommonError::InvalidGguf(format!("unsupported ggml_type {}", t.ggml_type))
        })?;
        if t.n_elements % blk_elems != 0 {
            return Err(CommonError::InvalidGguf(format!(
                "tensor elements {} not divisible by block elements {} for ggml_type {}",
                t.n_elements, blk_elems, t.ggml_type
            )));
        }
        let n_bytes = (t.n_elements / blk_elems)
            .checked_mul(blk_bytes)
            .ok_or_else(|| CommonError::InvalidGguf("tensor byte length overflow".into()))?;
        let data_offset = data_start
            .checked_add(t.rel_offset)
            .ok_or_else(|| CommonError::InvalidGguf("tensor offset overflow".into()))?;
        let end = data_offset
            .checked_add(n_bytes)
            .ok_or_else(|| CommonError::InvalidGguf("tensor end overflow".into()))?;
        if end > gguf_bytes.len() as u64 {
            return Err(CommonError::InvalidGguf(format!(
                "tensor range {}..{} exceeds GGUF file size {}",
                data_offset,
                end,
                gguf_bytes.len()
            )));
        }
        entries.push(TensorPlaneEntry {
            data_offset,
            n_bytes,
            ggml_type: t.ggml_type,
        });
    }

    entries.sort_by_key(|e| e.data_offset);
    validate_entries(&entries, gguf_bytes.len() as u64)?;
    Ok(entries)
}

fn validate_entries(entries: &[TensorPlaneEntry], total_len: u64) -> Result<(), CommonError> {
    let mut prev_end = 0u64;
    for e in entries {
        let end = e
            .data_offset
            .checked_add(e.n_bytes)
            .ok_or_else(|| CommonError::InvalidArchive("entry range overflow".into()))?;
        if end > total_len {
            return Err(CommonError::InvalidArchive(format!(
                "tensor plane entry {}..{} out of bounds for length {}",
                e.data_offset, end, total_len
            )));
        }
        if e.data_offset < prev_end {
            return Err(CommonError::InvalidArchive(format!(
                "overlapping tensor plane entries at offset {} (prev end {})",
                e.data_offset, prev_end
            )));
        }
        prev_end = end;
    }
    Ok(())
}

/// Applies forward or inverse byte-plane transposition to all non-overlapping tensor slices in parallel.
fn apply_plane_transform_parallel(
    buf: &mut [u8],
    entries: &[TensorPlaneEntry],
    forward: bool,
) -> Result<(), CommonError> {
    validate_entries(entries, buf.len() as u64)?;
    if entries.is_empty() {
        return Ok(());
    }

    // Split `buf` into disjoint mutable slices corresponding to each entry (sorted & non-overlapping).
    let mut slices: Vec<(&mut [u8], usize)> = Vec::with_capacity(entries.len());
    let mut cursor = 0usize;
    let mut rest = buf;
    for entry in entries {
        let start = entry.data_offset as usize;
        let len = entry.n_bytes as usize;
        let skip = start - cursor;
        let (_, after_skip) = rest.split_at_mut(skip);
        let (tensor_slice, remainder) = after_skip.split_at_mut(len);
        let block_size = plane_block_size(entry.ggml_type);
        if block_size > 1 && len >= block_size {
            slices.push((tensor_slice, block_size));
        }
        cursor = start + len;
        rest = remainder;
    }

    slices.into_par_iter().for_each(|(slice, block_size)| {
        if forward {
            transpose_planes_forward(slice, block_size);
        } else {
            transpose_planes_inverse(slice, block_size);
        }
    });

    Ok(())
}

/// Encodes Segment 0 payload (`TPRT` table).
pub fn encode_segment0(gguf_sha256: &[u8; 32], entries: &[TensorPlaneEntry]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + 32 + 4 + entries.len() * TensorPlaneEntry::ENCODED_LEN);
    out.extend_from_slice(&TPRT_MAGIC);
    out.extend_from_slice(gguf_sha256);
    out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for e in entries {
        out.extend_from_slice(&e.encode());
    }
    out
}

/// Decodes Segment 0 payload (`TPRT` table).
pub fn decode_segment0(raw: &[u8]) -> Result<([u8; 32], Vec<TensorPlaneEntry>), CommonError> {
    if raw.len() < 40 {
        return Err(CommonError::InvalidArchive("segment 0 too short".into()));
    }
    if raw[0..4] != TPRT_MAGIC {
        return Err(CommonError::InvalidArchive(format!(
            "invalid segment 0 magic: {:?}",
            &raw[0..4]
        )));
    }
    let gguf_sha256: [u8; 32] = raw[4..36].try_into().unwrap();
    let num_entries = u32::from_le_bytes(raw[36..40].try_into().unwrap()) as usize;
    let expected_len = 40 + num_entries * TensorPlaneEntry::ENCODED_LEN;
    if raw.len() != expected_len {
        return Err(CommonError::InvalidArchive(format!(
            "segment 0 length mismatch: expected {expected_len}, got {}",
            raw.len()
        )));
    }
    let mut entries = Vec::with_capacity(num_entries);
    for i in 0..num_entries {
        let start = 40 + i * TensorPlaneEntry::ENCODED_LEN;
        entries.push(TensorPlaneEntry::decode(
            &raw[start..start + TensorPlaneEntry::ENCODED_LEN],
        )?);
    }
    Ok((gguf_sha256, entries))
}

/// Losslessly packs a GGUF file into a self-contained `UNB1` segmented zstd byte-plane archive.
pub fn pack_gguf_to_archive(
    gguf_bytes: &[u8],
    segment_size: usize,
    zstd_level: i32,
) -> Result<(Vec<u8>, [u8; 32]), CommonError> {
    if segment_size == 0 {
        return Err(CommonError::InvalidArchive(
            "segment_size must be > 0".into(),
        ));
    }
    let gguf_sha256: [u8; 32] = Sha256::digest(gguf_bytes).into();
    let entries = parse_gguf_tensor_entries(gguf_bytes)?;

    let mut transformed = gguf_bytes.to_vec();
    apply_plane_transform_parallel(&mut transformed, &entries, true)?;

    let seg0_raw = encode_segment0(&gguf_sha256, &entries);
    let mut raw_segments: Vec<&[u8]> = Vec::new();
    raw_segments.push(&seg0_raw);
    if transformed.is_empty() {
        raw_segments.push(&[]);
    } else {
        for chunk in transformed.chunks(segment_size) {
            raw_segments.push(chunk);
        }
    }

    let compressed_segments: Result<Vec<Vec<u8>>, CommonError> = raw_segments
        .par_iter()
        .map(|seg| {
            zstd::bulk::compress(seg, zstd_level)
                .map_err(|e| CommonError::Zstd(format!("compress failed: {e}")))
        })
        .collect();
    let compressed_segments = compressed_segments?;

    let num_segments = compressed_segments.len() as u32;
    let total_payload: usize = compressed_segments.iter().map(|s| s.len()).sum();
    let mut archive = Vec::with_capacity(24 + compressed_segments.len() * 4 + total_payload);
    archive.extend_from_slice(&ARCHIVE_MAGIC);
    archive.extend_from_slice(&ARCHIVE_VERSION.to_le_bytes());
    archive.extend_from_slice(&0u16.to_le_bytes());
    archive.extend_from_slice(&(gguf_bytes.len() as u64).to_le_bytes());
    archive.extend_from_slice(&(segment_size as u32).to_le_bytes());
    archive.extend_from_slice(&num_segments.to_le_bytes());
    for seg in &compressed_segments {
        archive.extend_from_slice(&(seg.len() as u32).to_le_bytes());
    }
    for seg in compressed_segments {
        archive.extend_from_slice(&seg);
    }

    Ok((archive, gguf_sha256))
}

/// Decompresses a self-contained `UNB1` archive in parallel across all CPU cores,
/// inverts super-block byte planes purely from Segment 0 metadata, and verifies SHA-256.
pub fn unpack_archive_to_gguf(
    archive_bytes: &[u8],
    expected_gguf_sha256: Option<&[u8; 32]>,
) -> Result<(Vec<u8>, [u8; 32]), CommonError> {
    if archive_bytes.len() < 24 {
        return Err(CommonError::InvalidArchive("archive header too short".into()));
    }
    if archive_bytes[0..4] != ARCHIVE_MAGIC {
        return Err(CommonError::InvalidArchive(format!(
            "invalid archive magic: {:?}",
            &archive_bytes[0..4]
        )));
    }
    let version = u16::from_le_bytes([archive_bytes[4], archive_bytes[5]]);
    if version != ARCHIVE_VERSION {
        return Err(CommonError::InvalidArchive(format!(
            "unsupported archive version {version}"
        )));
    }
    let original_gguf_len = u64::from_le_bytes(archive_bytes[8..16].try_into().unwrap()) as usize;
    let _segment_uncompressed_size =
        u32::from_le_bytes(archive_bytes[16..20].try_into().unwrap()) as usize;
    let num_segments = u32::from_le_bytes(archive_bytes[20..24].try_into().unwrap()) as usize;
    if num_segments < 2 {
        return Err(CommonError::InvalidArchive(format!(
            "archive must have at least 2 segments, got {num_segments}"
        )));
    }

    let table_end = 24usize
        .checked_add(num_segments * 4)
        .ok_or_else(|| CommonError::InvalidArchive("segment table overflow".into()))?;
    if archive_bytes.len() < table_end {
        return Err(CommonError::InvalidArchive(
            "truncated segment length table".into(),
        ));
    }

    let mut seg_slices: Vec<&[u8]> = Vec::with_capacity(num_segments);
    let mut offset = table_end;
    for i in 0..num_segments {
        let len_off = 24 + i * 4;
        let seg_len =
            u32::from_le_bytes(archive_bytes[len_off..len_off + 4].try_into().unwrap()) as usize;
        let end = offset
            .checked_add(seg_len)
            .ok_or_else(|| CommonError::InvalidArchive("segment offset overflow".into()))?;
        if end > archive_bytes.len() {
            return Err(CommonError::InvalidArchive(format!(
                "segment {i} range {offset}..{end} exceeds archive length {}",
                archive_bytes.len()
            )));
        }
        seg_slices.push(&archive_bytes[offset..end]);
        offset = end;
    }
    if offset != archive_bytes.len() {
        return Err(CommonError::InvalidArchive(format!(
            "trailing garbage bytes in archive: {} extra bytes",
            archive_bytes.len() - offset
        )));
    }

    // Decompress all segments in parallel across all CPU cores using zstd streaming decoder.
    let decompressed: Result<Vec<Vec<u8>>, CommonError> = seg_slices
        .par_iter()
        .enumerate()
        .map(|(i, seg)| {
            zstd::stream::decode_all(*seg)
                .map_err(|e| CommonError::Zstd(format!("segment {i} decompress failed: {e}")))
        })
        .collect();
    let decompressed = decompressed?;

    let (embedded_sha256, entries) = decode_segment0(&decompressed[0])?;

    let mut gguf = Vec::with_capacity(original_gguf_len);
    for seg in &decompressed[1..] {
        gguf.extend_from_slice(seg);
    }
    if gguf.len() != original_gguf_len {
        return Err(CommonError::InvalidArchive(format!(
            "reconstructed GGUF length {} != declared {}",
            gguf.len(),
            original_gguf_len
        )));
    }

    apply_plane_transform_parallel(&mut gguf, &entries, false)?;

    let actual_sha256: [u8; 32] = Sha256::digest(&gguf).into();
    if actual_sha256 != embedded_sha256 {
        return Err(CommonError::Sha256Mismatch {
            expected: hex::encode(embedded_sha256),
            actual: hex::encode(actual_sha256),
        });
    }
    if let Some(expected) = expected_gguf_sha256 {
        if &actual_sha256 != expected {
            return Err(CommonError::Sha256Mismatch {
                expected: hex::encode(expected),
                actual: hex::encode(actual_sha256),
            });
        }
    }

    Ok((gguf, actual_sha256))
}


/// Streaming, low-RAM `UNB1` archive unpacker for multi-gigabyte models (e.g. 21.43 GB ARK #0001).
///
/// Decompresses zstd segments in bounded parallel batches directly into `out_path`,
/// inverts super-block byte planes from Segment 0 metadata in bounded memory batches
/// in ascending file-offset order, and verifies streaming SHA-256 against both the
/// embedded Segment 0 digest and `expected_gguf_sha256` (if provided).
pub fn unpack_archive_file_to_gguf_file(
    archive_path: &std::path::Path,
    out_path: &std::path::Path,
    expected_gguf_sha256: Option<&[u8; 32]>,
) -> Result<(u64, [u8; 32]), CommonError> {
    use std::fs::{File, OpenOptions};
    use std::io::{Read, Seek, SeekFrom, Write};

    let mut af = File::open(archive_path)
        .map_err(|e| CommonError::InvalidArchive(format!("failed to open archive: {e}")))?;
    let file_len = af
        .metadata()
        .map_err(|e| CommonError::InvalidArchive(format!("failed to stat archive: {e}")))?
        .len();
    if file_len < 24 {
        return Err(CommonError::InvalidArchive("archive header too short".into()));
    }

    let mut hdr = [0u8; 24];
    af.read_exact(&mut hdr)
        .map_err(|e| CommonError::InvalidArchive(format!("failed to read archive header: {e}")))?;
    if hdr[0..4] != ARCHIVE_MAGIC {
        return Err(CommonError::InvalidArchive(format!(
            "invalid archive magic: {:?}",
            &hdr[0..4]
        )));
    }
    let version = u16::from_le_bytes([hdr[4], hdr[5]]);
    if version != ARCHIVE_VERSION {
        return Err(CommonError::InvalidArchive(format!(
            "unsupported archive version {version}"
        )));
    }
    let original_gguf_len = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
    let _segment_uncompressed_size = u32::from_le_bytes(hdr[16..20].try_into().unwrap()) as usize;
    let num_segments = u32::from_le_bytes(hdr[20..24].try_into().unwrap()) as usize;
    if num_segments < 2 {
        return Err(CommonError::InvalidArchive(format!(
            "archive must have at least 2 segments, got {num_segments}"
        )));
    }

    let table_bytes_len = num_segments
        .checked_mul(4)
        .ok_or_else(|| CommonError::InvalidArchive("segment table overflow".into()))?;
    let table_end = 24u64
        .checked_add(table_bytes_len as u64)
        .ok_or_else(|| CommonError::InvalidArchive("segment table offset overflow".into()))?;
    if file_len < table_end {
        return Err(CommonError::InvalidArchive(
            "truncated segment length table".into(),
        ));
    }

    let mut table_buf = vec![0u8; table_bytes_len];
    af.read_exact(&mut table_buf)
        .map_err(|e| CommonError::InvalidArchive(format!("failed to read segment table: {e}")))?;

    let mut seg_lens: Vec<usize> = Vec::with_capacity(num_segments);
    let mut offset = table_end;
    for i in 0..num_segments {
        let seg_len =
            u32::from_le_bytes(table_buf[i * 4..i * 4 + 4].try_into().unwrap()) as usize;
        offset = offset
            .checked_add(seg_len as u64)
            .ok_or_else(|| CommonError::InvalidArchive("segment offset overflow".into()))?;
        if offset > file_len {
            return Err(CommonError::InvalidArchive(format!(
                "segment {i} end {offset} exceeds archive length {file_len}"
            )));
        }
        seg_lens.push(seg_len);
    }
    if offset != file_len {
        return Err(CommonError::InvalidArchive(format!(
            "trailing garbage bytes in archive: {} extra bytes",
            file_len - offset
        )));
    }

    // 1. Read and decompress Segment 0 (embedded SHA-256 + tensor byte-plane table)
    let mut seg0_comp = vec![0u8; seg_lens[0]];
    af.read_exact(&mut seg0_comp)
        .map_err(|e| CommonError::InvalidArchive(format!("failed to read segment 0: {e}")))?;
    let seg0_raw = zstd::stream::decode_all(&seg0_comp[..])
        .map_err(|e| CommonError::Zstd(format!("segment 0 decompress failed: {e}")))?;
    let (embedded_sha256, entries) = decode_segment0(&seg0_raw)?;

    // 2. Stream-decompress data segments 1..num_segments in parallel batches of 8 (~128 MiB RAM)
    let mut out_file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(true)
        .open(out_path)
        .map_err(|e| CommonError::InvalidArchive(format!("failed to create output file: {e}")))?;

    let mut written: u64 = 0;
    const SEG_BATCH: usize = 8;
    let mut idx = 1usize;
    while idx < num_segments {
        let end = (idx + SEG_BATCH).min(num_segments);
        let mut comp_batch: Vec<(usize, Vec<u8>)> = Vec::with_capacity(end - idx);
        for s in idx..end {
            let mut buf = vec![0u8; seg_lens[s]];
            af.read_exact(&mut buf).map_err(|e| {
                CommonError::InvalidArchive(format!("failed to read segment {s}: {e}"))
            })?;
            comp_batch.push((s, buf));
        }
        let decomp_batch: Result<Vec<Vec<u8>>, CommonError> = comp_batch
            .into_par_iter()
            .map(|(s, c)| {
                zstd::stream::decode_all(&c[..])
                    .map_err(|e| CommonError::Zstd(format!("segment {s} decompress failed: {e}")))
            })
            .collect();
        for seg in decomp_batch? {
            out_file
                .write_all(&seg)
                .map_err(|e| CommonError::InvalidArchive(format!("failed to write output: {e}")))?;
            written += seg.len() as u64;
        }
        idx = end;
    }

    if written != original_gguf_len {
        return Err(CommonError::InvalidArchive(format!(
            "reconstructed GGUF length {written} != declared {original_gguf_len}"
        )));
    }

    // 3. Invert super-block byte planes in ascending offset order in bounded RAM batches (~256 MiB)
    let mut active_entries: Vec<(u64, u64, usize)> = Vec::new();
    for entry in &entries {
        let end = entry
            .data_offset
            .checked_add(entry.n_bytes)
            .ok_or_else(|| CommonError::InvalidArchive("tensor entry range overflow".into()))?;
        if end > original_gguf_len {
            return Err(CommonError::InvalidArchive(format!(
                "tensor range {}..{} exceeds GGUF length {}",
                entry.data_offset, end, original_gguf_len
            )));
        }
        let bs = plane_block_size(entry.ggml_type);
        if bs > 1 && entry.n_bytes >= bs as u64 {
            active_entries.push((entry.data_offset, entry.n_bytes, bs));
        }
    }
    active_entries.sort_unstable_by_key(|e| e.0);

    const MAX_BATCH_BYTES: u64 = 256 * 1024 * 1024;
    let mut i = 0usize;
    while i < active_entries.len() {
        let mut batch_items: Vec<(u64, usize, Vec<u8>)> = Vec::new();
        let mut batch_bytes: u64 = 0;
        while i < active_entries.len() {
            let (off, n_bytes, bs) = active_entries[i];
            if !batch_items.is_empty() && batch_bytes + n_bytes > MAX_BATCH_BYTES {
                break;
            }
            let mut buf = vec![0u8; n_bytes as usize];
            out_file.seek(SeekFrom::Start(off)).map_err(|e| {
                CommonError::InvalidArchive(format!("seek failed at {off}: {e}"))
            })?;
            out_file.read_exact(&mut buf).map_err(|e| {
                CommonError::InvalidArchive(format!("read tensor at {off} failed: {e}"))
            })?;
            batch_items.push((off, bs, buf));
            batch_bytes += n_bytes;
            i += 1;
        }

        batch_items.par_iter_mut().for_each(|(_off, bs, buf)| {
            transpose_planes_inverse(buf, *bs);
        });

        for (off, _bs, buf) in batch_items {
            out_file.seek(SeekFrom::Start(off)).map_err(|e| {
                CommonError::InvalidArchive(format!("seek write failed at {off}: {e}"))
            })?;
            out_file.write_all(&buf).map_err(|e| {
                CommonError::InvalidArchive(format!("write tensor at {off} failed: {e}"))
            })?;
        }
    }

    out_file
        .flush()
        .map_err(|e| CommonError::InvalidArchive(format!("flush output failed: {e}")))?;

    // 4. Stream-compute SHA-256 over the finalized GGUF file
    out_file
        .seek(SeekFrom::Start(0))
        .map_err(|e| CommonError::InvalidArchive(format!("seek for sha256 failed: {e}")))?;
    let mut hasher = Sha256::new();
    let mut read_buf = vec![0u8; 16 * 1024 * 1024];
    loop {
        let n = out_file
            .read(&mut read_buf)
            .map_err(|e| CommonError::InvalidArchive(format!("read for sha256 failed: {e}")))?;
        if n == 0 {
            break;
        }
        hasher.update(&read_buf[..n]);
    }
    let actual_sha256: [u8; 32] = hasher.finalize().into();

    if actual_sha256 != embedded_sha256 {
        return Err(CommonError::Sha256Mismatch {
            expected: hex::encode(embedded_sha256),
            actual: hex::encode(actual_sha256),
        });
    }
    if let Some(expected) = expected_gguf_sha256 {
        if &actual_sha256 != expected {
            return Err(CommonError::Sha256Mismatch {
                expected: hex::encode(expected),
                actual: hex::encode(actual_sha256),
            });
        }
    }

    Ok((original_gguf_len, actual_sha256))
}

/// Splits an archive byte slice into chunks of at most `chunk_size` bytes.
pub fn split_into_chunks(archive: &[u8], chunk_size: usize) -> Vec<Vec<u8>> {
    archive.chunks(chunk_size).map(|c| c.to_vec()).collect()
}

/// Applies symmetric RFC 8439 ChaCha20 pre-reveal cloaking / uncloaking to a chunk in-place.
///
/// Nonce layout (12 bytes): `[0u8; 8] || chunk_idx.to_le_bytes()`, initial block counter = `0`.
/// If `cloak_key == &[0u8; 32]`, acts as an uncloaked passthrough no-op.
pub fn cloak_chunk_in_place(cloak_key: &[u8; 32], chunk_idx: u32, data: &mut [u8]) {
    if *cloak_key == [0u8; 32] || data.is_empty() {
        return;
    }
    let mut nonce = [0u8; 12];
    nonce[8..12].copy_from_slice(&chunk_idx.to_le_bytes());
    chacha20_xor_rfc8439(cloak_key, &nonce, 0, data);
}

/// Splits an archive into chunks and cloaks every chunk in parallel with `cloak_key`.
pub fn split_and_cloak_chunks(
    archive: &[u8],
    chunk_size: usize,
    cloak_key: &[u8; 32],
) -> Vec<Vec<u8>> {
    let mut chunks = split_into_chunks(archive, chunk_size);
    if *cloak_key != [0u8; 32] {
        chunks
            .par_iter_mut()
            .enumerate()
            .for_each(|(idx, chunk)| cloak_chunk_in_place(cloak_key, idx as u32, chunk));
    }
    chunks
}

/// Uncloaks ordered chunks in parallel using `cloak_key` (no-op if `[0u8; 32]`).
pub fn uncloak_chunks_in_place(chunks: &mut [Vec<u8>], cloak_key: &[u8; 32]) {
    if *cloak_key == [0u8; 32] {
        return;
    }
    chunks
        .par_iter_mut()
        .enumerate()
        .for_each(|(idx, chunk)| cloak_chunk_in_place(cloak_key, idx as u32, chunk));
}

#[inline(always)]
fn chacha_quarter_round(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
    s[a] = s[a].wrapping_add(s[b]);
    s[d] = (s[d] ^ s[a]).rotate_left(16);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_left(12);
    s[a] = s[a].wrapping_add(s[b]);
    s[d] = (s[d] ^ s[a]).rotate_left(8);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_left(7);
}

fn chacha20_block(key: &[u8; 32], counter: u32, nonce: &[u8; 12]) -> [u8; 64] {
    let mut state = [0u32; 16];
    state[0] = 0x6170_7865;
    state[1] = 0x3320_646e;
    state[2] = 0x7962_2d32;
    state[3] = 0x6b20_6574;
    for i in 0..8 {
        state[4 + i] = u32::from_le_bytes(key[i * 4..i * 4 + 4].try_into().unwrap());
    }
    state[12] = counter;
    state[13] = u32::from_le_bytes(nonce[0..4].try_into().unwrap());
    state[14] = u32::from_le_bytes(nonce[4..8].try_into().unwrap());
    state[15] = u32::from_le_bytes(nonce[8..12].try_into().unwrap());

    let mut w = state;
    for _ in 0..10 {
        chacha_quarter_round(&mut w, 0, 4, 8, 12);
        chacha_quarter_round(&mut w, 1, 5, 9, 13);
        chacha_quarter_round(&mut w, 2, 6, 10, 14);
        chacha_quarter_round(&mut w, 3, 7, 11, 15);
        chacha_quarter_round(&mut w, 0, 5, 10, 15);
        chacha_quarter_round(&mut w, 1, 6, 11, 12);
        chacha_quarter_round(&mut w, 2, 7, 8, 13);
        chacha_quarter_round(&mut w, 3, 4, 9, 14);
    }

    let mut out = [0u8; 64];
    for i in 0..16 {
        let word = w[i].wrapping_add(state[i]);
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }
    out
}

pub fn chacha20_xor_rfc8439(key: &[u8; 32], nonce: &[u8; 12], initial_counter: u32, data: &mut [u8]) {
    let mut counter = initial_counter;
    for block_slice in data.chunks_mut(64) {
        let ks = chacha20_block(key, counter, nonce);
        for (dst, &k) in block_slice.iter_mut().zip(ks.iter()) {
            *dst ^= k;
        }
        counter = counter.wrapping_add(1);
    }
}
