use anyhow::{anyhow, bail, Result};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::io::{Read, Write};
use solana_address::Address;
use solana_message::VersionedMessage;
use solana_transaction::versioned::VersionedTransaction;
use unbound_common::{decode_inscribe_chunk_ix, TXV1_PREFIX_BYTE};

/// Reads an unsigned LEB128 varint from `reader`. Returns `Ok(None)` on clean EOF at byte 0.
pub fn read_uvarint<R: Read>(reader: &mut R) -> Result<Option<u64>> {
    let mut result: u64 = 0;
    let mut shift = 0u32;
    let mut byte = [0u8; 1];

    loop {
        let n = reader.read(&mut byte)?;
        if n == 0 {
            if shift == 0 {
                return Ok(None);
            }
            bail!("unexpected EOF while reading CAR uvarint");
        }
        let b = byte[0];
        if shift >= 64 {
            bail!("CAR uvarint overflow");
        }
        result |= u64::from(b & 0x7F) << shift;
        if (b & 0x80) == 0 {
            return Ok(Some(result));
        }
        shift += 7;
    }
}

/// Encodes an unsigned LEB128 varint into `writer`.
pub fn write_uvarint<W: Write>(writer: &mut W, mut v: u64) -> Result<()> {
    loop {
        let mut byte = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            byte |= 0x80;
        }
        writer.write_all(&[byte])?;
        if v == 0 {
            break;
        }
    }
    Ok(())
}

/// Skips a CIDv0 or CIDv1 prefix inside a CAR v1 block and returns the slice offset of block data.
fn skip_cid(block: &[u8]) -> Result<usize> {
    if block.len() < 2 {
        bail!("CAR block too short for CID");
    }
    // CIDv0: 0x12 (sha2-256), 0x20 (32 bytes) followed by 32-byte digest
    if block[0] == 0x12 && block[1] == 0x20 {
        if block.len() < 34 {
            bail!("truncated CIDv0 in CAR block");
        }
        return Ok(34);
    }

    // CIDv1: <version: uvarint> <codec: uvarint> <mh_code: uvarint> <mh_len: uvarint> <digest>
    let mut cur = block;
    let version = read_uvarint(&mut cur)?.ok_or_else(|| anyhow!("missing CID version"))?;
    if version != 1 {
        bail!("unsupported CID version {version}");
    }
    let _codec = read_uvarint(&mut cur)?.ok_or_else(|| anyhow!("missing CID codec"))?;
    let _mh_code = read_uvarint(&mut cur)?.ok_or_else(|| anyhow!("missing multihash code"))?;
    let mh_len = read_uvarint(&mut cur)?.ok_or_else(|| anyhow!("missing multihash len"))? as usize;
    if cur.len() < mh_len {
        bail!("truncated CIDv1 multihash digest");
    }
    let consumed = (block.len() - cur.len()) + mh_len;
    Ok(consumed)
}

/// Extracts `(chunk_idx, payload)` from a raw `wincode`-serialized `txv1` transaction
/// if it targets `expected_program` (when `Some`) and carries `0x00` chunk calldata for `model_id`.
pub fn extract_chunk_from_txv1_wire(
    wire: &[u8],
    expected_program: Option<&Address>,
    model_id: u16,
) -> Option<(u32, Vec<u8>)> {
    if wire.is_empty() || wire[0] != TXV1_PREFIX_BYTE {
        return None;
    }
    let tx: VersionedTransaction = wincode::deserialize(wire).ok()?;
    let VersionedMessage::V1(msg) = tx.message else {
        return None;
    };

    for ix in &msg.instructions {
        let prog_key = msg.account_keys.get(ix.program_id_index as usize)?;
        if let Some(expected) = expected_program {
            if prog_key != expected {
                continue;
            }
        }
        if let Ok((mid, chunk_idx, payload)) = decode_inscribe_chunk_ix(&ix.data) {
            if mid == model_id {
                return Some((chunk_idx, payload.to_vec()));
            }
        }
    }
    None
}

/// Streams a Project Old Faithful CAR v1 archive block-by-block from `reader` (bounded RAM)
/// and collects all `0x00` chunk payloads matching `(expected_program, model_id)`.
pub fn stream_chunks_from_car<R: Read>(
    mut reader: R,
    expected_program: Option<&Address>,
    model_id: u16,
) -> Result<HashMap<u32, Vec<u8>>> {
    // 1. Read CAR v1 header: [varint header_len][CBOR header bytes]
    let header_len = read_uvarint(&mut reader)?
        .ok_or_else(|| anyhow!("empty CAR file (missing header)"))? as usize;
    let mut header_buf = vec![0u8; header_len];
    reader.read_exact(&mut header_buf)?;

    // 2. Stream CAR blocks: [varint block_len][CID][block_data]
    let mut chunks = HashMap::new();
    while let Some(block_len) = read_uvarint(&mut reader)? {
        let mut block = vec![0u8; block_len as usize];
        reader.read_exact(&mut block)?;
        let data_offset = skip_cid(&block)?;
        let payload = &block[data_offset..];

        // Case A: Direct Old Faithful Transaction block containing raw wincode txv1 wire bytes
        if let Some((idx, data)) =
            extract_chunk_from_txv1_wire(payload, expected_program, model_id)
        {
            chunks.insert(idx, data);
            continue;
        }

        // Case B: Batched Old Faithful Entry block (`b"OFTX"` + repeated `[u32_le len][tx_wire]`)
        if payload.len() >= 4 && &payload[0..4] == b"OFTX" {
            let mut pos = 4usize;
            while pos + 4 <= payload.len() {
                let tx_len =
                    u32::from_le_bytes(payload[pos..pos + 4].try_into().unwrap()) as usize;
                pos += 4;
                if pos + tx_len > payload.len() {
                    break;
                }
                if let Some((idx, data)) = extract_chunk_from_txv1_wire(
                    &payload[pos..pos + tx_len],
                    expected_program,
                    model_id,
                ) {
                    chunks.insert(idx, data);
                }
                pos += tx_len;
            }
        }
    }

    Ok(chunks)
}

/// Builds a canonical CIDv1 (raw codec `0x55`, sha2-256 multihash `0x12 0x20`) for `data`.
fn make_cidv1_raw(data: &[u8]) -> Vec<u8> {
    let digest: [u8; 32] = Sha256::digest(data).into();
    let mut cid = Vec::with_capacity(36);
    cid.push(0x01); // CIDv1
    cid.push(0x55); // raw binary codec
    cid.push(0x12); // sha2-256 multihash code
    cid.push(0x20); // 32 bytes
    cid.extend_from_slice(&digest);
    cid
}

/// Writes a valid CAR v1 archive containing one CIDv1 block per raw `txv1` wire transaction.
pub fn write_car_v1_tx_slice<W: Write>(mut writer: W, wire_txs: &[Vec<u8>]) -> Result<()> {
    // Minimal valid DAG-CBOR CAR v1 header: `{"roots": [], "version": 1}`
    // CBOR map(2): "roots" -> [], "version" -> 1
    let cbor_header: &[u8] = &[
        0xA2, // map(2)
        0x65, b'r', b'o', b'o', b't', b's', // "roots"
        0x80, // []
        0x67, b'v', b'e', b'r', b's', b'i', b'o', b'n', // "version"
        0x01, // 1
    ];
    write_uvarint(&mut writer, cbor_header.len() as u64)?;
    writer.write_all(cbor_header)?;

    for wire in wire_txs {
        let cid = make_cidv1_raw(wire);
        let block_len = (cid.len() + wire.len()) as u64;
        write_uvarint(&mut writer, block_len)?;
        writer.write_all(&cid)?;
        writer.write_all(wire)?;
    }
    Ok(())
}
