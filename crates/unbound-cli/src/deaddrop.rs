use anyhow::{anyhow, ensure, Result};
use solana_address::Address;
use solana_hash::Hash;
use solana_keypair::Keypair;
use solana_message::VersionedMessage;
use solana_transaction::versioned::VersionedTransaction;
use unbound_blaster::{compile_chunk_txv1, CompiledTxV1};
use unbound_common::{
    decode_inscribe_chunk_ix, decrypt_dead_drop, encrypt_dead_drop, DEADDROP_MAGIC,
    TXV1_PREFIX_BYTE,
};

/// Dedicated `model_id` channel (`0xFFFF`) for encrypted X25519 dead-drop messages in `txv1` calldata.
pub const DEAD_DROP_CHANNEL_ID: u16 = 0xFFFF;

/// Encrypts `plaintext` to `recipient_x25519_pub` (X25519 + ChaCha20-Poly1305)
/// and compiles it into a `4,096`-byte-capped `txv1` calldata transaction (`0x00`).
pub fn encrypt_to_dead_drop_txv1(
    payer: &Keypair,
    program_id: &Address,
    recipient_x25519_pub: &[u8; 32],
    drop_seq: u32,
    plaintext: &[u8],
    recent_blockhash: Hash,
) -> Result<CompiledTxV1> {
    let envelope = encrypt_dead_drop(recipient_x25519_pub, plaintext)?;
    compile_chunk_txv1(
        payer,
        program_id,
        DEAD_DROP_CHANNEL_ID,
        drop_seq,
        &envelope,
        recent_blockhash,
        None,
    )
}

/// Extracts and decrypts a `UDD1` X25519 + ChaCha20-Poly1305 dead-drop payload
/// from a raw `wincode`-serialized `txv1` wire transaction.
pub fn decrypt_dead_drop_from_txv1_wire(
    wire: &[u8],
    recipient_x25519_secret: &[u8; 32],
) -> Result<Vec<u8>> {
    ensure!(
        !wire.is_empty() && wire[0] == TXV1_PREFIX_BYTE,
        "expected txv1 wire transaction (prefix 0x81)"
    );
    let tx: VersionedTransaction = wincode::deserialize(wire)?;
    let VersionedMessage::V1(msg) = tx.message else {
        return Err(anyhow!("expected VersionedMessage::V1"));
    };

    for ix in &msg.instructions {
        if let Ok((channel_id, _seq, payload)) = decode_inscribe_chunk_ix(&ix.data) {
            if channel_id == DEAD_DROP_CHANNEL_ID
                && payload.len() >= 4
                && payload[0..4] == DEADDROP_MAGIC
            {
                let plaintext = decrypt_dead_drop(recipient_x25519_secret, payload)?;
                return Ok(plaintext);
            }
        }
    }
    Err(anyhow!(
        "no UDD1 dead-drop payload found inside txv1 transaction"
    ))
}
