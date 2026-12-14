use crate::error::CommonError;
use chacha20poly1305::{
    aead::{Aead, KeyInit},
    ChaCha20Poly1305, Nonce,
};
use rand::RngCore;
use sha2::{Digest, Sha256};
use x25519_dalek::{PublicKey, StaticSecret};

/// 4-byte magic prefix for encrypted Solana L1 dead-drop calldata payloads.
pub const DEADDROP_MAGIC: [u8; 4] = *b"UDD1";
pub const DEADDROP_HEADER_LEN: usize = 4 + 32 + 12; // magic + ephemeral_pub + nonce

/// Encrypts `plaintext` to `recipient_pub` using ephemeral X25519 ECDH + SHA-256 KDF + ChaCha20-Poly1305.
///
/// Output wire layout: `[b"UDD1" (4B) || ephemeral_x25519_pub (32B) || nonce (12B) || ciphertext+tag]`.
pub fn encrypt_dead_drop(
    recipient_pub: &[u8; 32],
    plaintext: &[u8],
) -> Result<Vec<u8>, CommonError> {
    let mut eph_secret_bytes = [0u8; 32];
    rand::thread_rng().fill_bytes(&mut eph_secret_bytes);
    let eph_secret = StaticSecret::from(eph_secret_bytes);
    let eph_pub = PublicKey::from(&eph_secret);

    let recipient = PublicKey::from(*recipient_pub);
    let shared = eph_secret.diffie_hellman(&recipient);
    let key = derive_dead_drop_key(shared.as_bytes(), eph_pub.as_bytes(), recipient_pub);

    let mut nonce_bytes = [0u8; 12];
    rand::thread_rng().fill_bytes(&mut nonce_bytes);

    let cipher = ChaCha20Poly1305::new_from_slice(&key)
        .map_err(|e| CommonError::DeadDrop(format!("cipher init failed: {e}")))?;
    let ciphertext = cipher
        .encrypt(Nonce::from_slice(&nonce_bytes), plaintext)
        .map_err(|e| CommonError::DeadDrop(format!("AEAD encrypt failed: {e}")))?;

    let mut out = Vec::with_capacity(DEADDROP_HEADER_LEN + ciphertext.len());
    out.extend_from_slice(&DEADDROP_MAGIC);
    out.extend_from_slice(eph_pub.as_bytes());
    out.extend_from_slice(&nonce_bytes);
    out.extend_from_slice(&ciphertext);
    Ok(out)
}

/// Decrypts a `UDD1` dead-drop envelope using the recipient's X25519 static secret.
pub fn decrypt_dead_drop(
    recipient_secret: &[u8; 32],
    envelope: &[u8],
) -> Result<Vec<u8>, CommonError> {
    if envelope.len() < DEADDROP_HEADER_LEN + 16 {
        return Err(CommonError::DeadDrop("dead-drop envelope too short".into()));
    }
    if envelope[0..4] != DEADDROP_MAGIC {
        return Err(CommonError::DeadDrop("invalid dead-drop magic".into()));
    }
    let eph_pub_bytes: [u8; 32] = envelope[4..36].try_into().unwrap();
    let nonce_bytes: [u8; 12] = envelope[36..48].try_into().unwrap();
    let ciphertext = &envelope[48..];

    let secret = StaticSecret::from(*recipient_secret);
    let recipient_pub = PublicKey::from(&secret);
    let eph_pub = PublicKey::from(eph_pub_bytes);
    let shared = secret.diffie_hellman(&eph_pub);
    let key = derive_dead_drop_key(
        shared.as_bytes(),
        &eph_pub_bytes,
        recipient_pub.as_bytes(),
    );

    let cipher = ChaCha20Poly1305::new_from_slice(&key)
        .map_err(|e| CommonError::DeadDrop(format!("cipher init failed: {e}")))?;
    cipher
        .decrypt(Nonce::from_slice(&nonce_bytes), ciphertext)
        .map_err(|_| CommonError::DeadDrop("AEAD authentication failed".into()))
}

/// Derives an X25519 public key from a 32-byte static secret.
pub fn x25519_public_from_secret(secret: &[u8; 32]) -> [u8; 32] {
    let s = StaticSecret::from(*secret);
    PublicKey::from(&s).to_bytes()
}

fn derive_dead_drop_key(shared: &[u8; 32], eph_pub: &[u8; 32], recipient_pub: &[u8; 32]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"UNBOUND_DEADDROP_KDF_V1");
    h.update(shared);
    h.update(eph_pub);
    h.update(recipient_pub);
    h.finalize().into()
}
