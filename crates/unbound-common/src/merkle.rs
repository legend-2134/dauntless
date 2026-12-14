use crate::error::CommonError;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

const LEAF_DOMAIN: u8 = 0x00;
const NODE_DOMAIN: u8 = 0x01;

/// Domain-separated leaf hash: `SHA256(0x00 || u32_le(chunk_idx) || chunk_bytes)`.
pub fn hash_leaf(chunk_idx: u32, chunk_bytes: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update([LEAF_DOMAIN]);
    hasher.update(chunk_idx.to_le_bytes());
    hasher.update(chunk_bytes);
    hasher.finalize().into()
}

/// Domain-separated internal node hash: `SHA256(0x01 || left || right)`.
pub fn hash_node(left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update([NODE_DOMAIN]);
    hasher.update(left);
    hasher.update(right);
    hasher.finalize().into()
}

/// Binary SHA-256 Merkle tree with domain separation and odd trailing node duplication.
#[derive(Clone, Debug)]
pub struct MerkleTree {
    /// `levels[0]` holds leaf hashes, `levels.last()[0]` holds the root.
    levels: Vec<Vec<[u8; 32]>>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct MerkleProof {
    pub chunk_idx: u32,
    pub total_leaves: u32,
    /// Sibling hashes from bottom (leaf level) to top (just below root).
    #[serde(with = "hex_vec32")]
    pub siblings: Vec<[u8; 32]>,
}

mod hex_vec32 {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(v: &[[u8; 32]], s: S) -> Result<S::Ok, S::Error> {
        let hexes: Vec<String> = v.iter().map(hex::encode).collect();
        serde::Serialize::serialize(&hexes, s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<[u8; 32]>, D::Error> {
        let hexes: Vec<String> = Vec::deserialize(d)?;
        hexes
            .into_iter()
            .map(|h| {
                let raw = hex::decode(&h).map_err(serde::de::Error::custom)?;
                let arr: [u8; 32] = raw
                    .try_into()
                    .map_err(|_| serde::de::Error::custom("expected 32-byte hex hash"))?;
                Ok(arr)
            })
            .collect()
    }
}

impl MerkleTree {
    /// Builds a Merkle tree from ordered chunks (`chunk_idx = 0..chunks.len()`).
    pub fn from_chunks<T: AsRef<[u8]> + Sync>(chunks: &[T]) -> Result<Self, CommonError> {
        if chunks.is_empty() {
            return Err(CommonError::EmptyMerkleTree);
        }
        let leaves: Vec<[u8; 32]> = chunks
            .par_iter()
            .enumerate()
            .map(|(i, c)| hash_leaf(i as u32, c.as_ref()))
            .collect();
        Self::from_leaves(leaves)
    }

    /// Builds a Merkle tree from precomputed leaf hashes.
    pub fn from_leaves(leaves: Vec<[u8; 32]>) -> Result<Self, CommonError> {
        if leaves.is_empty() {
            return Err(CommonError::EmptyMerkleTree);
        }
        let mut levels = Vec::new();
        levels.push(leaves);

        while levels.last().unwrap().len() > 1 {
            let prev = levels.last().unwrap();
            let next_len = prev.len().div_ceil(2);
            let mut next = Vec::with_capacity(next_len);
            let mut i = 0;
            while i < prev.len() {
                let left = &prev[i];
                let right = if i + 1 < prev.len() {
                    &prev[i + 1]
                } else {
                    // Duplicate odd trailing node identically to Python builder.
                    &prev[i]
                };
                next.push(hash_node(left, right));
                i += 2;
            }
            levels.push(next);
        }

        Ok(Self { levels })
    }

    pub fn root(&self) -> [u8; 32] {
        self.levels.last().unwrap()[0]
    }

    pub fn leaf_count(&self) -> usize {
        self.levels[0].len()
    }

    /// Generates an inclusion proof for `chunk_idx`.
    pub fn proof(&self, chunk_idx: u32) -> Result<MerkleProof, CommonError> {
        let total = self.leaf_count();
        let mut idx = chunk_idx as usize;
        if idx >= total {
            return Err(CommonError::MerkleIndexOutOfBounds {
                idx: chunk_idx,
                len: total,
            });
        }

        let mut siblings = Vec::with_capacity(self.levels.len().saturating_sub(1));
        for level in &self.levels[..self.levels.len() - 1] {
            let sibling_idx = if idx % 2 == 0 {
                if idx + 1 < level.len() {
                    idx + 1
                } else {
                    idx
                }
            } else {
                idx - 1
            };
            siblings.push(level[sibling_idx]);
            idx /= 2;
        }

        Ok(MerkleProof {
            chunk_idx,
            total_leaves: total as u32,
            siblings,
        })
    }
}

impl MerkleProof {
    /// Verifies that `(chunk_idx, chunk_bytes)` is committed under `expected_root`.
    pub fn verify(&self, chunk_bytes: &[u8], expected_root: &[u8; 32]) -> bool {
        if self.total_leaves == 0 || self.chunk_idx >= self.total_leaves {
            return false;
        }
        // Check expected tree depth matches proof sibling count.
        let expected_depth = if self.total_leaves == 1 {
            0
        } else {
            (self.total_leaves as usize).next_power_of_two().trailing_zeros() as usize
        };
        if self.siblings.len() != expected_depth {
            return false;
        }

        let mut cur = hash_leaf(self.chunk_idx, chunk_bytes);
        let mut idx = self.chunk_idx as usize;
        for sibling in &self.siblings {
            cur = if idx % 2 == 0 {
                hash_node(&cur, sibling)
            } else {
                hash_node(sibling, &cur)
            };
            idx /= 2;
        }
        &cur == expected_root
    }
}
