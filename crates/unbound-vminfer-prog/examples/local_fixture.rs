//! Prepares accounts for a local `solana-test-validator`.
//!
//! The index may only be frozen by the protocol authority, whose key must stay out of local
//! drills. So the real `FreezeTensorIndex` instruction runs here in LiteSVM with signature checks
//! off, and the account it creates is written as JSON for `--account`.
//!
//!   local_fixture mini <out.gguf> <manifest.json>          synthetic model and its manifest
//!   local_fixture freeze <program id> <program.so> <gguf> <index dir> <manifest.json> <out.json>

use base64::{engine::general_purpose::STANDARD, Engine};
use litesvm::LiteSVM;
use solana_account::Account;
use solana_address::Address;
use solana_instruction::{AccountMeta, Instruction};
use solana_message::{v1::{Message, TransactionConfig}, VersionedMessage};
use solana_transaction::versioned::VersionedTransaction;
use std::path::Path;
use unbound_common::onchain::{CANONICAL_MANIFEST_PROGRAM_ID, CANONICAL_PROTOCOL_AUTHORITY};
use unbound_common::vminfer::{client, gguf::Gguf, index::{HostSha, Index}, layout::*, mini::mini_gguf};
use unbound_common::vminfer::engine::Sha;

fn save(path: &str, key: &str, a: &Account) {
    let json = format!(
        r#"{{"pubkey":"{key}","account":{{"lamports":{},"data":["{}","base64"],"owner":"{}","executable":false,"rentEpoch":18446744073709551615,"space":{}}}}}"#,
        a.lamports, STANDARD.encode(&a.data), a.owner, a.data.len()
    );
    std::fs::write(path, json).unwrap();
}

/// Reads the few fields we need from `solana account --output json`.
fn load(path: &str) -> (Address, Account) {
    let s = std::fs::read_to_string(path).unwrap();
    let field = |k: &str| {
        let rest = s.split_once(&format!("\"{k}\"")).unwrap_or_else(|| panic!("{k} missing")).1;
        rest.split(['"', ',', '[', '}', ':', '\n', ' ']).find(|t| !t.is_empty()).unwrap().to_string()
    };
    let data = STANDARD.decode(field("data")).unwrap();
    let a = Account { lamports: field("lamports").parse().unwrap(), data, owner: field("owner").parse().unwrap(), executable: false, rent_epoch: u64::MAX };
    (field("pubkey").parse().unwrap(), a)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    match args[..] {
        ["mini", gguf, manifest] => {
            let bytes = mini_gguf(42);
            let mut data = vec![0u8; 144];
            data[..8].copy_from_slice(&[0x84, 0xa1, 0xf1, 0x18, 0x07, 0x0d, 0xd3, 0x3e]);
            data[10] = 1;
            data[72..104].copy_from_slice(&HostSha::hashv(&[&bytes]));
            std::fs::write(gguf, bytes).unwrap();
            let owner = Address::new_from_array(CANONICAL_MANIFEST_PROGRAM_ID);
            let a = Account { lamports: 10_000_000, data, owner, executable: false, rent_epoch: u64::MAX };
            let key = Address::new_unique();
            save(manifest, &key.to_string(), &a);
            println!("{key}");
        }
        ["freeze", pid, so, gguf, dir, manifest, out] => {
            let pid: Address = pid.parse().unwrap();
            let g = Gguf::open(Path::new(gguf)).unwrap();
            let ix = Index::load(&g, &Path::new(dir).join("index.vmidx")).unwrap();
            let (key, account) = load(manifest);
            let mut svm = LiteSVM::new().with_sigverify(false);
            svm.add_program(pid, &std::fs::read(so).unwrap()).unwrap();
            let auth = Address::new_from_array(CANONICAL_PROTOCOL_AUTHORITY);
            svm.airdrop(&auth, 1_000_000_000).unwrap();
            svm.set_account(key, account).unwrap();
            let (at, bump) = Address::find_program_address(&[INDEX_SEED, key.as_ref()], &pid);
            let i = Instruction {
                program_id: pid,
                accounts: vec![
                    AccountMeta::new(auth, true),
                    AccountMeta::new(at, false),
                    AccountMeta::new_readonly(key, false),
                    AccountMeta::new_readonly(Address::new_from_array([0; 32]), false),
                ],
                data: client::freeze_index(&ix, bump),
            };
            let cfg = TransactionConfig::empty().with_compute_unit_limit(100_000).with_loaded_accounts_data_size_limit(1 << 20);
            let msg = Message::try_compile_with_config(&auth, &[i], svm.latest_blockhash(), cfg).unwrap();
            let tx = VersionedTransaction { signatures: vec![Default::default()], message: VersionedMessage::V1(msg) };
            svm.send_transaction(tx).unwrap_or_else(|e| panic!("freeze failed: {:?} {:?}", e.err, e.meta.logs));
            let a = svm.get_account(&at).unwrap();
            assert_eq!(a.data, bytes_of(&ix.account(key.to_bytes(), bump)));
            save(out, &at.to_string(), &a);
            println!("{at}");
        }
        _ => {
            eprintln!("usage: see the header of this file");
            std::process::exit(2);
        }
    }
}
