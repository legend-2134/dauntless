//! Runs a complete synthetic model through the compiled program, with tiles in random order and
//! replays, and compares every step with the host reference bit for bit.

use litesvm::{types::TransactionResult, LiteSVM};
use rand::{rngs::StdRng, seq::SliceRandom, Rng, SeedableRng};
use solana_account::Account;
use solana_address::Address;
use solana_instruction::{AccountMeta, Instruction};
use solana_keypair::Keypair;
use solana_message::{
    v1::{Message, TransactionConfig},
    VersionedMessage,
};
use solana_signer::Signer;
use solana_transaction::versioned::VersionedTransaction;
use std::{collections::BTreeMap, path::PathBuf, sync::OnceLock};
use unbound_common::onchain::{CANONICAL_MANIFEST_PROGRAM_ID, CANONICAL_PROTOCOL_AUTHORITY};
use unbound_common::vminfer::{
    arch::*, client, engine::Fault, gguf::Gguf, host::HostSession, index::{lane_tree, Index}, layout::*,
    mini::mini_gguf,
};

const SYSTEM: Address = Address::new_from_array([0; 32]);

fn so() -> Vec<u8> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/deploy/unbound_vminfer_prog.so");
    std::fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}; run scripts/build_all_sbf.sh", p.display()))
}

struct Model {
    g: Gguf,
    ix: Index,
}

fn model() -> &'static Model {
    static M: OnceLock<Model> = OnceLock::new();
    M.get_or_init(|| {
        let p = std::env::temp_dir().join(format!("vminfer-litesvm-{}.gguf", std::process::id()));
        std::fs::write(&p, mini_gguf(42)).unwrap();
        let g = Gguf::open(&p).unwrap();
        std::fs::remove_file(&p).unwrap();
        let ix = Index::build(&g, &|_, _| {}).unwrap();
        Model { g, ix }
    })
}

/// Account data with the alignment the zero-copy casts need.
fn aligned(b: &[u8]) -> Vec<u64> {
    b.chunks(8)
        .map(|c| {
            let mut w = [0; 8];
            w[..c.len()].copy_from_slice(c);
            u64::from_le_bytes(w)
        })
        .collect()
}

fn header_of(b: &[u8]) -> Header {
    let w = aligned(b);
    // SAFETY: u64 memory viewed as bytes.
    let b = unsafe { std::slice::from_raw_parts(w.as_ptr().cast::<u8>(), w.len() * 8) };
    *cast::<Header>(b).unwrap()
}

#[derive(Default)]
struct Cost {
    n: u64,
    max: u64,
    sum: u64,
    max_wire: usize,
}

struct Env {
    m: &'static Model,
    svm: LiteSVM,
    pid: Address,
    payer: Keypair,
    index: Address,
    manifest: Address,
    header: Address,
    header_bump: u8,
    slab: Keypair,
    lanes: Vec<(Address, u8)>,
    costs: BTreeMap<String, Cost>,
}

/// Variant name without its payload.
fn op_name(op: Op) -> String {
    let d = match op {
        Op::Mat(m) => format!("{m:?}"),
        Op::Vec(v) => format!("{v:?}"),
        Op::End => "End".into(),
    };
    d.split('(').next().unwrap().into()
}

fn table(costs: &BTreeMap<String, Cost>) {
    println!("{:<34} {:>7} {:>9} {:>9} {:>6}", "instruction", "txs", "avg CU", "max CU", "wire");
    for (k, c) in costs {
        println!("{k:<34} {:>7} {:>9} {:>9} {:>6}", c.n, c.sum / c.n, c.max, c.max_wire);
    }
}

fn code(r: &TransactionResult) -> String {
    match r {
        Ok(_) => "ok".into(),
        Err(e) => format!("{:?}", e.err),
    }
}

fn custom(r: &TransactionResult, f: Fault) {
    let want = format!("Custom({})", f as u32);
    assert!(code(r).contains(&want), "expected {f:?} ({want}), got {}", code(r));
}

impl Env {
    fn new() -> Self {
        Self::with(model())
    }

    fn with(m: &'static Model) -> Self {
        let mut svm = LiteSVM::new().with_sigverify(false).with_transaction_history(0);
        let pid = Address::new_unique();
        svm.add_program(pid, &so()).unwrap();
        let payer = Keypair::new();
        let auth = Address::new_from_array(CANONICAL_PROTOCOL_AUTHORITY);
        svm.airdrop(&payer.pubkey(), 1_000_000_000_000).unwrap();
        svm.airdrop(&auth, 10_000_000_000).unwrap();
        let manifest = Address::new_unique();
        let index = Address::find_program_address(&[INDEX_SEED, manifest.as_ref()], &pid).0;
        let mut e = Self {
            m, svm, pid, payer, index, manifest, header: SYSTEM, header_bump: 0, slab: Keypair::new(),
            lanes: vec![], costs: BTreeMap::new(),
        };
        e.set_manifest(1, Address::new_from_array(CANONICAL_MANIFEST_PROGRAM_ID));
        e
    }

    fn set_manifest(&mut self, frozen: u8, owner: Address) {
        let mut data = vec![0u8; 144];
        data[..8].copy_from_slice(&[0x84, 0xa1, 0xf1, 0x18, 0x07, 0x0d, 0xd3, 0x3e]);
        data[10] = frozen;
        data[72..104].copy_from_slice(&self.m.ix.gguf_sha256);
        let a = Account { lamports: 10_000_000, data, owner, executable: false, rent_epoch: 0 };
        self.svm.set_account(self.manifest, a).unwrap();
    }

    fn send_as(&mut self, kind: &str, payer: Address, ixs: &[Instruction], cu: u32) -> TransactionResult {
        let cfg = TransactionConfig::empty()
            .with_compute_unit_limit(cu)
            .with_loaded_accounts_data_size_limit(16 << 20);
        let msg = Message::try_compile_with_config(&payer, ixs, self.svm.latest_blockhash(), cfg).unwrap();
        let n = msg.header.num_required_signatures as usize;
        let tx = VersionedTransaction { signatures: vec![Default::default(); n], message: VersionedMessage::V1(msg) };
        let wire = wincode::serialize(&tx).unwrap();
        assert_eq!(wire[0], 0x81);
        assert!(wire.len() <= 4096, "{kind}: {} bytes", wire.len());
        let r = self.svm.send_transaction(tx);
        if let Ok(m) = &r {
            let c = self.costs.entry(kind.into()).or_default();
            c.n += 1;
            c.sum += m.compute_units_consumed;
            c.max = c.max.max(m.compute_units_consumed);
            c.max_wire = c.max_wire.max(wire.len());
        }
        r
    }

    fn send(&mut self, kind: &str, ixs: &[Instruction], cu: u32) -> TransactionResult {
        let p = self.payer.pubkey();
        self.send_as(kind, p, ixs, cu)
    }

    fn freeze_ix(&self, auth: Address, signer: bool) -> Instruction {
        let bump = Address::find_program_address(&[INDEX_SEED, self.manifest.as_ref()], &self.pid).1;
        Instruction {
            program_id: self.pid,
            accounts: vec![
                AccountMeta::new(auth, signer),
                AccountMeta::new(self.index, false),
                AccountMeta::new_readonly(self.manifest, false),
                AccountMeta::new_readonly(SYSTEM, false),
            ],
            data: client::freeze_index(&self.m.ix, bump),
        }
    }

    fn freeze(&mut self) {
        let auth = Address::new_from_array(CANONICAL_PROTOCOL_AUTHORITY);
        let ix = self.freeze_ix(auth, true);
        self.send_as("FreezeTensorIndex", auth, &[ix], 200_000).unwrap();
    }

    fn init_ixs(&mut self, nonce: u64, prompt: &[u32], max_new: u32, sign_slab: bool) -> Vec<Instruction> {
        let payer = self.payer.pubkey();
        let n = nonce.to_le_bytes();
        let (h, hb) = Address::find_program_address(&[HEADER_SEED, payer.as_ref(), &n], &self.pid);
        self.header = h;
        self.header_bump = hb;
        self.lanes = (0..LANES as u8)
            .map(|k| Address::find_program_address(&[LANE_SEED, h.as_ref(), &[k]], &self.pid))
            .collect();
        let cfg = &self.m.ix.cfg;
        let space = Regions::new(cfg, prompt.len() as u32, max_new).bytes();
        let rent = self.svm.minimum_balance_for_rent_exemption(space);
        let args = client::InitArgs {
            nonce,
            header_bump: hb,
            lane_bumps: std::array::from_fn(|k| self.lanes[k].1),
            prompt,
            max_new: max_new as u8,
            refund_to: payer.to_bytes(),
        };
        let mut accounts = vec![
            AccountMeta::new(payer, true),
            AccountMeta::new(h, false),
            AccountMeta::new(self.slab.pubkey(), sign_slab),
            AccountMeta::new_readonly(self.index, false),
            AccountMeta::new_readonly(SYSTEM, false),
        ];
        accounts.extend(self.lanes.iter().map(|l| AccountMeta::new(l.0, false)));
        let data = client::init_session(&args, cfg, &self.m.ix.tree.root());
        vec![
            solana_system_interface::instruction::create_account(&payer, &self.slab.pubkey(), rent, space as u64, &self.pid),
            Instruction { program_id: self.pid, accounts, data },
            Instruction {
                program_id: self.pid,
                accounts: self.lanes.iter().map(|l| AccountMeta::new(l.0, false)).collect(),
                data: client::grow_lanes(),
            },
        ]
    }

    fn open(&mut self, prompt: &[u32], max_new: u32) {
        let ixs = self.init_ixs(1, prompt, max_new, true);
        self.send("CreateSlab+InitSession", &ixs, 1_400_000).unwrap();
    }

    fn head(&self) -> Header {
        header_of(&self.svm.get_account(&self.header).unwrap().data)
    }

    fn begin_ix(&self, data: Vec<u8>) -> Instruction {
        let mut accounts = vec![AccountMeta::new(self.header, false), AccountMeta::new(self.slab.pubkey(), false)];
        accounts.extend(self.lanes.iter().map(|l| AccountMeta::new(l.0, false)));
        Instruction { program_id: self.pid, accounts, data }
    }

    fn tile_ix(&self, lane: u32, data: Vec<u8>) -> Instruction {
        Instruction {
            program_id: self.pid,
            accounts: vec![
                AccountMeta::new_readonly(self.header, false),
                AccountMeta::new_readonly(self.slab.pubkey(), false),
                AccountMeta::new(self.lanes[lane as usize].0, false),
            ],
            data,
        }
    }

    fn advance_ix(&self, h: &Header) -> Instruction {
        let mut accounts = vec![AccountMeta::new(self.header, false), AccountMeta::new(self.slab.pubkey(), false)];
        if h.mode == MODE_STREAM {
            accounts.extend(self.lanes.iter().map(|l| AccountMeta::new_readonly(l.0, false)));
        }
        Instruction { program_id: self.pid, accounts, data: client::advance(h.cursor()) }
    }

    fn close_ix(&self, auth: Address, receipt: Option<(Address, u8)>) -> Instruction {
        let mut accounts = vec![
            AccountMeta::new(auth, true),
            AccountMeta::new(self.payer.pubkey(), false),
            AccountMeta::new(self.header, false),
            AccountMeta::new(self.slab.pubkey(), false),
        ];
        accounts.extend(self.lanes.iter().map(|l| AccountMeta::new(l.0, false)));
        if let Some((r, _)) = receipt {
            accounts.push(AccountMeta::new(r, false));
            accounts.push(AccountMeta::new_readonly(SYSTEM, false));
        }
        Instruction { program_id: self.pid, accounts, data: client::close_session(receipt.map(|r| r.1)) }
    }

    /// Offers `phase`'s valid roots and proof while claiming the tensor type the cursor expects.
    fn begin_forged(&mut self, phase: u32) -> TransactionResult {
        let h = self.head();
        let Op::Mat(m) = h.op() else { panic!() };
        let mut d = client::begin_phase(&self.m.ix, phase, h.cursor());
        d[1] = self.m.ix.types[h.phase_of(m) as usize] as u8;
        let ix = self.begin_ix(d);
        self.send("x", &[ix], 450_000)
    }

    fn begin(&mut self, phase: u32) -> TransactionResult {
        let ix = self.begin_ix(client::begin_phase(&self.m.ix, phase, self.head().cursor()));
        self.send("BeginPhase", &[ix], 450_000)
    }

    /// Tiles of the open phase, as `(lane, instruction data)`.
    fn tiles(&self) -> Vec<(u32, Vec<u8>)> {
        let h = self.head();
        let Op::Mat(m) = h.op() else { panic!() };
        let src = self.m.g.source(&h.cfg, h.stage.saturating_sub(1), m, h.emb_phase()).unwrap();
        (0..LANES as u32)
            .flat_map(|k| client::lane_tiles(&self.m.g, &src, k).into_iter().map(move |(t, d)| (k, t, d)))
            .filter(|(k, t, _)| src.shape.kind != Kind::Row || (*k == h.only_lane && *t == h.only_tile))
            .map(|(k, _, d)| (k, d))
            .collect()
    }

    fn advance(&mut self, label: &str) -> TransactionResult {
        let ix = self.advance_ix(&self.head());
        self.send(label, &[ix], 450_000)
    }

    /// Runs one program step on chain.
    fn step(&mut self, r: &mut StdRng) {
        let h = self.head();
        let op = h.op();
        if let Op::Mat(m) = op {
            self.begin(h.phase_of(m)).unwrap();
            let mut tiles = self.tiles();
            let again: Vec<_> = tiles.iter().filter(|_| r.gen_ratio(1, 10)).cloned().collect();
            tiles.extend(again);
            tiles.shuffle(r);
            let src = self.m.ix.types[h.phase_of(m) as usize];
            for (lane, d) in tiles {
                let ix = self.tile_ix(lane, d);
                self.send(&format!("StreamTile type {src}"), &[ix], 400_000).unwrap();
            }
        }
        let name = match op {
            Op::Mat(_) => "AdvanceBarrier reduce".to_string(),
            _ => format!("AdvanceBarrier {}", op_name(op)),
        };
        loop {
            self.advance(&name).unwrap();
            let n = self.head();
            if n.mode == MODE_DONE || (n.tok, n.stage, n.pc, n.bpos) != (h.tok, h.stage, h.pc, h.bpos) {
                return;
            }
        }
    }

    /// Steps until `stop` accepts the header.
    fn until(&mut self, r: &mut StdRng, stop: impl Fn(&Header) -> bool) {
        while !stop(&self.head()) {
            self.step(r);
        }
    }

    fn scratch(&self) -> Vec<Address> {
        let mut v = vec![self.header, self.slab.pubkey()];
        v.extend(self.lanes.iter().map(|l| l.0));
        v
    }

    fn lamports(&self, a: &Address) -> u64 {
        self.svm.get_account(a).map_or(0, |a| a.lamports)
    }
}

#[test]
fn shuffled_tiles_with_replays_match_the_host_bit_for_bit() {
    let m = model();
    let mut e = Env::new();
    e.freeze();
    let ix = e.svm.get_account(&e.index).unwrap();
    let bump = Address::find_program_address(&[INDEX_SEED, e.manifest.as_ref()], &e.pid).1;
    assert_eq!(ix.data, bytes_of(&m.ix.account(e.manifest.to_bytes(), bump)), "host and program freeze the same bytes");

    let before = e.lamports(&e.payer.pubkey());
    let prompt = [7u32, 300, 41];
    e.open(&prompt, 3);
    let locked: u64 = e.scratch().iter().map(|a| e.lamports(a)).sum();
    assert_eq!(before - e.lamports(&e.payer.pubkey()), locked + 10_000, "two signatures of fees");

    let mut host = HostSession::new(&m.g, &m.ix.cfg, &prompt, 3).unwrap();
    let mut r = StdRng::seed_from_u64(9);
    let mut steps = 0;
    loop {
        let op = e.head().op();
        e.step(&mut r);
        let done = host.step().unwrap();
        steps += 1;
        let (c, h) = (e.head(), *host.head());
        assert_eq!(
            (c.cursor(), c.selected, c.weights, c.shared_weight, c.best_logit, c.best_id, c.tokens, c.total_tiles, c.logits_sha256),
            (h.cursor(), h.selected, h.weights, h.shared_weight, h.best_logit, h.best_id, h.tokens, h.total_tiles, h.logits_sha256),
            "header differs after {op:?}"
        );
        let slab = e.svm.get_account(&e.slab.pubkey()).unwrap().data;
        assert!(slab[64..] == host.slab.bytes()[64..], "slab differs after {op:?} at step {steps}");
        if done {
            break;
        }
    }
    let rc = e.head().receipt;
    let hr = host.head().receipt;
    assert_eq!(rc.tokens, hr.tokens);
    assert_eq!((rc.n_out, rc.prompt_len, rc.disc), (3, 3, RECEIPT_DISC));
    assert_eq!((rc.gguf_sha256, rc.manifest), (m.ix.gguf_sha256, e.manifest.to_bytes()));
    assert_eq!(rc.index, e.index.to_bytes());
    assert!(rc.start_slot > 0 && rc.start_slot <= rc.completed_slot, "{} {}", rc.start_slot, rc.completed_slot);

    let receipt = Address::find_program_address(&[RECEIPT_SEED, e.header.as_ref()], &e.pid);
    let payer = e.payer.pubkey();
    let had = e.lamports(&payer);
    let close = e.close_ix(payer, Some(receipt));
    e.send("CloseSession", &[close], 400_000).unwrap();
    let kept = e.lamports(&receipt.0);
    assert_eq!(e.lamports(&payer), had + locked - kept - 5_000, "every scratch lamport comes back");
    for a in e.scratch() {
        assert_eq!(e.lamports(&a), 0);
    }
    let mut want = rc;
    want.bump = receipt.1;
    assert_eq!(e.svm.get_account(&receipt.0).unwrap().data, bytes_of(&want));

    println!("\n{steps} steps, output {:?}, {} distinct tiles", &rc.tokens[3..6], rc.total_tiles);
    table(&e.costs);
}

#[test]
fn hostile_tiles_phases_and_barriers_are_rejected() {
    let m = model();
    let mut e = Env::new();
    e.freeze();
    e.open(&[1, 2], 1);
    let mut r = StdRng::seed_from_u64(10);

    // a phase other than the one the cursor points at
    custom(&e.begin_forged(5), Fault::PhaseProof);
    // nothing can be streamed or advanced before a phase opens
    custom(&e.advance("x"), Fault::Mode);
    e.until(&mut r, |h| h.stage == 1 && h.op() == Op::Mat(Mat::QkvGate));
    let h = e.head();
    e.begin(h.phase_of(Mat::QkvGate)).unwrap();
    // reopening an open phase
    custom(&e.begin(h.phase_of(Mat::QkvGate)), Fault::Mode);

    let tiles = e.tiles();
    let (lane, good) = tiles[0].clone();
    let body = 5 + 32 * good[4] as usize;
    // one flipped weight bit, anywhere in the tile
    for at in [body, body + 33, good.len() - 1] {
        let mut bad = good.clone();
        bad[at] ^= 0x10;
        let ix = e.tile_ix(lane, bad);
        custom(&e.send("x", &[ix], 400_000), Fault::TileProof);
    }
    if body > 5 {
        let mut bad = good.clone();
        bad[6] ^= 1;
        let ix = e.tile_ix(lane, bad);
        custom(&e.send("x", &[ix], 400_000), Fault::TileProof);
    }
    // the same tile claimed for another lane
    let mut bad = good.clone();
    bad[1] = 1;
    let ix = e.tile_ix(1, bad);
    custom(&e.send("x", &[ix], 400_000), Fault::TileProof);
    // lane id and lane account disagree
    let ix = e.tile_ix(1, good.clone());
    assert!(code(&e.send("x", &[ix], 400_000)).contains("InvalidAccountData"));
    // another tile index, an index past the end, a truncated tile
    let mut bad = good.clone();
    bad[2] = 200;
    let ix = e.tile_ix(lane, bad);
    custom(&e.send("x", &[ix], 400_000), Fault::TileIndex);
    let ix = e.tile_ix(lane, good[..good.len() - 34].to_vec());
    custom(&e.send("x", &[ix], 400_000), Fault::TileSize);

    // all tiles but one: the barrier must hold, also against replays of delivered tiles
    for (l, d) in &tiles[1..] {
        let ix = e.tile_ix(*l, d.clone());
        e.send("x", &[ix], 400_000).unwrap();
    }
    let before = e.svm.get_account(&e.lanes[1].0).unwrap().data;
    let dup = tiles.iter().find(|t| t.0 == 1).unwrap().clone();
    let ix = e.tile_ix(1, dup.1);
    e.send("x", &[ix], 400_000).unwrap();
    assert_eq!(before, e.svm.get_account(&e.lanes[1].0).unwrap().data, "a replay changes nothing");
    custom(&e.advance("x"), Fault::Incomplete);
    // lanes in the wrong order
    let mut ix = e.advance_ix(&e.head());
    ix.accounts.swap(2, 3);
    assert!(code(&e.send("x", &[ix], 450_000)).contains("InvalidAccountData"));
    let ix = e.tile_ix(lane, good);
    e.send("x", &[ix], 400_000).unwrap();
    // a stale cursor
    let mut ix = e.advance_ix(&e.head());
    ix.data = client::advance(h.cursor());
    custom(&e.send("x", &[ix], 450_000), Fault::Cursor);
    e.advance("x").unwrap();

    // expert the router did not pick
    e.until(&mut r, |h| matches!(h.op(), Op::Mat(Mat::ExpGateUp(_))));
    let h = e.head();
    // the batch's experts in streaming order
    let chosen = &h.union[..h.n_union as usize];
    let other = (0..h.cfg.n_expert).find(|x| !chosen.contains(x)).unwrap();
    custom(&e.begin_forged(h.phase_of(Mat::ExpGateUp(other))), Fault::PhaseProof);
    // a routed expert, but out of turn
    custom(&e.begin_forged(h.phase_of(Mat::ExpGateUp(chosen[1]))), Fault::PhaseProof);
    e.begin(h.phase_of(Mat::ExpGateUp(chosen[0]))).unwrap();

    // a foreign account in place of the slab
    let (lane, d) = e.tiles()[0].clone();
    let mut ix = e.tile_ix(lane, d);
    ix.accounts[1].pubkey = e.index;
    assert!(code(&e.send("x", &[ix], 400_000)).contains("InvalidAccountData"));

    // closing: only the authority, and no receipt for an unfinished run
    let thief = Keypair::new();
    e.svm.airdrop(&thief.pubkey(), 1_000_000_000).unwrap();
    let ix = e.close_ix(thief.pubkey(), None);
    assert!(code(&e.send_as("x", thief.pubkey(), &[ix], 400_000)).contains("MissingRequiredSignature"));
    let payer = e.payer.pubkey();
    let mut ix = e.close_ix(payer, None);
    ix.accounts[1].pubkey = thief.pubkey();
    assert!(code(&e.send("x", &[ix], 400_000)).contains("InvalidAccountData"));
    let receipt = Address::find_program_address(&[RECEIPT_SEED, e.header.as_ref()], &e.pid);
    let ix = e.close_ix(payer, Some(receipt));
    custom(&e.send("x", &[ix], 400_000), Fault::Mode);
    // an interrupted run still returns all of its rent
    let locked: u64 = e.scratch().iter().map(|a| e.lamports(a)).sum();
    let had = e.lamports(&payer);
    let ix = e.close_ix(payer, None);
    e.send("x", &[ix], 400_000).unwrap();
    assert_eq!(e.lamports(&payer), had + locked - 5_000);
    let _ = m;
}

#[test]
fn freeze_and_init_enforce_their_authorities() {
    let mut e = Env::new();
    let auth = Address::new_from_array(CANONICAL_PROTOCOL_AUTHORITY);
    let payer = e.payer.pubkey();
    // not the protocol authority / authority present but not signing
    let ix = e.freeze_ix(payer, true);
    assert!(code(&e.send("x", &[ix], 200_000)).contains("MissingRequiredSignature"));
    let ix = e.freeze_ix(auth, false);
    assert!(code(&e.send("x", &[ix], 200_000)).contains("MissingRequiredSignature"));
    // a manifest that is not frozen, or not owned by the manifest program
    e.set_manifest(0, Address::new_from_array(CANONICAL_MANIFEST_PROGRAM_ID));
    let ix = e.freeze_ix(auth, true);
    assert!(code(&e.send_as("x", auth, &[ix.clone()], 200_000)).contains("InvalidAccountData"));
    e.set_manifest(1, e.pid);
    assert!(code(&e.send_as("x", auth, &[ix.clone()], 200_000)).contains("IllegalOwner"));
    e.set_manifest(1, Address::new_from_array(CANONICAL_MANIFEST_PROGRAM_ID));
    // no session before the index exists
    let ixs = e.init_ixs(1, &[1], 1, true);
    assert!(e.send("x", &ixs, 1_400_000).is_err());
    e.freeze();
    assert!(code(&e.send_as("x", auth, &[ix], 200_000)).contains("Immutable"));

    // the slab must sign, the geometry must be the frozen one, prompts must fit
    let mut ixs = e.init_ixs(1, &[1], 1, false);
    let create = ixs.remove(0);
    e.send("x", &[create], 200_000).unwrap();
    assert!(code(&e.send("x", &ixs, 1_400_000)).contains("MissingRequiredSignature"));
    e.slab = Keypair::new();
    let mut ixs = e.init_ixs(1, &[1], 1, true);
    ixs[1].data[10 + LANES + 66 + 8] ^= 1;
    custom(&e.send("x", &ixs, 1_400_000), Fault::Config);
    let ixs = e.init_ixs(1, &[512], 1, true);
    custom(&e.send("x", &ixs, 1_400_000), Fault::Prompt);
    let ixs = e.init_ixs(1, &[1; 14], 3, true);
    custom(&e.send("x", &ixs, 1_400_000), Fault::Prompt);
    e.open(&[1], 1);
    // one slab cannot serve two sessions
    let mut ixs = e.init_ixs(2, &[1], 1, true);
    ixs.remove(0);
    assert!(code(&e.send("x", &ixs, 1_400_000)).contains("AccountAlreadyInitialized"));
}

/// Every BeginPhase and AdvanceBarrier of one token of the real model, plus sampled real tiles.
/// Lane contents of the tiles that are not sent come from the host engine.
/// `VMINFER_GGUF=.. VMINFER_INDEX=../index.vmidx cargo test --release -- --ignored real_geometry --nocapture`
#[test]
#[ignore = "needs the 21 GB model file"]
fn real_geometry_compute_units() {
    let path = |v: &str| PathBuf::from(std::env::var(v).unwrap_or_else(|_| panic!("set {v}")));
    let g = Gguf::open(&path("VMINFER_GGUF")).unwrap();
    let ix = Index::load(&g, &path("VMINFER_INDEX")).unwrap();
    let m: &'static Model = Box::leak(Box::new(Model { g, ix }));
    let mut e = Env::with(m);
    e.freeze();
    // VMINFER_PROMPT=29426,3722 measures a batch of two positions
    let prompt: Vec<u32> = std::env::var("VMINFER_PROMPT")
        .unwrap_or_else(|_| "760".into())
        .split(',')
        .map(|t| t.trim().parse().unwrap())
        .collect();
    e.open(&prompt, 1);
    let mut host = HostSession::new(&m.g, &m.ix.cfg, &prompt, 1).unwrap();
    loop {
        let h = e.head();
        let op = h.op();
        // every transaction gets exactly the compute budget the crank would ask for
        if let Op::Mat(mat) = op {
            let ix = e.begin_ix(client::begin_phase(&m.ix, h.phase_of(mat), h.cursor()));
            let budget = client::with_margin(client::TX_BASE_CU + client::begin_cu(&h));
            e.send("BeginPhase", &[ix], budget).unwrap();
            let h = e.head();
            let src = m.g.source(&h.cfg, h.stage.saturating_sub(1), mat, h.emb_phase()).unwrap();
            for k in [0u32, 17, 31, h.only_lane] {
                let n = src.cut.lane_tiles(&src.shape, k);
                let mut pick = vec![0, n / 2, n.saturating_sub(1)];
                if src.shape.kind == Kind::Row {
                    pick = vec![h.only_tile];
                }
                if n == 0 || (src.shape.kind == Kind::Row) != (op == Op::Mat(Mat::Embed) && k == h.only_lane) {
                    continue;
                }
                let tree = lane_tree(&m.g, &src, k);
                pick.dedup();
                for t in pick {
                    let ix = e.tile_ix(k, client::stream_tile(&m.g, &src, &tree, k, t));
                    let budget = client::with_margin(client::tile_cu(mat, src.ty) * h.slots());
                    e.send(&format!("StreamTile {} type {}", op_name(op), src.ty), &[ix], budget).unwrap();
                }
            }
        }
        let done = host.step().unwrap();
        if matches!(op, Op::Mat(_)) {
            for (k, lane) in host.lanes.iter().enumerate() {
                let mut a = e.svm.get_account(&e.lanes[k].0).unwrap();
                a.data[40..].copy_from_slice(&lane.bytes()[40..]);
                e.svm.set_account(e.lanes[k].0, a).unwrap();
            }
        }
        loop {
            let at = e.head();
            let ix = e.advance_ix(&at);
            let budget = client::with_margin(client::TX_BASE_CU + client::step_cu(&at));
            e.send(&format!("AdvanceBarrier {}", op_name(op)), &[ix], budget).unwrap();
            let n = e.head();
            if n.mode == MODE_DONE || (n.tok, n.stage, n.pc, n.bpos) != (h.tok, h.stage, h.pc, h.bpos) {
                break;
            }
        }
        if done {
            break;
        }
    }
    let (c, h) = (e.head(), *host.head());
    let slab = e.svm.get_account(&e.slab.pubkey()).unwrap().data;
    assert!(slab[64..] == host.slab.bytes()[64..], "slab differs");
    assert_eq!((c.receipt.tokens, c.logits_sha256, c.total_tiles), (h.receipt.tokens, h.logits_sha256, h.total_tiles));
    println!("\ntoken {} = {:?}, logits {}", c.receipt.tokens[1], m.g.token_text(c.receipt.tokens[1]), c.logits_sha256.map(|b| format!("{b:02x}")).concat());
    table(&e.costs);
    let worst = e.costs.iter().filter(|c| c.0.starts_with("Advance")).map(|c| c.1.max).max().unwrap();
    assert!(worst < 450_000, "a barrier step takes {worst} CU");
}

/// Vector steps read more history at later positions. Places a session at the last position it
/// can reach, with the real geometry, and checks that each step still fits its budget.
#[test]
fn longest_session_stays_within_the_step_budget() {
    let cfg = Cfg {
        eps_q60: 1_152_921_504_607, n_layer: 40, n_embd: 2048, n_vocab: 248_320, hc: 4, hc_rank: 256,
        full_interval: 4, n_head: 16, n_kv: 2, head_dim: 256, rope_dim: 64, rope_base: 10_000_000,
        d_conv: 4, d_state: 128, k_heads: 16, v_heads: 32, n_expert: 256, n_used: 8, n_ff: 512,
        n_ff_sh: 512, qsa_top_k: 2048, qsa_block: 4, eos: 248_046, reserved: [0; 4],
    };
    let mut e = Env::new();
    e.freeze();
    e.open(&[1], 1);
    let mut h = e.head();
    h.start(&cfg, &[1; 15], 1).unwrap();
    let r = h.regions();
    let mut words = vec![0i64; r.bytes() / 8];
    let mut rng = StdRng::seed_from_u64(12);
    words.iter_mut().for_each(|w| *w = rng.gen_range(-(3 << 24)..3 << 24));
    for hist in [r.conv_hist, r.gdn_k, r.gdn_u, r.gdn_g, r.kv] {
        // block floating point: plausible exponents, full mantissas
        words[hist.at..hist.at + hist.len].fill(7);
    }
    words[0] = SLAB_DISC as i64;
    let data: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let a = Account { lamports: 100_000_000_000, data, owner: e.pid, executable: false, rent_epoch: 0 };
    e.svm.set_account(e.slab.pubkey(), a).unwrap();
    // the last position, alone in its batch, reads the longest history
    (h.tok, h.nb, h.bpos) = (14, 1, 0);
    for stage in [1, 4] {
        for pc in 0.. {
            (h.stage, h.pc, h.chunk, h.mode) = (stage, pc, 0, MODE_READY);
            match h.op() {
                Op::End => break,
                Op::Mat(_) => continue,
                Op::Vec(_) => {}
            }
            for chunk in 0..h.chunks() {
                h.chunk = chunk;
                let mut a = e.svm.get_account(&e.header).unwrap();
                a.data.copy_from_slice(bytes_of(&h));
                e.svm.set_account(e.header, a).unwrap();
                let ix = e.advance_ix(&h);
                e.send(&format!("AdvanceBarrier {}", op_name(h.op())), &[ix], 1_400_000).unwrap();
            }
        }
    }
    e.costs.retain(|k, _| k.starts_with("Advance"));
    table(&e.costs);
    for (k, c) in &e.costs {
        assert!(c.max < 450_000, "{k} takes {} CU", c.max);
    }
}

/// A stranger who sends lamports to the predictable addresses must not be able to block anything,
/// and the dust ends up with the session's owner.
#[test]
fn prefunded_addresses_cannot_block_creation() {
    let mut e = Env::new();
    let dust = |e: &mut Env, at: Address, lamports: u64| {
        let a = Account { lamports, data: vec![], owner: SYSTEM, executable: false, rent_epoch: 0 };
        e.svm.set_account(at, a).unwrap();
    };
    let index = e.index;
    dust(&mut e, index, 1);
    e.freeze();
    let ixs = e.init_ixs(1, &[1], 1, true);
    let (header, lane) = (e.header, e.lanes[5].0);
    dust(&mut e, header, 1_000_000);
    dust(&mut e, lane, 5_000_000_000);
    e.send("x", &ixs, 1_400_000).unwrap();
    let payer = e.payer.pubkey();
    let (had, locked) = (e.lamports(&payer), e.scratch().iter().map(|a| e.lamports(a)).sum::<u64>());
    assert!(locked > 5_000_000_000);
    let ix = e.close_ix(payer, None);
    e.send("x", &[ix], 400_000).unwrap();
    assert_eq!(e.lamports(&payer), had + locked - 5_000);
}

/// Lanes open at the 10,240 bytes a program may give a new account in one instruction, with the
/// rent of a full lane. Until GrowLanes runs, nothing streams into them; a session closes at
/// either size, so its rent is never stranded. Growing twice changes nothing, and only lanes grow.
#[test]
fn lanes_grow_once_to_full_size_and_close_at_either_size() {
    assert!(LANE_SIZE > LANE_OPEN);
    let mut e = Env::new();
    e.freeze();
    let mut ixs = e.init_ixs(1, &[1, 2], 1, true);
    let grow = ixs.pop().unwrap();
    e.send("x", &ixs, 1_400_000).unwrap();
    let full = e.svm.minimum_balance_for_rent_exemption(LANE_SIZE);
    for (l, _) in e.lanes.clone() {
        let a = e.svm.get_account(&l).unwrap();
        assert_eq!((a.data.len(), a.lamports), (LANE_OPEN, full));
    }
    // a lane that has not grown takes no tiles
    let h = e.head();
    let Op::Mat(m) = h.op() else { panic!() };
    assert!(code(&e.begin(h.phase_of(m))).contains("InvalidAccountData"));

    // only this program's lanes grow
    let mut bad = grow.clone();
    bad.accounts[0] = AccountMeta::new(e.header, false);
    assert!(code(&e.send("x", &[bad], 200_000)).contains("InvalidAccountData"));
    let mut bad = grow.clone();
    bad.accounts[0] = AccountMeta::new(e.payer.pubkey(), false);
    assert!(code(&e.send("x", &[bad], 200_000)).contains("IllegalOwner"));

    // closing an ungrown session returns all its rent
    let payer = e.payer.pubkey();
    let before = e.lamports(&payer);
    let locked: u64 = e.scratch().iter().map(|a| e.lamports(a)).sum();
    let close = e.close_ix(payer, None);
    e.send("x", &[close], 200_000).unwrap();
    assert_eq!(e.lamports(&payer), before + locked - 5_000);
    assert!(e.scratch().iter().all(|a| e.lamports(a) == 0));

    // a grown session streams, and a second GrowLanes leaves its lanes as they are
    e.slab = Keypair::new();
    let ixs = e.init_ixs(2, &[1, 2], 1, true);
    let grow = ixs.last().unwrap().clone();
    e.send("x", &ixs, 1_400_000).unwrap();
    let h = e.head();
    let Op::Mat(m) = h.op() else { panic!() };
    e.begin(h.phase_of(m)).unwrap();
    let (lane, d) = e.tiles()[0].clone();
    let ix = e.tile_ix(lane, d);
    e.send("x", &[ix], 1_400_000).unwrap();
    let k = e.lanes[lane as usize].0;
    let had = e.svm.get_account(&k).unwrap().data;
    e.svm.expire_blockhash();
    e.send("x", &[grow], 200_000).unwrap();
    assert_eq!(e.svm.get_account(&k).unwrap().data, had);
    assert_eq!(had.len(), LANE_SIZE);
}
