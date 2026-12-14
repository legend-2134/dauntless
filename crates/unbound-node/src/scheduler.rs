use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use tokio::sync::oneshot;

/// 3-tier strict preemption priority lanes:
/// - `Oracle` (Lane 0): On-chain `PromptRequestPDA` jobs (150-slot expiry + escrowed SOL)
/// - `Sovereign` (Lane 1): `x402` paid requests & SIWS-verified `$UNBOUND` SPL holders
/// - `Trial` (Lane 2): Unauthenticated 5-prompt free browser trials
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PriorityLane {
    Oracle = 0,
    Sovereign = 1,
    Trial = 2,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct QueueTelemetry {
    pub active_gpu_slots: usize,
    pub max_gpu_slots: usize,
    pub queued_total: usize,
    pub max_queue_depth: usize,
    pub lane0_oracle_queued: usize,
    pub lane1_sovereign_queued: usize,
    pub lane2_trial_queued: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct QueueOverloadError {
    pub retry_after_secs: u64,
    pub telemetry: QueueTelemetry,
}

struct SchedulerInner {
    active_slots: usize,
    lane0_oracle: VecDeque<oneshot::Sender<()>>,
    lane1_sovereign: VecDeque<oneshot::Sender<()>>,
    lane2_trial: VecDeque<oneshot::Sender<()>>,
}

impl SchedulerInner {
    fn total_queued(&self) -> usize {
        self.lane0_oracle.len() + self.lane1_sovereign.len() + self.lane2_trial.len()
    }

    fn snapshot(&self, max_gpu_slots: usize, max_queue_depth: usize) -> QueueTelemetry {
        QueueTelemetry {
            active_gpu_slots: self.active_slots,
            max_gpu_slots,
            queued_total: self.total_queued(),
            max_queue_depth,
            lane0_oracle_queued: self.lane0_oracle.len(),
            lane1_sovereign_queued: self.lane1_sovereign.len(),
            lane2_trial_queued: self.lane2_trial.len(),
        }
    }

    fn pop_highest_live(&mut self) -> Option<oneshot::Sender<()>> {
        for queue in [
            &mut self.lane0_oracle,
            &mut self.lane1_sovereign,
            &mut self.lane2_trial,
        ] {
            while let Some(tx) = queue.pop_front() {
                if !tx.is_closed() {
                    return Some(tx);
                }
            }
        }
        None
    }

    fn prune_closed(&mut self) {
        self.lane0_oracle.retain(|tx| !tx.is_closed());
        self.lane1_sovereign.retain(|tx| !tx.is_closed());
        self.lane2_trial.retain(|tx| !tx.is_closed());
    }
}

/// Bounded 3-lane GPU concurrency controller enforcing strict `Lane 0 > Lane 1 > Lane 2`
/// preemption and deterministic HTTP 429 shedding when queue depth hits `max_queue_depth`.
pub struct GpuScheduler {
    max_gpu_slots: usize,
    max_queue_depth: usize,
    inner: Mutex<SchedulerInner>,
}

/// RAII permit holding one active GPU slot; releases or hands off to the highest-priority
/// waiting lane on `Drop`.
pub struct GpuSlotPermit {
    scheduler: Arc<GpuScheduler>,
}

impl Drop for GpuSlotPermit {
    fn drop(&mut self) {
        self.scheduler.release_slot();
    }
}

impl GpuScheduler {
    pub fn new(max_gpu_slots: usize, max_queue_depth: usize) -> Arc<Self> {
        Arc::new(Self {
            max_gpu_slots: max_gpu_slots.max(1),
            max_queue_depth,
            inner: Mutex::new(SchedulerInner {
                active_slots: 0,
                lane0_oracle: VecDeque::new(),
                lane1_sovereign: VecDeque::new(),
                lane2_trial: VecDeque::new(),
            }),
        })
    }

    pub fn snapshot(&self) -> QueueTelemetry {
        let mut guard = self.inner.lock().unwrap();
        guard.prune_closed();
        guard.snapshot(self.max_gpu_slots, self.max_queue_depth)
    }

    /// Acquires one GPU execution slot in the requested priority lane.
    /// Returns `Err(QueueOverloadError)` immediately if the queue is at `max_queue_depth`.
    pub async fn acquire(
        self: &Arc<Self>,
        lane: PriorityLane,
    ) -> Result<GpuSlotPermit, QueueOverloadError> {
        let rx_opt = {
            let mut guard = self.inner.lock().unwrap();
            guard.prune_closed();

            if guard.active_slots < self.max_gpu_slots && guard.total_queued() == 0 {
                guard.active_slots += 1;
                None
            } else if guard.total_queued() >= self.max_queue_depth {
                let telemetry = guard.snapshot(self.max_gpu_slots, self.max_queue_depth);
                let retry_after_secs = ((telemetry.queued_total / self.max_gpu_slots).max(1) as u64)
                    .min(30);
                return Err(QueueOverloadError {
                    retry_after_secs,
                    telemetry,
                });
            } else {
                let (tx, rx) = oneshot::channel();
                match lane {
                    PriorityLane::Oracle => guard.lane0_oracle.push_back(tx),
                    PriorityLane::Sovereign => guard.lane1_sovereign.push_back(tx),
                    PriorityLane::Trial => guard.lane2_trial.push_back(tx),
                }
                Some(rx)
            }
        };

        if let Some(rx) = rx_opt {
            // Wait until a slot hands off directly to this waiter.
            // If this future is cancelled before wakeup, `tx.is_closed()` becomes true and
            // `release_slot()` skips it cleanly without leaking the slot.
            let _ = rx.await;
        }

        Ok(GpuSlotPermit {
            scheduler: Arc::clone(self),
        })
    }

    fn release_slot(&self) {
        let mut guard = self.inner.lock().unwrap();
        while let Some(tx) = guard.pop_highest_live() {
            // Direct slot handoff: `active_slots` stays unchanged if receiver accepts
            if tx.send(()).is_ok() {
                return;
            }
        }
        guard.active_slots = guard.active_slots.saturating_sub(1);
    }
}
