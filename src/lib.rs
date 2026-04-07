use rr_nkc_core::{
    guard_for_scale, AagaGate, AagaError, NkcCapabilityProfile, NkcEventLoop,
    NkcCapabilities, NkcScale, StaticLeaseStore,
};
use rr_nkc_core::{KernelEvent, LocalVerdict, LeaseGrant, GuardSet, RightClass};

#[derive(Clone, Debug, Default)]
pub struct WebProfile;

impl NkcCapabilityProfile for WebProfile {
    fn profile_slug(&self) -> &'static str {
        "nkc-web"
    }

    fn capabilities(&self) -> NkcCapabilities {
        NkcCapabilities {
            scale: NkcScale::Mini,
            static_rules: true,
            signature_verification: false,
            rc_binding: false,
            asc_voting: false,
            federated_consensus: false,
            ze_proof: false,
        }
    }

    fn check_right_matrix(&self, _event: &KernelEvent) -> LocalVerdict {
        LocalVerdict::Approve
    }

    fn apply_execution_guards(
        &self,
        _event: &KernelEvent,
        _lease: &LeaseGrant,
    ) -> Result<GuardSet, AagaError> {
        Ok(guard_for_scale(NkcScale::Mini, false))
    }

    fn authority_level(&self, lease: &LeaseGrant) -> u16 {
        lease.max_authority_level
    }

    fn reactor_binding(&self) -> rr_nkc_core::ReactorBinding {
        rr_nkc_core::ReactorBinding::Royda
    }
}

pub struct NkcWebKernel {
    pub loop_: NkcEventLoop<WebProfile>,
}

impl NkcWebKernel {
    pub fn new(leases: StaticLeaseStore) -> Self {
        let gate = AagaGate::new(WebProfile, leases);
        Self {
            loop_: NkcEventLoop::new(gate),
        }
    }

    pub fn submit(&mut self, event: KernelEvent) {
        self.loop_.submit(event);
    }

    pub fn drain(&mut self, limit: usize) -> Vec<rr_nkc_core::AdmissionRecord> {
        self.loop_.drain(limit)
    }

    pub fn default_execute_right() -> RightClass {
        RightClass::Execute
    }
}
