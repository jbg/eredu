//! Residency-aware execution of a stateless vision encoder and projector.

use crate::{
    ExecutionUnitAddressMap, LayerwiseAcquireError, LayerwisePolicy, LayerwisePolicyForward,
};
use oi_kit_inference_nn::{Error, NeuralBackend, Tensor};

/// One encoder invocation's architecture-owned continuation.
pub trait VisionContinuation<B: NeuralBackend, U>: Sized {
    /// Semantic identity of the next weight unit.
    type Unit: Copy;

    /// Next unit in the admitted invocation.
    fn next_unit(&self) -> Self::Unit;

    /// Image input or current encoder activation.
    fn activation(&self) -> &B::Tensor;

    /// Additional activation roots retained across unit boundaries.
    fn retained(&self) -> impl Iterator<Item = &B::Tensor>;

    /// Runs one unit without acquiring or retiring its parameters.
    fn submit(
        &self,
        unit: &mut U,
        context: &<B::Tensor as Tensor>::Context,
    ) -> Result<VisionAdvance<Self, B::Tensor>, Error>;
}

/// Submitted continuation or projected decoder rows.
pub enum VisionAdvance<C, T> {
    /// Another encoder unit remains.
    Continue(C),
    /// The final projection has completed submission.
    Projected(T),
}

/// Observable progress through an encoder invocation.
pub enum VisionProgress<T> {
    /// Another unit is ready.
    Pending,
    /// Final encoder activation and language-width rows.
    Complete {
        /// Activation before projection.
        hidden: T,
        /// Projected decoder rows.
        projected: T,
    },
}

/// Exclusive traversal over an installed unit policy. Dropping it aborts any
/// unfinished acquisition or native submission through the policy guard.
pub struct VisionTraversal<'a, B, U, P, C, Build>
where
    B: NeuralBackend,
    P: LayerwisePolicy<B, U>,
{
    addresses: &'a ExecutionUnitAddressMap,
    policy: Option<LayerwisePolicyForward<'a, B, U, P>>,
    context: &'a <B::Tensor as Tensor>::Context,
    current: Option<C>,
    build: Build,
    ordinal: usize,
}

impl<'a, B, U, P, C, Build> VisionTraversal<'a, B, U, P, C, Build>
where
    B: NeuralBackend,
    P: LayerwisePolicy<B, U>,
    P::Error: std::error::Error + Send + Sync + 'static,
    C: VisionContinuation<B, U>,
    Build: Fn(C::Unit, &<B::Tensor as Tensor>::Context) -> Result<U, Error>,
{
    /// Starts before any weight unit is acquired.
    pub fn begin(
        addresses: &'a ExecutionUnitAddressMap,
        policy: &'a mut P,
        current: C,
        build: Build,
        context: &'a <B::Tensor as Tensor>::Context,
    ) -> Result<Self, Error> {
        let policy = LayerwisePolicyForward::begin(policy, current.activation(), context)
            .map_err(Error::backend_source)?;
        Ok(Self {
            addresses,
            policy: Some(policy),
            context,
            current: Some(current),
            build,
            ordinal: 0,
        })
    }

    /// Next unit while the pass is live.
    pub fn next_unit(&self) -> Option<C::Unit> {
        self.current.as_ref().map(C::next_unit)
    }

    /// Acquires, submits and completes one unit before advancing.
    pub fn advance(&mut self) -> Result<VisionProgress<B::Tensor>, Error> {
        let current = self
            .current
            .take()
            .ok_or_else(|| Error::backend("vision pass is terminal"))?;
        let mut policy = self
            .policy
            .take()
            .expect("live vision pass owns a policy transaction");
        let mut addresses = self.addresses.logical_addresses().skip(self.ordinal);
        let address = addresses
            .next()
            .ok_or_else(|| Error::backend("vision invocation ended before projection"))?;
        let last = addresses.next().is_none();
        let unit = policy
            .acquire(self.ordinal, address, |context| {
                (self.build)(current.next_unit(), context)
            })
            .map_err(|error| match error {
                LayerwiseAcquireError::Architecture(error) => error,
                LayerwiseAcquireError::Policy(error) => Error::backend_source(error),
            })?;
        let previous = current.activation();
        match current.submit(unit, self.context)? {
            VisionAdvance::Continue(next) if !last => {
                policy
                    .complete(
                        next.activation(),
                        next.retained(),
                        std::iter::once(previous).chain(current.retained()),
                    )
                    .map_err(Error::backend_source)?;
                self.policy = Some(policy);
                self.current = Some(next);
                self.ordinal += 1;
                Ok(VisionProgress::Pending)
            }
            VisionAdvance::Projected(projected) if last => {
                policy
                    .complete(&projected, current.retained(), std::iter::once(previous))
                    .map_err(Error::backend_source)?;
                policy.finish(&projected).map_err(Error::backend_source)?;
                Ok(VisionProgress::Complete {
                    hidden: previous.clone(),
                    projected,
                })
            }
            _ => Err(Error::backend(
                "vision continuation differs from the admitted unit sequence",
            )),
        }
    }

    /// Drains the same traversal used for controlled advancement.
    pub fn finish(mut self) -> Result<(B::Tensor, B::Tensor), Error> {
        loop {
            if let VisionProgress::Complete { hidden, projected } = self.advance()? {
                return Ok((hidden, projected));
            }
        }
    }
}
