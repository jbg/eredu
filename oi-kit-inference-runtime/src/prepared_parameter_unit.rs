//! Reuse of execution operators derived from one canonical parameter resource.

use oi_kit_inference_nn::{
    Error, ParameterVisitor, ParameterVisitorMut, Parameterized, Tensor, TensorContextKey,
};

/// Owns a parameter resource and its context-specific execution operators.
/// Derived operators live only as long as the owning parameter resource.
pub struct PreparedParameterUnit<P, O> {
    parameters: P,
    prepared: Option<(TensorContextKey, O)>,
}

impl<P, O> PreparedParameterUnit<P, O> {
    /// Creates a resource whose operators are prepared on first use.
    pub const fn new(parameters: P) -> Self {
        Self {
            parameters,
            prepared: None,
        }
    }

    /// Borrows the authoritative parameters without exposing the derived operators.
    pub const fn parameters(&self) -> &P {
        &self.parameters
    }

    /// Uses the operators for this context, preparing them if needed.
    ///
    /// A context without an immutable key uses transient operators. The
    /// preparation must depend only on the parameters and stable configuration.
    pub fn with_prepared<T: Tensor, R>(
        &mut self,
        context: &T::Context,
        prepare: impl FnOnce(&P) -> Result<O, Error>,
        execute: impl FnOnce(&mut O) -> Result<R, Error>,
    ) -> Result<R, Error> {
        let key = T::immutable_context_key(context)?;
        if self.prepared.as_ref().map(|(key, _)| *key) != key {
            self.prepared = None;
        }
        let Some(key) = key else {
            return execute(&mut prepare(&self.parameters)?);
        };
        if self.prepared.is_none() {
            self.prepared = Some((key, prepare(&self.parameters)?));
        }
        let result = execute(&mut self.prepared.as_mut().expect("prepared operators").1);
        if result.is_err() {
            self.prepared = None;
        }
        result
    }
}

impl<P: Clone, O> Clone for PreparedParameterUnit<P, O> {
    fn clone(&self) -> Self {
        Self::new(self.parameters.clone())
    }
}

impl<T: 'static, P: Parameterized<T>, O> Parameterized<T> for PreparedParameterUnit<P, O> {
    fn visit_parameters<'a, V: ParameterVisitor<'a, T>>(&'a self, visitor: &mut V) {
        self.parameters.visit_parameters(visitor);
    }

    fn visit_parameters_mut<'a, V: ParameterVisitorMut<'a, T>>(&'a mut self, visitor: &mut V) {
        self.prepared = None;
        self.parameters.visit_parameters_mut(visitor);
    }

    fn set_trainable(&mut self, trainable: bool) {
        self.prepared = None;
        self.parameters.set_trainable(trainable);
    }
}
