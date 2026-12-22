//! Verifier persistence trait
//!
//! Defines the interface for verifier persistence operations

use anyhow::Result;
use async_trait::async_trait;

use crate::rental::RentalInfo;

/// Trait for verifier persistence operations
#[async_trait]
pub trait VerifierPersistence: Send + Sync {
    /// Save rental information
    async fn save_rental(&self, rental: &RentalInfo) -> Result<()>;

    /// Load rental by ID
    async fn load_rental(&self, rental_id: &str) -> Result<Option<RentalInfo>>;

    /// List all rentals operated by this verifier
    async fn list_verifier_rentals(&self) -> Result<Vec<RentalInfo>>;

    /// Query all rentals that are not in terminal states (not Stopped or Failed)
    async fn query_non_terminated_rentals(&self) -> Result<Vec<RentalInfo>>;

    /// Delete rental
    async fn delete_rental(&self, rental_id: &str) -> Result<()>;
}
