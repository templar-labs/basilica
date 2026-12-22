//! Upgrading a chain-era validator database archives its slash, earnings and
//! rental history (021) and starts the recreated tables empty.

use sqlx::migrate::Migrate;
use sqlx::sqlite::SqlitePoolOptions;
use sqlx::Executor;

static MIGRATIONS: sqlx::migrate::Migrator = sqlx::migrate!("./migrations");

#[tokio::test]
async fn chain_era_history_is_archived_not_dropped() {
    let pool = SqlitePoolOptions::new()
        .max_connections(1)
        .connect("sqlite::memory:")
        .await
        .unwrap();
    let mut connection = pool.acquire().await.unwrap();
    connection.ensure_migrations_table().await.unwrap();
    for migration in MIGRATIONS.iter().filter(|m| m.version < 21) {
        connection.apply(migration).await.unwrap();
    }
    connection
        .execute(
            "INSERT INTO incentive_slash_events (idempotency_key, node_id, reason, detected_at_ms) \
             VALUES ('k', 'node-1', 'test', 1); \
             INSERT INTO miner_delivery_cache (period_start, period_end, deliveries, received_at) \
             VALUES ('2026-01-01', '2026-01-02', '[]', '2026-01-02'); \
             INSERT INTO emission_metrics (id, timestamp, burn_amount, burn_percentage, \
                 category_distributions_json, total_miners, weight_set_block) \
             VALUES (1, '2026-01-01', 0, 0, '{}', 1, 7); \
             INSERT INTO weight_allocation_history (miner_uid, gpu_category, allocated_weight, \
                 miner_score, category_total_score, weight_set_block, timestamp, \
                 emission_metrics_id) \
             VALUES (3, 'H100', 10, 0.5, 1.0, 7, '2026-01-01', 1);",
        )
        .await
        .unwrap();
    drop(connection);

    MIGRATIONS.run(&pool).await.unwrap();

    for (table, rows) in [
        ("incentive_slash_events_chain_archive", 1),
        ("incentive_slash_events", 0),
        ("miner_delivery_cache_chain_archive", 1),
        ("emission_metrics_chain_archive", 1),
        ("weight_allocation_history_chain_archive", 1),
        ("rentals_chain_archive", 0),
        ("rentals", 0),
        ("availability_log_chain_archive", 0),
        ("availability_log", 0),
    ] {
        let count: i64 = sqlx::query_scalar(&format!("SELECT COUNT(*) FROM {table}"))
            .fetch_one(&pool)
            .await
            .unwrap_or_else(|e| panic!("{table}: {e}"));
        assert_eq!(count, rows, "{table}");
    }
}
