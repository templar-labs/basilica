-- Bourse nodes: the verifier's working state for nodes that Bourse providers
-- register through the API (the API's `bourse_nodes` is the system of record).
--
-- Chain-era data is not migrated (decision D9): every table keyed by a miner
-- UID, hotkey or hash-derived node id is recreated with the new keys. The
-- validator hotkey columns are gone because the verifier no longer has an
-- on-chain identity.
--
-- History behind past earnings, slashes and rentals is archived, never dropped:
-- those tables keep every row under a `*_chain_archive` name that no code reads.
-- Their indexes go, because SQLite cannot rename an index and the recreated
-- tables reuse the names. Working state (the metagraph copy, node profiles,
-- verification results, collateral) is dropped.

DROP INDEX IF EXISTS idx_weight_history_miner;
DROP INDEX IF EXISTS idx_weight_history_category;
DROP INDEX IF EXISTS idx_weight_history_block;
ALTER TABLE weight_allocation_history RENAME TO weight_allocation_history_chain_archive;
DROP INDEX IF EXISTS idx_emission_metrics_timestamp;
DROP INDEX IF EXISTS idx_emission_metrics_block;
ALTER TABLE emission_metrics RENAME TO emission_metrics_chain_archive;
DROP INDEX IF EXISTS idx_delivery_cache_period;
ALTER TABLE miner_delivery_cache RENAME TO miner_delivery_cache_chain_archive;
DROP INDEX IF EXISTS idx_availability_log_current_unique;
DROP INDEX IF EXISTS idx_availability_log_hotkey_node_effective;
DROP INDEX IF EXISTS idx_availability_log_expiration;
DROP INDEX IF EXISTS idx_availability_log_effective_id;
ALTER TABLE availability_log RENAME TO availability_log_chain_archive;
ALTER TABLE rentals RENAME TO rentals_chain_archive;
DROP INDEX IF EXISTS idx_incentive_slash_events_unprocessed;
ALTER TABLE incentive_slash_events RENAME TO incentive_slash_events_chain_archive;

DROP TABLE IF EXISTS weight_set_epochs;
DROP TABLE IF EXISTS miner_prover_results;
DROP TABLE IF EXISTS miner_gpu_profiles;
DROP TABLE IF EXISTS verification_requests;
DROP TABLE IF EXISTS miner_nodes;
DROP TABLE IF EXISTS miners;
DROP TABLE IF EXISTS collateral_status;
DROP TABLE IF EXISTS collateral_grace_periods;
DROP TABLE IF EXISTS node_hardware_profile;
DROP TABLE IF EXISTS node_speedtest_profile;
DROP TABLE IF EXISTS node_network_profile;
DROP TABLE IF EXISTS node_docker_profile;
DROP TABLE IF EXISTS node_nat_profile;
DROP TABLE IF EXISTS node_storage_profile;
DROP TABLE IF EXISTS gpu_uuid_assignments;
DROP TABLE IF EXISTS executor_misbehaviour_log;
DROP TABLE IF EXISTS verification_logs;

-- Unprocessed slash events are keyed by hash-derived node ids the API would
-- refuse (they are not in bourse_nodes) and a submitter could retry for ever,
-- so they stay in the archive and the new table, as 018 defined it, starts
-- empty. The CU generator progress row (018) is kept on purpose: it holds only
-- the last completed hour, so a reset would regenerate hours that were already
-- settled or are deliberately never paid.
CREATE TABLE incentive_slash_events (
  idempotency_key TEXT PRIMARY KEY,
  node_id TEXT NOT NULL,
  reason TEXT NOT NULL,
  rental_id TEXT,
  slash_mode TEXT,
  applied_slash_pct INTEGER,
  detected_at_ms INTEGER NOT NULL,
  processed_at_ms INTEGER,
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_incentive_slash_events_unprocessed
  ON incentive_slash_events (processed_at_ms, detected_at_ms);

-- One row per machine in the node directory. Normal work (verification,
-- placement, rentals) only ever sees rows with address_claimed = 1; unclaimed
-- rows exist so the claim probe can find them and nothing else.
CREATE TABLE nodes (
  node_id TEXT PRIMARY KEY,
  bourse_provider_id TEXT NOT NULL,
  provider_status TEXT NOT NULL DEFAULT 'active'
    CHECK (provider_status IN ('pending', 'active', 'suspended', 'closed')),
  lifecycle TEXT NOT NULL DEFAULT 'active'
    CHECK (lifecycle IN ('active', 'draining', 'retired')),
  address_claimed INTEGER NOT NULL CHECK (address_claimed IN (0, 1)),
  -- 0 once the node left the directory snapshot (treated as retired)
  in_directory INTEGER NOT NULL DEFAULT 1 CHECK (in_directory IN (0, 1)),
  directory_generation INTEGER NOT NULL DEFAULT 0,
  left_directory_at TEXT,
  -- Connection details: IPv4 literal, port and user as registered
  node_ip TEXT NOT NULL,
  ssh_port INTEGER NOT NULL CHECK (ssh_port BETWEEN 1 AND 65535),
  ssh_user TEXT NOT NULL,
  ssh_endpoint TEXT NOT NULL,
  host_key_lines TEXT NOT NULL,
  host_keys_updated_at TEXT,
  hourly_rate_cents INTEGER DEFAULT NULL,
  -- Verification outcome reported back to the API
  verification_state TEXT NOT NULL
    CHECK (verification_state IN ('awaiting_approval', 'awaiting_setup', 'verifying', 'verified', 'failed', 'unreachable')),
  verification_reason TEXT,
  last_verified_at TEXT,
  consecutive_failures INTEGER NOT NULL DEFAULT 0,
  next_verification_at TEXT,
  reported_state TEXT,
  reported_reason TEXT,
  -- Claim probe schedule (15 minutes for 24 hours, then hourly up to 7 days,
  -- 300 attempts for the node's lifetime)
  claim_probe_attempts INTEGER NOT NULL DEFAULT 0,
  claim_probe_first_at TEXT,
  claim_probe_last_at TEXT,
  claim_probe_next_at TEXT,
  claim_probe_requested_at TEXT,
  -- The provider account's age, which breaks probe ties between providers
  provider_created_at TEXT,
  -- Runtime state read by the prover and the rental code
  gpu_model TEXT,
  gpu_count INTEGER NOT NULL DEFAULT 0,
  gpu_category TEXT,
  status TEXT DEFAULT 'unknown',
  last_node_check TEXT,
  last_provider_health_check TEXT,
  active_rental_id TEXT DEFAULT NULL,
  extra_mount_path TEXT,
  created_at TEXT NOT NULL,
  updated_at TEXT
);

CREATE INDEX idx_nodes_provider ON nodes(bourse_provider_id);
CREATE INDEX idx_nodes_status ON nodes(status);
CREATE INDEX idx_nodes_placement
  ON nodes(address_claimed, provider_status, lifecycle, verification_state);
CREATE INDEX idx_nodes_pricing ON nodes(node_id, hourly_rate_cents);
CREATE INDEX idx_nodes_active_rental ON nodes(active_rental_id);
CREATE INDEX idx_nodes_node_check ON nodes(last_node_check);
CREATE INDEX idx_nodes_claim_probe ON nodes(address_claimed, claim_probe_next_at);
-- One claimed node per address. Unclaimed nodes may share an address: the
-- probe is deduplicated per target and the API arbitrates the claim. Rows that
-- left the directory snapshot are excluded, so a stale claimed row can never
-- make the next snapshot's insert for the same address fail.
CREATE UNIQUE INDEX idx_nodes_claimed_address
  ON nodes(node_ip, ssh_port)
  WHERE address_claimed = 1 AND lifecycle <> 'retired' AND in_directory = 1;

-- Last applied directory snapshot, so a failed or partial sync never empties
-- the node set and a complete empty snapshot is still applied.
CREATE TABLE directory_sync (
  id INTEGER PRIMARY KEY CHECK (id = 1),
  generation INTEGER NOT NULL,
  nodes_total INTEGER NOT NULL,
  claim_candidates_total INTEGER NOT NULL,
  synced_at TEXT NOT NULL,
  last_error TEXT,
  last_error_at TEXT
);

CREATE TABLE verification_logs (
  id TEXT PRIMARY KEY,
  node_id TEXT NOT NULL,
  verification_type TEXT NOT NULL,
  timestamp TEXT NOT NULL,
  score REAL NOT NULL,
  success INTEGER NOT NULL,
  details TEXT NOT NULL,
  duration_ms INTEGER NOT NULL,
  error_message TEXT,
  last_binary_validation TEXT,
  last_binary_validation_score REAL,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE INDEX idx_verification_logs_node_time ON verification_logs(node_id, timestamp);

CREATE TABLE rentals (
  id TEXT PRIMARY KEY,
  node_id TEXT NOT NULL,
  bourse_provider_id TEXT NOT NULL,
  container_id TEXT NOT NULL,
  ssh_session_id TEXT NOT NULL,
  ssh_credentials TEXT NOT NULL,
  state TEXT NOT NULL,
  created_at TEXT NOT NULL,
  container_spec TEXT NOT NULL,
  customer_public_key TEXT,
  docker_image TEXT,
  env_vars TEXT,
  gpu_requirements TEXT,
  ssh_access_info TEXT,
  cost_per_hour REAL,
  status TEXT,
  updated_at TEXT,
  started_at TEXT,
  terminated_at TEXT,
  termination_reason TEXT,
  total_cost REAL,
  metadata TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX idx_rentals_node ON rentals(node_id);
CREATE INDEX idx_rentals_provider ON rentals(bourse_provider_id);

-- Per-node profiles, now keyed by node_id alone (the id is globally unique)
CREATE TABLE node_hardware_profile (
  node_id TEXT PRIMARY KEY,
  cpu_model TEXT,
  cpu_cores INTEGER,
  ram_gb INTEGER,
  disk_gb INTEGER,
  full_hardware_json TEXT,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP,
  updated_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE node_speedtest_profile (
  node_id TEXT PRIMARY KEY,
  download_mbps REAL,
  upload_mbps REAL,
  test_timestamp TEXT NOT NULL,
  test_server TEXT,
  full_result_json TEXT,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP,
  updated_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE node_network_profile (
  node_id TEXT PRIMARY KEY,
  ip_address TEXT,
  hostname TEXT,
  city TEXT,
  region TEXT,
  country TEXT,
  location TEXT,
  organization TEXT,
  postal_code TEXT,
  timezone TEXT,
  test_timestamp TEXT NOT NULL,
  full_result_json TEXT,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP,
  updated_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE node_docker_profile (
  node_id TEXT PRIMARY KEY,
  service_active BOOLEAN NOT NULL,
  docker_version TEXT,
  images_pulled TEXT,
  dind_supported BOOLEAN DEFAULT 0,
  validation_error TEXT,
  full_json TEXT,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP,
  updated_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE node_nat_profile (
  node_id TEXT PRIMARY KEY,
  is_accessible BOOLEAN NOT NULL,
  test_port INTEGER NOT NULL,
  test_path TEXT NOT NULL,
  container_id TEXT,
  response_content TEXT,
  test_timestamp TEXT NOT NULL,
  full_json TEXT NOT NULL,
  error_message TEXT,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP,
  updated_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE node_storage_profile (
  node_id TEXT PRIMARY KEY,
  total_bytes INTEGER NOT NULL,
  available_bytes INTEGER NOT NULL,
  required_bytes INTEGER NOT NULL,
  filesystem_details TEXT NOT NULL,
  collection_timestamp TEXT NOT NULL,
  full_json TEXT NOT NULL,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP,
  updated_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_node_hardware_updated ON node_hardware_profile(updated_at);
CREATE INDEX idx_node_speedtest_timestamp ON node_speedtest_profile(test_timestamp);
CREATE INDEX idx_node_network_timestamp ON node_network_profile(test_timestamp);
CREATE INDEX idx_node_network_country ON node_network_profile(country);
CREATE INDEX idx_node_docker_updated ON node_docker_profile(updated_at);

-- GPU scoring profile per node (was per miner UID)
CREATE TABLE node_gpu_profiles (
  node_id TEXT PRIMARY KEY,
  bourse_provider_id TEXT NOT NULL,
  gpu_counts_json TEXT NOT NULL,
  total_score REAL NOT NULL,
  verification_count INTEGER NOT NULL,
  last_updated TEXT NOT NULL,
  last_successful_validation TEXT,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP,
  CONSTRAINT valid_score CHECK (
    total_score >= 0.0
    AND total_score <= 1.0
  ),
  CONSTRAINT valid_count CHECK (verification_count >= 0)
);

CREATE INDEX idx_gpu_profiles_score ON node_gpu_profiles(total_score DESC);
CREATE INDEX idx_gpu_profiles_updated ON node_gpu_profiles(last_updated);
CREATE INDEX idx_gpu_profiles_provider ON node_gpu_profiles(bourse_provider_id);

CREATE TABLE gpu_uuid_assignments (
  gpu_uuid TEXT PRIMARY KEY,
  gpu_index INTEGER NOT NULL,
  node_id TEXT NOT NULL,
  bourse_provider_id TEXT NOT NULL,
  gpu_name TEXT,
  gpu_memory_gb REAL DEFAULT NULL,
  last_verified TEXT NOT NULL,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP,
  updated_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX idx_gpu_assignments_node ON gpu_uuid_assignments(node_id);
CREATE INDEX idx_gpu_assignments_provider ON gpu_uuid_assignments(bourse_provider_id);
CREATE INDEX idx_gpu_assignments_provider_node
  ON gpu_uuid_assignments(bourse_provider_id, node_id);

-- Bans key on the provider as well as the node, so retiring and re-adding a
-- node does not clear its provider's misbehaviour.
CREATE TABLE executor_misbehaviour_log (
  bourse_provider_id TEXT NOT NULL,
  node_id TEXT NOT NULL,
  recorded_at TEXT NOT NULL,
  endpoint_executor TEXT NOT NULL,
  type_of_misbehaviour TEXT NOT NULL,
  details TEXT NOT NULL,
  created_at TEXT DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (bourse_provider_id, node_id, recorded_at)
);

CREATE INDEX idx_misbehaviour_node_id ON executor_misbehaviour_log(node_id);
CREATE INDEX idx_misbehaviour_provider_recorded
  ON executor_misbehaviour_log(bourse_provider_id, recorded_at);
CREATE INDEX idx_misbehaviour_recorded_at ON executor_misbehaviour_log(recorded_at);

CREATE TABLE availability_log (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  bourse_provider_id TEXT NOT NULL,
  node_id TEXT NOT NULL,
  is_available INTEGER NOT NULL CHECK (is_available IN (0, 1)),
  is_rented INTEGER NOT NULL CHECK (is_rented IN (0, 1)),
  is_validated INTEGER NOT NULL CHECK (is_validated IN (0, 1)),
  source TEXT NOT NULL,
  source_metadata TEXT,
  gpu_category TEXT,
  gpu_count INTEGER,
  row_effective_at INTEGER NOT NULL,
  row_expiration_at INTEGER,
  is_current INTEGER NOT NULL CHECK (is_current IN (0, 1)),
  created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
  CHECK (
    (is_current = 1 AND row_expiration_at IS NULL)
    OR (is_current = 0 AND row_expiration_at IS NOT NULL)
  )
);

CREATE UNIQUE INDEX idx_availability_log_current_unique
  ON availability_log (bourse_provider_id, node_id)
  WHERE is_current = 1;
CREATE INDEX idx_availability_log_provider_node_effective
  ON availability_log (bourse_provider_id, node_id, row_effective_at DESC);
CREATE INDEX idx_availability_log_expiration
  ON availability_log (row_expiration_at);
CREATE INDEX idx_availability_log_effective_id
  ON availability_log (row_effective_at ASC, id ASC);
