-- Every GPU UUID a node ever reported. A UUID already seen on another
-- non-retired node, or on any node of a different provider, fails the later
-- node with gpu_uuid_conflict.
CREATE TABLE gpu_uuid_history (
  gpu_uuid TEXT NOT NULL,
  node_id TEXT NOT NULL,
  bourse_provider_id TEXT NOT NULL,
  first_seen_at TEXT NOT NULL,
  last_seen_at TEXT NOT NULL,
  PRIMARY KEY (gpu_uuid, node_id)
);

CREATE INDEX idx_gpu_uuid_history_node ON gpu_uuid_history(node_id);
CREATE INDEX idx_gpu_uuid_history_provider ON gpu_uuid_history(bourse_provider_id);
