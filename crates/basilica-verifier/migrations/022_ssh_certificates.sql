-- SSH user certificates: serial counter, CA rotation progress and the CA lines
-- installed on each node.

-- Single-row counter; the certificate serial is read and advanced in one
-- transaction so serials never repeat.
CREATE TABLE ssh_cert_serial (
  id INTEGER PRIMARY KEY CHECK (id = 1),
  next INTEGER NOT NULL CHECK (next >= 1)
);

INSERT INTO ssh_cert_serial (id, next) VALUES (1, 1);

-- One row per previous CA whose rotation is in progress
CREATE TABLE ssh_ca_rotation (
  previous_ca_fingerprint TEXT PRIMARY KEY,
  started_at TEXT NOT NULL
);

-- CA lines (tagged basilica-node-ca-<fingerprint>) the verifier appended to a
-- node's authorized_keys
CREATE TABLE node_ca_lines (
  node_id TEXT NOT NULL,
  ca_fingerprint TEXT NOT NULL,
  installed_at TEXT NOT NULL,
  PRIMARY KEY (node_id, ca_fingerprint)
);

CREATE INDEX idx_node_ca_lines_fingerprint ON node_ca_lines(ca_fingerprint);
