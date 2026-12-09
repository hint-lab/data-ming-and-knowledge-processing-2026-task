PRAGMA foreign_keys = ON;
BEGIN IMMEDIATE;

CREATE TABLE IF NOT EXISTS openpick_schema_migrations (
    version TEXT PRIMARY KEY NOT NULL,
    applied_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS technology_identifiers (
    id INTEGER PRIMARY KEY,
    technology_id INTEGER NOT NULL REFERENCES technologies(id),
    identifier_type TEXT NOT NULL CHECK (identifier_type IN
        ('pypi', 'github_topic', 'github_name', 'package_name', 'other')),
    identifier_value TEXT NOT NULL CHECK (length(trim(identifier_value)) > 0),
    canonical_key TEXT NOT NULL CHECK (length(trim(canonical_key)) > 0),
    source TEXT NOT NULL CHECK (length(trim(source)) > 0),
    verified INTEGER NOT NULL DEFAULT 0 CHECK (verified IN (0, 1)),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (technology_id, identifier_type, identifier_value, source)
);

-- Multiple independent sources may verify the same mapping.
CREATE INDEX IF NOT EXISTS idx_v4_identifier_lookup
    ON technology_identifiers(identifier_type, canonical_key, verified, technology_id);

CREATE TRIGGER IF NOT EXISTS v4_identifier_verify_insert
BEFORE INSERT ON technology_identifiers
WHEN NEW.verified = 1 AND EXISTS (
    SELECT 1 FROM technology_identifiers
    WHERE identifier_type = NEW.identifier_type AND canonical_key = NEW.canonical_key
      AND verified = 1 AND technology_id <> NEW.technology_id
)
BEGIN
    SELECT RAISE(ABORT, 'identifier already verified for another technology');
END;

CREATE TRIGGER IF NOT EXISTS v4_identifier_verify_update
BEFORE UPDATE ON technology_identifiers
WHEN NEW.verified = 1 AND EXISTS (
    SELECT 1 FROM technology_identifiers
    WHERE identifier_type = NEW.identifier_type AND canonical_key = NEW.canonical_key
      AND verified = 1 AND technology_id <> NEW.technology_id AND id <> OLD.id
)
BEGIN
    SELECT RAISE(ABORT, 'identifier already verified for another technology');
END;

CREATE TABLE IF NOT EXISTS technology_relations (
    id INTEGER PRIMARY KEY,
    source_technology_id INTEGER NOT NULL REFERENCES technologies(id),
    target_technology_id INTEGER NOT NULL REFERENCES technologies(id),
    relation_type TEXT NOT NULL CHECK (relation_type IN
        ('hard_dependency', 'empirical_association', 'compatibility', 'conflict')),
    direction TEXT NOT NULL CHECK (direction IN ('directed', 'undirected')),
    status TEXT NOT NULL DEFAULT 'unconfirmed' CHECK (status IN
        ('unconfirmed', 'confirmed', 'rejected')),
    description TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CHECK (source_technology_id <> target_technology_id),
    CHECK (relation_type NOT IN ('hard_dependency', 'empirical_association')
           OR direction = 'directed'),
    CHECK (direction <> 'undirected' OR source_technology_id < target_technology_id),
    UNIQUE (source_technology_id, target_technology_id, relation_type, direction),
    UNIQUE (id, relation_type)
);

CREATE INDEX IF NOT EXISTS idx_v4_relation_target
    ON technology_relations(target_technology_id, relation_type);

CREATE TABLE IF NOT EXISTS technology_relation_evidence (
    id INTEGER PRIMARY KEY,
    relation_id INTEGER,
    relation_type TEXT NOT NULL,
    evidence_type TEXT NOT NULL CHECK (evidence_type IN
        ('apriori', 'package_metadata', 'repository_manifest', 'official_document', 'verification')),
    evidence_source TEXT NOT NULL CHECK (length(trim(evidence_source)) > 0),
    source_reference TEXT NOT NULL CHECK (length(trim(source_reference)) > 0),
    repository_id INTEGER REFERENCES repositories(id) ON DELETE SET NULL,
    dependency_id INTEGER REFERENCES repo_dependencies(id) ON DELETE SET NULL,
    algorithm TEXT,
    dataset_version TEXT,
    parameters TEXT CHECK (parameters IS NULL OR json_type(parameters) = 'object'),
    antecedent TEXT CHECK (antecedent IS NULL OR json_type(antecedent) = 'array'),
    consequent TEXT CHECK (consequent IS NULL OR json_type(consequent) = 'array'),
    transaction_count INTEGER,
    evidence_count INTEGER CHECK (evidence_count IS NULL OR
        (typeof(evidence_count) = 'integer' AND evidence_count > 0)),
    support REAL CHECK (support > 0 AND support <= 1),
    confidence REAL CHECK (confidence > 0 AND confidence <= 1),
    lift REAL CHECK (lift > 0 AND lift <= 1.7976931348623157e308),
    raw_declaration TEXT,
    source_version_constraint TEXT,
    version_constraint TEXT,
    environment_condition TEXT,
    details TEXT CHECK (details IS NULL OR json_type(details) = 'object'),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (relation_id, relation_type) REFERENCES technology_relations(id, relation_type),
    CHECK ((relation_type = 'empirical_association') = (evidence_type = 'apriori')),
    CHECK (relation_id IS NOT NULL OR evidence_type = 'apriori'),
    CHECK (evidence_type <> 'apriori' OR (
        nullif(trim(algorithm), '') IS NOT NULL
        AND nullif(trim(dataset_version), '') IS NOT NULL AND parameters IS NOT NULL
        AND antecedent IS NOT NULL AND json_array_length(antecedent) > 0
        AND consequent IS NOT NULL AND json_array_length(consequent) > 0
        AND typeof(transaction_count) = 'integer'
        AND evidence_count IS NOT NULL AND evidence_count <= transaction_count
        AND support IS NOT NULL AND confidence IS NOT NULL AND lift IS NOT NULL
        AND abs(support - 1.0 * evidence_count / transaction_count) < 0.000000001
        AND ((relation_id IS NOT NULL) =
             (json_array_length(antecedent) = 1 AND json_array_length(consequent) = 1))
        AND raw_declaration IS NULL AND source_version_constraint IS NULL
        AND version_constraint IS NULL AND environment_condition IS NULL
    )),
    CHECK (evidence_type = 'apriori' OR (
        support IS NULL AND confidence IS NULL AND lift IS NULL AND transaction_count IS NULL
        AND antecedent IS NULL AND consequent IS NULL
    )),
    CHECK (relation_type <> 'hard_dependency' OR nullif(trim(raw_declaration), '') IS NOT NULL),
    CHECK (dependency_id IS NULL OR nullif(trim(raw_declaration), '') IS NOT NULL)
);

CREATE INDEX IF NOT EXISTS idx_v4_evidence_relation ON technology_relation_evidence(relation_id);
CREATE INDEX IF NOT EXISTS idx_v4_evidence_repository ON technology_relation_evidence(repository_id);
CREATE INDEX IF NOT EXISTS idx_v4_evidence_dependency ON technology_relation_evidence(dependency_id);
CREATE INDEX IF NOT EXISTS idx_v4_evidence_dataset ON technology_relation_evidence(dataset_version)
    WHERE evidence_type = 'apriori';

INSERT INTO openpick_schema_migrations(version) VALUES ('v4_relations_1')
ON CONFLICT(version) DO NOTHING;
COMMIT;
