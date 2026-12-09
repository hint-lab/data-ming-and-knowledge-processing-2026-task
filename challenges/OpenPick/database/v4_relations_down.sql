PRAGMA foreign_keys = ON;
BEGIN IMMEDIATE;

-- Deliberate rollback of the V4 relation schema. Archive V4 data beforehand.
DELETE FROM openpick_schema_migrations WHERE version = 'v4_relations_1';
DROP TABLE IF EXISTS technology_relation_evidence;
DROP TABLE IF EXISTS technology_relations;
DROP TABLE IF EXISTS technology_identifiers;
-- Keep the migration ledger available to other migrations.

COMMIT;
