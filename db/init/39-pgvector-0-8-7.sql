-- Change 0042: the postgres image moves to pgvector 0.8.7. A new image only ships the new extension files;
-- existing databases keep running the old extension version until it is updated. Safe to run twice:
-- on a fresh database (initdb already created 0.8.7) it does nothing.
ALTER EXTENSION vector UPDATE;
