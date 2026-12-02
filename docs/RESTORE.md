# Backups and restore

## What is backed up

| Data | How | Where |
|---|---|---|
| The whole `rag` database (documents, chunks, vectors, conversations, settings, API keys, prompts, audit log) | `pg_dump` each night, then read back with `pg_restore --list` to prove the file is usable | `BACKUP_DIR/<date_time>/rag.dump` |
| Original files and parsed text (MinIO) | Copied incrementally: only files not already in the backup are copied | `BACKUP_DIR/files/…`, listed with checksums in `BACKUP_DIR/<date_time>/files.json` |

**Not backed up:**

- **Redis:** a cache only.
- **Ollama models:** downloaded again automatically.
- **Langfuse:** a separate stack with its own data.
- **Your `.env` file:** keep a copy somewhere safe, such as a password manager. A restored system needs the same passwords.

**Defaults:** a backup every night at **02:00** (`BACKUP_TIME`, in time zone `TZ`), the newest **14** kept (`BACKUP_KEEP`), stored in `./backups` (`BACKUP_DIR`).

> If `BACKUP_DIR` is inside a OneDrive folder (the project folder is), OneDrive also keeps an off-site copy. That copy includes confidential documents. Point `BACKUP_DIR` elsewhere if you'd rather it didn't.

> **Retention and erasure don't rewrite backups.** Conversations, files and people removed by the retention rules or by erasing a person (console → *Data retention*, *Users*) stay in existing backups until those backups age out (the newest `BACKUP_KEEP`, 14 by default). Restoring an older backup brings them back; apply retention again after a restore.

## Everyday commands

Make a backup now (or click **Back up now** on the console's *Backups* page):

```bash
docker compose exec backup python -m app.backup now
```

List backups:

```bash
docker compose exec backup python -m app.backup list
```

**Check that a backup really restores.** This is safe: it restores into a scratch database and bucket, compares them with the backup, then deletes them. Do this now and then.

```bash
docker compose exec backup python -m app.backup verify latest
```

## Disaster recovery

### A. Same machine, data damaged or deleted

1. Stop the services that write data:

   ```bash
   docker compose stop admin api worker
   ```

2. Restore. This **replaces the live database** with the backup and re-uploads the original files:

   ```bash
   docker compose exec backup python -m app.backup restore latest --yes
   ```

   To restore an older backup, use its name from `list` instead of `latest`.

3. Start everything again:

   ```bash
   docker compose up -d
   ```

### B. New machine (or Docker volumes lost)

1. Install Docker Desktop, then clone the repository (from the address you first installed it from):

   ```bash
   git clone <repository-url> rag-platform
   ```

2. Put your saved `.env` in the project folder. Copy the backup folder there too (or set `BACKUP_DIR` to where it is).
3. Start only the storage services. The database setup scripts create the roles and an empty schema:

   ```bash
   docker compose up -d postgres redis minio backup
   ```

4. Restore:

   ```bash
   docker compose exec backup python -m app.backup restore latest --yes
   ```

5. Start everything:

   ```bash
   docker compose up -d --build
   ```

   The worker downloads the local models again on first start.

6. Check the console dashboard, and ask a question on the chat page.

## How restore works

- **Database:** active connections are closed, the `rag` database is dropped, and `pg_restore --create` recreates it exactly as it was, including its settings, row-level security policies, functions and data. The database roles themselves (`rag_app`, `rag_ingest`, `rag_console`) come from the setup scripts and `.env`, not from the backup.
- **Files:** each file's checksum is compared with `files.json` before upload, so a damaged backup copy is reported rather than restored.
