# Inbox for folder sources

Put folders of documents here (or point `INBOX_DIR` in `.env` at another folder, such as a OneDrive folder).
Then, on a knowledge base page in the admin console, add a source of kind **filesystem (folder on this PC)**
with settings like:

```json
{"path": "handbook", "interval_minutes": 60, "delete_missing": true}
```

`path` is relative to this folder. Click **Sync now**, or choose sync mode **scheduled** to sync automatically.
New files are added, changed files get a new version, and files you delete here are removed from the
knowledge base (unless `delete_missing` is false). The worker reads this folder read-only.

Everything in this folder except this README is ignored by Git.
