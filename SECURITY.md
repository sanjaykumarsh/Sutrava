# Security policy

Sutrava handles confidential documents, so security reports are welcome and taken seriously.

## Reporting a vulnerability

Please **don't open a public issue** for a security problem. Report it privately instead: on GitHub, open the
repository's **Security** tab and choose **Report a vulnerability**.

Include what you can of:
- what an attacker could do, and who they need to be (anyone on the network, a signed-in user, an API key holder);
- steps to reproduce it, against a fresh install if you can;
- the version (the commit) you tested.

Don't include real confidential documents or real API keys in a report.

You'll get an acknowledgement within a week. Once a fix is released, the advisory is published with credit to you,
unless you'd rather stay anonymous.

## Supported versions

Only the latest commit on `main` gets security fixes.

## What's in scope

- The console, the query API, the MCP endpoint, the ingestion API and the worker.
- Leaks across knowledge bases, tenants, groups or classification levels (row-level security and ACLs).
- A confidential or restricted passage reaching a cloud model.
- Prompt injection that gets past the guard and changes what the system does.
- The Docker Compose setup and the gateway configuration as shipped.

Out of scope: problems that need an already-compromised host or a changed `.env`, and vulnerabilities in third-party
images or models (report those to their projects; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).

The security design is described in [DESIGN.md](DESIGN.md).
