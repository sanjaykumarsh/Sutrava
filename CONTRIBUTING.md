# Contributing to Sutrava

Thank you for helping. Bug reports, fixes, documentation and new features are all welcome.

## Before you start

- For a bug, open an issue with steps to reproduce it. For a **security** problem, follow [SECURITY.md](SECURITY.md)
  instead.
- For a larger change, open an issue first, so we can agree on the approach before you spend time on it.

## Running it

Follow [Install and start with one command](README.md#install-and-start-with-one-command) in the README. Everything
runs in Docker Compose; the console is at http://localhost:5510.

## Tests

The tests run against the real services, inside the containers. The worker tests run the pipeline themselves, so stop
the live worker first:

```bash
docker compose build migrate          # the console, API and worker share one image, which includes the tests
docker compose up -d
docker compose stop worker
docker compose exec admin python -m pytest -q
docker compose start worker
docker compose exec guard python -m pytest -q
```

The backup and migration tests run in the backup container:

```bash
docker compose exec backup python -m pytest -q tests/test_backup.py tests/test_migrate.py
```

A few tests call the local models and can vary from run to run. If one of those fails, run it again before
looking further.

## Making a change

- **Keep the code generic.** Don't put real organisations, people, file names or documents in code, tests, comments
  or docs. Use made-up examples.
- **Never commit secrets.** That means `.env`, API keys (`rag_...`), password hashes, or real confidential documents.
- **Code shared by two or more modules** goes once in `admin/app/utility.py` (standard library only), or
  `admin/app/console/common.py` for console sections.
- **Database changes** go in a new numbered file in `db/init/`, as plain SQL (no psql `\` commands). Never edit a file
  that has already shipped to change what it does.
- **Update the docs with the code:** the help pages under `admin/app/templates/help/`, the API docs, and
  [DESIGN.md](DESIGN.md) when the design changes.
- **Think about access and safety:** check what a tenant admin can do against a platform admin, and keep
  confidential passages on local models.
- **Add or update tests** for what you changed.

## Pull requests

- One topic per pull request, with a description of what changed and why.
- Say which tests you ran.
- By contributing, you agree that your contribution is licensed under the [Apache License 2.0](LICENSE), as section 5
  of the licence says.
