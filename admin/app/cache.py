"""Redis: answer cache, configuration versions and job wake-up notifications.

Redis is never the source of truth. If it is down, the console keeps working and
these helpers fail quietly; workers fall back to polling PostgreSQL.

Key naming (all keys start with "rag:"):
  rag:cfgver:{kb_id}             config version, bumped on every knowledge-base or strategy change
  rag:qc:{tenant}:{kb}:{hash}    cached answers; the hash includes cfgver and the reader's permissions
  rag:ratelimit:{tenant}:{user}  request counters (used by the query API)
Pub/sub channel:
  rag:jobs                       published when jobs are queued, so idle workers wake immediately
"""
import json
import logging

import redis

from .config import settings

log = logging.getLogger(__name__)
r = redis.Redis.from_url(settings.redis_url, decode_responses=True, socket_timeout=2, socket_connect_timeout=2)
JOBS_CHANNEL = "rag:jobs"


def notify_jobs(tenant_id: str, job_type: str, count: int) -> int:
    """Returns how many subscribers (workers) received the message."""
    try:
        return r.publish(JOBS_CHANNEL, json.dumps({"tenant_id": str(tenant_id), "job_type": job_type, "count": count}))
    except redis.RedisError as exc:
        log.warning("job notification skipped: %s", exc)
        return 0


def bump_config_version(kb_id) -> int | None:
    try:
        return r.incr(f"rag:cfgver:{kb_id}")
    except redis.RedisError as exc:
        log.warning("config version bump skipped: %s", exc)
        return None


def config_version(kb_id) -> int:
    try:
        return int(r.get(f"rag:cfgver:{kb_id}") or 0)
    except redis.RedisError:
        return 0


def get_answer(key: str) -> dict | None:
    try:
        raw = r.get(key)
        return json.loads(raw) if raw else None
    except (redis.RedisError, ValueError) as exc:
        log.warning("answer cache read skipped: %s", exc)
        return None


def set_answer(key: str, value: dict, ttl: int) -> None:
    try:
        r.set(key, json.dumps(value), ex=ttl)
    except redis.RedisError as exc:
        log.warning("answer cache write skipped: %s", exc)


def flush_query_cache(tenant_id: str) -> int:
    try:
        keys = list(r.scan_iter(f"rag:qc:{tenant_id}:*", count=500))
        return r.delete(*keys) if keys else 0
    except redis.RedisError as exc:
        log.warning("cache flush failed: %s", exc)
        return 0


def list_keys(pattern: str = "rag:*", limit: int = 200) -> list[dict]:
    out = []
    try:
        for key in r.scan_iter(pattern, count=500):
            out.append({"key": key, "type": r.type(key), "ttl": r.ttl(key)})
            if len(out) >= limit:
                break
    except redis.RedisError:
        pass
    return sorted(out, key=lambda k: k["key"])


def info() -> dict:
    try:
        i = r.info()
        return {"ok": True, "version": i.get("redis_version"), "used_memory": i.get("used_memory_human"),
                "maxmemory": i.get("maxmemory_human"), "policy": i.get("maxmemory_policy"),
                "clients": i.get("connected_clients"), "hits": i.get("keyspace_hits"),
                "misses": i.get("keyspace_misses"), "keys": r.dbsize(),
                "aof": i.get("aof_enabled"), "uptime_s": i.get("uptime_in_seconds")}
    except redis.RedisError as exc:
        return {"ok": False, "error": str(exc)}


def health() -> bool:
    try:
        return bool(r.ping())
    except redis.RedisError:
        return False
