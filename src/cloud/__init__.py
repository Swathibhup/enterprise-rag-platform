"""
Shared state for running several API containers (AWS Fargate behind an ALB).

Every backend is optional and switched on by environment variables, so the
app still runs as a single local process with none of them:

    REDIS_URL          rediss://:token@host:6379/0  rate limits, answer cache, indexing lock
    DB_HOST/DB_USER/   Postgres (RDS)               indexing jobs, audit trail
    DB_PASSWORD/DB_NAME (or DATABASE_URL)
    UPLOADS_BUCKET     S3 bucket                    original uploaded files
    ASYNC_INDEXING     "true"                       /upload returns a job id (202)
"""
