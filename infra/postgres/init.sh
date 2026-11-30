#!/usr/bin/env bash
# Runs once, on the first start of an empty Postgres volume. Creates the login roles with the passwords
# from .env, then runs src/data/schema.sql as aegis_owner so that role owns the tables.
# aegis_owner owns the tables, aegis_app may only SELECT; neither can bypass row-level security.
set -e

: "${OWNER_DB_PASSWORD:?set OWNER_DB_PASSWORD in .env}"
: "${APP_DB_PASSWORD:?set APP_DB_PASSWORD in .env}"

psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" \
    -v owner_password="$OWNER_DB_PASSWORD" -v app_password="$APP_DB_PASSWORD" <<'SQL'
CREATE ROLE aegis_owner LOGIN NOBYPASSRLS PASSWORD :'owner_password';
CREATE ROLE aegis_app LOGIN NOBYPASSRLS PASSWORD :'app_password';
GRANT CREATE ON SCHEMA public TO aegis_owner;
SET ROLE aegis_owner;
\i /opt/aegismed/schema.sql
SQL
