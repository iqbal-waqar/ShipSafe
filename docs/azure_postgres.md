# PostgreSQL on Azure for ShipSafe

ShipSafe keeps two kinds of state in a relational database:

| Store | Local default | Production |
|---|---|---|
| MLflow metadata (runs, metrics, model versions, aliases) | `mlflow.db` (SQLite) | Azure Database for PostgreSQL, database `mlflow` |
| Prediction store (predictions, outcomes, alerts, notifications) | `data/predictions.db` (SQLite) | Azure Database for PostgreSQL, database `shipsafe` |

Both are selected by a connection URL, so switching needs no code change. The prediction store is
built on SQLAlchemy (`src/shipsafe/store.py`) and the MLflow server accepts any SQLAlchemy URL.

## 1. Create the server (one time)

**Portal.** Create resource → *Azure Database for PostgreSQL Flexible Server*.

| Setting | Value | Why |
|---|---|---|
| Resource group | `shipsafe-rg` | keeps everything in one place to delete later |
| Server name | `shipsafe-pg-<yourname>` | must be globally unique |
| Region | nearest offered (e.g. Central India, UAE North) | latency |
| PostgreSQL version | 16 | matches local and Compose |
| Workload type | **Development** | pre-selects the cheap tier |
| Compute + storage | **Burstable, Standard_B1ms, 32 GiB, High availability Disabled** | ~13–15 USD/month instead of ~600 |
| Authentication | **PostgreSQL authentication only** | plain user/password, which the code uses |
| Admin login | `shipsafe_admin` | |
| Password | strong, saved in a password manager | goes in `.env`, never in git |
| Networking | **Public access**, tick *Allow public access from any Azure service*, click *Add current client IP* | lets your laptop and Container Apps connect |

**Or CLI.** `az login`, then:

```bash
./infra/azure/create_postgres.sh shipsafe-pg-<yourname> '<strong-admin-password>'
```

The script creates the resource group, the server with the cheap SKU, a firewall rule for your IP,
the two databases, and prints the two URLs for `.env`.

## 2. Create the two databases (portal path only)

Server → left menu **Databases** → **Add**: `shipsafe`, then `mlflow`.

## 3. Get the credentials

On the server's **Overview** page:

- **Server name**: `shipsafe-pg-<yourname>.postgres.database.azure.com`
- **Admin username**: `shipsafe_admin`
- Password: the one you chose. If lost, **Reset password** on the Overview page.

Compose the URLs. `sslmode=require` is mandatory: Azure refuses unencrypted connections.

```
SHIPSAFE_DATABASE_URL=postgresql+psycopg://shipsafe_admin:PASSWORD@shipsafe-pg-<yourname>.postgres.database.azure.com:5432/shipsafe?sslmode=require
MLFLOW_TRACKING_URI=postgresql+psycopg://shipsafe_admin:PASSWORD@shipsafe-pg-<yourname>.postgres.database.azure.com:5432/mlflow?sslmode=require
```

If the password contains `@`, `:`, `/` or `#`, URL-encode it (`@` → `%40`, `#` → `%23`, and so on).

## 4. Put them in `.env` and verify

```bash
make db-check
```

Expected output: dialect `postgresql`, the Azure host, the server version string, row counts
(zero at first), and `OK`. If it says `FAILED`:

| Message contains | Fix |
|---|---|
| `no pg_hba.conf entry` or `connection timed out` | your IP is not in the firewall; add it under **Networking** |
| `password authentication failed` | wrong password or username; note Azure wants just `shipsafe_admin`, not `shipsafe_admin@server` |
| `SSL connection is required` | add `?sslmode=require` |
| `database "shipsafe" does not exist` | create the two databases (step 2) |

## 5. Move the existing data (optional)

The registry starts empty on the new server. Either retrain (`make train`), or migrate the
SQLite MLflow store:

```bash
pip install mlflow[extras]   # provides mlflow db
mlflow db upgrade "$MLFLOW_TRACKING_URI"
```

then retrain once so the pyfunc artifacts exist.

### Model files

The database holds only the *path* of each model. The files stay in `mlruns/` on the machine that
trained them, so another server cannot load those versions. Two ways to deploy:

- **Start fresh (simplest).** `docker compose up` uses its own MLflow database and trains a first
  model on the server. Nothing to move; the old version history stays behind.
- **Keep the history.** Create a storage account with a container called `models`, put its
  connection string in `.env` as `AZURE_STORAGE_CONNECTION_STRING`, then on the laptop run:

  ```bash
  pip install azure-storage-blob
  make move-models TO=wasbs://models@ACCOUNT.blob.core.windows.net/shipsafe
  ```

  It uploads the files, checks that they arrived, and only then updates the paths. Local files are
  kept. On the server, set `MLFLOW_BACKEND_URI` to the Azure `mlflow` database URL.

## 6. Run against Azure

- **Local processes**: `make serve`, `make train`, `make monitor` all read `.env`, so they now use
  Azure. Restart `make serve` after editing `.env`.
- **Docker Compose**: `SHIPSAFE_DATABASE_URL` and `MLFLOW_BACKEND_URI` override the bundled
  `postgres` container.
- **Azure Container Apps** (planned): set the two URLs as Container Apps secrets.

## 7. Cost control

- **Stop** the server when not demoing: Overview → *Stop*. Stopped servers bill storage only
  (~1 USD/month). Azure auto-starts it after 7 days; stop it again.
- Set a **budget alert** on the subscription at, say, 20 USD.
- **Delete** `shipsafe-rg` after the course to remove everything.
