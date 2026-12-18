#!/usr/bin/env bash
# Create the cheapest Azure Database for PostgreSQL Flexible Server that fits ShipSafe, plus the
# two databases it needs, and print the two connection URLs to put in .env.
#
#   az login
#   ./infra/azure/create_postgres.sh shipsafe-pg-<yourname> '<strong-admin-password>'
#
# Cost: Burstable B1ms + 32 GiB, no HA, ~13-15 USD/month. Stop it when idle:
#   az postgres flexible-server stop -g shipsafe-rg -n <server>
set -euo pipefail

SERVER="${1:?server name (globally unique, lowercase)}"
PASSWORD="${2:?admin password}"
RG="${RG:-shipsafe-rg}"
LOCATION="${LOCATION:-centralindia}"
ADMIN="${ADMIN:-shipsafe_admin}"

az group create -n "$RG" -l "$LOCATION" -o none

az postgres flexible-server create \
  --resource-group "$RG" --name "$SERVER" --location "$LOCATION" \
  --tier Burstable --sku-name Standard_B1ms --storage-size 32 --version 16 \
  --high-availability Disabled --backup-retention 7 \
  --admin-user "$ADMIN" --admin-password "$PASSWORD" \
  --public-access 0.0.0.0 \
  --yes -o none

# allow your current public IP
MYIP="$(curl -s https://api.ipify.org)"
az postgres flexible-server firewall-rule create -g "$RG" -n "$SERVER" \
  --rule-name laptop --start-ip-address "$MYIP" --end-ip-address "$MYIP" -o none

az postgres flexible-server db create -g "$RG" -s "$SERVER" -d shipsafe -o none
az postgres flexible-server db create -g "$RG" -s "$SERVER" -d mlflow -o none

HOST="$SERVER.postgres.database.azure.com"
echo
echo "Add these to .env (keep the password out of git):"
echo "SHIPSAFE_DATABASE_URL=postgresql+psycopg://$ADMIN:$PASSWORD@$HOST:5432/shipsafe?sslmode=require"
echo "MLFLOW_TRACKING_URI=postgresql+psycopg://$ADMIN:$PASSWORD@$HOST:5432/mlflow?sslmode=require"
echo
echo "Verify with:  make db-check"
