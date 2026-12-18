-- Runs once when the local postgres container is first created.
-- The container already creates the `shipsafe` database (prediction store); MLflow gets its own.
CREATE DATABASE mlflow OWNER shipsafe;
