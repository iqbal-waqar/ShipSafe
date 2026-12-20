"""Use cases. Each module orchestrates the ML core, the database and the services for one
feature; routes call these and never touch MLflow, SMTP or the store directly."""
