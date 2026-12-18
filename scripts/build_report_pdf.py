"""Build the ShipSafe project report PDF."""

# ruff: noqa: E501
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = "/home/waqar-iqbal/Desktop/ShipSafe"
RUN = f"{ROOT}/mlruns/1/60e83bd92d8346c1a5d50392afcf05c6/artifacts/evaluation"
OUT = f"{ROOT}/docs/ShipSafe_Project_Report.pdf"

ss = getSampleStyleSheet()
BASE = ParagraphStyle("base", parent=ss["Normal"], fontName="Helvetica", fontSize=9.5, leading=13)
H1 = ParagraphStyle(
    "h1",
    parent=ss["Heading1"],
    fontSize=17,
    spaceBefore=14,
    spaceAfter=8,
    textColor=colors.HexColor("#0b3d91"),
)
H2 = ParagraphStyle(
    "h2",
    parent=ss["Heading2"],
    fontSize=12.5,
    spaceBefore=10,
    spaceAfter=5,
    textColor=colors.HexColor("#0b3d91"),
)
SMALL = ParagraphStyle("small", parent=BASE, fontSize=8, leading=10, textColor=colors.grey)
CODE = ParagraphStyle(
    "code",
    parent=BASE,
    fontName="Courier",
    fontSize=7.8,
    leading=9.5,
    backColor=colors.HexColor("#f4f4f4"),
    borderPadding=4,
    leftIndent=4,
)
CELL = ParagraphStyle("cell", parent=BASE, fontSize=8.3, leading=10.5)
CELLB = ParagraphStyle("cellb", parent=CELL, fontName="Helvetica-Bold")
TITLE = ParagraphStyle(
    "title",
    parent=ss["Title"],
    fontSize=26,
    leading=32,
    alignment=TA_CENTER,
    textColor=colors.HexColor("#0b3d91"),
)
SUB = ParagraphStyle("sub", parent=BASE, fontSize=12, leading=16, alignment=TA_CENTER)


def P(t, s=BASE):
    return Paragraph(t, s)


def bullets(items):
    return [
        P(f"• {i}", ParagraphStyle("b", parent=BASE, leftIndent=12, firstLineIndent=-8))
        for i in items
    ]


def table(rows, widths, header=True):
    data = [
        [P(c, CELLB if (header and r == 0) else CELL) for c in row] for r, row in enumerate(rows)
    ]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    style = [
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#bbbbbb")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e3eaf6"))]
    for r in range(1, len(rows)):
        if r % 2 == 0:
            style.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#f8f9fb")))
    t.setStyle(TableStyle(style))
    return t


def code(text):
    return Preformatted(text.strip("\n"), CODE)


W = A4[0] - 4 * cm
story = []

# ------------------------------------------------------------------ title page
story += [
    Spacer(1, 5 * cm),
    P("ShipSafe", TITLE),
    Spacer(1, 6),
    P("Late-delivery risk prediction with a production-grade MLOps lifecycle", SUB),
    Spacer(1, 18),
    P("Project report · MLOps finals", SUB),
    Spacer(1, 6),
    P("Basim · December 2026", SUB),
    Spacer(1, 3 * cm),
]
story += [
    table(
        [
            ["Measure", "Before", "After"],
            ["Offline AUC", "0.837 (inflated)", "0.734 (honest)"],
            ["Live AUC (first week, 1,400 deliveries)", "0.549", "0.739"],
            ["Offline–live gap", "0.288", "0.005"],
            ["Late rate in the “low risk” band", "18.5%", "8.3%"],
            [
                "Promotion rule",
                "fixed AUC ≥ 0.80",
                "beats baseline and production on the same test data",
            ],
            ["Traceability", "row count only", "dates, data SHA-256, git commit, params, CI"],
            ["Failure detection", "a week, by hand", "daily automated monitor with alerts"],
        ],
        [6.2 * cm, 4.5 * cm, W - 10.7 * cm],
    )
]
story += [
    Spacer(1, 1 * cm),
    P(
        "Starting point: exercise <i>05-great-offline-wrong-in-production</i> by kashif-se. "
        "The diagnosis, feature pipeline, promotion gate, service, monitoring, automation and "
        "tests in this project are new work.",
        SMALL,
    ),
    PageBreak(),
]

# ------------------------------------------------------------------ contents
story += [P("Contents", H1)]
story += bullets(
    [
        "1. Overview and the failure we start from",
        "2. Root-cause diagnosis, with a number per bug",
        "3. Architecture and technology stack",
        "4. Repository layout",
        "5. Data validation and the single feature pipeline",
        "6. Time-based split and training",
        "7. Experiment tracking and provenance (MLflow)",
        "8. The promotion gate and rollback",
        "9. Serving: MLflow pyfunc, FastAPI, Docker",
        "10. Monitoring, alerts and the outcomes loop",
        "11. Orchestration and automated retraining (Prefect)",
        "12. Web interface (HTML, CSS, JavaScript)",
        "13. Testing and CI/CD",
        "14. Model card",
        "15. Results and evaluation plots",
        "16. How to run and demo script",
        "17. Lessons learned",
    ]
)
story += [PageBreak()]

# ------------------------------------------------------------------ 1 overview
story += [
    P("1. Overview and the failure we start from", H1),
    P(
        "ShipSafe predicts, before dispatch, the probability that a parcel in Karachi will arrive "
        "late, so operations can warn the customer or re-plan. The model itself is modest. The "
        "point of the project is the system around it: a lifecycle built so that <b>a bad model "
        "cannot quietly reach production</b>."
    ),
    Spacer(1, 6),
    P(
        "A courier company trained a model on six months of deliveries (9,000 rows, May to October "
        "2026), logged it to MLflow, and promoted it automatically because the test AUC of "
        "<b>0.837</b> cleared a fixed 0.80 rule. After its first week live (1,400 deliveries, 2 to 8 "
        "November), operations reported that of the 725 deliveries marked low risk, 18.5% were late, "
        "against 20.9% overall. Measured on that week, the AUC was <b>0.549</b>, barely better than a "
        "coin toss. Nothing crashed. No error was logged. The three original tests passed."
    ),
    Spacer(1, 6),
    P("The original code in one paragraph", H2),
    P(
        "<i>features.py</i> computed each driver's late rate as the mean of <i>late</i> over all of "
        "that driver's deliveries, including the one being predicted. <i>train.py</i> used a shuffled "
        "<i>train_test_split</i> and promoted on a fixed threshold. <i>serve.py</i> rebuilt the five "
        "features by hand: it took the hour from the UTC timestamp, looked the driver up in a "
        "<i>driver_stats.csv</i> snapshot, and gave unknown drivers a rate of 0.0."
    ),
]

# ------------------------------------------------------------------ 2 diagnosis
story += [
    P("2. Root-cause diagnosis", H1),
    table(
        [
            ["#", "Cause", "Effect on offline score", "Effect on live score"],
            [
                "1",
                "<b>Target leakage.</b> Each delivery's own outcome was inside its own "
                "driver_late_rate. The median driver has 7 deliveries, so one late delivery moves "
                "the rate by about 0.14. The model learned to read the label back.",
                "Far too high",
                "None directly",
            ],
            [
                "2",
                "<b>Shuffled split.</b> May and October rows were mixed, so the test set shared "
                "drivers and periods with training, and later outcomes informed earlier test rows.",
                "Too high",
                "None directly",
            ],
            [
                "3",
                "<b>Training–serving skew.</b> Training used Karachi local hours; serving used UTC "
                "hours, five hours behind. Rush-hour pickups (late rate ≈ 0.40 at 08–09 and 17–19) "
                "were scored as quiet mid-day ones (≈ 0.13). Unknown drivers were rated 0.0.",
                "None",
                "Far too low",
            ],
        ],
        [0.7 * cm, 9.3 * cm, 3.5 * cm, W - 13.5 * cm],
    ),
    Spacer(1, 8),
    P(
        "Causes 1 and 2 push the offline number up; cause 3 pushes the live number down. Each side "
        "was internally consistent. They were measuring different things."
    ),
    P("Each bug with a number", H2),
    P(
        "<i>scripts/diagnose.py</i> retrains the original approach with each bug switched on or off "
        "and scores the real first live week through the matching serving path."
    ),
    Spacer(1, 4),
    table(
        [
            ["Variant", "Offline AUC", "Live AUC", "Gap", "Late rate in low-risk"],
            ["Original (leak + shuffle + UTC bug)", "0.837", "0.549", "+0.288", "18.5%"],
            ["Fix UTC only", "0.837", "0.622", "+0.214", "15.1%"],
            ["Fix leak only", "0.721", "0.546", "+0.175", "18.5%"],
            ["Fix shuffle only (time split)", "0.841", "0.567", "+0.274", "17.1%"],
            ["Fix leak + shuffle (UTC bug remains)", "0.710", "0.550", "+0.159", "17.5%"],
            ["<b>All fixed</b>", "<b>0.710</b>", "<b>0.711</b>", "<b>−0.001</b>", "<b>9.6%</b>"],
        ],
        [6.5 * cm, 2.4 * cm, 2.2 * cm, 2 * cm, W - 13.1 * cm],
    ),
    Spacer(1, 6),
]
story += bullets(
    [
        "Removing the leak alone drops the offline score from 0.837 to 0.721. That is the size of the lie.",
        "Fixing the split alone changes nothing while the leak remains: the leaked feature dominates.",
        "Fixing the timezone alone lifts live AUC from 0.55 to 0.62: the model had learned the leaked "
        "feature and little else, so correct hours only help a little.",
        "Only with all three fixed do offline and live agree. The final ShipSafe model adds hour as a "
        "categorical feature and a driver_deliveries count and reaches 0.734 offline / 0.739 live.",
    ]
)
story += [PageBreak()]

# ------------------------------------------------------------------ 3 architecture
story += [
    P("3. Architecture and technology stack", H1),
    P(
        "Two loops. The <b>training loop</b> can only promote a model that wins. The <b>serving loop</b> "
        "logs every prediction so the monitor can measure live accuracy and feed drift back into "
        "retraining."
    ),
    code("""
TRAINING LOOP
 Raw data  -->  Validate  -->  Features  -->  Train          -->  Promotion gate
 CSV+SHA256    Pandera        ONE pipeline   time split,         vs baseline
                                             MLflow              vs production
     ^                                                                | pass
     | weekly / on drift / manual                                     v
 Retrain   <--  Monitor   <--  Prediction  <--  FastAPI      <--  Registry
 Prefect       PSI, live      store +          pyfunc in         production /
 flow          AUC, alerts    outcomes         Docker            previous alias
SERVING LOOP
 Web UI (served by the API): Predict | Monitoring | Performance | Model history
"""),
    Spacer(1, 6),
    table(
        [
            ["Layer", "Tool", "Why"],
            ["Language", "Python 3.12", "Every component"],
            [
                "Data handling",
                "pandas 3.1",
                "Loading, timezone conversion, point-in-time joins, time split",
            ],
            [
                "Machine learning",
                "scikit-learn 1.9",
                "HistGradientBoosting model, logistic-regression baseline, metrics",
            ],
            [
                "Data validation",
                "Pandera",
                "Schema and range checks on the training file and live batches",
            ],
            [
                "Data versioning",
                "SHA-256 in MLflow",
                "Every run and version records the exact data file hash",
            ],
            [
                "Tracking + registry",
                "MLflow 3.18",
                "Runs, metrics, tags, model versions, production/previous aliases",
            ],
            [
                "Packaging",
                "MLflow pyfunc",
                "Feature code, driver history and estimator shipped as one unit",
            ],
            ["API", "FastAPI + Pydantic", "Typed requests, 422 on bad input, auto Swagger docs"],
            [
                "Prediction store",
                "SQLite",
                "Predictions, outcomes and alerts (Postgres is a connection string away)",
            ],
            [
                "Monitoring",
                "scipy + custom PSI",
                "Feature drift, prediction drift, live AUC, calibration, alerts, HTML report",
            ],
            ["Orchestration", "Prefect 3", "Weekly retrain flow, on-drift trigger, UI"],
            [
                "Web UI",
                "HTML, CSS, JavaScript",
                "Four-page dashboard served by the API: predict, performance, monitoring, model history, customer email",
            ],
            [
                "Containers",
                "Docker, Compose",
                "One command starts MLflow, API with web UI, Prefect",
            ],
            [
                "CI/CD",
                "GitHub Actions",
                "Lint, tests with coverage, end-to-end train, Docker build, GHCR push",
            ],
            ["Testing", "pytest, httpx", "53 tests: parity, leakage, timezone, gate, API, drift"],
        ],
        [3.2 * cm, 3.6 * cm, W - 6.8 * cm],
    ),
]
story += [PageBreak()]

# ------------------------------------------------------------------ 4 layout
story += [
    P("4. Repository layout", H1),
    code("""
ShipSafe/
  config/config.yaml             all paths, dates, thresholds (env overrides)
  data/raw/deliveries.csv        9,000 deliveries, May-Oct 2026 (training)
  data/live/production_week1.csv 1,400 deliveries, 1-7 Nov 2026 (live week + outcomes)
  src/shipsafe/
    config.py        typed settings            promote.py   gate + rollback
    validation.py    Pandera schemas           tracking.py  MLflow setup, hash, git
    features.py      THE feature pipeline      store.py     prediction/outcome/alert DB
    split.py         time-based split          monitor.py   drift, live AUC, alerts
    evaluate.py      metrics, CI, plots        train.py     train, log, register, gate
    model.py         MLflow pyfunc wrapper
  api/main.py                    FastAPI service
  frontend/html css js           web UI served by the API at /
  pipelines/training_flow.py     Prefect flow
  scripts/  check_live.py  diagnose.py  replay_live.py  rollback.py
  tests/    test_features.py  test_split_and_validation.py
            test_training_and_promotion.py  test_api.py  test_monitoring.py
  docs/     diagnosis.md  architecture.md  model_card.md  diagnosis_numbers.md
  legacy/   the original exercise code, kept for the before/after
  .github/workflows/ci.yml   Dockerfile   docker-compose.yml   Makefile
  pyproject.toml   requirements.txt   .env.example
"""),
]

# ------------------------------------------------------------------ 5 validation + features
story += [
    P("5. Data validation and the single feature pipeline", H1),
    P("Data contracts", H2),
    P(
        "Two Pandera schemas reject bad data before it reaches a model. <i>DeliveriesSchema</i> covers "
        "the historical file (unique delivery_id, driver_id matching D\\d+, distance in (0, 100], weight "
        "in [0, 50], raining and late in {0, 1}, local pickup_time format). <i>LiveRequestSchema</i> "
        "covers dispatch batches and requires pickup_time_utc to end in Z. The API validates single "
        "requests with Pydantic and returns 422. If validation fails, the pipeline stops and logs why."
    ),
    P("One pipeline, three rules", H2),
    P(
        "<i>build_features()</i> in <i>src/shipsafe/features.py</i> is the only place a model input is "
        "computed. Training, the promotion gate, the API and the web UI all call it. It accepts "
        "either a historical row (local pickup_time) or a raw dispatch request (pickup_time_utc)."
    ),
]
story += bullets(
    [
        "<b>Time.</b> Any timestamp is converted to Asia/Karachi before the hour is taken. 03:00 UTC becomes hour 8.",
        "<b>Driver late rate is point-in-time.</b> For a delivery at time t, only the driver's deliveries strictly "
        "before t count. Implemented with pandas merge_asof(by=driver_id, allow_exact_matches=False) over a "
        "running-total event table, so a row can never see itself and the same call serves training rows "
        "and live requests.",
        "<b>Smoothing.</b> rate = (late_before + k · p̄) / (n_before + k), k = 5, p̄ = training-window late rate. "
        "A driver with no history gets p̄, never 0. A driver with 1 late out of 1 is not rated 100%.",
    ]
)
story += [
    Spacer(1, 4),
    table(
        [
            ["Feature", "Definition"],
            ["hour", "Pickup hour in Asia/Karachi, treated as categorical by the model"],
            ["distance_km, parcel_weight_kg, raining", "As sent by dispatch"],
            ["driver_late_rate", "Smoothed point-in-time rate as above"],
            ["driver_deliveries", "Number of the driver's deliveries before this pickup"],
        ],
        [5.5 * cm, W - 5.5 * cm],
    ),
    Spacer(1, 6),
    P(
        "The registered model carries its own copy of the driver history, so <i>any</i> version can be "
        "scored on <i>any</i> set of raw deliveries through the identical path. That is what makes a fair "
        "candidate-versus-production comparison possible."
    ),
]
story += [PageBreak()]

# ------------------------------------------------------------------ 6 split + training
story += [
    P("6. Time-based split and training", H1),
    P(
        "The model is always tested on deliveries that happened after the ones it was trained on, "
        "because that is the only situation it will ever face in production."
    ),
    table(
        [
            ["Window", "Dates", "Rows", "Used for"],
            ["Train", "1 May – 14 Sep 2026", "6,707", "fitting the baseline and the model"],
            ["Validation", "15 – 30 Sep 2026", "764", "hyper-parameter choice, sanity metric"],
            ["Test", "1 – 30 Oct 2026", "1,529", "the honest offline score and the promotion gate"],
        ],
        [2.5 * cm, 4 * cm, 1.5 * cm, W - 8 * cm],
    ),
    Spacer(1, 6),
    P(
        "<i>time_split()</i> asserts that every validation date is after every training date and every "
        "test date after both. A test checks that the test set contains October only."
    ),
    P("Models", H2),
]
story += bullets(
    [
        "<b>Baseline:</b> logistic regression on one-hot hour, driver rate, distance and rain. Simple, honest, "
        "hard to beat by accident. Test AUC 0.730.",
        "<b>Main model:</b> HistGradientBoostingClassifier, max_depth 2, 200 iterations, learning rate 0.05, "
        "L2 5.0, min_samples_leaf 100, hour as a categorical feature. Chosen on the validation window. "
        "Test AUC 0.734, Brier 0.156, bootstrap 95% CI roughly 0.70 to 0.76.",
        "<b>A finding worth telling:</b> with hour treated as a number, the gradient-boosting model scored 0.707 "
        "and lost to the baseline, and the gate refused it. Treating hour as a label fixed it. The gate did its job "
        "on the first run.",
    ]
)

# ------------------------------------------------------------------ 7 tracking
story += [
    P("7. Experiment tracking and provenance (MLflow)", H1),
    P(
        "Every training run logs enough that someone six months from now can tell exactly which data a "
        "version was trained on and how it was tested."
    ),
    table(
        [
            ["What", "Where", "Example"],
            [
                "Train / valid / test date ranges",
                "run tags + version tags",
                "2026-05-01 to 2026-09-14",
            ],
            ["Data file SHA-256", "run tag, version tag, metadata.json", "ccfcb8915279…"],
            ["Row counts", "params", "rows.train 6707, rows.test 1529"],
            ["Git commit, code version", "tags", "git.commit, code.version 1.0.0"],
            [
                "Model parameters, smoothing k, features",
                "params",
                "model.max_depth 2, smoothing_k 5",
            ],
            [
                "Metrics",
                "metrics",
                "test_auc, test_pr_auc, test_brier, valid_auc, baseline_test_auc, "
                "test_auc_ci_low/high, test_low_band_late_rate",
            ],
            [
                "Artifacts",
                "evaluation/",
                "ROC curve, calibration curve, permutation importance, risk-band "
                "table, test predictions, driver stats snapshot, feature profile",
            ],
            [
                "Gate decision",
                "tags + gate/gate_decision.json",
                "gate.decision, gate.reason, gate.production_auc",
            ],
            ["The model", "registry", "pyfunc with estimator + driver history + metadata.json"],
        ],
        [4.5 * cm, 4.3 * cm, W - 8.8 * cm],
    ),
]
story += [PageBreak()]

# ------------------------------------------------------------------ 8 gate
story += [
    P("8. The promotion gate and rollback", H1),
    P(
        "<i>promote.py</i> replaces the fixed “AUC ≥ 0.80” rule. A candidate version gets the "
        "<b>production</b> alias only if, on the <b>same October test deliveries</b> sent exactly as the "
        "dispatch app would send them:"
    ),
]
story += bullets(
    [
        "It beats the logistic baseline (gain ≥ 0.000).",
        "If a production model exists, it beats that model's AUC by at least 0.005.",
        "Its calibration (Brier score) is not worse than production's.",
        "If no production model exists yet, the baseline is the bar.",
    ]
)
story += [
    Spacer(1, 4),
    P(
        "The current production version is loaded from the registry and scored through its own serving "
        "path on the candidate's test rows, so the comparison is like for like. Every decision, accepted "
        "or refused, is written as tags on the run and the model version with the reason. The displaced "
        "version receives the <b>previous</b> alias."
    ),
    P("Registry state after the build", H2),
    table(
        [
            ["Version", "Run", "Test AUC", "Decision", "Why"],
            [
                "1",
                "first-honest-model",
                "0.707",
                "refused",
                "lost to baseline 0.730 (hour as a number)",
            ],
            [
                "2",
                "tuned-model",
                "0.734",
                "<b>promoted → production</b>",
                "beats baseline; no production yet",
            ],
            [
                "3",
                "deliberately-worse",
                "0.561",
                "refused",
                "two weak features; fails all three checks",
            ],
            [
                "4",
                "scheduled-retrain (Prefect)",
                "0.734",
                "refused",
                "same data, gain +0.000 < 0.005",
            ],
        ],
        [1.6 * cm, 4 * cm, 1.8 * cm, 3.8 * cm, W - 11.2 * cm],
    ),
    Spacer(1, 6),
    P("Rollback", H2),
    P(
        "<i>make rollback</i> (or the Model history page button) swaps the production and previous aliases, tags "
        "both versions with who, when and why, and asks the API to reload. The API picks up the new "
        "alias without a restart. A test exercises the full swap and the rollback."
    ),
    P("On the 0.005 margin", H2),
    P(
        "With 1,529 test rows the bootstrap standard error of the AUC is about 0.015, so a 0.005 gain is "
        "within noise. The margin is a floor against pointless redeployments, not proof of improvement; "
        "the logged confidence interval is what a reviewer should read. A stricter gate would require "
        "the candidate's lower CI bound to exceed production's point estimate."
    ),
]

# ------------------------------------------------------------------ 9 serving
story += [
    P("9. Serving: MLflow pyfunc, FastAPI, Docker", H1),
    P(
        "<i>models:/shipsafe-late-delivery@production</i> is a pyfunc whose predict() takes raw dispatch "
        "rows. It contains the estimator, the full driver history and a metadata file. The API therefore "
        "never builds a feature; it cannot drift from training."
    ),
    table(
        [
            ["Endpoint", "Method", "Does"],
            [
                "/predict",
                "POST",
                "One delivery in; p_late, risk_band, model_version and the features used out",
            ],
            ["/predict/batch", "POST", "Up to 1,000 deliveries"],
            ["/outcome", "POST", "Records what actually happened (one or many), for live AUC"],
            ["/health", "GET", "200 when the model is loaded, 503 otherwise (Docker health check)"],
            [
                "/model-info",
                "GET",
                "Production version, train/test dates, data hash, git commit, test AUC",
            ],
            [
                "/reload",
                "POST",
                "Pick up a new production alias after promotion or rollback, no restart",
            ],
            ["/stats", "GET", "Counts in the prediction store"],
            ["/docs", "GET", "Swagger UI"],
        ],
        [3 * cm, 1.6 * cm, W - 4.6 * cm],
    ),
    Spacer(1, 6),
]
story += bullets(
    [
        "Pydantic validates input: distance in (0, 100], weight in [0, 50], raining 0 or 1, driver_id D\\d+, "
        "pickup_time_utc must be ISO-8601 ending in Z. Bad input returns 422.",
        "Risk bands from config: low < 15%, medium 15–35%, high ≥ 35%.",
        "Every prediction is written to the store with request id, inputs, features, output, model version and latency.",
        "Structured JSON access log per request: path, status, latency, model version.",
        "Optional X-API-Key header on the write endpoints, set with SHIPSAFE_API_KEY.",
        "Dockerfile: python:3.12-slim, pinned requirements, non-root user, HEALTHCHECK on /health.",
        "docker-compose.yml: mlflow (:5000), a one-shot trainer that bootstraps a model if the registry is empty, "
        "api with web UI (:8000); profile “orchestration” adds Prefect server (:4200) and the weekly scheduler.",
    ]
)
story += [PageBreak()]

# ------------------------------------------------------------------ 10 monitoring
story += [
    P("10. Monitoring, alerts and the outcomes loop", H1),
    P(
        "The first model failed silently for a week. The monitor makes the same failure visible within a day. "
        "The hour-distribution check alone catches the original timezone bug."
    ),
    table(
        [
            ["Signal", "How", "Alert when"],
            [
                "Input drift",
                "PSI and KS test per feature, live vs the model's test-window reference",
                "PSI ≥ 0.25 on 2+ features, or on hour (“check timezone handling”); warn at 0.10",
            ],
            [
                "Prediction drift",
                "Mean p_late and PSI of the score distribution",
                "Mean moves more than 30% from reference",
            ],
            [
                "Live accuracy",
                "AUC on deliveries whose outcome has arrived",
                "Falls more than 0.05 below the test AUC",
            ],
            ["Calibration", "Actual late rate per risk band", "Low-risk band late rate over 15%"],
            ["Unknown drivers", "Share of requests with no history", "Over 10%"],
            [
                "Service health",
                "JSON logs: status, latency per request",
                "(Docker health check on /health)",
            ],
        ],
        [2.8 * cm, 6.5 * cm, W - 9.3 * cm],
    ),
    Spacer(1, 6),
    P(
        "The reference window is the model's <i>test</i> month rather than its first training weeks, because "
        "driver-history features are structurally shallow early in the data and would always look drifted."
    ),
    P("Outcomes loop", H2),
]
story += bullets(
    [
        "The API logs every prediction with its delivery_id.",
        "When the delivery finishes, POST /outcome (or scripts/replay_live.py for a batch) records late.",
        "python -m shipsafe.monitor --from-store joins predictions with outcomes and computes live AUC "
        "and calibration; alerts are written to the store and shown in the web UI.",
        "Each run writes reports/monitoring_latest.html and .json plus a timestamped copy.",
    ]
)
story += [
    Spacer(1, 4),
    P(
        "Result on the real live week (production v2): all six features stable, mean p_late "
        "shift −2.1%, live AUC 0.739 vs test 0.734, unknown-driver share 0.1%, status OK. "
        "Replaying the week with the original five-hour shift raises an ALERT on hour "
        "(PSI 0.86) with the timezone message."
    ),
]

# ------------------------------------------------------------------ 11 orchestration
story += [
    P("11. Orchestration and automated retraining (Prefect)", H1),
    P(
        "<i>pipelines/training_flow.py</i> runs: validate data → build features, time split, train model "
        "and baseline, evaluate → promotion gate → monitor → notify. It is a Prefect flow with four tasks, "
        "and degrades to plain functions when Prefect is not installed, so CI and the Makefile can call it "
        "anywhere."
    ),
]
story += bullets(
    [
        "<b>Schedule:</b> every Monday 02:00 Asia/Karachi (python pipelines/training_flow.py --serve).",
        "<b>Drift:</b> a monitoring alert can trigger the same flow.",
        "<b>Manual:</b> make pipeline, or from the Prefect UI.",
        "Retraining never promotes unless the gate passes. The verification run produced version 4, "
        "refused because it did not beat production by the margin.",
        "Notifications go to a Slack webhook when SLACK_WEBHOOK_URL is set, and the API is asked to "
        "reload after a promotion.",
    ]
)

# ------------------------------------------------------------------ 12 dashboard
story += [
    P("12. Web interface (HTML, CSS, JavaScript)", H1),
    table(
        [
            ["Page", "Shows", "Built from"],
            [
                "Predict",
                "Form (driver, Karachi pickup time, distance, weight, rain) → risk % with a green, "
                "amber or red badge, model version, and the exact features the model saw",
                "FastAPI /predict",
            ],
            [
                "Model performance",
                "Production version and provenance, before/after table, ROC and calibration "
                "curves, late rate per risk band, permutation importance",
                "MLflow run artifacts",
            ],
            [
                "Monitoring",
                "Status, alerts, PSI bars per feature, prediction drift, live AUC, prediction "
                "volume per day, recent alerts",
                "reports/monitoring_latest.json + prediction store",
            ],
            [
                "Model history",
                "Every version with alias, test AUC, gate decision and reason, dates, data hash, "
                "git commit; one-click rollback",
                "MLflow registry",
            ],
        ],
        [3 * cm, 8.5 * cm, W - 11.5 * cm],
    ),
    Spacer(1, 4),
    P(
        "Built-in tool UIs that prove the MLOps parts are real: MLflow (localhost:5000), FastAPI Swagger "
        "(localhost:8000/docs), Prefect (localhost:4200), GitHub Actions tab."
    ),
]
story += [PageBreak()]

# ------------------------------------------------------------------ 13 tests + CI
story += [
    P("13. Testing and CI/CD", H1),
    P(
        "The original tests passed with a broken model. The new suite has 53 tests (about 30 seconds, "
        "91% coverage) and each one targets a way the model can be wrong. Tests run against a temporary "
        "MLflow store, never the project's registry."
    ),
    table(
        [
            ["Test", "Proves", "Bug it catches"],
            [
                "Feature parity",
                "The same deliveries fed as history rows and as raw UTC requests give identical features; the pyfunc's features equal build_features()",
                "Training–serving skew",
            ],
            ["Timezone", "03:00 UTC → hour 8; midnight wrap-around changes the date", "UTC bug"],
            [
                "No leakage",
                "Flipping a delivery's own late value leaves its features unchanged",
                "Target leakage",
            ],
            [
                "Point-in-time",
                "Rate on day 3 uses days 1–2 only; a request dated before all history sees none; same-minute rows are not counted",
                "Leakage through time",
            ],
            [
                "Time split",
                "Every test date after every train date; test set is October only; overlapping dates refused",
                "Shuffled split",
            ],
            [
                "New driver",
                "Unknown driver gets the global rate, not 0; small samples are smoothed",
                "Wrong default",
            ],
            [
                "Provenance",
                "Run and version carry date ranges, SHA-256, params, metrics",
                "Lost traceability",
            ],
            [
                "Honest range",
                "Honest AUC between 0.65 and 0.80; test window after train window",
                "Inflated score",
            ],
            [
                "Gate logic (5)",
                "Refuses: loses to baseline; misses the margin; worse Brier. Accepts: clearly better; baseline-only when no production",
                "Weak promotion rule",
            ],
            [
                "Gate end to end",
                "A deliberately weak model is trained and refused; alias unchanged; a promoted candidate displaces production, then rollback restores it",
                "Gate + rollback",
            ],
            ["Offline vs live", "Gap ≤ 0.03 on the real live week", "Overall honesty"],
            [
                "Validation (6)",
                "Negative distance, wrong time format, duplicate ids, non-binary late, bad driver id rejected",
                "Bad input data",
            ],
            [
                "API (12)",
                "/health 200; /model-info provenance; valid request → probability + band + hour 9; seven invalid inputs → 422; batch; outcomes join; reload",
                "Service contract",
            ],
            [
                "Monitoring (5)",
                "PSI near 0 for same distribution, large for shifted; quiet on the real live week; five-hour shift → ALERT with timezone message",
                "Silent failure",
            ],
        ],
        [2.6 * cm, 9.6 * cm, W - 12.2 * cm],
    ),
    Spacer(1, 8),
    P("GitHub Actions (.github/workflows/ci.yml)", H2),
]
story += bullets(
    [
        "On every push and pull request: install (cached), ruff + black --check, fast unit tests, full "
        "suite with coverage (fails under 80%), end-to-end train on a fresh registry plus check_live and "
        "monitor, pip-audit, upload reports.",
        "Then build the Docker image with layer cache and smoke-test it.",
        "On main only: push the image to GitHub Container Registry tagged latest and by commit SHA.",
        "Protect main so a pull request merges only when CI is green. CI is the gate on the code side, "
        "the promotion gate is the gate on the model side.",
    ]
)

# ------------------------------------------------------------------ 14 model card
story += [
    KeepTogether(
        [
            P("14. Model card", H1),
            table(
                [
                    ["Field", "Value"],
                    ["Model name", "shipsafe-late-delivery (MLflow registry, alias production)"],
                    ["Task", "Probability that a parcel arrives late, computed at dispatch"],
                    [
                        "Algorithm",
                        "HistGradientBoostingClassifier wrapped in an MLflow pyfunc with its feature pipeline and driver history",
                    ],
                    [
                        "Intended use",
                        "Risk triage for operations (warn customers, re-plan). Not for driver performance management.",
                    ],
                    [
                        "Training data",
                        "9,000 deliveries, 1 May – 30 Oct 2026, Karachi local time; late rate 23.4% in the training window",
                    ],
                    [
                        "Evaluation",
                        "Test (October): AUC 0.734, Brier 0.156, baseline 0.730. Live (2–8 Nov): AUC 0.739 (CI 0.711–0.769), Brier 0.145, low-band late rate 8.3%",
                    ],
                    [
                        "Known limits",
                        "New drivers rated at the global rate until they have history; few rows at 00–05h; six months of data, so seasonal patterns outside May–October are unseen; honest AUC ≈ 0.73 is useful for triage, not a guarantee",
                    ],
                    [
                        "Operations",
                        "Retrained weekly or on drift; promoted only through the gate; monitored daily; one-command rollback",
                    ],
                ],
                [3.2 * cm, W - 3.2 * cm],
            ),
        ]
    )
]
story += [PageBreak()]

# ------------------------------------------------------------------ 15 results + plots
story += [
    P("15. Results and evaluation plots", H1),
    table(
        [
            ["", "Before", "After"],
            ["Offline AUC", "0.837 (inflated)", "0.734 (honest)"],
            ["Live AUC", "0.549", "0.739"],
            ["Offline–live gap", "0.288", "0.005"],
            ["Late rate in “low risk” band", "18.5% (725 deliveries)", "8.3% (603 deliveries)"],
            ["Late rate in “high risk” band", "–", "42.1% (340 deliveries)"],
            [
                "Promotion rule",
                "Fixed AUC ≥ 0.80",
                "Beats production and baseline on the same test data",
            ],
            ["Traceability", "None", "Dates, data hash, git commit, params, CI"],
            ["Failure detection", "A week, by hand", "Within a day, automatic"],
        ],
        [4.5 * cm, 4.5 * cm, W - 9 * cm],
    ),
    Spacer(1, 10),
    P("Production model (version 2), test window October 2026:", SMALL),
]
imgs = Table(
    [
        [
            Image(f"{RUN}/roc_curve.png", width=7.6 * cm, height=7.6 * cm),
            Image(f"{RUN}/calibration_curve.png", width=7.6 * cm, height=7.6 * cm),
        ]
    ],
    colWidths=[W / 2, W / 2],
)
story += [
    imgs,
    Spacer(1, 6),
    Image(f"{RUN}/feature_importance.png", width=12 * cm, height=7 * cm),
    P(
        "Permutation importance on the test set: hour carries most of the signal, followed by distance "
        "and rain, which is why the five-hour timezone bug was so damaging.",
        SMALL,
    ),
]
story += [PageBreak()]

# ------------------------------------------------------------------ 16 how to run
story += [
    P("16. How to run and demo script", H1),
    P("Local", H2),
    code("""
make venv            # python3 -m venv .venv + all dependencies
source .venv/bin/activate
make train           # train, log to MLflow, register, run the gate
make check-live      # offline vs live AUC for the production model
make test            # 53 tests with coverage
make serve           # FastAPI on :8000   (web UI at /, make mlflow-ui -> :5000)
make replay          # push the live week through the API and post outcomes
make monitor-store   # drift + live AUC from the prediction store
make train-worse     # a weak model; watch the gate refuse it
make rollback REASON="live AUC dropped"
make pipeline        # the full Prefect flow once
"""),
    P("Containers", H2),
    code("""
cp .env.example .env
docker compose up --build                     # mlflow :5000, api + web UI :8000
docker compose --profile orchestration up     # + Prefect server :4200 and weekly scheduler
"""),
    P("Demo script (about 5 minutes)", H2),
]
story += bullets(
    [
        "docker compose up --build, open http://localhost:8000. Predict one delivery; show the band and the features the model saw.",
        "Performance page: before/after table, ROC and calibration, late rate per band.",
        "MLflow: the refused v1 and the promoted v2; date ranges and data hash as tags.",
        "make train-worse: the gate refuses it; Model history shows “refused” and the three reasons.",
        "make replay, then Monitoring: drift bars, live AUC 0.739, prediction volume.",
        "Show the Prefect flow run and the green CI run on GitHub.",
        "Record the demo as a backup video.",
    ]
)
story += [
    Spacer(1, 6),
    P("Two sentences for the operations manager", H2),
    P(
        "The first model was partly shown each driver's real outcome while being tested, and was tested on "
        "dates it had already learned from, so its score was too high. Live, it also got pickup times five "
        "hours off, so its rush-hour patterns pointed at the wrong hours."
    ),
]

# ------------------------------------------------------------------ 17 lessons
story += [P("17. Lessons learned", H1)]
story += bullets(
    [
        "<b>A high offline score is a claim, not a fact.</b> Ask what the test set shares with the training set "
        "and whether any feature could contain the label.",
        "<b>Two implementations of the same feature will diverge.</b> Ship the feature code with the model and "
        "test parity on real rows.",
        "<b>Evaluate the way you will be used.</b> Train on the past, test on the future, score through the "
        "serving path.",
        "<b>A fixed threshold is the wrong question.</b> “Better than what we have, on the same data” is the "
        "right one, and the answer must be logged.",
        "<b>Silent failures need outcome feedback.</b> Logging predictions is cheap; joining them to outcomes is "
        "what makes live accuracy measurable.",
        "<b>Let the gate refuse you.</b> The first honest model lost to a logistic baseline. That was the system "
        "working.",
    ]
)

doc = SimpleDocTemplate(
    OUT,
    pagesize=A4,
    leftMargin=2 * cm,
    rightMargin=2 * cm,
    topMargin=1.8 * cm,
    bottomMargin=1.8 * cm,
    title="ShipSafe Project Report",
    author="Basim",
    subject="Late-delivery risk prediction with a production-grade MLOps lifecycle",
)


def footer(canvas, doc_):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.grey)
    canvas.drawString(2 * cm, 1.1 * cm, "ShipSafe · Project report · December 2026")
    canvas.drawRightString(A4[0] - 2 * cm, 1.1 * cm, f"Page {doc_.page}")
    canvas.restoreState()


doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("wrote", OUT)
