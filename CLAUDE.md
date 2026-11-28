# CLAUDE.md — Sign Language Learning Assistant

This file gives Claude Code the context needed to work on this repository.
Read it fully at the start of every session. Keep it up to date: when a
decision changes, update the relevant section in the same commit.

---

## 1. Project context

- **What:** a web application that helps users learn the Russian Sign
  Language (RSL) fingerspelling (dactyl) alphabet. The user shows a letter to the webcam and gets
  real-time feedback: whether the sign is correct and *which finger* is wrong.
- **Why:** course project for **CSCI 436 Introduction to Cloud Computing**
  (Nazarbayev University, Fall 2026). The project is worth 30% of the grade.
  It must demonstrate cloud concepts, not only ML.
- **Who:** solo project by Ruslan (backend-focused CS student). The repo is
  also a portfolio piece, so code quality, tests, README and CI matter.
- **Core idea:** video never leaves the browser. The browser runs MediaPipe
  Hand Landmarker and sends only 21 hand landmarks per frame to the backend.
  The backend normalizes them, classifies the letter, generates per-finger
  feedback, and stores progress. This keeps the payload tiny, protects
  privacy, and makes the cloud part meaningful.

### Communication with Ruslan
- Explain things to Ruslan in **Russian**, keeping English technical terms
  as they are (e.g. "feature extraction", "WebSocket", "load testing").
- Everything inside the repo — code, comments, commit messages, docs,
  README, report drafts — is in **English**.
- Ask before: adding a new dependency, changing the DB schema, changing the
  WebSocket protocol, changing `FEATURE_VERSION`, or anything that deletes data.

---

## 2. Scope and priorities

Solo project → scope is cut aggressively. Work strictly in this order.
Do not start a lower tier until the tier above works end-to-end.

**Tier 1 — MVP (must have)**
1. Static RSL letters only (motion-based letters excluded, see §8.1)
   (no `no_sign` class, see §6.4).
2. Landmark dataset built from Bukva + trained classifier with honest,
   signer-independent evaluation.
3. Backend: auth, letters, WebSocket evaluation, attempts, progress.
4. Frontend: camera, skeleton overlay, Learn mode with per-finger hints.
5. Deployed on Azure with HTTPS, via Docker Compose.
6. Experiments: bandwidth, latency, load test.

**Tier 2 — should have**
7. Practice mode (random letters, weak letters appear more often).
8. Progress page with per-letter accuracy.
9. CI/CD with GitHub Actions (tests → build → deploy).
10. Prometheus + Grafana monitoring.
11. Horizontal scaling experiment (1 → 2 → 4 API replicas behind Nginx).

**Tier 3 — nice to have / future work**
12. Spell-a-word mode, plus free typing (both done 2026-10-28, brought forward
    at Ruslan's request ahead of Tier 2): tabs *Spell a word* and *Type* next
    to *Learn*. See 6.4 and 7.
13. Motion-based letters (Д Ё З Й Ц Щ Ъ Ь), delivered as a **second tab**:
    a test that mixes dynamic and static letters (requested 2026-10-19).
    Plan, in order:
    - Feasibility first, offline, no app changes: a script in
      `experiments/models/` classifying the 8 dynamic letters from the
      sequences already in the parquet (870 clips, 152 signers, ~7 frames
      each), with the signer-independent split of 8.4. Its result decides
      whether to build the rest; if it is poor, it goes into the report's
      future work.
    - Features: per-frame features drop global motion (step 5 moves the wrist
      to the origin), and that motion is what separates these letters. Add a
      sequence function to `features.py` (wrist trajectory + per-frame
      handshape), never a copy elsewhere; it needs its own version constant.
      Ask first (6.3).
    - Possibly re-extract only the dynamic clips with denser frames.
    - Server: the session keeps a sliding window of recent frames, so the
      protocol may stay as it is; success means "the movement was performed"
      instead of the hold rule. Hints for dynamic letters are limited to
      right/wrong plus handshape.
    - Risk: fast movement blurs frames and MediaPipe loses the hand, leaving
      gaps in the window. Measure it, do not assume it.
14. Client-side inference comparison (ONNX / TF.js).
15. Run the Bukva pretrained video model on our static subset as a baseline.

**Alphabet:** Russian Sign Language (RSL) dactyl, 33 letters.
Reference and primary data source: the **Bukva** dataset
(Kvanchiani et al., 2024, arXiv:2410.08675, github.com/ai-forever/bukva).
Record the final list of static letters used in the MVP in
`docs/alphabet.md`. Do not invent handshape descriptions; use only the
reference.

---

## 3. Tech stack

| Layer | Choice |
|---|---|
| Backend | Python 3.12, FastAPI, Pydantic v2, SQLAlchemy 2.x (async, asyncpg), Alembic |
| DB | PostgreSQL 16. (Redis 7 was in the stack unused until 2026-11-29 and was removed; add it back only for a real use, e.g. shared state across API replicas.) |
| ML | MediaPipe Tasks (Python, for dataset extraction/collection), OpenCV, NumPy, pandas, pyarrow (Parquet), scikit-learn, joblib |
| Frontend | Vite + TypeScript (vanilla, no framework), `@mediapipe/tasks-vision`, Canvas API |
| Infra | Docker, Docker Compose, Nginx, Let's Encrypt (certbot), DuckDNS |
| Cloud | Microsoft Azure Ubuntu VM (Azure for Students subscription; switched from OCI 2026-10-17) |
| CI/CD | GitHub Actions |
| Monitoring | Prometheus, Grafana |
| Load testing | Own asyncio generator on `websockets` (`experiments/loadtest/`). Was Locust; it has no WebSocket client, so it would have needed websocket-client on top, while one asyncio process drives the sockets directly and measures its own send lag, so a client-bound result is flagged rather than reported as server capacity (decided 2026-10-19) |
| Plots | matplotlib (ml dependency group only; never in the API image) |
| Quality | ruff (lint + format), mypy, pytest, pytest-asyncio, httpx |

Package management: `uv`. Do not add libraries outside this table without
asking. Prefer the standard library and existing dependencies.

---

## 4. Repository structure

```
sign-assistant/
├── CLAUDE.md
├── README.md
├── Makefile
├── docker-compose.yml            # local dev
├── .env.example                  # never commit .env
├── backend/
│   ├── pyproject.toml
│   ├── alembic/
│   ├── app/
│   │   ├── domain/               # pure Python, no framework imports
│   │   │   ├── gesture/
│   │   │   │   ├── features.py   # SINGLE SOURCE OF TRUTH for feature extraction
│   │   │   │   ├── feedback.py   # per-finger hint generation
│   │   │   │   └── stabilizer.py # N-consecutive-frames logic
│   │   │   ├── entities.py       # Letter, Attempt, Progress
│   │   │   └── ports.py          # repository / classifier interfaces (Protocols)
│   │   ├── application/          # use cases
│   │   │   ├── evaluate_gesture.py
│   │   │   ├── record_attempt.py
│   │   │   ├── next_letter.py
│   │   │   └── user_progress.py
│   │   ├── infrastructure/
│   │   │   ├── db/               # SQLAlchemy models + repositories
│   │   │   ├── ml/               # model loader implementing the classifier port
│   │   │   └── metrics.py        # Prometheus metrics
│   │   ├── presentation/
│   │   │   ├── api/              # REST routers + Pydantic schemas
│   │   │   └── ws/               # WebSocket handler
│   │   ├── config.py             # pydantic-settings
│   │   └── main.py
│   └── tests/
│       ├── unit/
│       ├── integration/
│       └── fixtures/             # recorded landmark samples (JSON)
├── frontend/
│   ├── public/mediapipe/         # self-hosted wasm + .task model
│   └── src/
│       ├── camera.ts
│       ├── landmarker.ts
│       ├── overlay.ts            # skeleton drawing, finger highlighting
│       ├── ws-client.ts
│       ├── i18n.ts               # hint codes → human text
│       └── pages/
├── ml/
│   ├── bukva/
│   │   ├── README.md             # license notes, download steps, BUKVA_DIR
│   │   ├── inspect_dataset.py    # explore annotation format FIRST
│   │   └── extract_landmarks.py  # videos → landmarks Parquet
│   ├── collect.py                # OpenCV + MediaPipe recorder (own webcam)
│   ├── visualize.py              # live overlay with predictions
│   ├── train.py
│   ├── evaluate.py               # signer-independent evaluation
│   ├── build_templates.py        # reference finger angles per letter
│   ├── labels.json               # class index ↔ Cyrillic letter (static letters)
│   ├── data/                     # derived landmark files only (see §8)
│   └── artifacts/                # model-vN.joblib + model-vN.json
├── experiments/
│   ├── bandwidth/
│   ├── latency/
│   ├── loadtest/
│   ├── scaling/
│   └── models/
├── deploy/
│   ├── docker-compose.prod.yml
│   ├── nginx/
│   ├── prometheus/
│   └── grafana/
├── docs/
│   ├── alphabet.md
│   ├── architecture.md
│   └── report/                   # report drafts
└── .github/workflows/
```

---

## 5. Architecture rules (Onion Architecture)

- Dependencies point **inward only**:
  `presentation → application → domain`, `infrastructure → application/domain`.
- `domain/` imports nothing from FastAPI, SQLAlchemy, Pydantic,
  scikit-learn or joblib. Only stdlib + NumPy.
- `application/` depends on interfaces from `domain/ports.py`, never on
  concrete infrastructure classes. Wiring happens in `main.py` (DI via
  FastAPI dependencies).
- Pydantic schemas live only in `presentation/`. Domain uses dataclasses.
- No business logic in routers or the WebSocket handler: they parse input,
  call one use case, serialize output.

---

## 6. Gesture pipeline (critical — read before touching ML code)

### 6.1 Single source of truth
Feature extraction lives **only** in `backend/app/domain/gesture/features.py`.
`ml/` scripts import it (`uv pip install -e backend`). Never duplicate the
logic in `ml/` or in the frontend. The browser sends **raw** MediaPipe
landmarks; all normalization happens on the server.

### 6.2 Feature extraction steps
1. Input: 21 landmarks `(x, y, z)` from MediaPipe + `handedness` + `mirrored`
   + the frame aspect ratio (`width / height`).
2. If `mirrored` is true, undo the mirror (`x → 1 - x`) and flip handedness.
   (Browser video is usually mirrored for the user; MediaPipe handedness
   labels flip with it — this is a known source of bugs.)
3. Convert left hand to right hand by reflecting X, so one model covers both.
4. Correct the aspect ratio: `x *= aspect` and `z *= aspect`. MediaPipe
   normalizes `x` by frame width but `y` by frame height, so on a non-square
   frame the hand arrives anisotropically stretched and the flexion angles are
   skewed; `z` shares the scale of `x`. Steps 2 and 3 run **before** this one,
   while the mirror axis is still `x = 0.5`.
5. Translate so the wrist (landmark 0) is the origin.
6. Scale by the distance wrist → middle finger MCP (landmark 9).
7. Output vector: 63 normalized coordinates + 15 joint flexion angles
   (3 per finger), in degrees.

`aspect` is a required argument, never defaulted: a silently wrong aspect
produces plausible-looking but wrong features. Bukva's `annotations.tsv`
carries `width`/`height`; the browser reads `videoWidth`/`videoHeight`.

### 6.3 Versioning
- `FEATURE_VERSION` constant in `features.py`. Bump it on **any** change to
  the steps above.
- Every model artifact has a metadata file `model-vN.json` with:
  `feature_version`, `classes`, `model_type`, `metrics`, `trained_at`,
  `dataset_sha256`, `participants`.
- The backend refuses to start if the model's `feature_version` does not
  match the code. Changing features ⇒ retrain ⇒ new artifact.

### 6.4 Classification and stabilization
- Classifier: scikit-learn (kNN / Random Forest / small MLP; final choice
  recorded in `experiments/models/`).
- Target inference time: < 5 ms per frame on the VM. Measure it.
- **There is no `no_sign` class** (decided 2026-10-17, replacing the original
  requirement). model-v1 had one: F1 0.06 on unseen signers, and it swallowed
  real letters — 13.4% of letter frames. Across class weightings, checked on
  training signers only (`experiments/models/no_sign_weighting.py`), its F1
  stayed near 0.15: a hand at rest looks like half the alphabet in one frame.
  Without it the confidence threshold does the rejecting — wrong frames
  accepted as a letter stayed at 2.6% (2.5% with no_sign) while clip accuracy
  rose from 0.774 to 0.818. A hand not forming the target is just a miss.
- A letter counts as shown correctly only if predicted as the target with
  `confidence ≥ CONFIDENCE_THRESHOLD` for `HOLD_FRAMES` consecutive frames
  (defaults 0.7 and 10, configurable via env). Any miss resets the counter.
- `hold_progress = consecutive_hits / HOLD_FRAMES` is sent to the client.
- **Free typing** (`domain/gesture/typing.py`) has no target: a letter is
  typed when *any* label holds the same rule (`CONFIDENCE_THRESHOLD`,
  `HOLD_FRAMES` consecutive frames). To type the same letter twice the hand
  must let go first: 3 frames that are not that letter, or a 0.5 s pause
  between frames (the browser sends nothing while no hand is in view).
  Moving straight to a different letter needs no release. Space, delete and
  the dynamic letters are buttons and keys in the browser.

### 6.5 Feedback engine
- Each letter has `template_angles` (median joint angles of its training
  examples, built by `ml/build_templates.py`) and `finger_tolerances`, one per
  finger, each the 90th percentile of that finger's worst-joint deviation on
  training signers. Per finger because ring and little finger vary about twice
  as much as thumb and index; a single tolerance had to suit the noisiest.
- For each finger, compare its worst joint with the template; beyond that
  finger's tolerance, emit a hint naming where the finger should end up:
  `STRAIGHTEN`, `BEND_HALFWAY`, `ONLY_HALFWAY`, `BEND_FULLY`, or for the thumb
  `BEND_MORE` / `BEND_LESS` (direction only). States come from the template's
  total flexion: half bent from 55°, fully bent from 130° — boundaries read off
  gaps in the data, see `feedback.py`. The thumb's values form one band with no
  gaps, so it gets no named states.
- Send at most **2 hints** per frame, ordered by how many tolerances out the
  finger is (not raw degrees, which would favour the noisy fingers).
- The server sends hint **codes**; human-readable text lives in
  `frontend/src/i18n.ts`.

---

## 7. WebSocket protocol (`/ws/practice`)

Any change here must be reflected in both backend and `frontend/src/ws-client.ts`
in the same commit, plus integration tests.

**Client → server**
```json
{"type": "auth", "token": "<JWT>"}
{"type": "start", "mode": "learn", "letter_id": 5, "width": 1280, "height": 720}
{"type": "start", "mode": "type", "width": 1280, "height": 720}
{"type": "frame", "seq": 123, "t_client": 1712345678123,
 "handedness": "Right", "mirrored": false,
 "landmarks": [[0.5123, 0.6201, -0.0307], "... 21 items total"]}
{"type": "stop"}
```

**Server → client**
```json
{"type": "eval", "seq": 123, "pred": "А", "confidence": 0.92,
 "correct": true, "hold_progress": 0.6,
 "hints": [{"finger": "index", "code": "BEND_HALFWAY"}],
 "server_ms": 2.1}
{"type": "success", "letter_id": 5, "time_to_success_ms": 3400}
{"type": "letter", "symbol": "А"}
{"type": "error", "code": "INVALID_FRAME", "detail": "..."}
```

Rules:
- Authenticate via the first `auth` message, not a query parameter
  (tokens must not appear in Nginx access logs).
- Client throttles frames to 10–15 Hz. Server drops frames above 30 Hz per
  connection and validates shape (exactly 21 × 3 finite floats).
- `handedness` is the **physical** hand, and `mirrored` describes the **pixels**
  — one meaning per field. MediaPipe's own label assumes a selfie-flipped
  image ("handedness is determined assuming the input image is mirrored […] If
  it is not the case, please swap the handedness output in the application"),
  and `getUserMedia` does not flip, so the client swaps the label before
  sending and sets `mirrored: false`. Mirroring the preview in CSS does not
  flip the pixels MediaPipe sees, so it does not make `mirrored` true.
  `ml/bukva/extract_landmarks.py` must apply the same rule to dataset videos:
  getting this wrong trains the model in a mirrored feature space and shows up
  only as unexplained inaccuracy.
- The client rounds every coordinate to **4 decimals** before sending
  (1/10,000 of the frame, 0.13 px at 1280 — below MediaPipe's jitter). It cuts
  a frame message from 1,395 to 592 bytes; on the held-out test signers
  accuracy moved 0.7020 → 0.7017 with no frame made invalid. 2 decimals is too
  coarse: joints collapse and frames become invalid (`experiments/bandwidth`).
- `seq` and `t_client` are echoed so the client can compute round-trip latency.
  `t_client` is opaque to the server; the browser client sends milliseconds
  since the epoch (`Date.now()`). `mode` is `learn`, `practice`, `spell` or
  `type`.
- `learn`, `practice` and `spell` practise one target, so `letter_id` is
  required, and attempts are recorded under that mode. Spelling a word is a
  `start` per letter, walked by the browser. `type` is free typing: no
  `letter_id` (sending one is `INVALID_MESSAGE`), no hints, no attempts.
  Its `eval` reuses `correct` for "this frame advanced a hold", and a typed
  letter arrives as a `letter` message right after that frame's `eval`.
- A message that is not JSON, or not valid, gets `INVALID_MESSAGE` and the
  connection stays open. Leaving a letter unfinished — a new `start`, a `stop`,
  or disconnecting after at least one frame — records a failed attempt; a
  passed letter is recorded once, as a success.
- Frame size travels in `start`, not in every frame: it is a property of the
  camera stream, and repeating it 15 times a second would inflate the payload
  the bandwidth experiment (§16.1) measures. The client **must** send a new
  `start` whenever the resolution changes — switching camera, or a phone
  rotating — otherwise every later frame is normalized with a stale aspect
  ratio. Server rejects `width`/`height` that are not positive integers.
- No endpoint in the application accepts images or video. Ever.

---

## 8. Data and dataset rules

### 8.1 Primary source: Bukva
- Open-source RSL dactyl video dataset: 3,757 videos, 33 letters
  (including dynamic ones), 155 deaf and hard-of-hearing signers, plus a
  "no sign" class.
- **First step, before writing any processing code:** read the license in
  the Bukva repository and write down in `ml/bukva/README.md` what it allows
  (training use, publishing derived landmarks, non-commercial limits).
  Then run `inspect_dataset.py` to learn the real annotation format
  (columns, signer IDs, sign start/end, official splits). Do not assume the
  format — read it from the data.
- Raw videos live outside the repo, in `BUKVA_DIR`. Never commit videos or frames.
- Static vs dynamic: the Bukva authors note disagreement on whether 7 or 8
  letters are dynamic. Decide the static subset from the reference, document
  it in `docs/alphabet.md`, keep dynamic letters out of the MVP.

### 8.2 Landmark extraction (`ml/bukva/extract_landmarks.py`)
- MediaPipe Tasks `HandLandmarker`, **IMAGE mode**, the **same `.task` file**
  as the frontend. (Was VIDEO mode. VIDEO mode demands monotonically
  increasing timestamps, which clips restarting at zero break, and it carries
  tracking state across clip boundaries; a detector per clip exhausted TFLite's
  allocator under parallelism. The frames we keep are sampled seconds apart, so
  they are independent estimates either way, and IMAGE mode runs inference only
  on the sampled frames.)
- Store **raw** landmarks plus each video's `width`/`height`. Normalization
  needs the aspect ratio (6.2, step 4), and keeping the raw output means a
  `FEATURE_VERSION` bump costs a retrain rather than another pass over 27 GB.
- Apply the same handedness rule as the browser (7): store the physical hand.
- Use only frames inside the annotated sign interval. If no interval is
  annotated, take the central part of the clip and document the heuristic.
- Sample up to K evenly spaced frames per video (configurable, default 8),
  so near-duplicate frames from one clip don't dominate.
- Drop frames with no detected hand or a low score; log drop counts per letter.
- Keep "no sign" frames in the parquet as `no_sign` (extracted, not trained on; see §6.4).
- Output: `ml/data/bukva_landmarks.parquet` with
  `video_id, signer_id, letter, frame_idx, handedness, x0, y0, z0, … x20, y20, z20`,
  plus `extraction_report.json` (videos processed, frames kept/dropped per class).
- Parallelize with multiprocessing and make the script resumable (skip
  already processed videos).

### 8.3 Own recordings
- `collect.py` (OpenCV + MediaPipe) and the hidden web data-collection mode
  record a small set from Ruslan's own webcam. Purpose: measure domain shift
  (Bukva cameras vs a laptop webcam, mirrored browser video). Not the main
  training set.
- Own participants are anonymized as `P01`, `P02`, … with verbal consent
  noted in `ml/data/README.md`. Only landmarks are stored, never frames or video.
- Webcam scripts run on Windows Python directly, not in WSL or Docker
  (no webcam access there by default).

### 8.4 Evaluation
- Splits are **by signer**: `GroupKFold` (k=5) on `signer_id` for model
  selection, plus a held-out test set of signers never seen in training.
  If Bukva ships an official split, also report results on it.
- Never use a random frame-level split as the main metric: frames from the
  same video leak between train and test.
- Report accuracy, macro F1, per-letter F1 and a confusion matrix.
- Report accuracy on own webcam data separately (domain-shift check).
- The Bukva paper's 83.6% top-1 (video model, all 33 letters incl. dynamic)
  is **not directly comparable** to our static-letter landmark classifier.
  The report must say so explicitly.

---

## 9. Database schema

```
users      (id, email UNIQUE, password_hash, created_at)
letters    (id, symbol, alphabet, reference_image_url, template_angles JSONB,
            finger_tolerances JSONB, is_static, sort_order)
attempts   (id, user_id FK, letter_id FK, mode, success, time_to_success_ms,
            avg_confidence, frames_count, created_at)
progress   (user_id FK, letter_id FK, attempts_count, success_rate,
            mastery_score, last_practiced_at, PRIMARY KEY (user_id, letter_id))
samples    (id, letter_id FK, participant, source, feature_version,
            landmarks JSONB, created_at)      -- web data-collection mode
```

- All schema changes go through Alembic migrations. Never edit an applied
  migration; create a new one.
- `progress` is updated in the same transaction as the attempt insert.

---

## 10. REST API

```
POST /auth/register          POST /auth/login        (JWT, bcrypt)
GET  /letters                GET  /letters/{id}
GET  /practice/next?mode=    → next letter, weak letters weighted higher
POST /attempts               GET  /me/progress
POST /samples                (data-collection mode, admin only)
GET  /health                 GET  /metrics            (Prometheus)
```

Errors use a consistent shape: `{"error": {"code": "...", "detail": "..."}}`,
including validation failures (`INVALID_REQUEST`, plus `field`) and unknown
routes (`NOT_FOUND`); `presentation/api/errors.py` enforces it. Implemented so
far: auth, letters, `/me/progress`, `/health`. Attempts are recorded through
the WebSocket rather than `POST /attempts`; `/practice/next`, `/samples` and
`/metrics` are planned (Tier 2 / M1).

---

## 11. Configuration

All config via environment variables (pydantic-settings), see `.env.example`:

```
DATABASE_URL, JWT_SECRET, JWT_TTL_MIN,
MODEL_PATH, CONFIDENCE_THRESHOLD=0.7, HOLD_FRAMES=10,
MAX_FPS_PER_CONN=30, CORS_ORIGINS, LOG_LEVEL,
DEV_AUTH=false   (local only: any token is accepted as one dev account)
BUKVA_DIR (ml scripts only)
```

`JWT_SECRET` must be at least 32 characters unless `DEV_AUTH` is on; the app
refuses to start otherwise. The production stack (`deploy/.env`) also takes
`DOMAIN`, `LETSENCRYPT_EMAIL`, `POSTGRES_PASSWORD`, `DUCKDNS_SUBDOMAIN`,
`DUCKDNS_TOKEN`, and optionally `MODEL_FILE` / `TEMPLATES_FILE`.

Never commit `.env`, secrets, SSH keys or certificates.

---

## 12. Commands

Run from Git Bash or WSL on Windows (Makefile targets).

```
make setup        # postgres, migrations, shipped hint templates
make dev          # setup, then the API on :8000 with reload
make web          # frontend on :5173 (vendor MediaPipe, vite dev server)
make test         # pytest (unit + integration)
make lint         # ruff check + format --check + mypy (backend, ml, experiments) + tsc
make fmt          # ruff format
make migrate      # alembic upgrade head
make revision m="msg"   # new alembic migration
make load-templates     # apply ml/artifacts/templates-v2.json; no dataset needed
make inspect      # ml/bukva/inspect_dataset.py
make extract      # ml/bukva/extract_landmarks.py → ml/data/bukva_landmarks.parquet
make train        # ml/train.py → the next unused ml/artifacts/model-vN.*; never overwrites
make eval         # ml/evaluate.py on the newest model (or v=N)
make templates    # ml/build_templates.py --apply: rebuild from the dataset and apply
make loadtest     # experiments/loadtest against LOADTEST_HOST (default: the Azure deployment)
```

`ml/collect.py` is run manually on Windows: `python ml/collect.py --participant P01`.

---

## 13. Testing

- `make lint` and `make test` must pass before every commit.
- **Unit:** features (normalization invariants: translation, scale,
  mirroring, left/right), stabilizer, feedback engine, use cases with fake
  repositories.
- **Integration:** REST endpoints and the WebSocket flow
  (auth → start → frames → success) against a real Postgres in Docker.
- Fixtures in `backend/tests/fixtures/` are recorded landmark sequences
  for a few letters — use them instead of random data.
- Every bug fix gets a regression test.

---

## 14. Deployment (Azure)

Production = `deploy/docker-compose.prod.yml` on an Azure Ubuntu VM:
nginx, api, postgres, certbot; prometheus and grafana under the `monitoring` profile. Step-by-step in
`deploy/README.md`.

Known pitfalls — check these first when something does not work:
1. **Inbound ports live in the Network Security Group.** Open 80 and 443 in
   the VM's NSG (Networking → inbound port rules). Azure's Ubuntu images do
   not firewall on the VM itself (ufw is inactive), unlike OCI's.
2. **The public IP may change.** A dynamic IP is released when the VM is
   deallocated (stopped from the portal), and comes back different. DuckDNS is
   updated by a cron job on the VM, so the domain follows it; a Standard
   static IP avoids the issue at a small monthly cost.
3. **Student credit is finite.** Azure for Students: $100 for 12 months, plus
   750 h/month free for 12 months of `B1s`, `B2pts v2` (Arm) and `B2ats v2`
   (x64), all 1 GiB. Use `B2ats v2`: the stack measured ~225 MiB with 10
   concurrent sessions (deploy/README.md). Deallocate when idle — a
   stopped-but-allocated VM still bills. Some subscriptions restrict regions
   or sizes by policy.
4. **Camera requires HTTPS.** `getUserMedia` works only in a secure context
   (or localhost). Use a DuckDNS domain + certbot; auto-renew via cron/timer.
5. **WebSocket through Nginx** needs `proxy_http_version 1.1`,
   `Upgrade`/`Connection` headers and a larger `proxy_read_timeout`.
6. **CPU architecture.** Check `uname -m`. B-series sizes are x86_64; an Arm
   size (`aarch64`) needs images built for `linux/arm64` with `docker buildx`.
7. **Small VM.** Check `free -h` / `nproc`. If RAM is tight, run
   Prometheus/Grafana only during experiments (compose profile `monitoring`).
8. Self-host MediaPipe wasm and `.task` model under `frontend/public/` —
   do not rely on a CDN during the demo.

CI/CD (GitHub Actions): lint + tests → build images → push to GHCR →
SSH to VM → `docker compose pull && docker compose up -d` → health check.
Secrets live in GitHub Actions secrets only.

---

## 15. Observability

Prometheus metrics (in `infrastructure/metrics.py`):
- `ws_active_connections` (gauge)
- `ws_frames_received_total`, `ws_frames_dropped_total` (counters)
- `gesture_eval_seconds` (histogram: features + inference + feedback)
- `attempts_total{success}` (counter)
- standard HTTP request latency histogram

Structured JSON logs. Never log tokens, passwords or full landmark arrays.

---

## 16. Experiments (the cloud part of the report)

Each experiment lives in its own folder with: `README.md` (hypothesis,
setup, how to run), a run script, raw results CSV, an analysis script and
generated plots. Minimum 3 repetitions per configuration. Record environment
info (VM shape, CPU, RAM, OS, Docker version) next to the results.

1. **Bandwidth:** bytes per frame and per minute for landmarks JSON vs JPEG
   frames. JPEG sizes are measured **offline** from recorded video
   (encode at several qualities/resolutions) — not by sending images to the app.
2. **Latency:** end-to-end round trip (p50/p95/p99) using `seq`/`t_client`;
   local Docker vs Azure deployment; split into network vs `server_ms`.
3. **Load test:** simulated users streaming frames at 15 Hz over WebSocket;
   increase users until p95 latency or error rate breaks a threshold.
4. **Horizontal scaling:** 1 / 2 / 4 API replicas behind Nginx; max
   sustainable users per configuration.
5. **Model comparison:** accuracy and macro F1 with signer-independent
   splits (§8.4), inference time, and accuracy on own webcam data, for each
   candidate classifier.

### Honesty rule (strict)
**Never invent, estimate or "fill in" measurements, accuracy numbers or
plots.** The report may only contain numbers produced by scripts in
`experiments/` or `ml/evaluate.py`, from files in the repo. If data is
missing, leave a visible `TODO: run experiment X` placeholder. When the
results contradict a claim in the report, flag it — do not adjust the claim
silently.

---

## 17. Report

Draft in `docs/report/`. Planned structure:
1. Introduction and motivation
2. Related work (Bukva and other RSL/KSL dactyl datasets, landmark-based
   fingerspelling recognition, MediaPipe, sign language trainers)
3. Cloud architecture — SaaS application on IaaS (Azure VM, public cloud);
   containers vs VMs; why edge processing in the browser + cloud backend
4. Implementation (backend, gesture pipeline, frontend, deployment, CI/CD)
5. Experiments and results (§16)
6. Discussion: scalability, elasticity, privacy by design, cost, limitations
7. Conclusion and future work

Link each design decision to concepts from the course lectures and readings
(Erl, Marinescu, Poulton) where appropriate.

---

## 18. Git conventions

- Conventional commits: `feat:`, `fix:`, `test:`, `docs:`, `refactor:`,
  `chore:`, `ci:`, `exp:` (experiment runs).
- Small, focused commits; one logical change each.
- `main` is always deployable. Work in short-lived branches.
- Model artifacts (< 10 MB) are committed together with their metadata JSON.
- Bukva videos are never committed. Derived landmark files are committed
  only if the license allows redistribution; otherwise they are regenerated
  with `make extract`.

---

## 19. Milestones

Update checkboxes as work progresses.

- [x] **M0 — Setup:** Bukva license checked, static letter subset in
      `docs/alphabet.md`, repo skeleton,
      Makefile, docker-compose, FastAPI `/health`, CI running lint + tests
- [ ] **M1 — Data:** Bukva downloaded, `inspect_dataset.py`,
      `extract_landmarks.py` + extraction report, `collect.py`,
      `visualize.py`, small own webcam set
      (done: download, inspection, extraction; open: collect.py, visualize.py,
      own webcam set)
- [x] **M2 — Model:** `features.py` with unit tests, `train.py`,
      `evaluate.py` (signer-independent + confusion matrix), templates,
      model-v2 (v1, with a no_sign class, superseded)
- [x] **M3 — Backend:** DB + migrations, auth, letters, WebSocket evaluation,
      attempts/progress, integration tests
- [ ] **M4 — Frontend:** camera, landmarker, overlay with finger highlighting,
      Learn mode end-to-end, browser-landmark validation of the model
      (done: all but browser-landmark validation, which needs webcam data)
- [ ] **M5 — Deploy:** Azure + HTTPS + Nginx WS, CD pipeline, monitoring
      (done: live at https://bukva-learning.duckdns.org on Azure B2ats v2 with
      Let's Encrypt and nginx WebSocket proxying; open: CD pipeline, monitoring)
- [ ] **M6 — Experiments:** bandwidth, latency, load test, scaling, models
      (done: bandwidth; latency and load test, local and Azure; models via
      ml/evaluate.py; open: scaling, own-webcam accuracy)
- [ ] **M7 — Delivery:** README with screenshots/GIF, report, demo video, slides

---

## 20. Things Claude must not do

- Duplicate feature-extraction logic anywhere outside `features.py`.
- Add an endpoint or code path that uploads images or video to the server.
- Invent experimental results, accuracy figures or participant data.
- Change the WebSocket protocol, DB schema or `FEATURE_VERSION` without asking.
- Commit secrets, `.env`, keys, certificates or non-anonymized data.
- Commit Bukva videos or frames, or redistribute derived data the license forbids.
- Put business logic in routers/handlers or framework imports in `domain/`.
- Expand scope into Tier 2/3 while Tier 1 items are still incomplete.
