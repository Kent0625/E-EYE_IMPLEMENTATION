# Interface Demo Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a local Flask-style presentation interface for the E-Eye screening workflow.

**Architecture:** Add an `interface/` folder with a Flask app factory, two templates, static CSS, an uploads placeholder folder, and a README. The app serves a home page, a simulated processing state, and a result page with clearly labeled placeholder outputs.

**Tech Stack:** Python, Flask, HTML templates, CSS, pytest.

---

### Task 1: Add Failing Interface Tests

**Files:**
- Create: `tests/test_interface_demo.py`

**Step 1: Write file existence test**

Assert that `interface/app.py`, `interface/templates/index.html`, `interface/templates/result.html`, `interface/static/css/style.css`, `interface/static/uploads/.gitkeep`, and `interface/README.md` exist.

**Step 2: Write route behavior test**

Import `interface/app.py` by path, call `create_app({"TESTING": True})`, and verify:

- `/` returns 200
- `/start-demo` returns 200
- `/result` returns 200

**Step 3: Write content safety test**

Verify that rendered pages include:

- `Presentation Demo Only - Not Clinical Output`
- `This result is for screening only`
- `Para sa screening lamang`
- `placeholder`
- `Referral recommendation`

**Step 4: Run failing test**

Run:

```powershell
python -m pytest tests/test_interface_demo.py -q
```

Expected: tests fail because the interface files do not exist yet.

### Task 2: Implement Flask App And Templates

**Files:**
- Create: `interface/app.py`
- Create: `interface/templates/index.html`
- Create: `interface/templates/result.html`
- Create: `interface/static/css/style.css`
- Create: `interface/static/uploads/.gitkeep`
- Create: `interface/README.md`
- Modify: `requirements.txt`
- Modify: `pyproject.toml`

**Step 1: Implement `create_app()`**

Define a Flask app with routes:

- `/` for the home screen
- `/start-demo` for processing status
- `/result` for placeholder result output

**Step 2: Implement templates**

Create an operator-first home page and result page with the required safety label, fields, bilingual note, and placeholder result values.

**Step 3: Implement responsive CSS**

Use a calm clinical/operator layout, dense but readable panels, stable dimensions, and no horizontal overflow on small screens.

**Step 4: Add README**

Document purpose, run command, workflow, safety note, and placeholder behavior.

**Step 5: Add Flask dependency**

Add `Flask>=3.0,<4.0` to `requirements.txt` and `pyproject.toml`.

### Task 3: Verify Interface

**Files:**
- Test: `tests/test_interface_demo.py`

**Step 1: Run focused tests**

Run:

```powershell
python -m pytest tests/test_interface_demo.py -q
```

Expected: all interface tests pass.

**Step 2: Run full tests**

Run:

```powershell
python -m pytest -q
```

Expected: all tests pass.

**Step 3: Run local Flask app**

Run:

```powershell
python interface/app.py
```

Open `http://localhost:5000`.

**Step 4: Browser verify**

Use the in-app browser to verify:

- home page renders
- start demo capture reaches processing screen
- processing redirects to result
- result page contains all required fields
- layout is usable at desktop and narrow widths
