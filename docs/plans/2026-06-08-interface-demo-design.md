# Interface Demo Design

## Goal

Build a local Flask-style interface mock that demonstrates the final E-Eye operator workflow: capture, process, estimate, and display screening output locally.

## Approved Direction

Create the module under:

```text
interface/
|-- app.py
|-- templates/
|   |-- index.html
|   `-- result.html
|-- static/
|   |-- css/
|   |   `-- style.css
|   `-- uploads/
`-- README.md
```

The interface is a presentation demo only. It must clearly show:

```text
Presentation Demo Only - Not Clinical Output
```

## Workflow

The operator flow is:

```text
Home page -> Start demo capture -> Processing screen/status -> Result page
```

Because this is a mock, the processing route uses placeholder capture status and redirects to a result page after a short delay. The result page displays placeholder model outputs and screening-level referral guidance.

## Result Content

The result screen includes:

- patient / eye ID
- sphere prediction
- cylinder magnitude
- spherical equivalent
- condition label
- referral recommendation
- pupil thumbnail placeholder
- capture status
- frame count
- working distance

The prediction values are clearly labeled as placeholders. The interface does not claim diagnosis, prescription, or validated clinical output.

## Operator Note

Include this bilingual note:

```text
This result is for screening only. Please refer to a licensed optometrist for confirmation.
Para sa screening lamang. Magpakonsulta sa lisensyadong optometrist para sa kumpirmasyon.
```

## Architecture

`app.py` exposes a small Flask application with a `create_app()` factory and three routes: `/`, `/start-demo`, and `/result`. Templates render the operator workflow and the static stylesheet handles the panel-ready responsive layout. The app does not import the ML pipeline yet; placeholder values are kept in a single demo result object so they can later be replaced by real prediction output.
