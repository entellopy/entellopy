# Healthcare Project Builder | Clínica Horizonte

**An interactive educational prototype for structuring healthcare data-management projects.**

Developed by **Maria Elena Mejia | Entellopy**  
Application language: Spanish  
Project status: **Initial prototype (v0.1)**

## Overview

Healthcare Project Builder is a browser-based planning tool designed for healthcare professionals and managers who need to structure an improvement project involving health data, information systems, interoperability, privacy, quality, risk management, and implementation planning.

The prototype uses a fictional healthcare organization, **Clínica Horizonte**, as its demonstration case. Its purpose is educational: to help users move from a project idea to a structured plan that can be reviewed and discussed by a multidisciplinary team.

## What it includes

The application is organized into five sections:

1. **Project summary** — project definition, scope, objectives, expected outcomes, and an editable project charter.
2. **Data and systems** — inventory of data sources, variables, sensitivity, identifiability, and data-quality observations.
3. **Data flow and interoperability** — an editable flow diagram and an interoperability review.
4. **Privacy, quality, and risks** — risk register, risk scoring, RACI responsibilities, and protection controls.
5. **Project management and tracking** — activities, milestones, KPIs, and a dynamic Gantt chart.

Additional functions include local browser saving, JSON import/export, selected CSV exports, and print/PDF output.

## How it works

- Built with **HTML, CSS, and vanilla JavaScript**.
- No framework, package installation, external library, API key, or backend is required.
- The initial project structure is generated using predefined local rules and templates.
- Project information is stored in the user's browser using `localStorage`.
- JSON and CSV exports are generated in the browser.

**Important distinction:** this prototype does not currently connect to a generative AI model or call an AI API at runtime. It is an AI-assisted prototyping project, while the application's current planning suggestions are rule-based.

## Run locally

1. Download or clone this repository.
2. Open `index.html` in a modern web browser.
3. Explore the preloaded fictional Clínica Horizonte case or create your own educational example.

No build step is required.

## Publish with GitHub Pages

1. Open the repository's **Settings**.
2. Select **Pages** from the sidebar.
3. Under **Build and deployment**, choose **Deploy from a branch**.
4. Select the `main` branch and the `/ (root)` folder.
5. Save. GitHub Pages will provide the published site URL after deployment.

Because the project is a static, self-contained HTML application, GitHub Pages is an appropriate hosting option.

## Data, privacy, and limitations

- The preloaded Clínica Horizonte scenario and its example records are fictional.
- Saved project data remains in the browser's local storage on the device/browser being used; it is not synchronized to a server by this application.
- Clearing browser data, using another browser/device, or changing the site's origin may make locally saved work unavailable. Export a JSON backup when needed.
- The application does not provide user accounts, access control, encryption, institutional security controls, or cloud backup.
- Do not enter identifiable patient information, real clinical records, credentials, or other sensitive information.
- Risk scores and suggested controls are planning aids only. They require review by qualified institutional teams.
- This is not a clinical decision-support system and must not be used to make patient-care decisions.
- The prototype does not replace legal, privacy, cybersecurity, clinical, technical, or institutional validation.

## Development status

**v0.1 — Initial prototype**

This repository preserves the initial HTML prototype for portfolio and educational demonstration. Future iterations may include usability testing, accessibility improvements, additional validation, and refined project templates.

## Author

**Maria Elena Mejia**  
Economist | Applied Analytics, AI & Strategic Intelligence  
**Entellopy**
