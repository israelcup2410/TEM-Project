# AI assistance log

Project: TEM Project — Magnetic Monopoles, Field Angular Momentum, and Conical Motion.
Tool: ChatGPT. This is a retrospective summary of assistance visible in the project conversation; no exact model version or unseen interaction is asserted.
Chat Link: https://chatgpt.com/share/6b1d242f-1224-83e9-9b4c-43b0ca5a646c

## 2026-12-11 — Theory and Simulation A

- User supplied handwritten derivations, a LaTeX draft and the final Simulation A notebook.
- AI assisted with explanation, mathematical notation, report wording and numerical-analysis text.
- Discussed why conservation of |J| alone does not establish vector conservation; added discussion of J·J0 and ||J-J0||.
- Distinguished constant mechanical |L| from changing direction of L.
- Interpreted the supplied tolerance results, separating numerical deviations from physical nonconservation.

## 2026-12-11 — Simulation B

- User supplied the cylindrical-coordinate derivation of field angular momentum and requested numerical checks of components, separation independence, singularities and convergence.
- Corrected the source-distance expression to rho²+(z-d)².
- Corrected the claim that the spherical radial unit vector averages to zero in azimuth: its vertical component survives.
- Retained epsilon_0 in the definition of field angular momentum and accounted for the cylindrical Jacobian.
- Generated the Simulation B Python script and Colab notebook using Gauss--Legendre panels and numerical azimuthal summation.
- Ran the Python code. The transverse components canceled at roundoff, and the largest-cutoff separation study agreed with Lz/kappa=-1 within about 0.03%.
- Clarified that azimuthal cancellation is built into symmetric sampling and that finite-cutoff bias cannot be removed by increasing quadrature resolution alone.

## Repository preparation

- AI organized notebooks, scripts, draft report, figure and table directories.
- Added a script to reproduce/export every figure and the numerical tables, plus README instructions.
- The supplied report draft was preserved; it still contains placeholders and pending corrections.

## Pending human review / Part 3

- Review the numerical methods and final report against the assignment requirements.
- Add the actual prompt, exact response, identified mistake and independently checked correction for “Trapping the LLM”. This experiment has not been documented here and must not be fabricated.
- Update this log for later AI-assisted changes. Final authorship, interpretation and submission decisions belong to the student.

- Reproduction check completed for both simulations. Removed optional Styler formatting to avoid a Jinja2 dependency; numerical logic unchanged.
