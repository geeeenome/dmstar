# Skill: Run dmstar GUI

Launch the GUI and import a task queue for processing DMS samples.

## When to Use
- User wants to use the graphical interface to manage pipeline tasks.
- User wants to import a CSV task queue into the GUI.

## Quick Instructions

1. Activate the virtual environment and launch the GUI:
   ```bash
   source .venv/bin/activate
   python task_manager_gui.py
   ```
2. Import a task CSV: click **[^] Import CSV** in the toolbar and select the file.
   - The CSV format is described in `agent-skills-for-this-program/run-batch-queue/SKILL.md`.
3. Adjust modes and settings as needed in the GUI.
4. Click **▶ Start Queue** to begin processing.
5. After completion, use the **Downstream Script** tab to generate downstream analysis scripts.

## Notes
- Queue state can be saved as **snapshots** (toolbar → Save Snapshot) and re-imported later.
- Snapshots are also importable via the Import CSV button (select `.csv.rslt` files).
- The **Help** tab in the GUI contains a Quick Start guide and per-feature help.
