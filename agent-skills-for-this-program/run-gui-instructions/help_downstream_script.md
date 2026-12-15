# Downstream Script

Generate downstream analysis scripts (DimSum, Enrich2, Rosace AA) from completed pipeline runs.

## How to Use

1. Go to the **Downstream Script** tab.
2. Add experiment pairs using the table: assign input and selected samples from completed runs.
   - **Sample names** must contain only letters, digits, and underscores (`A-Z`, `a-z`, `0-9`, `_`). A red error message appears next to the title if any name is invalid.
3. Fill in CDS start/end, WT DNA, WT AA, and bracket positions.
4. Set the project name (letters, numbers, and underscores only — required for Rosace/Enrich2 compatibility).
5. Check which tools to generate scripts for: ☑ Enrich2, ☑ DimSum, ☑ Rosace AA, ☑ HGVS CSV.
6. Click **Generate Analysis Script**.

## Output

- **Enrich2:** Experiment design JSON + bash run script.
- **DimSum:** Experiment design files + bash run script.
- **Rosace AA:** Standalone R script with full rosaceAA workflow.
- **HGVS CSV:** Flattened amino-acid-level mutation counts in HGVS-compatible format (e.g. A1S, A1T, ...). Only positions within the CDS region (as defined by CDS Start/End) are exported; amino acid numbering starts at 1 relative to the CDS. All samples from experiment pairs are columns. Choose 1-letter (stop = X) or 3-letter (stop = Ter) AA codes.

## Tips

- Use **Fill from Config YAML** to auto-populate CDS and sequence fields.
- Save experiment lists with **Save Exp List** for reuse.
- The project name appears in output filenames and R variable names — avoid spaces or special characters.
- CDS Start/End number fields do not respond to mouse scroll (prevents accidental changes while scrolling the page).
