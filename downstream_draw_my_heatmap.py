import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import argparse
import re

# --- Amino Acid Ordering Selections ---
# Default: Ordered by biochemical property
AA_ORDER_BY_PROPERTY = ['*', 'A', 'V', 'L', 'I', 'M', 'F', 'Y', 'W', 'R', 'K', 'H', 'D', 'E', 'S', 'T', 'N', 'Q', 'G', 'C', 'P']
# Alphabetical ordering
AA_ORDER_BY_ALPHABET = ['*', 'A', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'V', 'W', 'Y'] 

# Dictionary to convert three-letter amino acid codes to one-letter codes
AA_3_TO_1 = {
    'Ala': 'A', 'Arg': 'R', 'Asn': 'N', 'Asp': 'D', 'Cys': 'C', 'Gln': 'Q', 
    'Glu': 'E', 'Gly': 'G', 'His': 'H', 'Ile': 'I', 'Leu': 'L', 'Lys': 'K', 
    'Met': 'M', 'Phe': 'F', 'Pro': 'P', 'Ser': 'S', 'Thr': 'T', 'Trp': 'W', 
    'Tyr': 'Y', 'Val': 'V', 'Ter': '*' # Added Ter for stop codon
}

def parse_hgvs(hgvs_pro, wt_sequence):
    """Parses an HGVS protein notation string, now handling stop codons."""
    match = re.match(r'p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2}|Ter|\*)', hgvs_pro)
    if not match:
        return None, None, None

    wt_aa_3, pos_str, mut_aa_3 = match.groups()
    pos = int(pos_str)
    
    if pos > len(wt_sequence):
        return None, None, None
        
    wt_aa_1 = AA_3_TO_1.get(wt_aa_3)
    mut_aa_1 = AA_3_TO_1.get(mut_aa_3) if mut_aa_3 != '*' else '*'

    if wt_sequence[pos - 1] != '*' and wt_aa_1 != wt_sequence[pos - 1]:
        print(f"Warning: Mismatch at position {pos}. HGVS says {wt_aa_1}, but WT sequence has {wt_sequence[pos - 1]}.")

    return pos, mut_aa_1, wt_aa_1


# ── Data loading helpers ─────────────────────────────────────────────

def _load_dimsum_scores(data_path, no_se):
    """Load a DimSum CSV file and return a DataFrame with 'hgvs_pro', 'score', optionally 'se'."""
    df = pd.read_csv(data_path)
    required_cols = ['hgvs_pro', 'score']
    if not no_se:
        required_cols.append('se')
    if not all(col in df.columns for col in required_cols):
        raise ValueError(f"The CSV must contain the columns: {', '.join(required_cols)}")
    return df


def _load_rosace_scores(data_path, no_se):
    """Load a Rosace scores_model*_variant.csv and return a DataFrame with 'hgvs_pro', 'score', optionally 'se'."""
    df = pd.read_csv(data_path)
    # Rosace output has columns: variants (p.(A1S)), mean, sd, position, wildtype, mutation, type
    if 'variants' not in df.columns or 'mean' not in df.columns:
        raise ValueError("Rosace CSV must contain 'variants' and 'mean' columns.")
    # Convert single-letter p.(A1S) to three-letter p.Ala1Ser for parse_hgvs compatibility
    _AA1_TO_3 = {v: k for k, v in AA_3_TO_1.items()}
    _AA1_TO_3['*'] = 'Ter'
    def _convert_variant(v):
        m = re.match(r'p\.\(([A-Z*])(\d+)([A-Z*])\)', v)
        if not m:
            return v
        wt, pos, mut = m.groups()
        wt3 = _AA1_TO_3.get(wt, wt)
        mut3 = _AA1_TO_3.get(mut, mut)
        return f"p.{wt3}{pos}{mut3}"
    df['hgvs_pro'] = df['variants'].apply(_convert_variant)
    df['score'] = df['mean']
    if not no_se and 'sd' in df.columns:
        df['se'] = df['sd']
    # Filter out special rows
    df = df[~df['variants'].isin(['_wt', '_sy'])]
    return df


def _load_enrich2_scores(data_path, no_se):
    """Load an Enrich2 TSV file and return a DataFrame with 'hgvs_pro', 'score', optionally 'se'."""
    # Detect header row
    header_row = 0
    with open(data_path, 'r') as f:
        for i in range(10):
            line = f.readline()
            if not line:
                break
            parts = line.strip().split('\t')
            if 'score' in parts and ('value' in parts or 'SE' in parts):
                header_row = i
                break

    df = pd.read_csv(data_path, sep='\t', header=header_row)

    # Rename first column to 'hgvs_pro' for compatibility
    df = df.rename(columns={df.columns[0]: 'hgvs_pro'})

    if not no_se:
        if 'SE' not in df.columns:
            raise ValueError("--no-se not specified, but 'SE' column not found.")
        df = df.rename(columns={'SE': 'se'})

    required_cols = ['hgvs_pro', 'score']
    if not no_se:
        required_cols.append('se')
    if not all(col in df.columns for col in required_cols):
        raise ValueError(f"The TSV must contain the columns: {', '.join(required_cols)}")

    # Filter out special Enrich2 rows
    df = df[~df['hgvs_pro'].isin(['_sy', '_wt'])]
    return df


# ── Unified heatmap function ────────────────────────────────────────

def create_heatmap(data_path, wt_sequence, output_path, no_se, wt_score,
                   null_score, brackets, y_axis_order, input_format='dimsum'):
    """
    Generates and saves a heatmap from a fitness score file.

    Parameters
    ----------
    data_path : str
        Path to the input file (CSV for DimSum, TSV for Enrich2).
    input_format : str
        'dimsum' (default), 'enrich2', or 'rosace'.  Controls file loading
        and minor styling differences (bracket offsets, tick positions, title padding).
    """
    if y_axis_order == 'property':
        y_axis_labels = AA_ORDER_BY_PROPERTY
    else: # alphabet
        y_axis_labels = AA_ORDER_BY_ALPHABET

    if '*' in wt_sequence:
        print("Warning: Stop codon '*' found in wild-type sequence. It will be removed for length calculation.")
        wt_sequence = wt_sequence.replace('*', '')

    try:
        if input_format == 'enrich2':
            df = _load_enrich2_scores(data_path, no_se)
        elif input_format == 'rosace':
            df = _load_rosace_scores(data_path, no_se)
        else:
            df = _load_dimsum_scores(data_path, no_se)
    except FileNotFoundError:
        print(f"Error: The file '{data_path}' was not found.")
        return
    except ValueError as e:
        print(f"Error: {e}")
        return

    protein_length = len(wt_sequence)
    heatmap_data = pd.DataFrame(index=y_axis_labels, columns=range(1, protein_length + 1))
    if not no_se:
        se_data = pd.DataFrame(index=y_axis_labels, columns=range(1, protein_length + 1))

    for _, row in df.iterrows():
        pos, mut_aa, _ = parse_hgvs(row['hgvs_pro'], wt_sequence)
        if pos and mut_aa in heatmap_data.index:
            heatmap_data.loc[mut_aa, pos] = row['score']
            if not no_se and 'se' in df.columns:
                se_data.loc[mut_aa, pos] = row['se']

    numeric_heatmap_data = heatmap_data.apply(pd.to_numeric, errors='coerce')
    if not no_se:
        numeric_se_data = se_data.apply(pd.to_numeric, errors='coerce')

    fig, ax = plt.subplots(figsize=(max(15, protein_length / 4), 10))
    cmap = sns.diverging_palette(240, 10, as_cmap=True)
    cmap.set_bad(color='#d3d3d3')

    # pad: move colorbar closer to heatmap; label: add label to colorbar.
    sns.heatmap(numeric_heatmap_data, cmap=cmap, ax=ax, center=0,
                linewidths=.5, linecolor='lightgray', cbar_kws={'label': 'Fitness Score', 'pad': 0.01})

    # Add green dots for wild-type residues
    for i, wt_aa in enumerate(wt_sequence):
        if wt_aa in y_axis_labels:
            y = y_axis_labels.index(wt_aa)
            ax.plot(i + 0.5, y + 0.5, 'o', color='green', markersize=4)

    # Add diagonal lines for standard error
    if not no_se:
        # Use score range as denominator so SE lines scale proportionally
        min_val, max_val = numeric_heatmap_data.min().min(), numeric_heatmap_data.max().max()
        if pd.notna(min_val) and pd.notna(max_val):
            score_range = max_val - min_val
        else:
            score_range = 1.0
        if score_range == 0:
            score_range = 1.0

        for y_idx, aa in enumerate(y_axis_labels):
            for x_idx, pos in enumerate(range(1, protein_length + 1)):
                se_val = numeric_se_data.loc[aa, pos]
                if pd.notna(se_val):
                    line_len_prop = min(se_val / score_range, 1.0) / 2.0
                    x_center, y_center = x_idx + 0.5, y_idx + 0.5
                    
                    if line_len_prop > 0.45:
                        ax.add_line(Line2D([x_center - 0.5, x_center + 0.5], [y_center - 0.5, y_center + 0.5], color='gray', lw=0.8))
                        ax.add_line(Line2D([x_center - 0.5, x_center + 0.5], [y_center + 0.5, y_center - 0.5], color='gray', lw=0.8))
                    else:
                        x_start, x_end = x_center - line_len_prop, x_center + line_len_prop
                        y_start, y_end = y_center + line_len_prop, y_center - line_len_prop
                        ax.add_line(Line2D([x_start, x_end], [y_start, y_end], color='gray', lw=0.8))

    # Format-specific styling
    if input_format == 'enrich2':
        bracket_start_offset = -0.5
        title_pad = 40
        xtick_start = 4.5
        xlabel_start = 5
    else:  # dimsum, rosace
        bracket_start_offset = 0.5
        title_pad = 20
        xtick_start = 0.5
        xlabel_start = 1

    # Add horizontal brackets for domains
    if brackets:
        bracket_pairs = list(zip(brackets[::2], brackets[1::2]))
        y_min, y_max = ax.get_ylim()
        y_bracket = y_max + 0.2 - 0.7

        for start, end in bracket_pairs:
            ax.plot([start + bracket_start_offset, end + 0.5], [y_bracket, y_bracket], color='black', linewidth=2, clip_on=False)
            ax.plot([start + bracket_start_offset, start + bracket_start_offset], [y_bracket, y_bracket + 0.5], color='black', linewidth=2, clip_on=False)
            ax.plot([end + 0.5, end + 0.5], [y_bracket, y_bracket + 0.5], color='black', linewidth=2, clip_on=False)

    ax.set_title('Fitness Score Heatmap', fontsize=16, pad=title_pad) 
    ax.set_xlabel('Position', fontsize=14)
    ax.set_ylabel('Amino Acid Substitution', fontsize=14)
    
    if protein_length > 50:
        tick_spacing = 10
        ax.set_xticks(np.arange(xtick_start, protein_length + 0.5, tick_spacing))
        ax.set_xticklabels(np.arange(xlabel_start, protein_length + 1, tick_spacing))
    
    plt.xticks(rotation=0, fontsize=18)
    plt.yticks(rotation=0, fontsize=18)
    
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"Heatmap saved to '{output_path}'")

def main():
    parser = argparse.ArgumentParser(
        description='Generate a fitness-score heatmap from DimSum, Enrich2, or Rosace output.')
    parser.add_argument('data_path', help='Path to the input score file (CSV or TSV).')
    parser.add_argument('wt_sequence', help='Wild-type amino acid sequence (one-letter code).')
    parser.add_argument('-o', '--output', default='heatmap.png', help='Path to save the output heatmap image.')
    parser.add_argument('--format', dest='input_format', choices=['dimsum', 'enrich2', 'rosace'],
                        default='dimsum', help='Input file format (default: dimsum).')
    parser.add_argument('--no-se', action='store_true', help='Flag to indicate no SE/sd column.')
    parser.add_argument('--wt-score', type=float, help='The score representing wild-type function. Apply to scaling of SE lines.')
    parser.add_argument('--null-score', type=float, help='The score representing null function. Apply to scaling of SE lines.')
    parser.add_argument('--brackets', type=int, nargs='+', help='Even number of integers for start-end coordinates of brackets (e.g., 10 50 70 90).')
    parser.add_argument('--y-axis-order', type=str, choices=['property', 'alphabet'], default='property', help='Order of amino acids on the y-axis.')

    args = parser.parse_args()

    if args.brackets and len(args.brackets) % 2 != 0:
        parser.error("--brackets requires an even number of integers for start-end pairs.")

    create_heatmap(args.data_path, args.wt_sequence, args.output, args.no_se,
                   args.wt_score, args.null_score, args.brackets, args.y_axis_order,
                   input_format=args.input_format)

if __name__ == '__main__':
    main()
r"""
Usage examples (replace the input file and WT amino acid sequence):

python downstream_draw_my_heatmap.py scores.csv "WT_AMINO_ACID_SEQUENCE" \
    --format dimsum -o heatmap.png --brackets 10 30 50 70

Without standard-error lines:
python downstream_draw_my_heatmap.py scores.csv "WT_AMINO_ACID_SEQUENCE" --no-se

With explicit WT and null scores for standard-error scaling:
python downstream_draw_my_heatmap.py scores.csv "WT_AMINO_ACID_SEQUENCE" \
    --wt-score 0.0 --null-score -2.5 -o heatmap_with_se.png

If score arguments are omitted, scaling uses the minimum and maximum input scores.
"""