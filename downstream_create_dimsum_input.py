"""
Converting count tables to DimSum format.

Extracted from DimSum_protocol/convert_my_count_table_for_dimsum.py for use
as a root-level downstream script.  All conversion functions are preserved and a
new ``convert_count_tables()`` API is exposed so that other scripts (e.g.
downstream_create_enrich2_input.py) can import the conversion logic without
depending on an intermediate output file.

Input file format (per-library codon count CSV):
    codon_location,ori_seq,wt_count,mut_total_count,AAA,AAT,...,GGG,trunc_codon_front,trunc_codon_end

Output file format (DimSum-compatible TSV):
    nt_seq	input1	output1A
    AATAAT...	1	0
"""
import pandas as pd
import argparse
import sys
from typing import List, Tuple


def _load_and_prepare_data(filepath: str) -> pd.DataFrame:
    """Loads a CSV and prepares it for processing."""
    df = pd.read_csv(filepath)
    # Ensure codon_location is integer and set as index
    df['codon_location'] = df['codon_location'].astype(int)
    df = df.sort_values('codon_location').set_index('codon_location')
    return df


def _get_wt_sequence(df: pd.DataFrame) -> Tuple[str, int, int]:
    """
    Reconstructs the wild-type nucleotide sequence from the 'ori_seq' column.
    Also returns the start and end positions of the coding sequence.
    """
    # Filter out non-standard codons (e.g., 'ECC')
    coding_df = df[df['ori_seq'].str.len() == 3]
    wt_sequence = "".join(coding_df['ori_seq'])

    start_pos = coding_df.index.min()
    end_pos = coding_df.index.max()

    return wt_sequence, start_pos, end_pos


def _get_codon_columns(df: pd.DataFrame) -> list:
    """Get a list of columns that are valid codons."""
    return [col for col in df.columns if len(col) == 3 and col.isalpha() and col.isupper()]
    # col.isupper() is specific to my program output as shown above.


def get_input_params(args: argparse.Namespace) -> Tuple[List[str], List[str]]:
    """Parses arguments to get a list of files and column names."""
    if args.config_file:
        if args.count_files or args.column_names:
            raise ValueError("Cannot use --config_file with --count_files or --column_names.")
        config_df = pd.read_csv(args.config_file)
        if not {'filepath', 'column_name'}.issubset(config_df.columns):
            raise ValueError("Config file must contain 'filepath' and 'column_name' columns.")
        files = config_df['filepath'].tolist()
        names = config_df['column_name'].tolist()
    elif args.count_files and args.column_names:
        if len(args.count_files) != len(args.column_names):
            raise ValueError("The number of --count_files must match the number of --column_names.")
        files = args.count_files
        names = args.column_names
    else:
        raise ValueError("You must provide either --config_file or both --count_files and --column_names.")

    return files, names


def convert_count_tables(count_files: List[str], column_names: List[str],
                         start: int = None, end: int = None,
                         include_wt: bool = False) -> pd.DataFrame:
    """Convert raw codon-count CSVs into a single DimSum-format DataFrame.

    Parameters
    ----------
    count_files : list[str]
        Paths to per-library codon count CSVs.
    column_names : list[str]
        Column names for each library in the output.
    start, end : int, optional
        Nucleotide positions to bound the included codons.
    include_wt : bool
        Whether to include the wild-type sequence row.

    Returns
    -------
    pd.DataFrame
        Columns: ``['nt_seq'] + column_names``.
    """
    # Load all dataframes
    dataframes = [_load_and_prepare_data(f) for f in count_files]
    df_ref = dataframes[0]

    # Validate that all input files are comparable
    for i, df_current in enumerate(dataframes[1:], 1):
        if not df_ref.columns.equals(df_current.columns):
            raise ValueError(f"File {count_files[i]} has different columns than {count_files[0]}.")
        if not df_ref.index.equals(df_current.index):
            raise ValueError(f"File {count_files[i]} has different 'codon_location' indices than {count_files[0]}.")
        if not df_ref['ori_seq'].equals(df_current['ori_seq']):
            raise ValueError(f"File {count_files[i]} has different 'ori_seq' content than {count_files[0]}.")

    # Validate that codon locations are contiguous for coding regions
    coding_df = df_ref[df_ref['ori_seq'].str.len() == 3]
    locations = coding_df.index
    if not all(locations[i+1] - locations[i] == 3 for i in range(len(locations)-1)):
        raise ValueError("Codon locations for coding regions are not contiguous with a step of 3.")

    # Reconstruct WT sequence and determine boundaries
    wt_nt_sequence, auto_start_pos, auto_end_pos = _get_wt_sequence(df_ref)

    start_pos = start if start is not None else auto_start_pos
    end_pos = end if end is not None else auto_end_pos + 2  # Include the full last codon

    print(f"Requested range: start={start_pos}, end={end_pos}")

    # Determine included positions: complete codons within start_pos to end_pos
    included_pos = [pos for pos in df_ref.index if pos >= start_pos and pos + 2 <= end_pos]
    if not included_pos:
        raise ValueError("No complete codons found within the specified start and end positions.")

    actual_start = min(included_pos)
    actual_end = max(included_pos) + 2
    print(f"Actual range: start={actual_start}, end={actual_end}")

    # Build the nucleotide sequence only from included positions
    sorted_included_pos = sorted(included_pos)
    full_sequence = "".join(df_ref.loc[sorted_included_pos, 'ori_seq'])

    # Get the list of valid codon columns
    codon_cols = _get_codon_columns(df_ref)

    # Prepare data for output
    output_data = []

    # Add wild-type sequence and its counts if requested
    if include_wt:
        wt_counts = [df.loc[included_pos, 'wt_count'].sum() for df in dataframes]

        wt_entry = {'nt_seq': full_sequence}
        wt_entry.update(zip(column_names, wt_counts))
        output_data.append(wt_entry)

    # Iterate through included positions
    for pos in included_pos:
        wt_codon = df_ref.loc[pos, 'ori_seq']

        # Iterate through all possible mutant codons
        for mut_codon in codon_cols:
            if mut_codon == wt_codon:
                continue

            # Get counts from all libraries for this specific mutation
            counts = [df.loc[pos, mut_codon] for df in dataframes]

            # If the variant exists in any library, reconstruct its sequence
            if any(c > 0 for c in counts):
                # Find the index in the full_sequence for this pos
                pos_index = sorted_included_pos.index(pos)
                start_idx = pos_index * 3
                mutated_sequence = full_sequence[:start_idx] + mut_codon + full_sequence[start_idx + 3:]

                mut_entry = {'nt_seq': mutated_sequence}
                mut_entry.update(zip(column_names, counts))
                output_data.append(mut_entry)

    # Create and return the output DataFrame
    output_df = pd.DataFrame(output_data)
    output_df = output_df[['nt_seq'] + column_names]
    return output_df


def main(args):
    # Get input files and column names
    count_files, column_names = get_input_params(args)

    output_df = convert_count_tables(count_files, column_names,
                                     args.start, args.end, args.include_wt)

    output_df.to_csv(args.output_file, sep='\t', index=False)
    print(f"Conversion complete. Output saved to {args.output_file}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Convert multiple codon count tables to a single DimSum format table.")
    parser.add_argument('--count_files', nargs='+', help="Paths to the library codon counts CSV files.")
    parser.add_argument('--column_names', nargs='+', help="Column names for the counts from each file.")
    parser.add_argument('--config_file', help="Path to a CSV config file with 'filepath' and 'column_name' columns.")
    parser.add_argument('--output_file', required=True, help="Path for the output TSV file.")
    parser.add_argument('--start', type=int, help="Optional start nucleotide position to include in the sequence.")
    parser.add_argument('--end', type=int, help="Optional end nucleotide position to include in the sequence.")
    parser.add_argument('--include_wt', action='store_true', help="Include the wild-type sequence row in the output (default: False).")

    # Check if any arguments were passed. If not, print help and exit.
    if len(sys.argv) == 1:
        parser.print_help(sys.stderr)
        sys.exit(1)

    args = parser.parse_args()
    main(args)
