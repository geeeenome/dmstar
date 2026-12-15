"""
Create Enrich2 input files from raw codon-count CSVs.

Extracted from d_Enrich2/to_enrich2-count_to_barcode_with_count.py and made
independent of DimSum output: this script imports the conversion logic from
downstream_create_dimsum_input.py to produce the intermediate DimSum-format data
internally, then converts that to Enrich2 barcode/count files.

Outputs (written to --output_dir):
  - barcode_variant_map.tsv
  - {condition}_counts.tsv   (one per column / library)
"""
import argparse
import csv
import os
import sys
from typing import List

from downstream_create_dimsum_input import convert_count_tables


def int_to_dna_barcode(n, length=20):
    """
    Converts an integer to a DNA barcode of a minimum length.
    This is a base-4 conversion where 0=A, 1=T, 2=C, 3=G.
    """
    if n == 0:
        return 'A' * length

    bases = ['A', 'T', 'C', 'G']
    barcode = ''
    while n > 0:
        barcode = bases[n % 4] + barcode
        n //= 4

    # Pad with 'A's to the desired length
    return barcode.zfill(length).replace('0', 'A')


def convert_to_enrich2_format(input_file, output_dir):
    """
    Converts a variant count file to Enrich2 compatible files.

    Args:
        input_file (str): Path to the input tab-separated file.
        output_dir (str): Path to the directory to save output files.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    barcode_variant_map = {}
    # {barcode: {condition1: count1, condition2: count2}}
    counts_data = {}
    conditions = []

    with open(input_file, 'r', newline='') as infile:
        reader = csv.reader(infile, delimiter='\t')
        header = next(reader)

        # First column is sequence, the rest are conditions
        conditions = header[1:]

        for i, row in enumerate(reader):
            sequence = row[0]
            counts = row[1:]

            # Generate a sequential DNA barcode
            barcode = int_to_dna_barcode(i)

            # Map barcode to sequence
            barcode_variant_map[barcode] = sequence

            # Store counts for this barcode
            counts_data[barcode] = {cond: cnt for cond, cnt in zip(conditions, counts)}

    # --- Write Barcode-Variant Map File ---
    barcode_map_filename = os.path.join(output_dir, "barcode_variant_map.tsv")
    with open(barcode_map_filename, 'w', newline='') as outfile:
        writer = csv.writer(outfile, delimiter='\t')
        for barcode, sequence in barcode_variant_map.items():
            writer.writerow([barcode, sequence])
    print(f"Generated barcode-variant map: {barcode_map_filename}")

    # --- Write Counts Files (one for each condition) ---
    for condition in conditions:
        count_filename = os.path.join(output_dir, f"{condition}_counts.tsv")
        with open(count_filename, 'w', newline='') as outfile:
            writer = csv.writer(outfile, delimiter='\t')
            # Write Enrich2 specific header
            writer.writerow(['', 'count'])

            for barcode, count_values in counts_data.items():
                writer.writerow([barcode, count_values[condition]])
        print(f"Generated counts file: {count_filename}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Create Enrich2 input files from raw codon-count CSVs. "
                    "Internally converts to DimSum format first (via downstream_create_dimsum_input), "
                    "then generates barcode-variant map and per-condition count files.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument('--count_files', nargs='+',
                        help="Paths to the library codon counts CSV files.")
    parser.add_argument('--column_names', nargs='+',
                        help="Column names for the counts from each file.")
    parser.add_argument('--output_dir', required=True,
                        help="Directory to save the output Enrich2 files.")
    parser.add_argument('--start', type=int,
                        help="Optional start nucleotide position.")
    parser.add_argument('--end', type=int,
                        help="Optional end nucleotide position.")
    parser.add_argument('--include_wt', action='store_true',
                        help="Include the wild-type sequence row (default: False).")

    if len(sys.argv) == 1:
        parser.print_help(sys.stderr)
        sys.exit(1)

    args = parser.parse_args()

    if not args.count_files or not args.column_names:
        parser.error("Both --count_files and --column_names are required.")
    if len(args.count_files) != len(args.column_names):
        parser.error("The number of --count_files must match the number of --column_names.")

    # Step 1: Create DimSum-format intermediate data from raw count tables
    dimsum_df = convert_count_tables(
        args.count_files, args.column_names,
        start=args.start, end=args.end, include_wt=args.include_wt,
    )

    # Step 2: Write intermediate TSV and convert to Enrich2 format
    os.makedirs(args.output_dir, exist_ok=True)
    intermediate_path = os.path.join(args.output_dir, "dimsum_format_intermediate.tsv")
    dimsum_df.to_csv(intermediate_path, sep='\t', index=False)
    print(f"Intermediate DimSum-format file: {intermediate_path}")

    convert_to_enrich2_format(intermediate_path, args.output_dir)

    print(f"\nConversion complete. Output files are located in: {args.output_dir}")
