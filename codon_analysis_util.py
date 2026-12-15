import numpy as np
import logging
from typing import List, Dict, Any, Union, Tuple
from dataclasses import dataclass    #keep this. feels faster.

from config import Config
from codon_analysis_enum import CodonAnalysisStatus
from aln_class import AlignmentResult
from cigar_util import parse_cigar_noindel

# Set up logging
logger = logging.getLogger(__name__)

# Generate all possible 3-nt codons
nucleotides = ['A', 'T', 'C', 'G']
CODONS = [n1 + n2 + n3 for n1 in nucleotides for n2 in nucleotides for n3 in nucleotides]

# Standard DNA codon table 
CODON_TO_AA = {
    # Alanine (A)
    'GCT': 'A', 'GCC': 'A', 'GCA': 'A', 'GCG': 'A',    
    # Arginine (R)
    'CGT': 'R', 'CGC': 'R', 'CGA': 'R', 'CGG': 'R', 'AGA': 'R', 'AGG': 'R',    
    # Asparagine (N)
    'AAT': 'N', 'AAC': 'N',    
    # Aspartic acid (D)
    'GAT': 'D', 'GAC': 'D',    
    # Cysteine (C)
    'TGT': 'C', 'TGC': 'C',    
    # Glutamic acid (E)
    'GAA': 'E', 'GAG': 'E',    
    # Glutamine (Q)
    'CAA': 'Q', 'CAG': 'Q',    
    # Glycine (G)
    'GGT': 'G', 'GGC': 'G', 'GGA': 'G', 'GGG': 'G',    
    # Histidine (H)
    'CAT': 'H', 'CAC': 'H',    
    # Isoleucine (I)
    'ATT': 'I', 'ATC': 'I', 'ATA': 'I',    
    # Leucine (L)
    'TTA': 'L', 'TTG': 'L', 'CTT': 'L', 'CTC': 'L', 'CTA': 'L', 'CTG': 'L',    
    # Lysine (K)
    'AAA': 'K', 'AAG': 'K',    
    # Methionine (M) - also the start codon
    'ATG': 'M',    
    # Phenylalanine (F)
    'TTT': 'F', 'TTC': 'F',    
    # Proline (P)
    'CCT': 'P', 'CCC': 'P', 'CCA': 'P', 'CCG': 'P',    
    # Serine (S)
    'TCT': 'S', 'TCC': 'S', 'TCA': 'S', 'TCG': 'S', 'AGT': 'S', 'AGC': 'S',    
    # Threonine (T)
    'ACT': 'T', 'ACC': 'T', 'ACA': 'T', 'ACG': 'T',    
    # Tryptophan (W)
    'TGG': 'W',    
    # Tyrosine (Y)
    'TAT': 'Y', 'TAC': 'Y',    
    # Valine (V)
    'GTT': 'V', 'GTC': 'V', 'GTA': 'V', 'GTG': 'V',    
    # Stop codons (*)
    'TAA': '*', 'TAG': '*', 'TGA': '*'
}

# 3-letter amino acid codon table (same genetic code, 3-letter names)
CODON_TO_AA_3LETTER = {
    'GCT': 'Ala', 'GCC': 'Ala', 'GCA': 'Ala', 'GCG': 'Ala',
    'CGT': 'Arg', 'CGC': 'Arg', 'CGA': 'Arg', 'CGG': 'Arg', 'AGA': 'Arg', 'AGG': 'Arg',
    'AAT': 'Asn', 'AAC': 'Asn',
    'GAT': 'Asp', 'GAC': 'Asp',
    'TGT': 'Cys', 'TGC': 'Cys',
    'GAA': 'Glu', 'GAG': 'Glu',
    'CAA': 'Gln', 'CAG': 'Gln',
    'GGT': 'Gly', 'GGC': 'Gly', 'GGA': 'Gly', 'GGG': 'Gly',
    'CAT': 'His', 'CAC': 'His',
    'ATT': 'Ile', 'ATC': 'Ile', 'ATA': 'Ile',
    'TTA': 'Leu', 'TTG': 'Leu', 'CTT': 'Leu', 'CTC': 'Leu', 'CTA': 'Leu', 'CTG': 'Leu',
    'AAA': 'Lys', 'AAG': 'Lys',
    'ATG': 'Met',
    'TTT': 'Phe', 'TTC': 'Phe',
    'CCT': 'Pro', 'CCC': 'Pro', 'CCA': 'Pro', 'CCG': 'Pro',
    'TCT': 'Ser', 'TCC': 'Ser', 'TCA': 'Ser', 'TCG': 'Ser', 'AGT': 'Ser', 'AGC': 'Ser',
    'ACT': 'Thr', 'ACC': 'Thr', 'ACA': 'Thr', 'ACG': 'Thr',
    'TGG': 'Trp',
    'TAT': 'Tyr', 'TAC': 'Tyr',
    'GTT': 'Val', 'GTC': 'Val', 'GTA': 'Val', 'GTG': 'Val',
    'TAA': 'Stop', 'TAG': 'Stop', 'TGA': 'Stop',
}

# 3-letter to 1-letter amino acid mapping
AA_3TO1 = {
    'Ala': 'A', 'Arg': 'R', 'Asn': 'N', 'Asp': 'D', 'Cys': 'C',
    'Glu': 'E', 'Gln': 'Q', 'Gly': 'G', 'His': 'H', 'Ile': 'I',
    'Leu': 'L', 'Lys': 'K', 'Met': 'M', 'Phe': 'F', 'Pro': 'P',
    'Ser': 'S', 'Thr': 'T', 'Trp': 'W', 'Tyr': 'Y', 'Val': 'V',
    'Stop': '*',
}



def summarize_mutation_counts(
    mutation_array: np.ndarray,
    codon_to_aa_map: Dict[str, str] = CODON_TO_AA
) -> Dict[str, Any]:
    """
    Summarize the codon mutation data using Python lists and dictionaries.

    Args:
        mutation_array: Structured numpy array containing mutation counts.
        codon_to_aa_map: Mapping from codons to amino acids (defaults to standard genetic code).

    Returns:
        Dictionary with various mutation statistics and summaries stored in lists and dictionaries.
        'codon_freq_list': A list of dictionaries, each representing a codon position.
        'aa_mutation_data': A dictionary mapping codon position index to amino acid mutation summaries (if codon_to_aa_map provided).
    """
    codon_freq_list = []
    aa_mutation_data = {}
    codon_columns = [name for name in mutation_array.dtype.names if name in CODONS]

    for idx, record in enumerate(mutation_array):
        codon_data = {}
        total_counts = record["wt_count"] + record["mut_total_count"]
        mutation_rate = (record["mut_total_count"] / total_counts) if total_counts > 0 else 0.0

        codon_data["codon_location"] = int(record["codon_location"]) # Ensure standard int
        codon_data["ori_seq"] = record["ori_seq"]
        codon_data["total_counts"] = int(total_counts)
        codon_data["wt_count"] = int(record["wt_count"])
        codon_data["mut_count"] = int(record["mut_total_count"])
        codon_data["mutation_rate"] = mutation_rate
        codon_data["trunc_codon_front"] = int(record["trunc_codon_front"])
        codon_data["trunc_codon_end"] = int(record["trunc_codon_end"])


        # Calculate frequencies for each codon
        for codon in codon_columns:
            count = int(record[codon])
            freq = (count / total_counts) if total_counts > 0 else 0.0
            codon_data[f"{codon}_count"] = count # Store count as well
            codon_data[f"{codon}_freq"] = freq

        # Add amino acid information if mapping is provided
        if codon_to_aa_map:
            orig_codon = record["ori_seq"]
            original_aa = codon_to_aa_map.get(orig_codon)
            codon_data["original_aa"] = original_aa

            if original_aa is not None: # Check if original codon maps to an AA
                # Calculate amino acid-level mutation frequencies
                aa_counts = {}
                for codon in codon_columns:
                    codon_freq = codon_data.get(f"{codon}_freq", 0.0)
                    if codon_freq > 0:
                        mutated_aa = codon_to_aa_map.get(codon)
                        if mutated_aa is not None: # Check if mutated codon maps to an AA
                            aa_counts[mutated_aa] = aa_counts.get(mutated_aa, 0.0) + codon_freq

                # Use the original index (idx) as the key for aa_mutation_data
                aa_mutation_data[idx] = {
                    "codon_location": int(record["codon_location"]),
                    "original_aa": original_aa,
                    "aa_mutation_freqs": aa_counts # Store frequencies
                }

        codon_freq_list.append(codon_data)

    # Prepare return data
    summary = {
        "codon_freq_list": codon_freq_list,
    }

    if codon_to_aa_map:
        summary["aa_mutation_data"] = aa_mutation_data

    return summary