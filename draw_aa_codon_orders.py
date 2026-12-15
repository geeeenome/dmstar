
#
#Order can be None, "aa_alphabet", "aa_property", 
#if None, then AA is "aa_alphabet", codon is codon alphabet (AAA,...)

AA_ORDER_BY_PROPERTY = ['*', 'A', 'V', 'L', 'I', 'M', 'F', 'Y', 'W', 'R', 'K', 'H', 'D', 'E', 'S', 'T', 'N', 'Q', 'G', 'C', 'P']
AA_ORDER_BY_ALPHABET = ['*', 'A', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'V', 'W', 'Y'] 

CODON_ORDER_BY_AA_PROPERTY = [
    # Stop codons '*'
    'TAA', 'TAG', 'TGA', 
    # Alanine 'A'
    'GCT', 'GCC', 'GCA', 'GCG', 
    # Valine 'V'
    'GTT', 'GTC', 'GTA', 'GTG', 
    # Leucine 'L'
    'TTA', 'TTG', 'CTT', 'CTC', 'CTA', 'CTG',
    # Isoleucine 'I'
    'ATT', 'ATC', 'ATA',
    # Methionine 'M'
    'ATG',
    # Phenylalanine 'F'
    'TTT', 'TTC',
    # Tyrosine 'Y'
    'TAT', 'TAC',
    # Tryptophan 'W'
    'TGG',
    # Arginine 'R'
    'CGT', 'CGC', 'CGA', 'CGG', 'AGA', 'AGG',
    # Lysine 'K'
    'AAA', 'AAG',
    # Histidine 'H'
    'CAT', 'CAC',
    # Aspartic Acid 'D'
    'GAT', 'GAC',
    # Glutamic Acid 'E'
    'GAA', 'GAG',
    # Serine 'S'
    'TCT', 'TCC', 'TCA', 'TCG', 'AGT', 'AGC',
    # Threonine 'T'
    'ACT', 'ACC', 'ACA', 'ACG',
    # Asparagine 'N'
    'AAT', 'AAC',
    # Glutamine 'Q'
    'CAA', 'CAG',
    # Glycine 'G'
    'GGT', 'GGC', 'GGA', 'GGG',
    # Cysteine 'C'
    'TGT', 'TGC',
    # Proline 'P'
    'CCT', 'CCC', 'CCA', 'CCG'
]

CODON_ORDER_BY_AA_ALPHABET = [
    # Stop codons '*'
    'TAA', 'TAG', 'TGA', 
    # Alanine 'A'
    'GCT', 'GCC', 'GCA', 'GCG', 
    # Cysteine 'C'
    'TGT', 'TGC',
    # Aspartic Acid 'D'
    'GAT', 'GAC',
    # Glutamic Acid 'E'
    'GAA', 'GAG',
    # Phenylalanine 'F'
    'TTT', 'TTC',
    # Glycine 'G'
    'GGT', 'GGC', 'GGA', 'GGG',
    # Histidine 'H'
    'CAT', 'CAC',
    # Isoleucine 'I'
    'ATT', 'ATC', 'ATA',
    # Lysine 'K'
    'AAA', 'AAG',
    # Leucine 'L'
    'TTA', 'TTG', 'CTT', 'CTC', 'CTA', 'CTG',
    # Methionine 'M'
    'ATG',
    # Asparagine 'N'
    'AAT', 'AAC',
    # Proline 'P'
    'CCT', 'CCC', 'CCA', 'CCG',
    # Glutamine 'Q'
    'CAA', 'CAG',
    # Arginine 'R'
    'CGT', 'CGC', 'CGA', 'CGG', 'AGA', 'AGG',
    # Serine 'S'
    'TCT', 'TCC', 'TCA', 'TCG', 'AGT', 'AGC',
    # Threonine 'T'
    'ACT', 'ACC', 'ACA', 'ACG',
    # Valine 'V'
    'GTT', 'GTC', 'GTA', 'GTG',
    # Tryptophan 'W'
    'TGG',
    # Tyrosine 'Y'
    'TAT', 'TAC'
]

_nucleotides = ['A', 'T', 'C', 'G']
CODON_ORDER_BY_CODON_ALPHABET = [n1 + n2 + n3 for n1 in _nucleotides for n2 in _nucleotides for n3 in _nucleotides]
