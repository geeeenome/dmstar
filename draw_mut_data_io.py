
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple

import logging

logger = logging.getLogger(__name__)

#######################
# All functions in this file are 0-based for calculations.
# In the plot output functions, the codon position will be 1-based.
#
#
#
########################

from draw_aa_codon_orders import AA_ORDER_BY_ALPHABET, CODON_ORDER_BY_AA_ALPHABET, CODON_ORDER_BY_CODON_ALPHABET, CODON_ORDER_BY_AA_PROPERTY

class CodonAnlResultRaw:
    """
    A class to read, validate and store mutation summary data in a structured, read-only format.
    
    This class provides convenient access to different aspects of the codon analysis (Count stage) results:
    - Raw data from CSV file
    - Index-to-codon mapping
    - Index-to-wild-type mapping
    - Index-to-mismatch count mapping
    - Mutation frequency matrix

    Hints:
    - The class is designed to be read-only. Use the provided properties to access data.
    - The class performs validation checks on the input data to ensure consistency and correctness.
    - To save the data to a CSV file, use xx.raw_data.to_csv("output.csv", index=False).
    """
    
    def __init__(self, file_path: str, codon_order: str = 'codon_alphabet') -> None:
        """
        Initialize by reading and parsing the result_mutation_summary.csv file
        
        Args:
            file_path (str): Path to the result_mutation_summary.csv file
            codon_order (str): Codon order for the analysis. Can be 'codon_alphabet', 'aa_alphabet', aa_property.

        Example:
            codon_result_obj = CodonAnlResultRaw("result_mutation_summary.csv", codon_order='codon_alphabet')
            codon_result_obj.raw_data  # Access the raw data

        """
        # Read the CSV file
        self._raw_data = pd.read_csv(file_path)
        
        # Validate the required columns
        self._validate_data()
        
        # # Extract and store the structured data
        # self._extract_data()

        # Perform sum checks on the codon data
        self._sum_check_data() 

        # Check and format the raw data COLUMN names:
        # The columns are: from 0 to 3: codon_location,ori_seq,wt_count,mut_total_count
        # From 4 to 4+63: mutation columns
        # From 4+64 to 4+64+1: trunc_codon_front,trunc_codon_end
        # The mutation codons columns are ordered by the order of choice.
        self._standardize_column_names(codon_order)



    def _validate_data(self) -> None:
        """
        Validate that the CSV file has the required columns and structure.
        Raises ValueError if validation fails.
        """
        required_columns = ['codon_location', 'ori_seq', 'wt_count', 'mut_total_count']
        
        # Check for required columns
        missing_columns = [col for col in required_columns if col not in self._raw_data.columns]
        if missing_columns:
            raise ValueError(f"Required column(s) not found in the CSV file: {', '.join(missing_columns)}")
        
        # Check data types
        if not pd.api.types.is_integer_dtype(self._raw_data['codon_location']):
            logger.warning("codon_location column converted to integer type.")
            self._raw_data['codon_location'] = self._raw_data['codon_location'].astype(int)
        if not pd.api.types.is_string_dtype(self._raw_data['ori_seq']):
            logger.warning("ori_seq column is not string. Converting to string.")
            self._raw_data['ori_seq'] = self._raw_data['ori_seq'].astype(str)
        if not pd.api.types.is_numeric_dtype(self._raw_data['wt_count']):
            logger.warning("wt_count column is not numeric. Converting to numeric.")
            self._raw_data['wt_count'] = pd.to_numeric(self._raw_data['wt_count'], errors='coerce')
        if not pd.api.types.is_numeric_dtype(self._raw_data['mut_total_count']):
            logger.warning("mut_total_count column is not numeric. Converting to numeric.")
            self._raw_data['mut_total_count'] = pd.to_numeric(self._raw_data['mut_total_count'], errors='coerce')


    # def _extract_data(self) -> None:
    #     """
    #     Extract the structured data from the raw CSV data.
    #     """
    #     # Create index-codon table (full DataFrame indexed by codon location)
    #     self._index_location_table = self._raw_data.set_index('codon_location')
        
    #     # Create index-wt table (mapping from position to wild-type codon)
    #     self._index_wt_table = pd.Series(self._raw_data['ori_seq'].values, 
    #                                     index=self._raw_data['codon_location']).to_dict()
    #     # Create index-wt count table (mapping from position to wild-type count)
    #     self._index_wt_count_table = pd.Series(self._raw_data['wt_count'].values, 
    #                                           index=self._raw_data['codon_location']).to_dict()
        
    #     # Create index-total mutation count table (mapping from position to mismatch count)
    #     self._index_mut_total_count_table = pd.Series(self._raw_data['mut_total_count'].values, 
    #                                           index=self._raw_data['codon_location']).to_dict()
        
    #     # Create index-wt AA table (mapping from position to wild-type amino acid)
    #     self._index_wt_aa_table = pd.Series(self._raw_data['wt_aa'].values, 
    #                                        index=self._raw_data['codon_location']).to_dict()
        
    #     # Store mutation data (all codon columns except metadata)
    #     mutation_cols = [col for col in self._raw_data.columns if len(col) == 3 and col not in ['wt_aa']]
    #     if mutation_cols:
    #         self._mutation_data = self._raw_data.set_index('codon_location')[mutation_cols]
    #     else:
    #         # Fall back to heuristic if we can't identify mutation columns by length
    #         self._mutation_data = self._raw_data.set_index('codon_location').iloc[:, 4:-2]
    #         logger.warning("No 3-letter mutation columns found. Using heuristic to identify mutation columns.")
    
    def _sum_check_data(self) -> None:
        # Using len(col) == 3 to identify mutation columns.
        codon_col_names = [col for col in self._raw_data.columns if len(col) == 3 ]
        if codon_col_names:
            # Check if mut_total_count + wt_count == the sum of codon columns
            if not (self._raw_data['mut_total_count'] + self._raw_data['wt_count']   == self._raw_data[codon_col_names].sum(axis=1)).all():
                logger.warning("Mismatch between mut_total_count+wt_count and the sum of codon columns.")
            
            # Check if wt_count == the WT codon count of codon column matching the ori_seq (also 3-letter codon) of this row.
            wt_count_match_count = 0
            wt_count_mismatches = []
            mutant_count_match_count = 0
            mutant_count_mismatches = []
            for idx, row in self._raw_data.iterrows():
                ori_seq = row['ori_seq']
                # Skip rows where ori_seq is not a valid codon (eg. incomplete codon) or not a column name
                if not isinstance(ori_seq, str) or len(ori_seq) != 3 or ori_seq not in self._raw_data.columns:
                    continue
                
                # Check if wt_count equals the value in the column matching ori_seq
                # The program parameter "wt_treatment" = exclude case is dependent on this check to be accurate.
                if row['wt_count'] == row[ori_seq]:
                    wt_count_match_count += 1
                else:
                    wt_count_mismatches.append((row['codon_location'], row['wt_count'], row[ori_seq]))

                if row['mut_total_count'] == (row[codon_col_names].sum() - row[ori_seq]):
                    mutant_count_match_count += 1
                else:
                    mutant_count_mismatches.append((row['codon_location'], row['mut_total_count'], row[codon_col_names].sum() - row[ori_seq]))
            # Log the results
            logger.info(f"Checked {len(self._raw_data)} rows.")
            logger.info(f"Found {wt_count_match_count} matching wt_count values and {len(wt_count_mismatches)} mismatches.")
            logger.info(f"Found {mutant_count_match_count} matching mutant counts and {len(mutant_count_mismatches)} mismatches.")
            
            if wt_count_mismatches:
                mismatches_to_show = wt_count_mismatches[:5]  # Show up to 5 mismatches
                logger.warning(f"Found {len(wt_count_mismatches)} mismatches between wt_count and WT codon count. "
                              f"Example mismatches (position, wt_count, actual count): {mismatches_to_show}")
            else:
                logger.info(f"All {wt_count_match_count} wt_count values match their corresponding WT codon counts.")        
            if mutant_count_mismatches:
                mismatches_to_show = mutant_count_mismatches[:5]
                logger.warning(f"Found {len(mutant_count_mismatches)} mismatches between mut_total_count and mutant counts. "
                              f"Example mismatches (position, mut_total_count, actual count): {mismatches_to_show}")
            else:
                logger.info(f"All {mutant_count_match_count} mutant counts match their corresponding codon counts.")


        else:
            logger.warning("No mutation columns found. Cannot perform sum check.")



        # Check if the codon location is unique
        if not self._raw_data['codon_location'].is_unique:
            logger.warning("codon_location is not unique. This may cause issues with indexing.")

    def _standardize_column_names(self, codon_order: str) -> None:
        """
        Standardize the column names based on the specified codon order.
        
        Args:
            codon_order (str): The codon order for the analysis. Can be 'codon_alphabet', 'aa_alphabet', or 'aa_property'.
        """
        # Define expected column structure
        expected_prefix_cols = ['codon_location', 'ori_seq', 'wt_count', 'mut_total_count']
        expected_suffix_cols = ['trunc_codon_front', 'trunc_codon_end']
        
        # Get the codon order based on input
        if codon_order == 'codon_alphabet':
            ordered_codons = CODON_ORDER_BY_CODON_ALPHABET
        elif codon_order == 'aa_alphabet':
            ordered_codons = CODON_ORDER_BY_AA_ALPHABET
        elif codon_order == 'aa_property':
            ordered_codons = CODON_ORDER_BY_AA_PROPERTY
        else:
            logger.warning(f"Unknown codon order '{codon_order}'. Using 'codon_alphabet' order.")
            ordered_codons = CODON_ORDER_BY_CODON_ALPHABET
        
        # Identify all columns 
        all_cols = list(self._raw_data.columns)
        
        # Create a new DataFrame to hold the rearranged data
        new_data = pd.DataFrame(index=self._raw_data.index)
        
        # 1. First add the prefix columns in the correct order
        for col_name in expected_prefix_cols:
            if col_name in all_cols:
                new_data[col_name] = self._raw_data[col_name].copy()
            else:
                logger.warning(f"Required column '{col_name}' not found. Creating empty column.")
                new_data[col_name] = pd.NA
        
        # 2. Identify all codon columns (3-letter codes)
        codon_cols = [col for col in all_cols if len(col) == 3 
                     and col not in expected_prefix_cols 
                     and col not in expected_suffix_cols]
        
        # 3. Check if all 64 codons are present
        if len(codon_cols) != 64:
            logger.warning(f"Expected 64 codon columns, but found {len(codon_cols)}.")
            
        # 4. Add codon columns in the specified order
        missing_codons = []
        for codon in ordered_codons:
            if codon in codon_cols:
                new_data[codon] = self._raw_data[codon].copy()
            else:
                missing_codons.append(codon)
                new_data[codon] = 0  # Add missing codons as zeros
        
        # Log missing codons
        if missing_codons:
            logger.warning(f"Missing codon columns: {', '.join(missing_codons)}")
            
        # 5. Add suffix columns
        for col_name in expected_suffix_cols:
            if col_name in all_cols:
                new_data[col_name] = self._raw_data[col_name].copy()
            else:
                logger.warning(f"Expected column '{col_name}' not found. Creating empty column.")
                new_data[col_name] = pd.NA
                
        # Replace the original DataFrame with the rearranged one
        self._raw_data = new_data

    @property
    def raw_data(self) -> pd.DataFrame:
        """Get the raw data DataFrame (read-only)."""
        return self._raw_data.copy()
    
    # @property
    # def index_codon_table(self) -> pd.DataFrame:
    #     """Get the index-codon table (read-only)."""
    #     return self._index_location_table.copy()
    
    # @property
    # def index_wt_table(self) -> Dict[int, str]:
    #     """Get the index-wt table (read-only)."""
    #     return self._index_wt_table.copy()
    
    # @property
    # def index_wt_count_table(self) -> Dict[int, int]:
    #     """Get the index-wt count table (read-only)."""
    #     return self._index_wt_count_table.copy()
    
    # @property
    # def index_mut_total_count_table(self) -> Dict[int, int]:
    #     """Get the index-total mismatch count table (read-only)."""
    #     return self._index_mut_total_count_table.copy()
    
    # @property
    # def index_wt_aa_table(self) -> Dict[int, str]:
    #     """Get the index-wt amino acid table (read-only)."""
    #     return self._index_wt_aa_table.copy()
    
    # @property
    # def mutation_data(self) -> pd.DataFrame:
    #     """Get the mutation data (read-only)."""
    #     return self._mutation_data.copy()
    
    # def get_codon_at_position(self, position: int) -> Optional[str]:
    #     """
    #     Get the wild-type codon at the specified position.
        
    #     Args:
    #         position (int): The codon position to query
            
    #     Returns:
    #         str or None: The wild-type codon at the position
    #     """
    #     return self._index_wt_table.get(position)
    
    # def get_mut_total_count_at_position(self, position: int) -> Optional[int]:
    #     """
    #     Get the total mismatch count at the specified position.
        
    #     Args:
    #         position (int): The codon position to query
            
    #     Returns:
    #         int or None: The total mismatch count at the position
    #     """
    #     return self._index_mut_total_count_table.get(position)
    
    # def get_mutation_data_at_position(self, position: int) -> Optional[pd.Series]:
    #     """
    #     Get the mutation data for the specified position.
        
    #     Args:
    #         position (int): The codon position to query
            
    #     Returns:
    #         pandas.Series or None: The mutation data for the position
    #     """
    #     if position in self._mutation_data.index:
    #         return self._mutation_data.loc[position].copy()
    #     return None
    
    def get_aa_index(self, codon_position: int, start_codon_position) -> int:
        """
        Convert codon position to amino acid index.
        The incomplete codon in the beginning of the sequence is counted.
        
        Args:
            codon_position (int): The codon position
            start_codon_position (int): The start codon position (0-based)
            
        Returns:
            float: The amino acid index
        """
        return (codon_position - start_codon_position +2) // 3
    


# Example usage:
# codon_anl = CodonAnlResultRaw("result_mutation_summary.csv")
# codon_anl.get_codon_at_position(1)  # Get the wild-type codon at position 1

