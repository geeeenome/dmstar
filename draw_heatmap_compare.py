# Import necessary libraries
import pandas as pd
import numpy as np
from typing import Optional

from codon_analysis_util import CODON_TO_AA
from draw_mut_data_io import CodonAnlResultRaw
from draw_aa_codon_orders import (
    AA_ORDER_BY_ALPHABET,
    AA_ORDER_BY_PROPERTY,
    CODON_ORDER_BY_AA_ALPHABET,
    CODON_ORDER_BY_AA_PROPERTY,
)


import logging

logger = logging.getLogger(__name__)


#######################
# All functions in this file are 0-based for calculations.
# In the plot output functions, the codon position is not touched.
# In the drow_heatmap_workflow.py, the codon position is reindexed to 1-based, using reindex_for_start().
#
#
########################


# # Function to normalize frequencies using the 2-logarithm (log2)
# def normalize_frequencies_log2(df):
#     normalized_df = df.copy()
#     for col in df.columns[4:-2]:  # Normalize mutation columns only
#         normalized_df[col] = np.where((df[col] == 0) | (df['mut_total_count'] == 0), np.nan, np.log2(df[col]) - np.log2(df['mut_total_count']))  # check for 0 for stability
#     return normalized_df

# # Function to normalize frequencies using the 10-logarithm (log10)
# def normalize_frequencies_log10(df):
#     normalized_df = df.copy()
#     for col in df.columns[4:-2]:  # Normalize mutation columns only
#         normalized_df[col] = np.where((df[col] == 0) | (df['mut_total_count'] == 0), np.nan, np.log10(df[col]) - np.log10(df['mut_total_count']))  # check for 0 for stability
#     return normalized_df


def reindex_for_start(df: pd.DataFrame, start_codon_nt: int = None) -> pd.DataFrame:
    """
    Reindex the DataFrame to make the start codon (default: ATG) have index 1.
    The indexes will be amino acid indexes, not nucleotide indexes after this.
    The column name "codon_location" will be changed to "aa_location".
    """
    if start_codon_nt is None:
        start_codon_nt = df['codon_location'].min()
    # Reindex the DataFrame
    df_reindexed = df.copy()
    df_reindexed['codon_location'] = df_reindexed['codon_location'].apply(lambda x: (x - start_codon_nt)//3 + 1)

    # Change the column name 'codon_location' to 'aa_location'
    df_reindexed.rename(columns={'codon_location': 'aa_location'}, inplace=True)

    return df_reindexed


# Function to normalize frequencies without log.
def normalize_frequencies_muts_codon(df):
    """
    Normalize mutation frequencies by dividing each mutation count by the total count (wt_count + mut_total_count).
    
    """
    normalized_df = df.copy()
    total_count = df['wt_count'].astype(np.float64) + df['mut_total_count'].astype(np.float64)

    for col in df.columns[4:-2]:  # Normalize mutation columns only
        normalized_df[col] = np.where(
            (df[col] == 0) | (total_count == 0),
            np.nan,
            df[col].astype(np.float64) / total_count
        )  # check for 0 for stability, use high accuracy float
    return normalized_df

def sum_codon_to_aa(df: pd.DataFrame,
                     aa_order: str  = 'aa_alphabet',
                    wt_treatment: str = None,

                     ) -> pd.DataFrame:
    """
    Combine codon counts to amino acid counts.
    The rows will not change. The columns will be reduced. The first 4 columns and last 2 columns are still maintained.
    input: the raw count data, reindexed with start codon loc (the reindex doesn't matter.)
        wt_treatment: None: treat just as a mutation.
                    "exclude": exclude the wt_codon from the mutation counts of that aa. (showing synonymous mutations)
                    "mask": (no action in this func) mask the wt_aa on the plot. (excluding the synonymous mutations)

    
    """



    if aa_order:
        if aa_order == "aa_alphabet":
            aa_ordered_list = AA_ORDER_BY_ALPHABET
        elif aa_order == "aa_property":
            aa_ordered_list = AA_ORDER_BY_PROPERTY
        else:
            raise ValueError("Invalid aa_order value. Use 'aa_alphabet' or 'aa_property'.")
    else:
        aa_ordered_list = AA_ORDER_BY_ALPHABET

    df_aa_count = df.iloc[:,0:4]
    for idx, cur_aa in enumerate(aa_ordered_list):
        # Get the codons for the current amino acid

        codons = [codon for codon, aa in CODON_TO_AA.items() if aa == cur_aa]
        # Add the column for the current aa. Sum the counts for the current amino acid.
        
        df_aa_count[cur_aa] = df[codons].sum(axis=1)
        if wt_treatment:
            if wt_treatment == "exclude":
                wt_mask = df["ori_seq"].apply(lambda codon: CODON_TO_AA.get(codon) == cur_aa)
                df_aa_count[cur_aa] = df_aa_count[cur_aa] - df["wt_count"].where(wt_mask, 0)
    
    # Append the last two columns: trunc_codon_front,trunc_codon_end
    df_aa_count['trunc_codon_front'] = df['trunc_codon_front']
    df_aa_count['trunc_codon_end'] = df['trunc_codon_end']
    
    return df_aa_count
        

# Function to normalize frequencies without log.
def normalize_frequencies_muts_aa(df,
                                  normalize_against: str = "mut_total_count",

                                  ):
    """
    Normalize mutation frequencies by dividing each mutation count by "normalize_against".
    Set the zero counts to NaN.

    parameters:
        normalize_against: "mut_total_count": divide the mutation counts by the total mutation count.
                        "total_per_location": divide the mutation counts by the (mut_total_count + wt_codon) counts.
                        "global_total": divide the mutation counts by the global total counts.

    """
    normalized_df = df.copy()



    if normalize_against == "mut_total_count":
        for col in df.columns[4:-2]:  # Normalize mutation columns only
            normalized_df[col] = np.where(
                (df[col] == 0) | (df['mut_total_count'] == 0),
                np.nan,
                df[col].astype(np.float64) / df['mut_total_count'].astype(np.float64)
            )  # check for 0 for stability, use high accuracy float
    elif normalize_against == "total_per_location":
        for col in df.columns[4:-2]:
            normalized_df[col] = np.where(
                (df[col] == 0) | (df['mut_total_count'] == 0),
                np.nan,
                df[col].astype(np.float64) / (df['wt_count'].astype(np.float64) + df["mut_total_count"].astype(np.float64))
            )
    elif normalize_against == "global_total":
        # Calculate the global total counts
        global_total = df.iloc[:, 4:-2].sum().sum().astype(np.float64)
        # Handle division by zero here.
        if global_total == 0:
            raise ValueError("Global total is zero. Cannot normalize.")
        for col in df.columns[4:-2]:
            normalized_df[col] = np.where(
                (df[col] == 0),
                np.nan,
                df[col].astype(np.float64) / global_total
            )
    else:
        raise ValueError("Invalid normalize_against value. Use 'mut_total_count', 'total_per_location', or 'global_total'.")
    return normalized_df




def prep_hmap_data_codon(df: pd.DataFrame,
                         logx: str = None,
                         codon_order: str = None
                         ) -> pd.DataFrame:
    """
    Prepare data for heatmap plotting.

    input: DataFrame with formatted mutation df (as count numbers or frequencies)
           The columns are the standardized CodonAnlResultRaw.raw_data format.
           The first 4 columns are: "aa_location", "codon_seq", "mut_total_count", "aa_seq"
           The last 2 columns are: "aa_location", "aa_seq"
           The rest of the columns are mutation types.


    output: 
              DataFrame with the index (aa_location),
              and the rest of the columns are the mutation types.
              The index is 1-based, and the columns are the mutation types.
    """
    # Set the index to aa_location to prepare for Transpose.
    df_plot_ready = df.set_index('aa_location', drop=False).iloc[:, 4:-2]
    df_plot_ready = df_plot_ready.T

    if logx:
        # Apply log transformation
        if logx == "log2":
            df_plot_ready = np.log2(df_plot_ready)
        elif logx == "log10":
            df_plot_ready = np.log10(df_plot_ready)
        else:
            raise ValueError("Invalid logx value. Use 'log2' or 'log10'.")
    if codon_order:
        # Reorder the DataFrame based on the specified codon order
        if codon_order == "aa_alphabet":
            # Use the amino acid alphabet order
            df_plot_ready = df_plot_ready.reindex(CODON_ORDER_BY_AA_ALPHABET, axis=0)
        elif codon_order == "aa_property":
            # Use the amino acid property order
            df_plot_ready = df_plot_ready.reindex(CODON_ORDER_BY_AA_PROPERTY, axis=0)
        else:
            raise ValueError("Invalid codon_order value. Use 'aa_alphabet' or 'aa_property' or empty.")
    return df_plot_ready


def prep_hmap_data_aa(df: pd.DataFrame,
                         logx: str = None,
                        #  aa_order: str = None, # should deprecate
                         wt_treatment: str = None,

                         ) -> pd.DataFrame:
    """
    Prepare data for heatmap plotting.
    For the WT: if wt_treatment== 'mask', then the wt_aa will be set to NaN in the heatmap.

    input: DataFrame with formatted mutation df (as count numbers or frequencies)
           The columns are the standardized CodonAnlResultRaw.raw_data format.
           The first 4 columns are: "aa_location", "codon_seq", "mut_total_count", "aa_seq"
           The last 2 columns are: "aa_location", "aa_seq"
           The rest of the columns are mutation types.
           wt_treatment: None: treat just as a mutation.
                        "exclude" (no action in this function.): exclude the wt_codon from the mutation counts of that aa. (showing synonymous mutations)
                        "mask": mask the wt_aa on the plot. (excluding the synonymous mutations)



    output: 
              DataFrame with the index (aa_location),
              and the rest of the columns are the mutation types.
              The index is 1-based, and the columns are the mutation types.
    """
    # Set the index to aa_location to prepare for Transpose.
    df_plot_ready = df.set_index('aa_location', drop=False).iloc[:, 4:-2]
    df_plot_ready = df_plot_ready.T

    if logx:
        # Apply log transformation
        if logx == "log2":
            df_plot_ready = np.log2(df_plot_ready)
        elif logx == "log10":
            df_plot_ready = np.log10(df_plot_ready)
        else:
            raise ValueError("Invalid logx value. Use 'log2' or 'log10'.")
    # if aa_order:
    #     # Reorder the DataFrame based on the specified codon order
    #     if aa_order == "aa_alphabet":
    #         # Use the amino acid alphabet order
    #         from draw_aa_codon_orders import AA_ORDER_BY_ALPHABET
    #         df_plot_ready = df_plot_ready.reindex(AA_ORDER_BY_ALPHABET, axis=0)
    #     elif aa_order == "aa_property":
    #         # Use the amino acid property order
    #         from draw_aa_codon_orders import AA_ORDER_BY_PROPERTY
    #         df_plot_ready = df_plot_ready.reindex(AA_ORDER_BY_PROPERTY, axis=0)
    #     else:
    #         raise ValueError("Invalid codon_order value. Use 'aa_alphabet' or 'aa_property' or empty.")
    # If wt_treatment is mask, then set the wt_aa units to NaN in the final df_plot_ready.
    if wt_treatment:
        if wt_treatment == "mask":
            # Exclude the wt_codon from the heatmap
            # Iterate through the original DataFrame for all locations. But edit the final df_plot_ready.
            for idx, row in df.iterrows():
                wt_codon = row['ori_seq']  # Get the wt_codon for the current row
                aa_location = row['aa_location']  # Get the codon location
                # Get the corresponding amino acid for the codon
                wt_aa = CODON_TO_AA.get(wt_codon, None)
                if wt_aa in df_plot_ready.index and aa_location in df_plot_ready.columns:
                    T_row_idx = df_plot_ready.index.get_loc(wt_aa)
                    T_col_idx = df_plot_ready.columns.get_loc(aa_location)
                    df_plot_ready.iloc[T_row_idx, T_col_idx] = np.nan


    return df_plot_ready

def prep_hmap_compare_samples_aa_simple_divide(df1: pd.DataFrame,
                                                df2: pd.DataFrame,
                                                logx: str = None,
                                                aa_order: str = None, # should deprecate
                                                wt_treatment: str = None,
                                                normalize_by_position: str = 'none',
                                                ) -> pd.DataFrame:
    """
    Prepare data for comparison heatmap plotting.
    It is usually used on the normalized data. but raw counts could be calculated, although not meaningful.
    This function first does the element-wise division of df2 / df1, then optionally normalizes
    each position (column), then does log if logx is defined.
    The input dataframes are assumed to be the same size.

    input: DataFrame mut_aa_freq_sample1: count_tables grouped by aa prepared df (as count numbers or frequencies)
                                           prepared by normalize_frequencies_muts_aa(normalize_against=xxx)
              The columns are: [0:4]: "aa_location", "codon_seq", "mut_total_count", "aa_seq"
              The last 2 columns are: "aa_location", "aa_seq"
              The rest of the columns are aa types.
              The rows the aa location. Their index has been adjusted by reindex_for_start().
           wt_treatment: None: treat just as a mutation.
                        "exclude" (no action in this function.): exclude the wt_codon from the mutation counts of that aa. (showing synonymous mutations)
                        "mask": mask the wt_aa on the plot. (excluding the synonymous mutations)
           normalize_by_position: 'none' (no normalization), 'median' (center each position using median),
                                 'wildtype' (center to wild-type value at each position, fallback to median if WT missing).

    output: 
              DataFrame with the index (aa_location),
              and the rest of the columns are the mutation types.
              The index is 1-based, and the columns are the mutation types.
    """

    # Set the index to aa_location to prepare for Transpose.
    df1_plot_ready = df1.set_index('aa_location', drop=False).iloc[:, 4:-2]
    df2_plot_ready = df2.set_index('aa_location', drop=False).iloc[:, 4:-2]
    df1_plot_ready = df1_plot_ready.T
    df2_plot_ready = df2_plot_ready.T
    # Check if the two DataFrames have the same shape
    if df1_plot_ready.shape != df2_plot_ready.shape:
        raise ValueError("The two DataFrames must have the same shape for element-wise division.")
    # Check if the two DataFrames have the same index and columns
    if not (df1_plot_ready.index.equals(df2_plot_ready.index) and df1_plot_ready.columns.equals(df2_plot_ready.columns)):
        raise ValueError("The two DataFrames must have the same index and columns for element-wise division.")
    # Perform element-wise division
    df_plot_ready = df2_plot_ready / df1_plot_ready
    # Check for inf values and replace them with NaN. Although zeros should have been set to NaN by normalize_frequencies_muts_aa().
    df_plot_ready = df_plot_ready.replace([np.inf, -np.inf], np.nan)
    # Leave the NaN there for now.

    # Apply position-wise normalization BEFORE log transformation
    if normalize_by_position != 'none':
        if normalize_by_position == 'median':
            print("\nApplying position-wise median normalization (centering each position)...")
            # For each position (column), subtract the median across all AAs (rows)
            for col in df_plot_ready.columns:
                col_values = df_plot_ready[col]
                non_na_mask = ~np.isnan(col_values)
                
                if np.sum(non_na_mask) > 0:
                    median_val = np.median(col_values[non_na_mask])
                    df_plot_ready[col] = col_values / median_val
                    # print(f"  Position {col}: median = {median_val:.6f}")
        
        elif normalize_by_position == 'wildtype':
            print("\nApplying wild-type-based position normalization (center to WT value at each position)...")
            
            # For each position (column), center to the WT amino acid value
            for col in df_plot_ready.columns:
                # Get the WT amino acid at this position from df1
                pos_data = df1[df1['aa_location'] == col]
                if pos_data.empty:
                    continue
                
                wt_codon = pos_data['ori_seq'].values[0]
                wt_aa = CODON_TO_AA.get(wt_codon, None)
                
                center_value = None
                center_method = None
                
                if wt_aa is not None and wt_aa in df_plot_ready.index:
                    wt_value = df_plot_ready.loc[wt_aa, col]
                    if not np.isnan(wt_value):
                        center_value = wt_value
                        center_method = 'wildtype'
                
                # Fallback to median if WT not available
                if center_value is None:
                    col_values = df_plot_ready[col]
                    non_na_mask = ~np.isnan(col_values)
                    if np.sum(non_na_mask) > 0:
                        center_value = np.median(col_values[non_na_mask])
                        center_method = 'median_fallback'
                
                # Apply centering
                if center_value is not None:
                    df_plot_ready[col] = df_plot_ready[col] / center_value
                    # print(f"  Position {col}: center_value = {center_value:.6f} ({center_method})")

    # If wt_treatment is mask, then set the wt_aa units to NaN in the final df_plot_ready.
    if wt_treatment:
        if wt_treatment == "mask":
            # Exclude the wt_codon from the heatmap
            # Iterate through the original DataFrame for all locations. But edit the final df_plot_ready.
            for idx, row in df1.iterrows():
                wt_codon = row['ori_seq']  # Get the wt_codon for the current row
                aa_location = row['aa_location']  # Get the codon location
                # Get the corresponding amino acid for the codon
                wt_aa = CODON_TO_AA.get(wt_codon, None)
                if wt_aa in df_plot_ready.index and aa_location in df_plot_ready.columns:
                    T_row_idx = df_plot_ready.index.get_loc(wt_aa)
                    T_col_idx = df_plot_ready.columns.get_loc(aa_location)
                    df_plot_ready.iloc[T_row_idx, T_col_idx] = np.nan

    if logx:
        # Apply log transformation
        if logx == "log2":
            df_plot_ready = np.log2(df_plot_ready)
        elif logx == "log10":
            df_plot_ready = np.log10(df_plot_ready)
        else:
            raise ValueError("Invalid logx value. Use 'log2' or 'log10'.")

    return df_plot_ready

