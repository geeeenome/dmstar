# a class that contains the stats of the readpair and the alignment results.
# It will sum up the types of readpair merging methods, alignment status, codon analysis (Counting) results,
# Reading from the current batch of readpair and alignmentresults objects.
# Including both the current batch stats and cumulative stats.

import numpy as np
import csv
import os
from enum import IntEnum
from typing import List, Tuple, Dict, Any, Optional
from dataclasses import dataclass, field
from datetime import datetime
from pe_io import ReadPair
from pe_enum import MergeMethodStatus
from aln_class import AlignmentResult, AlignmentStatus
from codon_analysis_enum import CodonAnalysisStatus, PERFECT_MATCH_STATUSES, WITH_MISMATCH_STATUSES

import logging
logger = logging.getLogger(__name__)

class PipelineStats:
    """
    Tracks statistics for read merging, alignment, and codon analysis (Counting) processes.
    Maintains both current batch statistics and cumulative statistics.
    """
    
    def __init__(self):
        """Initialize empty statistics containers"""
        # Merge statistics
        self.merge_stats = {
            "current": self._init_merge_stats_dict(),
            "cumulative": self._init_merge_stats_dict()
        }
        
        # Alignment statistics
        self.alignment_stats = {
            "current": self._init_alignment_stats_dict(),
            "cumulative": self._init_alignment_stats_dict()
        }
        
        # Codon analysis (Counting) statistics
        self.codon_stats = {
            "current": self._init_codon_stats_dict(),
            "cumulative": self._init_codon_stats_dict()
        }
        
        # Summary statistics
        self.summary_stats = {
            "current": self._init_summary_stats_dict(),
            "cumulative": self._init_summary_stats_dict()
        }
        
        # Batch counter
        self.batch_count = 0
    
    def _init_merge_stats_dict(self) -> Dict[str, int]:
        """Initialize the merge statistics dictionary with zero counts"""
        stats = {
            "total_pairs": 0,
            "merged_pairs": 0,
            "failed_merges": 0,
            "internal_mis_n_pass": 0,
            "internal_mis_n_fail": 0,
            "pairs_with_n_trimming": 0,
            "r1_n_trimmed": 0,
            "r2_n_trimmed": 0
        }
        # Add specific counts for each AlignmentStatus
        for status in MergeMethodStatus:
            stats[f"MergeMethodStatus_{status.name}"] = 0
            
        return stats

    
    def _init_alignment_stats_dict(self) -> Dict[str, int]:
        """Initialize the alignment statistics dictionary with zero counts"""
        stats = {
            "total_alignments": 0,
            "successful_alignments": 0,
            "perfect_matches": 0,
            "alignments_with_mismatches": 0,
            "failed_alignments": 0,
            "below_threshold": 0,
            "missing_sequence": 0
        }
        
        # Add specific counts for each AlignmentStatus
        for status in AlignmentStatus:
            stats[f"AlnStatus_{status.name}"] = 0
            
        return stats
    
    def _init_codon_stats_dict(self) -> Dict[str, int]:
        """Initialize the codon analysis (Count) statistics dictionary with zero counts"""
        stats = {
            "total_processed": 0,
            "perfect_matches": 0,
            "processed_with_mismatches": 0,
            "skipped_alignments": 0,
            "alignments_with_indels": 0,
            "alignments_with_n": 0,
            "alignments_end_before_cds": 0,
            "alignments_start_after_cds": 0
        }
        
        # Add specific counts for each CodonAnalysisStatus
        for status in CodonAnalysisStatus:
            stats[f"CodonAnlStatus_{status.name}"] = 0
            
        return stats
    
    def _init_summary_stats_dict(self) -> Dict[str, float]:
        """Initialize the summary statistics dictionary"""
        return {
            "merge_success_rate": 0.0,
            "alignment_success_rate": 0.0,
            "perfect_match_rate": 0.0,
            "codon_analysis_success_rate": 0.0,
            "overall_success_rate": 0.0,
            "mean_alignment_score": 0.0,
            "mean_mutation_count": 0.0
        }
    
    def process_readpair_batch(self, batch: List[ReadPair]) -> Dict[str, int]:
        """
        Process a batch of ReadPair objects and update merge statistics.
        
        Args:
            batch: List of ReadPair objects
            
        Returns:
            Current batch merge statistics
        """
        self.batch_count += 1
        
        # Reset current batch stats
        self.merge_stats["current"] = self._init_merge_stats_dict()
        
        if not batch:
            return self.merge_stats["current"]
        
        # Count merging statistics
        for pair in batch:
            self.merge_stats["current"]["total_pairs"] += 1
            
            if pair.is_merged:
                self.merge_stats["current"]["merged_pairs"] += 1
            else:
                self.merge_stats["current"]["failed_merges"] += 1
                
            # Track merge method
            if pair.merge_method is not None:
                method_key = f"MergeMethodStatus_{MergeMethodStatus(pair.merge_method).name}"
                if method_key in self.merge_stats["current"]:
                    self.merge_stats["current"][method_key] += 1
                else:
                    logger.warning(f"Stats: Unknown merge method: {pair.merge_method}")
            # Track internal mismatch/N validation
            if hasattr(pair, 'internal_mis_n_pass'):
                if pair.internal_mis_n_pass:
                    self.merge_stats["current"]["internal_mis_n_pass"] += 1
                else:
                    self.merge_stats["current"]["internal_mis_n_fail"] += 1
            
            # Track merge status from MergeMethodStatus enum
            if hasattr(pair, 'merge_status'):
                status_key = f"MergeMethodStatus_{MergeMethodStatus(pair.merge_status).name}"
                if status_key in self.merge_stats["current"]:
                    self.merge_stats["current"][status_key] += 1
            
            # Track N trimming
            if hasattr(pair, 'is_r1_n_trim_attempted') and not pair.direct_read_from_pair:
                if pair.is_r1_n_trim_attempted:
                    self.merge_stats["current"]["r1_n_trimmed"] += 1
                    self.merge_stats["current"]["pairs_with_n_trimming"] += 1
                
                if hasattr(pair, 'is_r2_n_trim_attempted') and pair.is_r2_n_trim_attempted:
                    self.merge_stats["current"]["r2_n_trimmed"] += 1
                    self.merge_stats["current"]["pairs_with_n_trimming"] += 1
        
        # Update cumulative stats
        for key, value in self.merge_stats["current"].items():
            self.merge_stats["cumulative"][key] += value
            
        # Calculate derived metrics
        self._update_summary_stats()
        
        return self.merge_stats["current"]       
     
    def process_alignment_batch(self, batch: List[AlignmentResult]) -> Dict[str, int]:
        """
        Process a batch of AlignmentResult objects and update alignment statistics.
        Including processing the alignment status and codon analysis (Counting) results.

        Args:
            batch: List of AlignmentResult objects
            
        Returns:
            Current batch alignment statistics
        """
        # Reset current batch stats
        self.alignment_stats["current"] = self._init_alignment_stats_dict()
        
        if not batch:
            return self.alignment_stats["current"]
        
        _alignment_scores = []
        
        # Count alignment statistics
        for aln in batch:
            self.alignment_stats["current"]["total_alignments"] += 1
            
            # Track alignment status
            if hasattr(aln, 'alignment_status'):
                status_name = f"AlnStatus_{AlignmentStatus(aln.alignment_status).name}"
                if status_name in self.alignment_stats["current"]:
                    self.alignment_stats["current"][status_name] += 1
                else:
                    logger.warning(f"Stats: Unknown alignment status: {aln.alignment_status}")
                
                if aln.alignment_status >= AlignmentStatus.SUCCESS_CASES_IF_HIGHER:
                    self.alignment_stats["current"]["successful_alignments"] += 1
                    
                    if aln.is_perfect_match:
                        self.alignment_stats["current"]["perfect_matches"] += 1
                    else:
                        self.alignment_stats["current"]["alignments_with_mismatches"] += 1
                    
                    if aln.alignment_score is not None:
                        _alignment_scores.append(aln.alignment_score)
                else:
                    self.alignment_stats["current"]["failed_alignments"] += 1
                    
                    if aln.alignment_status == AlignmentStatus.BELOW_THRESHOLD:
                        self.alignment_stats["current"]["below_threshold"] += 1
                    elif aln.alignment_status == AlignmentStatus.MISSING_SEQUENCE:
                        self.alignment_stats["current"]["missing_sequence"] += 1
        
        # Calculate mean alignment score
        if _alignment_scores:
            self.summary_stats["current"]["mean_alignment_score"] = sum(_alignment_scores) / len(_alignment_scores)
        
        # Update cumulative stats
        for key, value in self.alignment_stats["current"].items():
            self.alignment_stats["cumulative"][key] += value
        
        # Process codon analysis stats (Count stage in documentation)
        self.process_codon_analysis_stats(batch)
        
        # Calculate derived metrics
        self._update_summary_stats()
        
        return self.alignment_stats["current"]
    
    def process_codon_analysis_stats(self, batch: List[AlignmentResult]) -> Dict[str, int]:
        """
        Process codon analysis (Counting) statistics from a batch of AlignmentResult objects.
        
        Args:
            batch: List of AlignmentResult objects
            
        Returns:
            Current batch codon analysis (Counting) statistics
        """
        # Reset current batch stats
        self.codon_stats["current"] = self._init_codon_stats_dict()
        
        if not batch:
            return self.codon_stats["current"]
        
        # Status codes that indicate a perfect match (no mismatched codons)
        _PERFECT_MATCH_STATUSES = PERFECT_MATCH_STATUSES
        # Status codes that indicate successful processing with mismatches
        _WITH_MISMATCH_STATUSES = WITH_MISMATCH_STATUSES

        # Count codon analysis (Counting) statistics
        for aln in batch:
            if hasattr(aln, 'codon_anl_status') and aln.codon_anl_status is not None:
                self.codon_stats["current"]["total_processed"] += 1
                
                # Track codon analysis (Counting) status
                status_name = f"CodonAnlStatus_{CodonAnalysisStatus(aln.codon_anl_status).name}"
                self.codon_stats["current"][status_name] += 1
                
                # Categorize by status type
                if aln.codon_anl_status in _PERFECT_MATCH_STATUSES:
                    self.codon_stats["current"]["perfect_matches"] += 1
                    
                elif aln.codon_anl_status in _WITH_MISMATCH_STATUSES:
                    self.codon_stats["current"]["processed_with_mismatches"] += 1
                    
                elif aln.codon_anl_status < CodonAnalysisStatus.PROCESSED_SUCCESSFULLY_CODE_LARGER_THAN:
                    self.codon_stats["current"]["skipped_alignments"] += 1
                    
                    # Track specific skip reasons
                    if aln.codon_anl_status == CodonAnalysisStatus.SKIPPED_CONTAINS_INDELS:
                        self.codon_stats["current"]["alignments_with_indels"] += 1
                    elif aln.codon_anl_status == CodonAnalysisStatus.SKIPPED_CONTAINS_N:
                        self.codon_stats["current"]["alignments_with_n"] += 1
                    elif aln.codon_anl_status == CodonAnalysisStatus.SKIPPED_ENDS_BEFORE_CDS:
                        self.codon_stats["current"]["alignments_end_before_cds"] += 1
                    elif aln.codon_anl_status == CodonAnalysisStatus.SKIPPED_STARTS_AFTER_CDS:
                        self.codon_stats["current"]["alignments_start_after_cds"] += 1
                
        # Update cumulative stats
        for key, value in self.codon_stats["current"].items():
            self.codon_stats["cumulative"][key] += value
        
        return self.codon_stats["current"]
    
    def _update_summary_stats(self):
        """Update summary statistics for both current and cumulative stats"""
        # Current batch summaries
        curr = self.summary_stats["current"]
        
        # Merge success rate
        if self.merge_stats["current"]["total_pairs"] > 0:
            curr["merge_success_rate"] = self.merge_stats["current"]["merged_pairs"] / self.merge_stats["current"]["total_pairs"]
        
        # Alignment success rate
        if self.alignment_stats["current"]["total_alignments"] > 0:
            curr["alignment_success_rate"] = self.alignment_stats["current"]["successful_alignments"] / self.alignment_stats["current"]["total_alignments"]
            
            if self.alignment_stats["current"]["successful_alignments"] > 0:
                curr["perfect_match_rate"] = self.alignment_stats["current"]["perfect_matches"] / self.alignment_stats["current"]["successful_alignments"]
        
        # Codon analysis (Counting) success rate
        if self.codon_stats["current"]["total_processed"] > 0:
            successful = self.codon_stats["current"]["perfect_matches"] + self.codon_stats["current"]["processed_with_mismatches"]
            curr["codon_analysis_success_rate"] = successful / self.codon_stats["current"]["total_processed"]
        
        # Overall success rate (merged → aligned → analyzed)
        if self.merge_stats["current"]["total_pairs"] > 0:
            successful_codons = self.codon_stats["current"]["perfect_matches"] + self.codon_stats["current"]["processed_with_mismatches"]
            curr["overall_success_rate"] = successful_codons / self.merge_stats["current"]["total_pairs"]
            
        # Update cumulative summary stats similarly
        cum = self.summary_stats["cumulative"]
        
        if self.merge_stats["cumulative"]["total_pairs"] > 0:
            cum["merge_success_rate"] = self.merge_stats["cumulative"]["merged_pairs"] / self.merge_stats["cumulative"]["total_pairs"]
        
        if self.alignment_stats["cumulative"]["total_alignments"] > 0:
            cum["alignment_success_rate"] = self.alignment_stats["cumulative"]["successful_alignments"] / self.alignment_stats["cumulative"]["total_alignments"]
            
            if self.alignment_stats["cumulative"]["successful_alignments"] > 0:
                cum["perfect_match_rate"] = self.alignment_stats["cumulative"]["perfect_matches"] / self.alignment_stats["cumulative"]["successful_alignments"]
        
        if self.codon_stats["cumulative"]["total_processed"] > 0:
            successful = self.codon_stats["cumulative"]["perfect_matches"] + self.codon_stats["cumulative"]["processed_with_mismatches"]
            cum["codon_analysis_success_rate"] = successful / self.codon_stats["cumulative"]["total_processed"]
        
        if self.merge_stats["cumulative"]["total_pairs"] > 0:
            successful_codons = self.codon_stats["cumulative"]["perfect_matches"] + self.codon_stats["cumulative"]["processed_with_mismatches"]
            cum["overall_success_rate"] = successful_codons / self.merge_stats["cumulative"]["total_pairs"]
    
    def get_current_stats(self) -> Dict[str, Dict[str, Any]]:
        """Get a consolidated dictionary of current batch statistics"""
        return {
            "batch_number": self.batch_count,
            "merge": self.merge_stats["current"],
            "alignment": self.alignment_stats["current"],
            "codon_analysis": self.codon_stats["current"],
            "summary": self.summary_stats["current"]
        }
    
    def get_cumulative_stats(self) -> Dict[str, Dict[str, Any]]:
        """Get a consolidated dictionary of cumulative statistics"""
        return {
            "total_batches": self.batch_count,
            "merge": self.merge_stats["cumulative"],
            "alignment": self.alignment_stats["cumulative"],
            "codon_analysis": self.codon_stats["cumulative"],
            "summary": self.summary_stats["cumulative"]
        }

    def ingest_precomputed_stats(self, block_stats: Dict[str, Dict[str, Any]]):
        """Ingest pre-computed per-block stats (e.g. from a worker process).
        (designed for the block workflow to report stats back to the main process in a way that can be merged into the cumulative stats)
        ``block_stats`` must have the same shape as ``get_current_stats()``::

            {"batch_number": int,
             "merge": {...}, "alignment": {...},
             "codon_analysis": {...}, "summary": {...}}

        If ``batch_number`` is provided in *block_stats* it is used as the
        identifier for this batch (e.g. the block_id); otherwise an internal
        counter is incremented.

        This updates both current and cumulative counters so that the
        existing ``write_stats_to_csv`` machinery works unchanged.
        """
        if "batch_number" in block_stats:
            self.batch_count = block_stats["batch_number"]
        else:
            self.batch_count += 1

        # Replace current stats with the incoming snapshot
        if "merge" in block_stats:
            self.merge_stats["current"] = dict(block_stats["merge"])
            for k, v in block_stats["merge"].items():
                if isinstance(v, (int, float)):
                    self.merge_stats["cumulative"][k] = (
                        self.merge_stats["cumulative"].get(k, 0) + v
                    )

        if "alignment" in block_stats:
            self.alignment_stats["current"] = dict(block_stats["alignment"])
            for k, v in block_stats["alignment"].items():
                if isinstance(v, (int, float)):
                    self.alignment_stats["cumulative"][k] = (
                        self.alignment_stats["cumulative"].get(k, 0) + v
                    )

        if "codon_analysis" in block_stats:
            self.codon_stats["current"] = dict(block_stats["codon_analysis"])
            for k, v in block_stats["codon_analysis"].items():
                if isinstance(v, (int, float)):
                    self.codon_stats["cumulative"][k] = (
                        self.codon_stats["cumulative"].get(k, 0) + v
                    )

        if "summary" in block_stats:
            self.summary_stats["current"] = dict(block_stats["summary"])

        # Recompute cumulative summary rates from cumulative counters
        self._update_summary_stats()
    
    def format_stats_report(self, cumulative: bool = False) -> str:
        """
        Generate a formatted text report of statistics
        
        Args:
            cumulative: If True, report cumulative stats; otherwise report current batch stats
            
        Returns:
            Formatted statistics report string
        """
        _stats_type = "cumulative" if cumulative else "current"
        _stats = self.get_cumulative_stats() if cumulative else self.get_current_stats()
        
        # Build report string
        _lines = []
        _title = f"{'CUMULATIVE' if cumulative else 'CURRENT BATCH'} STATISTICS REPORT"
        _lines.append(f"{_title}")
        _lines.append("=" * len(_title))
        _lines.append("")
        
        # Merge statistics
        _lines.append("READ PAIR MERGING STATISTICS")
        _lines.append("-" * 26)
        _merge_stats = _stats["merge"]
        _lines.append(f"Total read pairs: {_merge_stats['total_pairs']}")
        if _merge_stats['total_pairs'] > 0:
            _merge_pct = _merge_stats['merged_pairs'] / _merge_stats['total_pairs'] * 100
            _lines.append(f"Successfully merged: {_merge_stats['merged_pairs']} ({_merge_pct:.2f}%)")
            _lines.append(f"Failed to merge: {_merge_stats['failed_merges']} ({100 - _merge_pct:.2f}%)")
            _lines.append("")
            
            # lines.append("Merge methods:")
            # for i in range(1, 5):
            #     method_name = ["", "sliding window R1", "sliding window R2", "lcstr", "direct read"][i]
            #     method_count = merge_stats[f'merge_method_{i}']
            #     if method_count > 0:
            #         method_pct = method_count / merge_stats['merged_pairs'] * 100 if merge_stats['merged_pairs'] > 0 else 0
            #         lines.append(f"  Method {i} ({method_name}): {method_count} ({method_pct:.2f}%)")
            # Add this to the format_stats_report method after the "Merge methods:" section
            _lines.append("\nMerge status distribution:")
            for _status in MergeMethodStatus:
                _status_name = _status.name
                _status_count = _merge_stats.get(f'MergeMethodStatus_{_status_name}', 0)
                if _status_count > 0:
                    _status_pct = _status_count / _merge_stats['total_pairs'] * 100
                    _lines.append(f"  {_status_name}: {_status_count} ({_status_pct:.2f}%)")
        _lines.append("")
        
        # Alignment statistics
        _lines.append("ALIGNMENT STATISTICS")
        _lines.append("-" * 20)
        _aln_stats = _stats["alignment"]
        _lines.append(f"Total alignments: {_aln_stats['total_alignments']}")
        if _aln_stats['total_alignments'] > 0:
            _success_pct = _aln_stats['successful_alignments'] / _aln_stats['total_alignments'] * 100
            _lines.append(f"Successful alignments: {_aln_stats['successful_alignments']} ({_success_pct:.2f}%)")
            _lines.append(f"Failed alignments: {_aln_stats['failed_alignments']} ({100 - _success_pct:.2f}%)")
            
            if _aln_stats['successful_alignments'] > 0:
                _perfect_pct = _aln_stats['perfect_matches'] / _aln_stats['successful_alignments'] * 100
                _lines.append(f"Perfect matches: {_aln_stats['perfect_matches']} ({_perfect_pct:.2f}% of successful)")
            
            _lines.append(f"Mean alignment score: {_stats['summary']['mean_alignment_score']:.2f}")
        _lines.append("")
        
        # Codon analysis (Counting) statistics
        _lines.append("CODON ANALYSIS STATISTICS")
        _lines.append("-" * 24)
        _codon_stats = _stats["codon_analysis"]
        _lines.append(f"Total processed: {_codon_stats['total_processed']}")
        if _codon_stats['total_processed'] > 0:
            _success_count = _codon_stats['perfect_matches'] + _codon_stats['processed_with_mismatches']
            _success_pct = _success_count / _codon_stats['total_processed'] * 100
            _lines.append(f"Successfully analyzed: {_success_count} ({_success_pct:.2f}%)")
            _lines.append(f"  - Perfect matches: {_codon_stats['perfect_matches']}")
            _lines.append(f"  - With mismatches: {_codon_stats['processed_with_mismatches']}")
            _lines.append(f"Skipped alignments: {_codon_stats['skipped_alignments']} ({100 - _success_pct:.2f}%)")
            
            if _codon_stats['skipped_alignments'] > 0:
                _lines.append(f"  - With indels: {_codon_stats['alignments_with_indels']}")
                _lines.append(f"  - With N bases: {_codon_stats['alignments_with_n']}")
                _lines.append(f"  - End before CDS: {_codon_stats['alignments_end_before_cds']}")
                _lines.append(f"  - Start after CDS: {_codon_stats['alignments_start_after_cds']}")
            
            _lines.append(f"Mean mutation count: {_stats['summary']['mean_mutation_count']:.2f}")
        _lines.append("")
        
        # Overall pipeline statistics
        _lines.append("OVERALL PIPELINE STATISTICS")
        _lines.append("-" * 26)
        
        if cumulative:
            _lines.append(f"Total batches processed: {_stats['total_batches']}")
            
        if _stats["merge"]["total_pairs"] > 0:
            _lines.append(f"Overall success rate (read→merge→align→analyze): {_stats['summary']['overall_success_rate']*100:.2f}%")
            
        return "\n".join(_lines)
    
    def write_stats_to_csv(self, filename: str, cumulative: bool = False, current: bool = True, 
                        append: bool = True, transpose: bool = False):
        """
        Write statistics to a CSV file after each batch processing.
        
        Args:
            filename: Path to the CSV file
            cumulative: Whether to include cumulative stats
            current: Whether to include current batch stats
            append: Whether to append to existing file (if False, will overwrite)
            transpose: If True, each statistic becomes a row (rather than each batch being a row)
                    This is useful for cumulative stats where you want to compare across batches.
        """
        # Ensure at least one of current or cumulative is True
        if not current and not cumulative:
            raise ValueError("At least one of 'current' or 'cumulative' must be True")
        
        # Get the stats data
        _stats_data = {}
        
        if current:
            _current_stats = self.get_current_stats()
            # Flatten the nested dictionaries with prefixes
            for _category, _values in _current_stats.items():
                if isinstance(_values, dict):
                    for _key, _value in _values.items():
                        _stats_data[f"current.{_category}.{_key}"] = _value
                else:
                    _stats_data[f"current.{_category}"] = _values
        
        if cumulative:
            _cumulative_stats = self.get_cumulative_stats()
            # Flatten the nested dictionaries with prefixes
            for _category, _values in _cumulative_stats.items():
                if isinstance(_values, dict):
                    for _key, _value in _values.items():
                        _stats_data[f"cumulative.{_category}.{_key}"] = _value
                else:
                    _stats_data[f"cumulative.{_category}"] = _values
        
        # Add timestamp and batch info
        _timestamp = datetime.now().isoformat()
        _stats_data["timestamp"] = _timestamp
        _stats_data["batch_number"] = self.batch_count
        
        # Check if file exists to determine if headers are needed
        _file_exists = os.path.isfile(filename) and os.path.getsize(filename) > 0
        
        if transpose:
            # Handle transposed format (statistics as rows, batches as columns)
            # Read existing data if we're appending
            _existing_data = {}
            if _file_exists and append:
                try:
                    with open(filename, 'r', newline='') as csvfile:
                        _reader = csv.DictReader(csvfile)
                        for _row in _reader:
                            _stat_name = _row.get('statistic', '')
                            if _stat_name:
                                _existing_data[_stat_name] = _row
                except Exception as e:
                    logger.warning(f"Could not read existing CSV for transpose: {e}")
                    _existing_data = {}
            
            # Create a new dictionary with statistic names as keys
            _transposed_data = {}
            for _stat_name, _value in _stats_data.items():
                if _stat_name in _existing_data:
                    # Update existing row
                    _row_data = _existing_data[_stat_name]
                else:
                    # Create new row
                    _row_data = {'statistic': _stat_name}
                
                # Add current batch value with timestamp as column
                _batch_col = f"batch_{self.batch_count}_{_timestamp[:10]}"
                _row_data[_batch_col] = _value
                _transposed_data[_stat_name] = _row_data
            
            # Write the transposed data
            if _transposed_data:
                # Determine all column names across all rows
                _all_columns = set(['statistic'])
                for _row_data in _transposed_data.values():
                    _all_columns.update(_row_data.keys())
                
                _fieldnames = ['statistic'] + sorted([col for col in _all_columns if col != 'statistic'])
                
                # Write to CSV
                _mode = 'w'  # Always write the full file in transposed mode
                with open(filename, _mode, newline='') as csvfile:
                    _writer = csv.DictWriter(csvfile, fieldnames=_fieldnames)
                    _writer.writeheader()
                    
                    # Sort by statistic name for consistency
                    for _stat_name in sorted(_transposed_data.keys()):
                        _writer.writerow(_transposed_data[_stat_name])
        else:
            # Standard format (each batch is a row)
            _mode = 'a' if append and _file_exists else 'w'
            
            with open(filename, _mode, newline='') as csvfile:
                # Use all keys as fieldnames to ensure consistent column order
                _fieldnames = sorted(_stats_data.keys())
                
                _writer = csv.DictWriter(csvfile, fieldnames=_fieldnames)
                
                # Write header if needed (new file or overwrite mode)
                if _mode == 'w':
                    _writer.writeheader()
                
                # Write the row
                _writer.writerow(_stats_data)