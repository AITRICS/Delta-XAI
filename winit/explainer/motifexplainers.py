from __future__ import annotations

import itertools
from typing import Dict, List, Set, Tuple, Optional
from dataclasses import dataclass, field
from collections import defaultdict
import pathlib

import numpy as np
import torch
from torch.utils.data import DataLoader

from winit.explainer.explainers import BaseExplainer
from winit.explainer.explainers import GradientShapEnsembleExplainer


class DTWCalculator:
    def __init__(
        self,
        normalize: bool = True,
        window: Optional[int] = None,
        use_mask: bool = True,
    ):
        self.normalize = normalize
        self.window = window  # For Sakoe-Chiba band constraint
        self.use_mask = use_mask

    def compute_distance(
        self,
        seq1: torch.Tensor,
        seq2: torch.Tensor,
        mask1: Optional[torch.Tensor] = None,
        mask2: Optional[torch.Tensor] = None,
    ) -> float:
        """
        Compute DTW distance considering irregular sampling

        Args:
            seq1, seq2: Value sequences
            mask1, mask2: Binary masks indicating valid measurements
        """
        # Handle masks if provided
        if self.use_mask and (mask1 is not None) and (mask2 is not None):
            # Extract valid observations
            valid1 = seq1[mask1.bool()]
            valid2 = seq2[mask2.bool()]

            if len(valid1) == 0 or len(valid2) == 0:
                return float("inf")
        else:
            valid1, valid2 = seq1, seq2

        # Compute cost matrix
        cost_matrix = self._compute_cost_matrix(valid1, valid2)

        # Apply window constraint if specified
        if self.window is not None:
            cost_matrix = self._apply_window_constraint(cost_matrix)

        # Compute accumulated cost matrix
        acc_cost_matrix = self._compute_accumulated_cost(cost_matrix)

        # Get DTW distance
        distance = acc_cost_matrix[-1, -1]

        # Normalize if requested
        if self.normalize:
            distance = distance / (len(valid1) + len(valid2))

        return distance

    def _compute_cost_matrix(
        self, seq1: torch.Tensor, seq2: torch.Tensor
    ) -> torch.Tensor:
        """Compute pairwise cost matrix"""
        n, m = len(seq1), len(seq2)
        cost_matrix = torch.zeros((n + 1, m + 1))
        cost_matrix[0, :] = float("inf")
        cost_matrix[:, 0] = float("inf")
        cost_matrix[0, 0] = 0

        # Compute pairwise distances
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                cost = (seq1[i - 1] - seq2[j - 1]).abs()
                cost_matrix[i, j] = cost

        return cost_matrix

    def _apply_window_constraint(self, cost_matrix: torch.Tensor) -> torch.Tensor:
        """Apply Sakoe-Chiba band constraint"""
        n, m = cost_matrix.shape
        for i in range(1, n):
            for j in range(1, m):
                if abs(i - j) > self.window:
                    cost_matrix[i, j] = float("inf")
        return cost_matrix

    def _compute_accumulated_cost(self, cost_matrix: torch.Tensor) -> torch.Tensor:
        """Compute accumulated cost matrix using dynamic programming"""
        n, m = cost_matrix.shape
        acc_cost_matrix = cost_matrix.clone()

        # Dynamic programming
        for i in range(1, n):
            for j in range(1, m):
                acc_cost_matrix[i, j] += min(
                    acc_cost_matrix[i - 1, j],  # Insertion
                    acc_cost_matrix[i, j - 1],  # Deletion
                    acc_cost_matrix[i - 1, j - 1],  # Match
                )

        return acc_cost_matrix

    def get_warping_path(self, acc_cost_matrix: torch.Tensor) -> List[Tuple[int, int]]:
        """Get optimal warping path from accumulated cost matrix"""
        i, j = acc_cost_matrix.shape[0] - 1, acc_cost_matrix.shape[1] - 1
        path = [(i, j)]

        while i > 0 and j > 0:
            candidates = [
                (i - 1, j - 1),  # Match
                (i - 1, j),  # Insertion
                (i, j - 1),  # Deletion
            ]

            costs = [acc_cost_matrix[i, j] for i, j in candidates]
            i, j = candidates[np.argmin(costs)]
            path.append((i, j))

        path.append((0, 0))
        return path[::-1]


@dataclass
class TemporalMotif:
    pattern: torch.Tensor
    mask: torch.Tensor
    frequency: int
    importance_score: float
    instances: List[Dict] = field(default_factory=list)
    
    # Pattern characteristics
    sampling_pattern: Dict = field(default_factory=dict)
    feature_interactions: Dict[int, float] = field(default_factory=dict)
    outcome_distribution: Dict = field(default_factory=lambda: defaultdict(int))

    # Value-based importance
    value_importance: float = 0.0
    temporal_importance: float = 0.0
    outcome_importance: float = 0.0

    def compute_sampling_pattern(self):
        """Extract and analyze temporal sampling pattern"""
        valid_indices = torch.where(self.mask)[0]
        gaps = valid_indices[1:] - valid_indices[:-1]

        self.sampling_pattern = {
            "gaps": gaps,
            "density": self.mask.float().mean().item(),
            "regularity": self._compute_gap_regularity(gaps),
            "pattern": self._classify_sampling_pattern(gaps),
        }

    def _compute_gap_regularity(self, gaps: torch.Tensor) -> float:
        """Compute how regular the sampling pattern is"""
        if len(gaps) <= 1:
            return 1.0
        return 1.0 / (gaps.std().item() + 1e-6)

    def _classify_sampling_pattern(self, gaps: torch.Tensor) -> str:
        """Classify the sampling pattern type"""
        if len(gaps) == 0:
            return "single"

        mean_gap = gaps.float().mean().item()
        std_gap = gaps.float().std().item()

        if std_gap < 0.1 * mean_gap:
            return "regular"
        elif std_gap > mean_gap:
            return "irregular"
        else:
            return "semi-regular"

    def get_total_importance(self, weights: Dict[str, float]) -> float:
        """Compute weighted total importance"""
        return (
            weights["value"] * self.value_importance
            + weights["temporal"] * self.temporal_importance
            + weights["outcome"] * self.outcome_importance
        )


class MultiFeatureMotif(TemporalMotif):
    def __init__(
        self,
        patterns: Dict[int, torch.Tensor],  # feature_idx -> pattern
        masks: Dict[int, torch.Tensor],  # feature_idx -> mask
        frequency: int,
        feature_set: Set[int],  # Set of involved features
    ):
        super().__init__(
            pattern=patterns[list(feature_set)[0]],  # primary pattern
            mask=masks[list(feature_set)[0]],  # primary mask
            frequency=frequency,
        )
        self.patterns = patterns
        self.masks = masks
        self.feature_set = feature_set
        self.cross_feature_importance = 0.0  # Importance of feature interaction


class MotifDiscovery:
    def __init__(
        self,
        min_length: int = 3,
        max_length: int = 10,
        distance_threshold: float = 0.1,
        min_frequency: int = 5,
        temporal_weight: float = 0.3,
        batch_size: int = 1000,
    ):
        self.min_length = min_length
        self.max_length = max_length
        self.distance_threshold = distance_threshold
        self.min_frequency = min_frequency
        self.temporal_weight = temporal_weight
        self.batch_size = batch_size

    def discover_motifs(self, train_data, train_masks):
        """Main motif discovery process"""
        motifs = {}

        for length in range(self.min_length, self.max_length + 1):
            # Extract subsequences for current length
            subsequences = self._extract_subsequences_batch(
                train_data, train_masks, length
            )

            if len(subsequences) == 0:
                continue

            # Cluster subsequences efficiently
            cluster_labels = self._cluster_subsequences(subsequences)

            # Extract motifs from clusters
            length_motifs = self._extract_motifs(cluster_labels, subsequences)

            if length_motifs:
                motifs[length] = length_motifs

        return motifs

    def _extract_multi_feature_subsequences(
        self,
        train_data: torch.Tensor,
        train_masks: torch.Tensor,
        length: int,
        feature_window: int = 3,  # Number of features to consider together
    ):
        """Extract subsequences considering multiple features"""
        subsequences = []
        batch_size, n_features, seq_length = train_data.shape

        for b in range(batch_size):
            for start in range(seq_length - length + 1):
                # Consider all possible feature combinations
                for f_start in range(n_features - feature_window + 1):
                    feature_set = set(range(f_start, f_start + feature_window))

                    patterns = {}
                    masks = {}
                    valid = True

                    # Get sequences for each feature
                    for f in feature_set:
                        submask = train_masks[b, f, start : start + length]
                        if submask.sum() < self.min_length:
                            valid = False
                            break

                        patterns[f] = train_data[b, f, start : start + length]
                        masks[f] = submask

                    if valid:
                        subsequences.append(
                            {
                                "patterns": patterns,
                                "masks": masks,
                                "batch": b,
                                "feature_set": feature_set,
                                "start": start,
                            }
                        )

        return subsequences

    def _extract_subsequences_batch(self, train_data, train_masks, length):
        """Extract subsequences in a memory-efficient way"""
        subsequences = []
        batch_size, n_features, seq_length = train_data.shape

        for b in range(batch_size):
            for f in range(n_features):
                valid_start_indices = []

                # Find all valid starting points
                for start in range(seq_length - length + 1):
                    submask = train_masks[b, f, start : start + length]
                    if submask.sum() >= self.min_length:
                        valid_start_indices.append(start)

                # Process valid subsequences
                for start in valid_start_indices:
                    subsequences.append(
                        {
                            "sequence": train_data[b, f, start : start + length],
                            "mask": train_masks[b, f, start : start + length],
                            "batch": b,
                            "feature": f,
                            "start": start,
                        }
                    )

                # If subsequences list gets too large, yield batch
                if len(subsequences) >= self.batch_size:
                    subsequences_batch = subsequences
                    subsequences = []
                    return subsequences_batch

        return subsequences

    def _cluster_subsequences(self, subsequences):
        """Memory-efficient clustering using batch processing"""
        n_subsequences = len(subsequences)
        labels = np.full(n_subsequences, -1)
        current_label = 0

        # Process subsequences in batches
        for i in range(0, n_subsequences, self.batch_size):
            batch_start = i
            batch_end = min(i + self.batch_size, n_subsequences)
            batch = subsequences[batch_start:batch_end]

            # Find neighbors for current batch
            neighbors = self._find_neighbors_batch(
                batch, subsequences, self.distance_threshold
            )

            # Assign cluster labels
            for j, neighs in enumerate(neighbors):
                if labels[batch_start + j] == -1 and len(neighs) >= self.min_frequency:
                    current_label = self._expand_cluster(
                        batch_start + j, neighs, labels, current_label
                    )

        return labels

    def _extract_motifs(
        self, clusters: np.ndarray, subsequences: List[Dict]
    ) -> List[TemporalMotif]:
        """Extract representative motifs from clusters"""
        motifs = []

        for cluster_id in np.unique(clusters):
            if cluster_id == -1:  # Noise points
                continue

            cluster_indices = np.where(clusters == cluster_id)[0]
            if len(cluster_indices) < self.min_frequency:
                continue

            # Compute representative pattern
            cluster_seqs = [subsequences[i]["sequence"] for i in cluster_indices]
            cluster_masks = [subsequences[i]["mask"] for i in cluster_indices]

            rep_pattern = self._compute_representative_pattern(
                cluster_seqs, cluster_masks
            )

            importance = self._compute_motif_importance(
                cluster_seqs, cluster_masks, cluster_indices, subsequences
            )

            motif = TemporalMotif(
                pattern=rep_pattern,
                mask=cluster_masks[0],  # Use first mask as representative
                frequency=len(cluster_indices),
                importance_score=importance,
            )

            # Store instances
            for idx in cluster_indices:
                motif.instances.append(
                    {
                        "batch": subsequences[idx]["batch"],
                        "feature": subsequences[idx]["feature"],
                        "start": subsequences[idx]["start"],
                    }
                )

            motifs.append(motif)

        return motifs

    def compute_multi_feature_distance(
        self,
        seq1_dict: Dict[int, torch.Tensor],
        seq2_dict: Dict[int, torch.Tensor],
        mask1_dict: Dict[int, torch.Tensor],
        mask2_dict: Dict[int, torch.Tensor],
    ):
        """Compute distance between multi-feature sequences"""
        total_distance = 0.0
        feature_set = seq1_dict.keys()

        # Individual feature distances
        for f in feature_set:
            dist = self.compute_sequence_distance(
                seq1_dict[f], seq2_dict[f], mask1_dict[f], mask2_dict[f]
            )
            total_distance += dist

        # Cross-feature relationship distances
        for f1, f2 in itertools.combinations(feature_set, 2):
            cross_dist = self._compute_cross_feature_distance(
                seq1_dict[f1],
                seq1_dict[f2],
                seq2_dict[f1],
                seq2_dict[f2],
                mask1_dict[f1],
                mask1_dict[f2],
                mask2_dict[f1],
                mask2_dict[f2],
            )
            total_distance += cross_dist

        return total_distance

    def _compute_cross_feature_distance(
        self,
        seq1_f1: torch.Tensor,
        seq1_f2: torch.Tensor,
        seq2_f1: torch.Tensor,
        seq2_f2: torch.Tensor,
        mask1_f1: torch.Tensor,
        mask1_f2: torch.Tensor,
        mask2_f1: torch.Tensor,
        mask2_f2: torch.Tensor,
    ):
        """Compute distance between cross-feature relationships"""
        # Get correlations
        corr1 = self._compute_masked_correlation(seq1_f1, seq1_f2, mask1_f1, mask1_f2)
        corr2 = self._compute_masked_correlation(seq2_f1, seq2_f2, mask2_f1, mask2_f2)

        # Compare relationship patterns
        return abs(corr1 - corr2)

    def _compute_masked_correlation(
        self,
        seq1: torch.Tensor,
        seq2: torch.Tensor,
        mask1: torch.Tensor,
        mask2: torch.Tensor,
    ):
        """Compute correlation considering masks"""
        # Get common valid points
        common_mask = mask1 & mask2
        if common_mask.sum() < 2:
            return 0.0

        valid_seq1 = seq1[common_mask]
        valid_seq2 = seq2[common_mask]

        return torch.corrcoef(torch.stack([valid_seq1, valid_seq2]))[0, 1].item()

    def _find_neighbors_batch(self, batch, all_subsequences, eps):
        """Find neighbors for a batch of subsequences"""
        neighbors = []

        for seq in batch:
            # Find neighbors using distance threshold
            seq_neighbors = []
            for j, other_seq in enumerate(all_subsequences):
                if (
                    self.compute_sequence_distance(
                        seq["sequence"],
                        other_seq["sequence"],
                        seq["mask"],
                        other_seq["mask"],
                    )
                    < eps
                ):
                    seq_neighbors.append(j)
            neighbors.append(seq_neighbors)

        return neighbors

    def _expand_cluster(self, point_idx, neighbors, labels, current_label):
        """Expand cluster from seed point"""
        labels[point_idx] = current_label

        # Process all neighbors
        i = 0
        while i < len(neighbors):
            neighbor_idx = neighbors[i]
            if labels[neighbor_idx] == -1:
                labels[neighbor_idx] = current_label
            i += 1

        return current_label + 1

    def compute_sequence_distance(self, seq1, seq2, mask1, mask2):
        """Compute distance between two sequences considering both values and temporal gaps"""
        # Debug prints for input shapes
        print("\nSequence Distance Computation:")
        print(f"Original shapes:")
        print(f"seq1: {seq1.shape}, type: {type(seq1)}")
        print(f"seq2: {seq2.shape}, type: {type(seq2)}")
        print(f"mask1: {mask1.shape}, type: {type(mask1)}")
        print(f"mask2: {mask2.shape}, type: {type(mask2)}")
        print(f"Values:")
        print(f"seq1: {seq1}")
        print(f"seq2: {seq2}")
        print(f"mask1: {mask1}")
        print(f"mask2: {mask2}")

        # Convert to tensors if needed
        if not isinstance(seq1, torch.Tensor):
            seq1 = torch.tensor(seq1)
        if not isinstance(seq2, torch.Tensor):
            seq2 = torch.tensor(seq2)
        if not isinstance(mask1, torch.Tensor):
            mask1 = torch.tensor(mask1)
        if not isinstance(mask2, torch.Tensor):
            mask2 = torch.tensor(mask2)

        # Handle multidimensional inputs
        if len(seq1.shape) > 1:
            seq1 = seq1.flatten()
        if len(seq2.shape) > 1:
            seq2 = seq2.flatten()
        if len(mask1.shape) > 1:
            mask1 = mask1.flatten()
        if len(mask2.shape) > 1:
            mask2 = mask2.flatten()

        # Ensure same length
        min_length = min(seq1.shape[0], seq2.shape[0])
        seq1 = seq1[:min_length]
        seq2 = seq2[:min_length]
        mask1 = mask1[:min_length]
        mask2 = mask2[:min_length]

        print("\nAfter preprocessing:")
        print(f"seq1: {seq1.shape}")
        print(f"seq2: {seq2.shape}")
        print(f"mask1: {mask1.shape}")
        print(f"mask2: {mask2.shape}")

        try:
            # Get valid observations
            valid_indices1 = mask1.bool()
            valid_indices2 = mask2.bool()
            
            print("\nValid indices:")
            print(f"valid_indices1: {valid_indices1.shape}, sum: {valid_indices1.sum()}")
            print(f"valid_indices2: {valid_indices2.shape}, sum: {valid_indices2.sum()}")
            
            valid_seq1 = seq1[valid_indices1]
            valid_seq2 = seq2[valid_indices2]

            print("\nValid sequences:")
            print(f"valid_seq1: {valid_seq1.shape}")
            print(f"valid_seq2: {valid_seq2.shape}")

        except Exception as e:
            print(f"Error during masking: {str(e)}")
            return float('inf')

        if len(valid_seq1) == 0 or len(valid_seq2) == 0:
            return float('inf')

        # Compute distances
        try:
            # Value distance
            min_len = min(len(valid_seq1), len(valid_seq2))
            value_dist = torch.nn.functional.mse_loss(
                valid_seq1[:min_len], 
                valid_seq2[:min_len]
            ).item()

            # Temporal distance
            temporal_dist = self.compute_temporal_distance(mask1, mask2)

            total_dist = value_dist + self.temporal_weight * temporal_dist
            print(f"\nDistances: value={value_dist:.4f}, temporal={temporal_dist:.4f}, total={total_dist:.4f}")
            
            return total_dist

        except Exception as e:
            print(f"Error during distance computation: {str(e)}")
            return float('inf')

    def compute_temporal_distance(self, mask1, mask2):
        """
        Compute distance between temporal patterns of two masks

        Args:
            mask1 (torch.Tensor): First mask
            mask2 (torch.Tensor): Second mask

        Returns:
            float: Temporal distance between masks
        """
        # Get gaps between observations
        gaps1 = self._compute_gaps(mask1)
        gaps2 = self._compute_gaps(mask2)

        if len(gaps1) == 0 or len(gaps2) == 0:
            return float('inf')

        # Pad gaps to the same length if needed
        max_length = max(len(gaps1), len(gaps2))

        padded_gaps1 = torch.full((max_length,), 0, dtype=torch.float32)
        padded_gaps2 = torch.full((max_length,), 0, dtype=torch.float32)

        padded_gaps1[: len(gaps1)] = gaps1.float()
        padded_gaps2[: len(gaps2)] = gaps2.float()

        # Compute mean absolute difference
        return torch.mean(torch.abs(padded_gaps1 - padded_gaps2)).item()

    def _compute_gaps(self, mask):
        """Compute temporal gaps between observations"""
        # Find positions of valid observations
        valid_indices = torch.where(mask)[0]

        if len(valid_indices) <= 1:
            return torch.tensor([])

        # Compute gaps between consecutive observations
        return valid_indices[1:] - valid_indices[:-1]


    def _compute_representative_pattern(self, cluster_seqs, cluster_masks):
        """
        Compute a representative pattern for a cluster of subsequences

        Args:
            cluster_seqs (List[torch.Tensor]): List of sequences in the cluster
            cluster_masks (List[torch.Tensor]): Corresponding masks for the sequences

        Returns:
            torch.Tensor: Representative pattern for the cluster
        """
        # Convert to tensor for easier processing
        seqs_tensor = torch.stack(cluster_seqs)
        masks_tensor = torch.stack(cluster_masks)

        # Compute completeness of each sequence (proportion of valid observations)
        sequence_completeness = masks_tensor.float().mean(dim=1)

        # Normalize weights so they sum to 1
        weights = sequence_completeness / sequence_completeness.sum()

        # Compute weighted average of sequences
        weighted_seqs = seqs_tensor * masks_tensor.float() * weights[:, None, None]

        # Compute the representative pattern
        rep_pattern = weighted_seqs.sum(dim=0)

        return rep_pattern

    def _compute_motif_importance(
        self, 
        cluster_seqs, 
        cluster_masks, 
        cluster_indices, 
        subsequences
    ):
        """
        Compute the importance score for a motif

        Args:
            cluster_seqs (List[torch.Tensor]): Sequences in the cluster
            cluster_masks (List[torch.Tensor]): Masks for the sequences
            cluster_indices (np.ndarray): Indices of sequences in the cluster
            subsequences (List[Dict]): Original subsequence data

        Returns:
            float: Importance score of the motif
        """
        # Compute average sequence completeness
        completeness = torch.stack(cluster_masks).float().mean()

        # Use cluster size as a measure of frequency
        frequency_score = len(cluster_indices)

        # Compute pattern consistency
        pattern_consistency = self._compute_pattern_consistency(cluster_seqs, cluster_masks)

        # Compute temporal regularity
        temporal_regularity = self._compute_temporal_regularity(cluster_masks)

        # Combine all factors
        importance_score = (
            completeness.item() * 
            frequency_score * 
            pattern_consistency * 
            temporal_regularity
        )

        return importance_score

    def _compute_pattern_consistency(self, sequences, masks):
        """Compute how consistent the pattern is across instances"""
        if not sequences:
            return 0.0
            
        # Stack sequences and masks
        seqs_tensor = torch.stack(sequences)
        masks_tensor = torch.stack(masks)
        
        # Get valid values only
        valid_values = seqs_tensor[masks_tensor.bool()]
        
        if len(valid_values) == 0:
            return 0.0
            
        # Compute coefficient of variation (inverse, so higher is better)
        mean = valid_values.mean()
        std = valid_values.std()
        
        if mean == 0:
            return 0.0
            
        cv = std / abs(mean)
        consistency = 1 / (1 + cv)
        
        return consistency.item()

    def _compute_temporal_regularity(self, masks):
        """Compute how regular the temporal sampling pattern is"""
        if not masks:
            return 0.0
            
        # Compute gaps for each sequence
        all_gaps = []
        for mask in masks:
            gaps = self._compute_gaps(mask)
            if len(gaps) > 0:
                all_gaps.append(gaps)
        
        if not all_gaps:
            return 0.0
            
        # Stack all gaps
        gaps_tensor = torch.cat(all_gaps)
        
        # Compute coefficient of variation of gaps (inverse, so higher is better)
        mean_gap = gaps_tensor.float().mean()
        std_gap = gaps_tensor.float().std()
        
        if mean_gap == 0:
            return 0.0
            
        cv = std_gap / mean_gap
        regularity = 1 / (1 + cv)
        
        return regularity.item()


class MotifExplainer(BaseExplainer):
    def __init__(
        self,
        device,
        num_features: int,
        data_name: str,
        path: pathlib.Path,
        train_loader: Optional[DataLoader] = None,
        feature_names: Optional[List[str]] = None,  # Add this
        **kwargs,
    ):
        super().__init__(device)
        self.device = device
        self.num_features = num_features
        self.motif_discoverer = MotifDiscovery()
        self.data_name = data_name
        self.path = path
        self.train_loader = train_loader
        self.feature_names = feature_names  # Store feature names
        self.kwargs = kwargs
        self.explainer = None

        # Initialize visualizer
        self.visualizer = MotifVisualizer(save_dir=path / "motifs" / data_name)

        self.discovered_motifs = {}
        if train_loader is not None:
            self._discover_training_motifs(train_loader)

    def _discover_training_motifs(self, train_loader: DataLoader):
        """Discover motifs from training data"""
        train_data = torch.stack([x[0] for x in train_loader.dataset])
        train_masks = torch.stack([x[2] for x in train_loader.dataset])

        # Discover motifs
        self.discovered_motifs = self.motif_discoverer.discover_motifs(
            train_data, train_masks
        )

        # Save and visualize discovered motifs
        # self.visualizer.save_motifs(
        #     self.discovered_motifs, feature_names=self.feature_names
        # )

    def set_model(self, model, set_eval=True):
        super().set_model(model, set_eval=set_eval)
        self.explainer = GradientShapEnsembleExplainer(
            self.device,
            self.num_features,
            self.data_name,
            path=self.path,
            train_loader=self.train_loader,
            **self.kwargs,
        )
        self.explainer.set_model(model, set_eval=set_eval)

    def attribute(self, x: torch.Tensor, mask: torch.Tensor) -> np.ndarray:
        """Compute enhanced attribution scores"""
        # Get base attribution
        base_attribution = self.explainer.attribute(x, mask)

        # Enhance with motif-based attribution
        enhanced_attribution = self._enhance_attribution(x, mask, base_attribution)

        return enhanced_attribution

    def _enhance_attribution(
        self, x: torch.Tensor, mask: torch.Tensor, base_attribution: np.ndarray
    ) -> np.ndarray:
        """Enhance base attribution with motif information"""
        enhanced_attribution = base_attribution.copy()

        for length, motifs in self.discovered_motifs.items():
            for motif in motifs:
                # Find matches in current sequence
                matches = self._find_motif_matches(x, mask, motif)

                # Enhance attribution based on matches
                for match in matches:
                    start_idx = match["start"]
                    feature_idx = match["feature"]

                    # Enhance attribution scores for matched region
                    enhancement = motif.importance_score * self._compute_match_quality(
                        x[:, feature_idx, start_idx : start_idx + length],
                        mask[:, feature_idx, start_idx : start_idx + length],
                        motif,
                    )

                    enhanced_attribution[
                        :, feature_idx, start_idx : start_idx + length
                    ] += enhancement

        return enhanced_attribution

    def _find_motif_matches(self, x, mask, motif):
        """Find matches of a motif in the current sequence"""
        print(f"\nFinding matches:")
        print(f"Input x shape: {x.shape}")
        print(f"Input mask shape: {mask.shape}")
        print(f"Motif pattern shape: {motif.pattern.shape}")
        print(f"Motif mask shape: {motif.mask.shape}")

        matches = []
        batch_size, n_features, seq_length = x.shape
        motif_length = motif.pattern.shape[0]

        for b in range(batch_size):
            for f in range(n_features):
                for start in range(seq_length - motif_length + 1):
                    subseq = x[b, f, start:start + motif_length]
                    submask = mask[b, f, start:start + motif_length]

                    print(f"\nSubsequence check:")
                    print(f"subseq shape: {subseq.shape}")
                    print(f"submask shape: {submask.shape}")
                    print(f"motif pattern shape: {motif.pattern.shape}")
                    print(f"motif mask shape: {motif.mask.shape}")

                    if submask.sum() >= self.motif_discoverer.min_length:
                        try:
                            distance = self.motif_discoverer.compute_sequence_distance(
                                subseq,
                                motif.pattern,
                                submask,
                                motif.mask
                            )

                            if distance < self.motif_discoverer.distance_threshold:
                                matches.append({
                                    "batch": b,
                                    "feature": f,
                                    "start": start,
                                    "distance": distance,
                                })
                        except Exception as e:
                            print(f"Error during distance computation:")
                            print(f"At batch {b}, feature {f}, start {start}")
                            raise

        return matches

    def get_name(self):
        return "motif_enhanced_attribution"


class MotifVisualizer:
    def __init__(self, save_dir: pathlib.Path):
        self.save_dir = save_dir
        self.save_dir.mkdir(parents=True, exist_ok=True)

    def save_motifs(
        self,
        motifs: Dict[int, List[TemporalMotif]],
        feature_names: Optional[List[str]] = None,
    ):
        """Save motifs with visualizations and metadata"""
        import matplotlib.pyplot as plt
        import json
        from datetime import datetime

        # Create timestamp directory
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_path = self.save_dir / timestamp
        save_path.mkdir(parents=True, exist_ok=True)

        # Save metadata
        metadata = {
            "timestamp": timestamp,
            "total_motifs": sum(len(motifs_list) for motifs_list in motifs.values()),
            "length_distribution": {k: len(v) for k, v in motifs.items()},
        }

        with open(save_path / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)

        # Save each motif
        for length, motifs_list in motifs.items():
            length_dir = save_path / f"length_{length}"
            length_dir.mkdir(exist_ok=True)

            for idx, motif in enumerate(motifs_list):
                motif_dir = length_dir / f"motif_{idx}"
                motif_dir.mkdir(exist_ok=True)

                # Save visualization
                self._visualize_motif(
                    motif,
                    feature_names=feature_names,
                    save_path=motif_dir / "visualization.png",
                )

                # Save motif data
                motif_data = {
                    "frequency": motif.frequency,
                    "importance_score": motif.importance_score,
                    "sampling_pattern": motif.sampling_pattern,
                    "feature_interactions": {
                        str(k): float(v) for k, v in motif.feature_interactions.items()
                    },
                    "outcome_distribution": {
                        str(k): int(v) for k, v in motif.outcome_distribution.items()
                    },
                    "instances": motif.instances,
                }

                with open(motif_dir / "info.json", "w") as f:
                    json.dump(motif_data, f, indent=2)

                # Save tensor data
                torch.save(
                    {"pattern": motif.pattern, "mask": motif.mask},
                    motif_dir / "tensors.pt",
                )

    def _visualize_motif(
        self,
        motif: TemporalMotif,
        feature_names: Optional[List[str]] = None,
        save_path: pathlib.Path = None,
        show: bool = False,
    ):
        """Create visualization for a motif"""
        import matplotlib.pyplot as plt
        import seaborn as sns

        plt.figure(figsize=(15, 10))

        # Create subplots
        gs = plt.GridSpec(3, 2)

        # 1. Pattern visualization
        ax1 = plt.subplot(gs[0, :])
        self._plot_pattern(ax1, motif, feature_names)

        # 2. Sampling pattern
        ax2 = plt.subplot(gs[1, 0])
        self._plot_sampling_pattern(ax2, motif)

        # 3. Feature interactions
        ax3 = plt.subplot(gs[1, 1])
        self._plot_feature_interactions(ax3, motif, feature_names)

        # 4. Outcome distribution
        ax4 = plt.subplot(gs[2, 0])
        self._plot_outcome_distribution(ax4, motif)

        # 5. Instance examples
        ax5 = plt.subplot(gs[2, 1])
        self._plot_instance_examples(ax5, motif)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path)
        if show:
            plt.show()
        plt.close()

    def _plot_pattern(self, ax, motif: TemporalMotif, feature_names: Optional[List[str]]):
        """Plot the motif pattern"""
        # First, analyze the shapes
        pattern_shape = motif.pattern.shape  # [time_steps, features] or [time_steps]
        time_steps = pattern_shape[0]
        n_features = pattern_shape[1] if len(pattern_shape) > 1 else 1
        
        # Create time points array
        time_points = np.arange(time_steps)
        
        # Ensure mask is same length as pattern
        valid_mask = motif.mask[:time_steps] if len(motif.mask) > time_steps else motif.mask
        valid_points = np.where(valid_mask)[0]
        
        # Plot each feature dimension
        for dim in range(n_features):
            # Get the pattern for this dimension
            if n_features > 1:
                pattern = motif.pattern[:, dim]
            else:
                pattern = motif.pattern
                
            # Plot the main line
            ax.plot(time_points, pattern, alpha=0.3, 
                    label=f'Feature {dim}' if n_features > 1 else 'Pattern')
            
            # Plot valid points
            if len(valid_points) > 0:
                # Ensure we only use valid points within pattern length
                valid_indices = valid_points[valid_points < len(pattern)]
                ax.scatter(valid_indices, pattern[valid_indices], alpha=0.8)

        ax.set_title(f'Motif Pattern (Frequency: {motif.frequency})')
        ax.set_xlabel('Time')
        ax.set_ylabel('Value')
        
        if feature_names and n_features > 1:
            ax.legend(feature_names[:n_features])
        elif n_features > 1:
            ax.legend()

    def _plot_sampling_pattern(self, ax, motif: TemporalMotif):
        """Plot the sampling pattern characteristics"""
        for i, (name, value) in enumerate(motif.sampling_pattern.items()):
            if isinstance(value, (int, float)):
                ax.bar([i], [value], label=name)

        ax.set_title("Sampling Pattern")
        ax.set_xticks(range(len(motif.sampling_pattern)))
        ax.set_xticklabels(motif.sampling_pattern.keys(), rotation=45)

    def _plot_feature_interactions(
        self, ax, motif: TemporalMotif, feature_names: Optional[List[str]]
    ):
        """Plot feature interactions"""
        features = list(motif.feature_interactions.keys())
        values = list(motif.feature_interactions.values())

        if feature_names:
            features = [feature_names[f] for f in features]

        ax.bar(range(len(features)), values)
        ax.set_title("Feature Interactions")
        ax.set_xticks(range(len(features)))
        ax.set_xticklabels(features, rotation=45)

    def _plot_outcome_distribution(self, ax, motif: TemporalMotif):
        """Plot outcome distribution"""
        outcomes = list(motif.outcome_distribution.keys())
        counts = list(motif.outcome_distribution.values())

        ax.bar(outcomes, counts)
        ax.set_title("Outcome Distribution")
        ax.set_xlabel("Outcome")
        ax.set_ylabel("Count")

    def _plot_instance_examples(self, ax, motif: TemporalMotif):
        """Plot a few example instances"""
        # This would need actual data - placeholder for now
        ax.text(
            0.5,
            0.5,
            f"Found in {len(motif.instances)} instances",
            ha="center",
            va="center",
        )
        ax.set_title("Instance Information")