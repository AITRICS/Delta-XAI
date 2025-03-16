from __future__ import annotations

import random
import abc
import os
import pathlib
import pickle
from typing import List

import numpy as np
import torch
from sklearn.model_selection import KFold
from torch.utils.data import TensorDataset, DataLoader, Subset
import pandas as pd


class WinITDataset(abc.ABC):
    """
    Dataset abstract class that needed to run using our code.
    """

    def __init__(
        self,
        data_path: pathlib.Path,
        batch_size: int,
        testbs: int | None,
        deterministic: bool,
        cv_to_use: List[int] | int | None,
        seed: int | None,
    ):
        """
        Constructor

        Args:
            data_path:
                The path of the data.
            batch_size:
                The batch size of the train loader and valid loader.
            testbs:
                The batch size for the test loader.
            deterministic:
                Indicate whether deterministic algorithm is to be used. GLOBAL behaviour!
            cv_to_use:
                Indicate which cv to use. CV are from 0 to 4.
            seed:
                The random seed.

        """
        self.data_path = data_path
        self.train_loaders: List[DataLoader] | None = None
        self.valid_loaders: List[DataLoader] | None = None
        self.test_loader: DataLoader | None = None
        self.feature_size: int | None = None

        self.seed = seed
        self.batch_size = batch_size
        self.testbs = testbs
        self._cv_to_use = cv_to_use

        torch.set_printoptions(precision=8)
        np.random.seed(seed)
        torch.manual_seed(seed)

        if deterministic:
            torch.use_deterministic_algorithms(True, warn_only=True)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)
                torch.backends.cudnn.deterministic = True

    def _get_loaders(
        self,
        train_data: np.ndarray,
        train_label: np.ndarray,
        test_data: np.ndarray,
        test_label: np.ndarray,
        train_mask: np.ndarry = None,
        test_mask: np.ndarry = None,
    ):
        """
        Get the train loader, valid loader and the test loaders. The "train_data" and "train_label"
        will be split to be the training set and the validation set.

        Args:
            train_data:
                The train data
            train_label:
                The train label
            test_data:
                The test data
            test_label:
                The test label
        """
        feature_size = train_data.shape[1]
        num_timesteps = train_data.shape[2]
        train_tensor_dataset = TensorDataset(
            torch.Tensor(train_data),
            torch.Tensor(train_label),
            torch.Tensor(train_mask),
        )
        test_tensor_dataset = TensorDataset(
            torch.Tensor(test_data),
            torch.Tensor(test_label),
            torch.Tensor(test_mask),
        )

        kf = KFold(n_splits=5)
        train_loaders = []
        valid_loaders = []
        for train_indices, valid_indices in kf.split(train_data):
            train_subset = Subset(train_tensor_dataset, train_indices)
            valid_subset = Subset(train_tensor_dataset, valid_indices)
            train_loaders.append(DataLoader(train_subset, batch_size=self.batch_size))
            valid_loaders.append(DataLoader(valid_subset, batch_size=self.batch_size))
        testbs = self.testbs if self.testbs is not None else len(test_data)
        test_loader = DataLoader(test_tensor_dataset, batch_size=testbs)
        self.train_loaders = train_loaders
        self.valid_loaders = valid_loaders
        self.test_loader = test_loader
        self.feature_size = feature_size
        self.num_timesteps = num_timesteps

    @abc.abstractmethod
    def load_data(self) -> None:
        """
        Load the data from the file.
        """

    @abc.abstractmethod
    def get_name(self) -> str:
        """
        Return the name of the dataset.
        """

    @property
    @abc.abstractmethod
    def data_type(self) -> str:
        """
        Return the type of the dataset. (Not currently used)
        """

    @property
    @abc.abstractmethod
    def num_classes(self) -> int:
        """
        Return the number of classes
        """

    def num_cv(self) -> int:
        """
        Return the total number of CV
        """
        if self.train_loaders is None:
            return 0
        return len(self.train_loaders)

    def cv_to_use(self) -> List[int]:
        """
        Return a list of CV to use.
        """
        if self.train_loaders is None:
            return [0]
        num_cv = self.num_cv()
        if self._cv_to_use is None:
            return list(range(num_cv))
        if isinstance(self._cv_to_use, int) and 0 <= self._cv_to_use < num_cv:
            return [self._cv_to_use]
        if isinstance(self._cv_to_use, list) and all(
            0 <= c < num_cv for c in self._cv_to_use
        ):
            return self._cv_to_use
        raise ValueError("CV to use range is invalid.")

    def get_train_loader(self, cv: int) -> DataLoader | None:
        """
        Get the train loader to the corresponding CV.
        """
        if self.train_loaders is None:
            return None
        return self.train_loaders[cv]

    def get_valid_loader(self, cv: int) -> DataLoader | None:
        """
        Get the valid loader to the corresponding CV.
        """
        if self.valid_loaders is None:
            return None
        return self.valid_loaders[cv]

    def get_test_loader(self) -> DataLoader | None:
        """
        Return the test loader.
        """
        return self.test_loader


class Mimic(WinITDataset):
    """
    The pre-processed Mimic mortality dataset.
    Num Features = 31, Num Times = 48, Num Classes = 1
    """

    def __init__(
        self,
        data_path: pathlib.Path = pathlib.Path("./data/"),
        batch_size: int = 100,
        testbs: int | None = None,
        deterministic: bool = False,
        file_name: str = "patient_vital_preprocessed_mask_reversed.pkl",
        cv_to_use: List[int] | int | None = None,
        seed: int | None = 1234,
    ):
        super().__init__(data_path, batch_size, testbs, deterministic, cv_to_use, seed)
        self.file_name = file_name

    def load_data(self, train_ratio=0.8):
        with (self.data_path / self.file_name).open("rb") as f:
            data = pickle.load(f)
        feature_size = len(data[0][0])

        n_train = int(train_ratio * len(data))

        X = np.array([datum[0] for datum in data])
        train_data = X[0:n_train]
        test_data = X[n_train:]
        train_label = np.array([datum[1] for datum in data[0:n_train]])
        test_label = np.array([datum[1] for datum in data[n_train:]])
        train_mask = np.array([datum[3] for datum in data[0:n_train]])
        test_mask = np.array([datum[3] for datum in data[n_train:]])

        print(f"{train_mask.shape=}")
        print(f"{test_mask.shape=}")

        train_data, test_data = self.normalize(train_data, test_data, feature_size)
        self._get_loaders(
            train_data, train_label, test_data, test_label, train_mask, test_mask
        )

    @staticmethod
    def normalize(train_data, test_data, feature_size):
        d = np.stack(train_data, axis=0)
        num_timesteps = train_data.shape[1]

        feature_means = np.mean(d.reshape(-1, feature_size), axis=0)
        feature_std = np.std(d.reshape(-1, feature_size), axis=0)

        feature_means = feature_means[None, None, :]
        feature_std = feature_std[None, None, :]

        np.seterr(divide="ignore", invalid="ignore")
        train_data = np.where(
            feature_std == 0,
            train_data - feature_means,
            (train_data - feature_means) / feature_std,
        )
        test_data = np.where(
            feature_std == 0,
            test_data - feature_means,
            (test_data - feature_means) / feature_std,
        )
        return train_data, test_data

    def get_name(self) -> str:
        return "mimic"

    @property
    def data_type(self) -> str:
        return "mimic"

    @property
    def num_classes(self) -> int:
        return 1


class SimulatedData(WinITDataset, abc.ABC):
    """
    An abstract class for simulated data.
    """

    def __init__(
        self,
        data_path: pathlib.Path,
        batch_size: int,
        testbs: int | None,
        deterministic: bool,
        file_name_prefix: str,
        ground_truth_prefix: str,
        cv_to_use: List[int] | int | None,
        seed: int | None,
    ):
        """
        Constructor

        Args:
            data_path:
                The path of the data.
            batch_size:
                The batch size of the train loader and valid loader.
            testbs:
                The batch size for the test loader.
            deterministic:
                Indicate whether deterministic algorithm is to be used. GLOBAL behaviour!
            file_name_prefix:
                The file name prefix for the train and the test data. The names of the files will
                be [PREFIX]x_train.pkl, [PREFIX]y_train.pkl, [PREFIX]x_test.pkl and
                [PREFIX]y_test.pkl.
            ground_truth_prefix:
                The ground truth importance file prefix. The file name will be [PREFIX]_test.pkl
            cv_to_use:
                Indicate which cv to use. CV are from 0 to 4.
            seed:
                The random seed.
        """
        super().__init__(data_path, batch_size, testbs, deterministic, cv_to_use, seed)
        self.file_name_prefix = file_name_prefix
        self.ground_truth_prefix = ground_truth_prefix

    def load_data(self) -> None:
        with (self.data_path / f"{self.file_name_prefix}x_train.pkl").open("rb") as f:
            train_data = pickle.load(f)
        with (self.data_path / f"{self.file_name_prefix}y_train.pkl").open("rb") as f:
            train_label = pickle.load(f)
        with (self.data_path / f"{self.file_name_prefix}x_test.pkl").open("rb") as f:
            test_data = pickle.load(f)
        with (self.data_path / f"{self.file_name_prefix}y_test.pkl").open("rb") as f:
            test_label = pickle.load(f)

        rng = np.random.default_rng(seed=self.seed)
        perm = rng.permutation(train_data.shape[0])
        train_data = train_data[perm]
        train_label = train_label[perm]

        self._get_loaders(train_data, train_label, test_data, test_label)

    @property
    def num_classes(self) -> int:
        return 1

    def load_ground_truth_importance(self) -> np.ndarray:
        with open(
            os.path.join(self.data_path, self.ground_truth_prefix + "_test.pkl"), "rb"
        ) as f:
            gt = pickle.load(f)
        return gt


class SimulatedState(SimulatedData):
    """
    Simulated State data
    """

    def __init__(
        self,
        data_path: pathlib.Path = pathlib.Path("./data/simulated_state_data"),
        batch_size: int = 100,
        testbs: int | None = None,
        deterministic: bool = False,
        file_name_prefix: str = "state_dataset_",
        ground_truth_prefix: str = "state_dataset_importance",
        cv_to_use: List[int] | int | None = None,
        seed: int | None = 1234,
    ):
        super().__init__(
            data_path,
            batch_size,
            testbs,
            deterministic,
            file_name_prefix,
            ground_truth_prefix,
            cv_to_use,
            seed,
        )

    def get_name(self) -> str:
        return "simulated_state"

    @property
    def data_type(self) -> str:
        return "state"


class SimulatedSwitch(SimulatedData):
    """
    Simulated Switch data
    """

    def __init__(
        self,
        data_path: pathlib.Path = pathlib.Path("./data/simulated_switch_data"),
        batch_size: int = 100,
        testbs: int | None = None,
        deterministic: bool = False,
        file_name_prefix: str = "state_dataset_",
        ground_truth_prefix: str = "state_dataset_importance",
        cv_to_use: List[int] | int | None = None,
        seed: int | None = 1234,
    ):
        super().__init__(
            data_path,
            batch_size,
            testbs,
            deterministic,
            file_name_prefix,
            ground_truth_prefix,
            cv_to_use,
            seed,
        )

    def get_name(self) -> str:
        return "simulated_switch"

    @property
    def data_type(self) -> str:
        return "switch"


class SimulatedSpike(SimulatedData):
    """
    Simulated Spike data, with possible delay involved.
    """

    def __init__(
        self,
        data_path: pathlib.Path = None,
        batch_size: int = 100,
        testbs: int | None = None,
        deterministic: bool = False,
        file_name_prefix: str = "",
        ground_truth_prefix: str = "gt",
        delay: int = 0,
        cv_to_use: List[int] | int | None = None,
        seed: int | None = 1234,
    ):
        if delay > 0:
            data_path = pathlib.Path(f"./data/simulated_spike_data_delay_{delay}")
        elif delay == 0:
            data_path = pathlib.Path("./data/simulated_spike_data")
        else:
            raise ValueError("delay must be non-negative.")
        self.delay = delay

        super().__init__(
            data_path,
            batch_size,
            testbs,
            deterministic,
            file_name_prefix,
            ground_truth_prefix,
            cv_to_use,
            seed,
        )

    def get_name(self) -> str:
        if self.delay == 0:
            return "simulated_spike"
        return f"simulated_spike_delay_{self.delay}"

    @property
    def data_type(self) -> str:
        return "spike"


class Mimic3o(WinITDataset):
    def __init__(
        self,
        args,
        data_path,
        batch_size=100,
        testbs=None,
        deterministic=False,
        cv_to_use=None,
        seed=None
    ):
        super().__init__(
            data_path=data_path,
            batch_size=batch_size,
            testbs=testbs,
            deterministic=deterministic,
            cv_to_use=cv_to_use,
            seed=seed,
        )
        self.args = args
        self.feature_size = 42
        self.num_timesteps = 48

        print(f"{cv_to_use=}")
        print(f"{self.cv_to_use=}")

    def __len__(self):
        return len(self._data_list)

    def __getitem__(self, index):
        pid = self._pid_list[index]
        label = self._label_list[index]
        data = self._data_list[index]
        return pid, data, label

    @property
    def num_classes(self) -> int:
        return 1

    @property
    def data_type(self) -> str:
        return "mimic3o"

    def get_name(self) -> str:
        return "mimic3o"

    def load_data(self):
        test_data_pkl = pickle.load(open(os.path.join(self.data_path, "test.pkl"), 'rb'))

        # # Load data from pickle file
        # mini_data_path = os.path.join(self.data_path, "mini_dataset.pkl")
        # if os.path.exists(mini_data_path):
        #     with open(mini_data_path, 'rb') as f:
        #         test_data_pkl = pickle.load(f)
        # else:
        #     with open(os.path.join(self.data_path, "test.pkl"), 'rb') as _f:
        #         test_data_pkl = pickle.load(_f)

        #     pids = np.array(test_data_pkl['pid'])
        #     data = np.array(test_data_pkl['data'])
        #     mask = np.array(test_data_pkl['mask'])
        #     labels = np.array(test_data_pkl['label'])

        #     positive_indices = np.where(labels == 1)[0][:10]
        #     negative_indices = np.where(labels == 0)[0][:10]
        #     selected_indices = np.concatenate((positive_indices, negative_indices))

        #     mini_data = {
        #         'pid': pids[selected_indices],
        #         'data': data[selected_indices],
        #         'mask': mask[selected_indices],
        #         'label': labels[selected_indices],
        #     }            
        #     with open(mini_data_path, 'wb') as f:
        #         pickle.dump(mini_data, f)
        #     test_data_pkl = mini_data

        # Extract data from pickle
        # test_pid_list = test_data_pkl['pid']
        test_data_list = np.array(test_data_pkl['data'])
        test_mask_list = np.array(test_data_pkl['mask'])
        test_label_list = np.array(test_data_pkl['label'])
        
        # Print statistics about the test data
        print(f"Test data shape: {test_data_list.shape}")
        print(f"Test mask shape: {test_mask_list.shape}")
        print(f"Test label shape: {test_label_list.shape}")
        print(f"Positive samples: {np.sum(test_label_list == 1)}")
        print(f"Negative samples: {np.sum(test_label_list == 0)}")
        
        # Create a histogram of mask counts
        try:
            import matplotlib.pyplot as plt
            
            # Create output directory for plots if it doesn't exist
            plot_dir = os.path.join(self.data_path, "feature_histograms")
            os.makedirs(plot_dir, exist_ok=True)
            
            # Count the number of observed features for each time step of each instance
            num_instances, num_timesteps, num_features = test_mask_list.shape
            mask_counts = np.sum(test_mask_list, axis=2)  # Sum over features
            
            # Only consider the last time step for each instance
            last_timestep_counts = []
            
            for i in range(num_instances):
                # Find the last non-zero mask count for this instance
                non_zero_indices = np.where(mask_counts[i] > 0)[0]
                if len(non_zero_indices) > 0:
                    # Get the last non-zero time step
                    last_non_zero = non_zero_indices[-1]
                    last_timestep_counts.append(mask_counts[i, last_non_zero])
            
            # Convert to numpy array
            last_timestep_counts = np.array(last_timestep_counts)
            
            print(f"Total instances: {num_instances}")
            print(f"Instances with at least one non-zero time step: {len(last_timestep_counts)}")
            
            # Calculate statistics on last time step counts
            if len(last_timestep_counts) > 0:
                min_val = np.min(last_timestep_counts)  # 0%
                q1 = np.percentile(last_timestep_counts, 25)  # 25%
                median = np.median(last_timestep_counts)  # 50%
                q3 = np.percentile(last_timestep_counts, 75)  # 75%
                max_val = np.max(last_timestep_counts)  # 100%
                mean_val = np.mean(last_timestep_counts)  # Mean
                
                # Count occurrences of each value
                max_count = int(np.max(last_timestep_counts))
                count_values = np.arange(1, max_count + 1)  # 1, 2, ..., max_count (exclude 0)
                count_frequencies = np.zeros(max_count, dtype=int)
                
                for count in last_timestep_counts:
                    count_idx = int(count) - 1  # Adjust index (1 -> idx 0)
                    if count_idx >= 0:  # Should always be true since we excluded zeros
                        count_frequencies[count_idx] += 1
                
                # Create bar chart
                plt.figure(figsize=(12, 8))
                bars = plt.bar(count_values, count_frequencies, width=0.8, align='center')
                plt.xlabel('Number of Observed Features')
                plt.ylabel('Frequency (Number of Instances)')
                plt.title('Distribution of Observed Features at Last Time Step')
                plt.grid(axis='y', alpha=0.75)
                
                # Set x-axis ticks to be integers
                plt.xticks(count_values)
                
                # If there are too many x-ticks, show only a subset
                if max_count > 20:
                    plt.xticks(np.arange(1, max_count + 1, 5))
                
                # Add vertical lines for the statistics
                plt.axvline(x=min_val, color='red', linestyle='--', alpha=0.7)
                plt.axvline(x=q1, color='orange', linestyle='--', alpha=0.7)
                plt.axvline(x=median, color='green', linestyle='--', alpha=0.7)
                plt.axvline(x=q3, color='purple', linestyle='--', alpha=0.7)
                plt.axvline(x=max_val, color='brown', linestyle='--', alpha=0.7)
                plt.axvline(x=mean_val, color='blue', linestyle='-', alpha=0.7)
                
                # Add legend with statistics
                legend_text = [
                    f'Min (0%): {min_val:.1f}',
                    f'Q1 (25%): {q1:.1f}',
                    f'Median (50%): {median:.1f}',
                    f'Q3 (75%): {q3:.1f}',
                    f'Max (100%): {max_val:.1f}',
                    f'Mean: {mean_val:.1f}'
                ]
                
                # Create custom legend handles
                from matplotlib.lines import Line2D
                legend_handles = [
                    Line2D([0], [0], color='red', linestyle='--', alpha=0.7),
                    Line2D([0], [0], color='orange', linestyle='--', alpha=0.7),
                    Line2D([0], [0], color='green', linestyle='--', alpha=0.7),
                    Line2D([0], [0], color='purple', linestyle='--', alpha=0.7),
                    Line2D([0], [0], color='brown', linestyle='--', alpha=0.7),
                    Line2D([0], [0], color='blue', linestyle='-', alpha=0.7)
                ]
                
                plt.legend(legend_handles, legend_text, loc='upper right')
                
                plt.savefig(os.path.join(plot_dir, 'last_timestep_histogram.png'))
                plt.close()
                
                # Print some statistics about the last time step counts
                print(f"Statistics for last time step:")
                print(f"Average observed features: {mean_val:.2f}")
                print(f"Median observed features: {median:.2f}")
                print(f"Min observed features: {min_val}")
                print(f"Max observed features: {max_val}")
                print(f"25th percentile: {q1:.2f}")
                print(f"75th percentile: {q3:.2f}")
                print(f"Histogram saved to {plot_dir}/last_timestep_histogram.png")
            else:
                print("No instances with non-zero time steps found. Cannot generate histogram.")
            
        except ImportError:
            print("Matplotlib not available. Skipping histogram.")
        except Exception as e:
            print(f"Error generating histogram: {e}")
        
        self.test_loader = DataLoader(
            TensorDataset(torch.Tensor(test_data_list), torch.Tensor(test_mask_list), torch.Tensor(test_label_list)),
            batch_size=self.testbs if self.testbs is not None else len(test_data_list),
            shuffle=False
        )
        
        # TODO: debugging (remove)
        self.train_loaders = self.valid_loaders = [self.test_loader]

        # if self.args.get("train", False) or self.args.get("traingen", False) or "afo" in self.args.get("explainer", []):
        #     train_path = os.path.join(self.data_path, "train.pkl")
        #     with open(train_path, 'rb') as f:
        #         train_data_pkl = pickle.load(f)

        #     # Extract training data
        #     train_data = np.array(train_data_pkl['data'])
        #     train_mask = np.array(train_data_pkl['mask'])
        #     train_labels = np.array(train_data_pkl['label'])
        #     self.train_loaders = [
        #         DataLoader(
        #             TensorDataset(torch.Tensor(train_data), torch.Tensor(train_mask), torch.Tensor(train_labels)),
        #             batch_size=self.batch_size,
        #             shuffle=False
        #         )
        #     ]

        #     valid_path = os.path.join(self.data_path, "val.pkl")
        #     with open(valid_path, 'rb') as f:
        #         valid_data_pkl = pickle.load(f)

        #     # Extract validation data
        #     valid_data = np.array(valid_data_pkl['data'])
        #     valid_mask = np.array(valid_data_pkl['mask'])
        #     valid_labels = np.array(valid_data_pkl['label'])
        #     self.valid_loaders = [
        #         DataLoader(
        #             TensorDataset(torch.Tensor(valid_data), torch.Tensor(valid_mask), torch.Tensor(valid_labels)),
        #             batch_size=self.batch_size,
        #             shuffle=False
        #         )
        #     ]
        # else:
        #     self.train_loaders = None
        #     self.valid_loaders = None


class Physionet19(Mimic3o):
    """
    Physionet19 dataset class that inherits from Mimic3o since they share the same structure.
    Only overrides necessary attributes and methods.
    """
    def __init__(
        self,
        args,
        data_path,
        batch_size=100,
        testbs=None,
        deterministic=False,
        cv_to_use=None,
        seed=None
    ):
        super().__init__(
            args,
            data_path=data_path,
            batch_size=batch_size,
            testbs=testbs,
            deterministic=deterministic,
            cv_to_use=cv_to_use,
            seed=seed,
        )
        # Override feature size and timesteps if different from Mimic3o
        self.feature_size = 40  # Update if different
        self.num_timesteps = 48  # Update if different

    @property
    def data_type(self) -> str:
        return "physionet19"

    def get_name(self) -> str:
        return "physionet19"


class VitalCareData(abc.ABC):
    def __init__(
        self,
        args,
        data_path: pathlib.Path,
        batch_size: int,
        testbs: int | None,
        deterministic: bool,
        cv_to_use: List[int] | int | None,
        seed: int | None,
    ):
        super().__init__()
        self.args = args
        self.data_path = data_path
        self.train_path = os.path.join(data_path, "..", "svrc_train.pkl")
        self.test_path = os.path.join(data_path, "pos_set_samples")

        self.median_list = [
            1.0,
            1.0,
            0.008,
            0.035,
            0.04,
            0.3,
            0.52857143,
            0.28,
            0.28,
            0.45,
            0.07,
            0.24,
            0.00166667,
        ]
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.train_loaders = None
        self.train_loaders = None
        self.valid_loaders = None
        self.test_loader = None
        self.feature_size = None

        self.seed = seed
        self.batch_size = batch_size
        self.testbs = testbs
        self._cv_to_use = cv_to_use

        # Set random seeds
        torch.set_printoptions(precision=8)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.backends.cudnn.deterministic = True

        self.load_data()

    def load_data(self) -> None:
        import pickle
        import os
        import numpy as np
        import torch
        from torch.utils.data import TensorDataset, DataLoader
        import pandas as pd

        # Get test data from all test files
        test_paths = []
        for file in os.listdir(self.test_path):
            test_paths.append(os.path.join(self.test_path, file))

        test_dicts = []
        for test_path in test_paths:
            with open(test_path, "rb") as f:
                test_dicts.append(pickle.load(f))

        # Initialize arrays for raw data
        all_pids = []
        all_last_v = []
        all_last_ti = []
        all_last_ty = []
        all_rest_v = []
        all_rest_ti = []
        all_rest_ty = []
        all_labels = []
        all_ages = []

        for i, test_dict in enumerate(test_dicts):
            # if i >= 5:
            #     break

            # Extend lists with data
            all_pids.extend(test_dict["pid"])
            all_last_v.extend(test_dict["last_v"])
            all_last_ti.extend(test_dict["last_ti"])
            all_last_ty.extend(test_dict["last_ty"])
            all_rest_v.extend(test_dict["rest_v"])
            all_rest_ti.extend(test_dict["rest_ti"])
            all_rest_ty.extend(test_dict["rest_ty"])
            all_labels.extend(test_dict["label"])
            all_ages.extend(test_dict["age"])

        # Convert lists to tensors
        all_last_v = torch.tensor(np.array(all_last_v))
        all_last_ti = torch.tensor(np.array(all_last_ti))
        all_last_ty = torch.tensor(np.array(all_last_ty))
        all_rest_v = torch.tensor(np.array(all_rest_v))
        all_rest_ti = torch.tensor(np.array(all_rest_ti))
        all_rest_ty = torch.tensor(np.array(all_rest_ty))

        # Convert raw data to processed arrays using convert2arr
        data_curr, data_prev, mask_curr, mask_prev = self.convert2arr(
            all_last_v, all_last_ti, all_last_ty, all_rest_v, all_rest_ti, all_rest_ty
        )

        # Create test TensorDataset with the masks from convert2arr
        test_dataset = TensorDataset(
            data_curr,  # Current data
            data_prev,  # Previous data
            mask_curr,  # Current data mask from convert2arr
            mask_prev,  # Previous data mask from convert2arr
            torch.tensor(all_ages, dtype=torch.float32),  # Static features (age)
            torch.tensor(all_labels, dtype=torch.float32),  # Labels as float32
        )

        # Create test loader
        testbs = self.testbs if self.testbs is not None else len(test_dataset)
        self.test_loader = DataLoader(test_dataset, batch_size=testbs, shuffle=False)

        # Set data dimensions
        self.feature_size = 18
        self.num_timesteps = 49

    def get_name(self) -> str:
        return "VitalCare"

    @property
    def data_type(self) -> str:
        return "time_series"

    @property
    def num_classes(self) -> int:
        return 2

    def cv_to_use(self) -> List[int]:
        return self._cv_to_use

    def get_train_loader(self, cv: int) -> DataLoader | None:
        return super().get_train_loader(cv)

    def get_valid_loader(self, cv: int) -> DataLoader | None:
        return super().get_valid_loader(cv)

    def get_test_loader(self) -> DataLoader | None:
        return super().get_test_loader()

    def convert2arr(self, last_v, last_ti, last_ty, rest_v, rest_ti, rest_ty):
        batch_size = len(last_v)

        data_curr = np.zeros((batch_size, 49, 18))
        data_prev = np.zeros((batch_size, 49, 18))
        mask_curr = np.zeros((batch_size, 49, 18))
        mask_prev = np.zeros((batch_size, 49, 18))

        for idx in range(batch_size):
            lv, lti, lty = last_v[idx], last_ti[idx], last_ty[idx]
            mask = lty != -1
            lv, lti, lty = lv[mask], lti[mask], lty[mask]

            rv, rti, rty = rest_v[idx], rest_ti[idx], rest_ty[idx]
            mask = rty != -1
            rv, rti, rty = rv[mask], rti[mask], rty[mask]

            np_arr_frame = np.full((73, 18), np.nan)
            mask_frame = np.zeros((73, 18))  # Track original data points

            rv_np = rv.cpu().numpy()
            rti_np = rti.cpu().numpy().astype(int)
            rty_np = rty.cpu().numpy().astype(int)

            valid_indices = rti_np < 73
            np_arr_frame[rti_np[valid_indices], rty_np[valid_indices]] = rv_np[
                valid_indices
            ]
            mask_frame[rti_np[valid_indices], rty_np[valid_indices]] = (
                1  # Mark valid data points
            )
            pre_arr = np_arr_frame[: max(rti_np) + 1]
            pre_mask = mask_frame[: max(rti_np) + 1]

            if len(lti) > 0:
                lv_np = lv.cpu().numpy()
                lti_np = lti.cpu().numpy().astype(int)
                lty_np = lty.cpu().numpy().astype(int)
                valid_indices = lti_np < 73
                np_arr_frame[lti_np[valid_indices], lty_np[valid_indices]] = lv_np[
                    valid_indices
                ]
                mask_frame[lti_np[valid_indices], lty_np[valid_indices]] = (
                    1  # Mark valid data points
                )
            post_arr = np_arr_frame[: max(lti_np) + 1]
            post_mask = mask_frame[: max(lti_np) + 1]

            if len(pre_arr) < 49:
                pre_arr = np.concatenate(
                    (pre_arr, np.full((49 - len(pre_arr), 18), np.nan))
                )
                pre_mask = np.concatenate(
                    (pre_mask, np.zeros((49 - len(pre_mask), 18)))
                )
            if len(post_arr) < 49:
                post_arr = np.concatenate(
                    (post_arr, np.full((49 - len(post_arr), 18), np.nan))
                )
                post_mask = np.concatenate(
                    (post_mask, np.zeros((49 - len(post_mask), 18)))
                )

            pre_arr = (
                pd.DataFrame(pre_arr)
                .fillna(method="ffill")
                .fillna(method="bfill")
                .values[-49:]
            )
            post_arr = (
                pd.DataFrame(post_arr)
                .fillna(method="ffill")
                .fillna(method="bfill")
                .values[-49:]
            )

            # Keep original masks after truncating to last 49 timesteps
            pre_mask = pre_mask[-49:]
            post_mask = post_mask[-49:]

            for i, v in enumerate(self.median_list):
                # Update masks where median imputation is applied
                pre_mask[:, i + 5][np.isnan(pre_arr[:, i + 5])] = 0
                post_mask[:, i + 5][np.isnan(post_arr[:, i + 5])] = 0

                pre_arr[:, i + 5][np.isnan(pre_arr[:, i + 5])] = v
                post_arr[:, i + 5][np.isnan(post_arr[:, i + 5])] = v

            data_curr[idx] = post_arr
            data_prev[idx] = pre_arr
            mask_curr[idx] = post_mask
            mask_prev[idx] = pre_mask

        data_prev = torch.tensor(data_prev, dtype=torch.float32).to(self.device)
        data_curr = torch.tensor(data_curr, dtype=torch.float32).to(self.device)
        mask_prev = torch.tensor(mask_prev, dtype=torch.float32).to(self.device)
        mask_curr = torch.tensor(mask_curr, dtype=torch.float32).to(self.device)

        # return mask_prev, data_prev, mask_curr, data_curr
        return data_curr, data_prev, mask_curr, mask_prev
