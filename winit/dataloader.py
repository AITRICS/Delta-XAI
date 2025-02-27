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
        d = np.stack([x.T for x in train_data], axis=0)
        num_timesteps = train_data.shape[-1]
        feature_means = np.tile(
            np.mean(d.reshape(-1, feature_size), axis=0), (num_timesteps, 1)
        ).T
        feature_std = np.tile(
            np.std(d.reshape(-1, feature_size), axis=0), (num_timesteps, 1)
        ).T
        np.seterr(divide="ignore", invalid="ignore")
        train_data = np.array(
            [
                np.where(
                    feature_std == 0,
                    (x - feature_means),
                    (x - feature_means) / feature_std,
                )
                for x in train_data
            ]
        )
        test_data = np.array(
            [
                np.where(
                    feature_std == 0,
                    (x - feature_means),
                    (x - feature_means) / feature_std,
                )
                for x in test_data
            ]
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
        self.test_path = os.path.join(data_path, "pos_samples")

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

    # def load_data(self) -> None:

    #     # Load train data
    #     with open(self.train_path, "rb") as f:
    #         train_pkl = pickle.load(f)

    #     # Get test data from all test files
    #     test_paths = []
    #     for file in os.listdir(self.test_path):
    #         test_paths.append(os.path.join(self.test_path, file))

    #     test_dicts = []
    #     for test_path in test_paths:
    #         with open(test_path, "rb") as f:
    #             test_dicts.append(pickle.load(f))

    #     # Aggregate data from all test dictionaries into single lists
    #     all_pids = []
    #     all_data = []
    #     all_labels = []
    #     all_masks = []
    #     all_deltas = []
    #     all_ages = []

    #     for test_dict in test_dicts:
    #         all_pids.extend(test_dict["pid"])
    #         all_data.extend(test_dict["data"])
    #         all_labels.extend(test_dict["label"])
    #         all_masks.extend(test_dict["mask"])
    #         all_deltas.extend(np.zeros_like(test_dict["data"]))
    #         all_ages.extend(np.array(test_dict["age"]))

    #     # Convert to numpy arrays
    #     test_pkl = {
    #         "pid": np.array(all_pids),
    #         "data": np.array(all_data),
    #         "label": np.array(all_labels),
    #         "mask": np.array(all_masks),
    #         "delta": np.array(all_deltas),
    #         "age": np.array(all_ages),
    #     }

    #     # Create train TensorDataset
    #     train_dataset = TensorDataset(
    #         torch.tensor(train_pkl["data"]).float().permute(0, 2, 1),
    #         torch.tensor(train_pkl["label"]).long(),
    #         torch.ones_like(torch.tensor(train_pkl["data"])).float().permute(0, 2, 1),
    #         torch.tensor(train_pkl["age"]).float(),
    #     )

    #     # Create test TensorDataset
    #     test_dataset = TensorDataset(
    #         torch.tensor(test_pkl["data"]).float().permute(0, 2, 1),
    #         torch.tensor(test_pkl["label"]).long(),
    #         torch.tensor(test_pkl["mask"]).float().permute(0, 2, 1),
    #         torch.tensor(test_pkl["delta"]).float().permute(0, 2, 1),
    #         torch.tensor(test_pkl["age"]).float(),
    #     )

    #     # Convert label tuples to numpy arrays if needed
    #     if isinstance(train_pkl["label"], tuple):
    #         train_pkl["label"] = np.array(train_pkl["label"])
    #     if isinstance(test_pkl["label"], tuple):
    #         test_pkl["label"] = np.array(test_pkl["label"])

    #     # Print label distributions
    #     train_label_dist = np.bincount(train_pkl["label"].astype(int)) / len(
    #         train_pkl["label"]
    #     )
    #     test_label_dist = np.bincount(test_pkl["label"].astype(int)) / len(
    #         test_pkl["label"]
    #     )

    #     # Round to 3 decimal places
    #     train_label_dist = np.round(train_label_dist, decimals=3)
    #     test_label_dist = np.round(test_label_dist, decimals=3)

    #     # Set data dimensions
    #     self.feature_size = test_pkl["data"][0].shape[1]  # Original feature dimension
    #     self.num_timesteps = test_pkl["data"][0].shape[0]  # Time steps

    #     unique_pids = np.unique(train_pkl["pid"])
    #     kf = KFold(n_splits=5, shuffle=True, random_state=self.seed)
    #     train_loaders = []
    #     valid_loaders = []

    #     for train_pid_idx, val_pid_idx in kf.split(unique_pids):
    #         train_pids = unique_pids[train_pid_idx]
    #         val_pids = unique_pids[val_pid_idx]

    #         train_mask = np.isin(train_pkl["pid"], train_pids)
    #         val_mask = np.isin(train_pkl["pid"], val_pids)

    #         train_subset = Subset(train_dataset, np.where(train_mask)[0])
    #         valid_subset = Subset(train_dataset, np.where(val_mask)[0])

    #         train_loaders.append(
    #             DataLoader(train_subset, batch_size=self.batch_size, shuffle=True)
    #         )
    #         valid_loaders.append(
    #             DataLoader(valid_subset, batch_size=self.batch_size, shuffle=False)
    #         )

    #     # Create test loader
    #     testbs = self.testbs if self.testbs is not None else len(test_dataset)
    #     test_loader = DataLoader(test_dataset, batch_size=testbs, shuffle=False)

    #     self.train_loaders = train_loaders
    #     self.valid_loaders = valid_loaders
    #     self.test_loader = test_loader

    def load_data(self) -> None:
        import pickle
        import os
        import numpy as np
        import torch
        from torch.utils.data import TensorDataset, DataLoader, Subset
        from sklearn.model_selection import KFold

        if "afo" in self.args.get("explainer"):
            with open(self.train_path, "rb") as f:
                train_pkl = pickle.load(f)
        else:
            train_pkl = None

        # Get test data from all test files
        test_paths = []
        for file in os.listdir(self.test_path):
            test_paths.append(os.path.join(self.test_path, file))

        test_dicts = []
        for test_path in test_paths:
            with open(test_path, "rb") as f:
                test_dicts.append(pickle.load(f))

        # Aggregate data from all test dictionaries into single lists
        all_pids = []
        all_data = []
        all_labels = []
        all_masks = []
        all_deltas = []
        all_ages = []

        for test_dict in test_dicts:
            all_pids.extend(test_dict["pid"])
            all_data.extend(test_dict["data"])
            all_labels.extend(test_dict["label"])
            all_masks.extend(test_dict["mask"])
            all_deltas.extend(np.zeros_like(test_dict["data"]))
            all_ages.extend(np.array(test_dict["age"]))

        # Convert to numpy arrays
        test_pkl = {
            "pid": np.array(all_pids),
            "data": np.array(all_data),
            "label": np.array(all_labels),
            "mask": np.array(all_masks),
            "delta": np.array(all_deltas),
            "age": np.array(all_ages),
        }

        # Create train TensorDataset only if train_pkl exists
        if train_pkl is not None:
            train_dataset = TensorDataset(
                torch.tensor(train_pkl["data"]).float().permute(0, 2, 1),
                torch.tensor(train_pkl["label"]).long(),
                torch.ones_like(torch.tensor(train_pkl["data"])).float().permute(0, 2, 1),
                torch.tensor(train_pkl["age"]).float(),
            )
        else:
            train_dataset = None

        # Create test TensorDataset
        test_dataset = TensorDataset(
            torch.tensor(test_pkl["data"]).float().permute(0, 2, 1),
            torch.tensor(test_pkl["label"]).long(),
            torch.tensor(test_pkl["mask"]).float().permute(0, 2, 1),
            torch.tensor(test_pkl["delta"]).float().permute(0, 2, 1),
            torch.tensor(test_pkl["age"]).float(),
        )

        # Convert label tuples to numpy arrays if needed
        if train_pkl is not None:
            if isinstance(train_pkl["label"], tuple):
                train_pkl["label"] = np.array(train_pkl["label"])

        if isinstance(test_pkl["label"], tuple):
            test_pkl["label"] = np.array(test_pkl["label"])

        # Print label distributions
        if train_pkl is not None:
            train_label_dist = np.bincount(train_pkl["label"].astype(int)) / len(
                train_pkl["label"]
            )
            train_label_dist = np.round(train_label_dist, decimals=3)
        else:
            train_label_dist = None

        test_label_dist = np.bincount(test_pkl["label"].astype(int)) / len(
            test_pkl["label"]
        )
        test_label_dist = np.round(test_label_dist, decimals=3)

        # Set data dimensions
        self.feature_size = test_pkl["data"][0].shape[1]  # Original feature dimension
        self.num_timesteps = test_pkl["data"][0].shape[0]  # Time steps

        # Create cross-validation loaders only if train_pkl exists
        if train_pkl is not None:
            unique_pids = np.unique(train_pkl["pid"])
            kf = KFold(n_splits=5, shuffle=True, random_state=self.seed)
            train_loaders = []
            valid_loaders = []

            for train_pid_idx, val_pid_idx in kf.split(unique_pids):
                train_pids = unique_pids[train_pid_idx]
                val_pids = unique_pids[val_pid_idx]

                train_mask = np.isin(train_pkl["pid"], train_pids)
                val_mask = np.isin(train_pkl["pid"], val_pids)

                train_subset = Subset(train_dataset, np.where(train_mask)[0])
                valid_subset = Subset(train_dataset, np.where(val_mask)[0])

                train_loaders.append(
                    DataLoader(train_subset, batch_size=self.batch_size, shuffle=True)
                )
                valid_loaders.append(
                    DataLoader(valid_subset, batch_size=self.batch_size, shuffle=False)
                )
        else:
            train_loaders = None
            valid_loaders = None

        # Create test loader
        testbs = self.testbs if self.testbs is not None else len(test_dataset)
        test_loader = DataLoader(test_dataset, batch_size=testbs, shuffle=False)

        # Set attributes only if train data exists
        self.train_loaders = train_loaders
        self.valid_loaders = valid_loaders
        self.test_loader = test_loader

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
