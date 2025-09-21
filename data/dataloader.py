from __future__ import annotations

import random
import abc
import os
import pathlib
import pdb
import pickle
from typing import List

import numpy as np
import torch
from sklearn.model_selection import KFold
from torch.utils.data import TensorDataset, DataLoader, Subset
import pandas as pd


class DeltaXAIDataset(abc.ABC):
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

        print(f"{test_data.shape=}")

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
            return 1  # Always at least 1 CV
        if isinstance(self.train_loaders, list):
            return max(1, len(self.train_loaders))  # Ensure at least 1
        return 1  # Default to 1 for non-list loaders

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


class Mimic(DeltaXAIDataset):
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


class SimulatedData(DeltaXAIDataset, abc.ABC):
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


class Mimic3o(DeltaXAIDataset):
    def __init__(
        self,
        args,
        data_path,
        time_difference=1,
        num_samples_per_instance=5,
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
        self.num_test_timesteps = 48 + time_difference
        self.num_max_samples = num_samples_per_instance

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
        if self.args.get("vis", False): # For visualization
            mini_data_path = os.path.join(self.data_path, "test_debug.pkl")
            # if os.path.exists(mini_data_path):
            #     with open(mini_data_path, 'rb') as f:
            #         test_data_pkl = pickle.load(f)
            # else:
            with open(os.path.join(self.data_path, "test.pkl"), 'rb') as _f:
                test_data_pkl = pickle.load(_f)

            data = np.array(test_data_pkl['data'])[:, -self.num_test_timesteps:]
            mask = np.array(test_data_pkl['mask'])[:, -self.num_test_timesteps:]
            pids = np.array(test_data_pkl['pid'])
            intervals = np.array(test_data_pkl['interval'])
            labels = np.array(test_data_pkl['label'])

            positive_indices = np.where(labels == 1)[0][:self.args["num_vis"]]
            negative_indices = np.where(labels == 0)[0][:self.args["num_vis"]]
            selected_indices = np.concatenate((positive_indices, negative_indices))

            mini_data = {
                'data': data[selected_indices],
                'mask': mask[selected_indices],
                'pid': pids[selected_indices],
                'interval': intervals[selected_indices],
                'label': labels[selected_indices],
            }            
            with open(mini_data_path, 'wb') as f:
                pickle.dump(mini_data, f)
            test_data_pkl = mini_data

            test_data_list = np.array(test_data_pkl['data'], dtype=np.float32)[:, -self.num_test_timesteps:]
            test_mask_list = np.array(test_data_pkl['mask'], dtype=np.float32)[:, -self.num_test_timesteps:]
            test_pid_list = np.array(test_data_pkl['pid'])
            test_interval_list = np.array(test_data_pkl['interval'], dtype=np.int32)
            test_label_list = np.array(test_data_pkl['label'], dtype=np.int32)
            self.test_loader = DataLoader(
                TensorDataset(
                    torch.Tensor(test_data_list),
                    torch.Tensor(test_mask_list),
                    torch.IntTensor(test_pid_list),
                    torch.Tensor(test_interval_list),
                    torch.Tensor(test_label_list),
                ),
                batch_size=self.testbs if self.testbs is not None else len(test_data_list),
                shuffle=False
            )    
            #self.train_loaders = self.valid_loaders = [self.test_loader] * self.num_cv()
            self.train_mu = torch.zeros(self.num_timesteps, self.feature_size)
            self.train_std = torch.ones(self.num_timesteps, self.feature_size)
        else:
            print(f"111")

            test_pkl_cache_path = os.path.join(self.data_path, f"test_data_cache_{self.num_max_samples}_{self.num_test_timesteps}_{self.seed}.pkl")
            test_pkl_path = os.path.join(self.data_path, "test.pkl")

            print(f"222")
            print(f"{test_pkl_cache_path=}")
            print(f"{self.num_test_timesteps=}")
            # import pdb; pdb.set_trace()

            if os.path.exists(test_pkl_cache_path):
                with open(test_pkl_cache_path, 'rb') as f:
                    test_data_pkl = pickle.load(f)
            else:
                with open(test_pkl_path, 'rb') as f:
                    test_data_pkl = pickle.load(f)

                # Process and sample the data
                test_data_list = np.array(test_data_pkl['data'])[:, -self.num_test_timesteps:]
                test_mask_list = np.array(test_data_pkl['mask'])[:, -self.num_test_timesteps:]
                test_pid_list = np.array(test_data_pkl['pid'])
                
                # Randomly assign test interval values
                np.random.seed(self.seed)
                print(f"{self.seed=}")
                print(f"{np.array(test_data_pkl['data']).shape=}")

                test_interval_list = np.random.randint(0, self.num_test_timesteps, size=len(test_data_pkl['data']))

                # import pdb; pdb.set_trace()

                test_label_list = np.array(test_data_pkl['label'])
                
                # Randomly sample points for each patient
                unique_pids = np.unique(test_pid_list)
                sampled_indices = []
                
                for pid in unique_pids:
                    patient_indices = np.where(test_pid_list == pid)[0]
                    if len(patient_indices) > self.num_max_samples:
                        sampled_patient_indices = np.random.choice(patient_indices, self.num_max_samples, replace=False)
                    else:
                        sampled_patient_indices = patient_indices
                    print(f"{pid=} {sampled_patient_indices=}")
                    sampled_indices.extend(sampled_patient_indices)
                
                sampled_indices = np.array(sampled_indices)
                sampled_indices.sort()
                
                # Apply sampling to all data arrays
                test_data_list = test_data_list[sampled_indices]
                test_mask_list = test_mask_list[sampled_indices]
                test_pid_list = test_pid_list[sampled_indices]
                test_interval_list = test_interval_list[sampled_indices]
                test_label_list = test_label_list[sampled_indices]
                
                # Save the processed data to cache
                processed_data = {
                    'data': test_data_list,
                    'mask': test_mask_list,
                    'pid': test_pid_list,
                    'interval': test_interval_list,
                    'label': test_label_list
                }
                with open(test_pkl_cache_path, 'wb') as f:
                    pickle.dump(processed_data, f)
                    
                # Update test_data_pkl to use the processed data
                test_data_pkl = processed_data
                
                print(f"333 {test_data_list.shape=}")
            
            # If data was loaded from cache, extract the arrays
            if 'data' in test_data_pkl:
                test_data_list = test_data_pkl['data'][:, -self.num_test_timesteps:]
                test_mask_list = test_data_pkl['mask'][:, -self.num_test_timesteps:]
                test_pid_list = test_data_pkl['pid']
                test_interval_list = test_data_pkl['interval']
                test_label_list = test_data_pkl['label']
            else:
                # Handle older cache format if necessary
                test_data_list = np.array(test_data_pkl['data'])[:, -self.num_test_timesteps:]
                test_mask_list = np.array(test_data_pkl['mask'])[:, -self.num_test_timesteps:]
                test_pid_list = np.array(test_data_pkl['pid'])
                np.random.seed(self.seed if self.seed else 42)
                test_interval_list = np.random.randint(0, self.num_test_timesteps, size=len(test_data_pkl['data']))
                test_label_list = np.array(test_data_pkl['label'])

            print(f"333")

            self.test_loader = DataLoader(
                TensorDataset(
                    torch.Tensor(test_data_list),
                    torch.Tensor(test_mask_list),
                    torch.IntTensor(test_pid_list),
                    torch.Tensor(test_interval_list),
                    torch.Tensor(test_label_list)
                ),
                batch_size=self.testbs if self.testbs is not None else len(test_data_list),
                shuffle=False
            )

            # Determine what loaders we need based on explainer types and existing generators
            need_train_loader = self.args.get("train", False) or self.args.get("traingen", False) or self.args.get("trainood", False)
            need_valid_loader = need_train_loader

            print(f"444")
            
            # Check for different explainer types
            has_afo = "AFO" in self.args.get("explainer", [])
            has_fit_winit = set(["FIT", "WinIT"]).intersection(self.args.get("explainer", []))
            
            # AFO always needs train loader (but not valid loader)
            if has_afo:
                need_train_loader = True
            
            # For FIT/WinIT, check if generators already exist
            if has_fit_winit and not need_train_loader:
                generator_exists = False
                base_path = pathlib.Path(self.args["ckptpath"]).parent.parent
                feature_size = self.feature_size
                fit_gen_path = base_path / "joint_generator" / f"len_{feature_size}.pt"
                winit_feature_path_list = [base_path / "feature_generator" / f"feature_{i}_len_10_cond_False.pt" for i in range(feature_size)]
                if ("FIT" in self.args["explainer"] and fit_gen_path.exists()) or ("WinIT" in self.args["explainer"] and all(winit_feature_path.exists() for winit_feature_path in winit_feature_path_list)):
                    generator_exists = True

                # Only need train/valid loaders if generators don't exist
                if not generator_exists:
                    need_train_loader = True
                    need_valid_loader = True

            print(f"555")

            if need_train_loader:
                train_path = os.path.join(self.data_path, "train.pkl") # used in training process

                with open(train_path, 'rb') as f:
                    train_data_pkl = pickle.load(f)

                train_data = np.array(train_data_pkl['data'])[:, -self.num_timesteps:]
                train_mask = np.array(train_data_pkl['mask'])[:, -self.num_timesteps:]

                print(f"{train_data.shape=}")
                print(f"{train_data.shape=}")

                train_pid = np.array(train_data_pkl['pid'])
                train_intervals = np.array(train_data_pkl['interval'])
                train_labels = np.array(train_data_pkl['label'])
                if 'TimeX' in self.args.get("explainer", []) or 'TimeXPP' in self.args.get("explainer", []):
                    self.train_mu = torch.Tensor(np.mean(train_data, 0))
                    self.train_std = torch.Tensor(np.std(train_data, 0))

                    class CustomTensorDataset(TensorDataset):
                        def __getitem__(self, index):
                            items = super().__getitem__(index)
                            items = [items[idx] for idx in range(len(items))] + [torch.tensor(index).long()]
                            return items

                    self.train_loaders = DataLoader(
                        CustomTensorDataset(
                            torch.Tensor(train_data),
                            torch.Tensor(train_mask),
                            torch.IntTensor(train_pid),
                            torch.Tensor(train_intervals),
                            torch.Tensor(train_labels)
                        ),
                        batch_size=self.batch_size,
                        shuffle=True
                    )
                else:
                    self.train_loaders = [DataLoader(
                        TensorDataset(
                            torch.Tensor(train_data),
                            torch.Tensor(train_mask),
                            torch.IntTensor(train_pid),
                            torch.Tensor(train_intervals),
                            torch.Tensor(train_labels)
                        ),
                        batch_size=self.batch_size,
                        shuffle=True
                    ) for _ in range(self.num_cv())]
            else:
                # train_path = os.path.join(self.data_path, "train.pkl")
                # with open(train_path, 'rb') as f:
                #     train_data_pkl = pickle.load(f)

                # train_data = np.array(train_data_pkl['data'])
                self.train_loaders = None
                self.train_mu = torch.zeros(self.num_timesteps, self.feature_size)
                self.train_std = torch.ones(self.num_timesteps, self.feature_size)

            print(f"666")

            if need_valid_loader:
                valid_path = os.path.join(self.data_path, "val.pkl")
                with open(valid_path, 'rb') as f:
                    valid_data_pkl = pickle.load(f)

                valid_data = np.array(valid_data_pkl['data'])[:, -self.num_timesteps:]
                valid_mask = np.array(valid_data_pkl['mask'])[:, -self.num_timesteps:]
                valid_pid = np.array(valid_data_pkl['pid'])
                valid_intervals = np.array(valid_data_pkl['interval'])
                valid_labels = np.array(valid_data_pkl['label'])
                
                self.valid_loaders = [DataLoader(
                    TensorDataset(
                        torch.Tensor(valid_data),
                        torch.Tensor(valid_mask),
                        torch.IntTensor(valid_pid),
                        torch.Tensor(valid_intervals),
                        torch.Tensor(valid_labels)
                    ),
                    batch_size=self.batch_size,
                    shuffle=False
                ) for _ in range(self.num_cv())]
            else:
                self.valid_loaders = None
                self.train_mu = torch.zeros(self.num_timesteps, self.feature_size)
                self.train_std = torch.ones(self.num_timesteps, self.feature_size)

            print(f"777")

        # Get distinct PIDs and count instances
        unique_pids = np.unique(test_pid_list)
        print(f"Number of distinct PIDs: {len(unique_pids)}")
        print(f"Total number of instances: {len(test_pid_list)}")

        # Count instances for each PID
        # pid_counts = {}
        # for pid in test_pid_list:
        #     pid_counts[pid] = pid_counts.get(pid, 0) + 1

        # print("\nInstances per PID:")
        # for pid, count in sorted(pid_counts.items()):
        #     print(f"PID {pid}: {count} instances", end=" ")

        # Make sure we have a valid CV structure
        if self.train_loaders is not None:
            if isinstance(self.train_loaders, list) and len(self.train_loaders) == 0:
                # Create at least one CV fold if none exist
                self.train_loaders = [self.train_loaders[0]]
                if self.valid_loaders is not None:
                    self.valid_loaders = [self.valid_loaders[0]]


class Physionet19(Mimic3o):
    """
    Physionet19 dataset class that inherits from Mimic3o since they share the same structure.
    Only overrides necessary attributes and methods.
    """
    def __init__(
        self,
        args,
        data_path,
        time_difference=1,
        num_samples_per_instance=5,
        batch_size=100,
        testbs=None,
        deterministic=False,
        cv_to_use=None,
        seed=None
    ):
        super().__init__(
            args,
            data_path=data_path,
            time_difference=time_difference,
            num_samples_per_instance=num_samples_per_instance,
            batch_size=batch_size,
            testbs=testbs,
            deterministic=deterministic,
            cv_to_use=cv_to_use,
            seed=seed,
        )
        self.feature_size = 40  # Update if different


    @property
    def data_type(self) -> str:
        return "physionet19"

    def get_name(self) -> str:
        return "physionet19"


class SimulatedStateo(Mimic3o):
    """
    SimulatedStateo dataset class that inherits from Mimic3o since they share the same structure.
    Only overrides necessary attributes and methods.
    """
    def __init__(
        self,
        args,
        data_path,
        time_difference=1,
        num_samples_per_instance=5,
        batch_size=100,
        testbs=None,
        deterministic=False,
        cv_to_use=None,
        seed=None
    ):
        super().__init__(
            args,
            data_path=data_path,
            time_difference=time_difference,
            num_samples_per_instance=num_samples_per_instance,
            batch_size=batch_size,
            testbs=testbs,
            deterministic=deterministic,
            cv_to_use=cv_to_use,
            seed=seed,
        )
        self.feature_size = 3  # Update if different
        self.num_timesteps = 100  # Update if different
        self.num_test_timesteps = 100 + time_difference
        self.num_max_samples = num_samples_per_instance
        
        print(F"{self.num_test_timesteps=}")
        print(F"{self.num_max_samples=}")
        
    @property
    def num_classes(self) -> int:
        return 1

    @property
    def data_type(self) -> str:
        return "stateo"

    def get_name(self) -> str:
        return "stateo"


class SimulatedSwitchFeatureo(Mimic3o):
    """
    SimulatedSwitchFeatureo dataset class that inherits from Mimic3o since they share the same structure.
    Only overrides necessary attributes and methods.
    """
    def __init__(
        self,
        args,
        data_path,
        time_difference=1,
        num_samples_per_instance=5,
        batch_size=100,
        testbs=None,
        deterministic=False,
        cv_to_use=None,
        seed=None
    ):
        super().__init__(
            args,
            data_path=data_path,
            time_difference=time_difference,
            num_samples_per_instance=num_samples_per_instance,
            batch_size=batch_size,
            testbs=testbs,
            deterministic=deterministic,
            cv_to_use=cv_to_use,
            seed=seed,
        )
        self.feature_size = 3  # Update if different
        self.num_timesteps = 50  # Update if different
        self.num_test_timesteps = 50 + time_difference
        self.num_max_samples = num_samples_per_instance

    @property
    def num_classes(self) -> int:
        return 1

    @property
    def data_type(self) -> str:
        return "switch_featureo"

    def get_name(self) -> str:
        return "switch_featureo"


class SimulatedSpikeo(Mimic3o):
    """
    SimulatedSpikeo dataset class that inherits from Mimic3o since they share the same structure.
    Only overrides necessary attributes and methods.
    """
    def __init__(
        self,
        args,
        data_path,
        time_difference=1,
        num_samples_per_instance=5,
        batch_size=100,
        testbs=None,
        deterministic=False,
        cv_to_use=None,
        seed=None
    ):
        super().__init__(
            args,
            data_path=data_path,
            time_difference=time_difference,
            num_samples_per_instance=num_samples_per_instance,
            batch_size=batch_size,
            testbs=testbs,
            deterministic=deterministic,
            cv_to_use=cv_to_use,
            seed=seed,
        )
        self.feature_size = 3  # Update if different
        self.num_timesteps = 40  # Update if different
        self.num_test_timesteps = 40 + time_difference
        self.num_max_samples = num_samples_per_instance
        
    @property
    def num_classes(self) -> int:
        return 1

    @property
    def data_type(self) -> str:
        return "spikeo"

    def get_name(self) -> str:
        return "spikeo"


class SimulatedDelayedSpikeo(Mimic3o):
    """
    SimulatedDelayedSpikeo dataset class that inherits from Mimic3o since they share the same structure.
    Only overrides necessary attributes and methods.
    """
    def __init__(
        self,
        args,
        data_path,
        time_difference=1,
        num_samples_per_instance=5,
        batch_size=100,
        testbs=None,
        deterministic=False,
        cv_to_use=None,
        seed=None
    ):
        super().__init__(
            args,
            data_path=data_path,
            time_difference=time_difference,
            num_samples_per_instance=num_samples_per_instance,
            batch_size=batch_size,
            testbs=testbs,
            deterministic=deterministic,
            cv_to_use=cv_to_use,
            seed=seed,
        )
        self.feature_size = 3  # Update if different
        self.num_timesteps = 40  # Update if different
        self.num_test_timesteps = 40 + time_difference
        self.num_max_samples = num_samples_per_instance
        
    @property
    def num_classes(self) -> int:
        return 1

    @property
    def data_type(self) -> str:
        return "delayed_spikeo"

    def get_name(self) -> str:
        return "delayed_spikeo"


class SimulatedActivityo(Mimic3o):
    """
    SimulatedActivityo dataset class that inherits from Mimic3o since they share the same structure.
    Only overrides necessary attributes and methods.
    """
    def __init__(
        self,
        args,
        data_path,
        time_difference=1,
        num_samples_per_instance=5,
        batch_size=100,
        testbs=None,
        deterministic=False,
        cv_to_use=None,
        seed=None
    ):
        super().__init__(
            args,
            data_path=data_path,
            time_difference=time_difference,
            num_samples_per_instance=num_samples_per_instance,
            batch_size=batch_size,
            testbs=testbs,
            deterministic=deterministic,
            cv_to_use=cv_to_use,
            seed=seed,
        )
        self.feature_size = 12  # Update if different
        self.num_timesteps = 50  # Update if different
        self.num_test_timesteps = 50 + time_difference
        self.num_max_samples = num_samples_per_instance
        
    @property
    def num_classes(self) -> int:
        return 7

    @property
    def data_type(self) -> str:
        return "activityo"

    def get_name(self) -> str:
        return "activityo"


# class Boilero:
#     pass


# class Epilepsyo:
#     pass


# class Freezero:
#     pass


# class Wafero:
#     pass