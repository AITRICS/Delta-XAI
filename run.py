from __future__ import annotations

import logging
import time
from datetime import datetime
import warnings

warnings.filterwarnings(action="ignore")

import numpy as np
import pandas as pd

from data.dataloader import (
    SimulatedData,
    Mimic,
)
from explanationrunner import ExplanationRunner
from utils.utils import append_df_to_csv, set_seed
from conf.config import Params, get_args


def display_compact_dataframe(df, max_rows=20, max_colwidth=12, col_truncate=12):
    """
    Display DataFrame in a compact format with truncated columns and formatted numbers.

    Args:
        df: pandas DataFrame to display
        max_rows: maximum number of rows to display
        max_colwidth: maximum width for each column
        col_truncate: number of characters to keep in column names
    """
    log = logging.getLogger("Base")

    # Save original display settings
    original_settings = {
        "max_columns": pd.get_option("display.max_columns"),
        "width": pd.get_option("display.width"),
        "max_rows": pd.get_option("display.max_rows"),
        "float_format": pd.get_option("display.float_format"),
        "max_colwidth": pd.get_option("display.max_colwidth"),
    }

    try:
        # Configure display settings for compact output
        pd.set_option("display.max_columns", None)
        pd.set_option("display.width", None)
        pd.set_option("display.max_rows", max_rows)
        pd.set_option("display.float_format", "{:.2g}".format)
        pd.set_option("display.max_colwidth", max_colwidth)

        # Create copy of DataFrame to avoid modifying original
        df_display = df.copy()
        df_display.columns = [col[:col_truncate] for col in df_display.columns]

        output = ["\nResults:"]
        for col in df_display.columns:
            value = df_display[col].values[0] if len(df_display) > 0 else None
            output.append(" " * 4 + f"{col}: {value}")

        # Log everything as a single message
        log.info("\n".join(output))

    finally:
        # Restore original settings
        for setting, value in original_settings.items():
            pd.set_option(f"display.{setting}", value)


if __name__ == "__main__":
    parser = get_args()
    data = parser.data
    explainers = parser.explainer
    skip_explain = parser.skipexplain
    eval_explain = parser.eval
    train_models = parser.train
    train_gen = parser.traingen
    result_file = parser.resultfile
    explainer_seed = parser.explainerseed
    cum = parser.cum
    device = parser.device

    params = Params(parser.__dict__)
    dataset = params.datasets
    model_args = params.model_args
    model_train_args = params.model_train_args
    all_explainer_dict = params.all_explainer_dict
    out_path = params.outpath
    ckpt_path = params.ckptpath

    start_time = time.time()
    log = logging.getLogger("Base")
    for k, v in parser.__dict__.items():
        log.info(f"{k:20}: {v}")
    first = True
    save_failed = False

    all_df = []
    dataset.load_data()
    runner = ExplanationRunner(parser.__dict__, dataset, device, out_path, ckpt_path)
    runner.init_model(**model_args)
    use_all_times = not isinstance(dataset, Mimic)
    if train_models:
        runner.train_model(**model_train_args, use_all_times=use_all_times)
    else:
        runner.load_model(use_all_times)

    if train_gen:
        generators_to_train = params.generators_to_train
        for explainer_name, explainer_dict_list in generators_to_train.items():
            for explainer_dict in explainer_dict_list:
                runner.get_explainers(parser.__dict__, explainer_name, explainer_dict=explainer_dict)
                log.info(f"Training Generator...Data={dataset.get_name()}, Explainer={explainer_name}")
                runner.train_generators(num_epochs=30)
        log.info("Training Generator Done.")

    for explainer_name, explainer_dict_list in all_explainer_dict.items():
        for explainer_dict in explainer_dict_list:
            explainer_start_time = time.time()

            set_seed(explainer_seed)
            runner.clean_up(clean_importance=True, clean_explainer=True, clean_model=False)
            runner.get_explainers(parser.__dict__, explainer_name, explainer_dict=explainer_dict)
            runner.set_model_for_explainer(set_eval=explainer_name != "fit")

            if not skip_explain:
                log.info(f"Running Explanations...Data={dataset.get_name()}, Explainer={explainer_name}, Dict={explainer_dict}")

                runner.load_generators()
                runner.run_attributes()
                runner.save_importance()
                if parser.vis:
                    runner.visualize()

                importances = runner.importances
                elapsed_times = runner.elapsed_times

                log.info("Explanations done.")

            if not eval_explain:
                continue

            log.info(f"Evaluating importance...Data={dataset.get_name()}, Explainer={explainer_name}")

            if runner.importances is None:
                runner.load_importance()
            if isinstance(dataset, SimulatedData):
                df = runner.evaluate_simulated_importance(parser["aggregate"])
            else:
                maskers = params.get_maskers(next(iter(runner.explainers.values())))
                if cum:
                    df = runner.evaluate_performance_drop_cum(maskers)
                else:
                    df = runner.evaluate_performance_drop(maskers)
            log.info("Evaluating importance done.")

            df = df.reset_index()
            original_columns = df.columns
            now = datetime.now()
            timestr = now.strftime("%Y%m%d-%H%M")
            df["date"] = timestr
            df["dataset"] = dataset.get_name()
            df["explainer"] = next(iter(runner.explainers.values())).get_name()

            if elapsed_times is not None:
                avg_elapsed_time = np.mean(list(elapsed_times.values()))
                df["elapsed_time"] = avg_elapsed_time
            else:
                df["elapsed_time"] = None

            df = df[["dataset", "explainer", "date", "elapsed_time"] + list(original_columns)]

            all_df.append(df)
            result_path = out_path / dataset.get_name()
            result_path.mkdir(parents=True, exist_ok=True)
            error_code = append_df_to_csv(df, result_path / result_file)
            if first:
                first = False
            else:
                if error_code != 0:
                    save_failed = True
            display_compact_dataframe(df)
    log.info(f"All done! Time elapsed: {time.time() - start_time}")