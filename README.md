# Delta-XAI

## Environmental Setup
```bash
conda create -n deltaxai python=3.10.9
conda activate deltaxai
pip install -r requirements.txt
```

## Quick-start (Ex: SWING)
1. Load an MIMIC-III dataset:
```python
from data.dataloader import Mimic3o
from conf.config import get_args
from run import Params

params = dict()
params['vis'] = False
params['train'] = False
params['traingen'] = False

dataset = Mimic3o(params, data_path="Mimic3o_data_path", testbs=128)
```
2. Load a ExplanationRunner with initialize a target model (LSTM) applied by a Wrapper Function(**PredictionDifferenceWrapper**)
```python
from run import ExplanationRunner

# output_path for result saving and ckpt_path for model checkpoint upload
runner = ExplanationRunner(args, dataset, device, output_path, ckpt_path)
runner.init_model(**model_args)
runner.load_model(True)
```
3. Compute the feature attribution:
```python
runner.clean_up(
	clean_importance=True, clean_explainer=True, clean_model=True
)
runner.get_explainers(
	args, 'SWING', explainer_dict=explainer_dict
)
runner.set_model_for_explainer(set_eval=True)

runner.load_generators()
runner.run_attributes()

importances = runner.importances
```
