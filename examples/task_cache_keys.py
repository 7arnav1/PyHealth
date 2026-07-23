"""Show how task configuration determines the set_task() cache location.

The task cache key is a hash of the task class, its instance attributes
(normally the constructor arguments), and its input/output schemas. This
script builds a tiny in-memory dataset and runs the same task class with
two different configurations, then prints the two distinct cache paths.

Run with: python examples/task_cache_keys.py
"""

import tempfile

import dask.dataframe as dd
import pandas as pd

from pyhealth.datasets.base_dataset import BaseDataset
from pyhealth.tasks.base_task import BaseTask


class ToyTask(BaseTask):
    """Emit one sample per event, labeled by comparing against a threshold."""

    task_name = "toy_task"
    input_schema = {"value": "raw"}
    output_schema = {"label": "binary"}

    def __init__(self, threshold=0):
        self.threshold = threshold

    def __call__(self, patient):
        samples = []
        for row in patient.data_source.iter_rows(named=True):
            samples.append(
                {
                    "value": row["toy/value"],
                    "label": int(row["toy/value"] > self.threshold),
                    "patient_id": row["patient_id"],
                }
            )
        return samples


class ToyDataset(BaseDataset):
    """Minimal in-memory dataset, just enough to drive set_task()."""

    def __init__(self, cache_dir):
        super().__init__(
            root="",
            tables=[],
            dataset_name="ToyDataset",
            cache_dir=cache_dir,
        )

    def load_data(self) -> dd.DataFrame:
        return dd.from_pandas(
            pd.DataFrame(
                {
                    "patient_id": ["1", "1", "2", "2"],
                    "event_type": ["toy", "toy", "toy", "toy"],
                    "timestamp": [None, None, None, None],
                    "toy/value": [3, 7, 1, 9],
                }
            ),
            npartitions=1,
        )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as cache_dir:
        dataset = ToyDataset(cache_dir=cache_dir)

        # Same task class, different init args -> different cache directories.
        samples_low = dataset.set_task(ToyTask(threshold=2))
        samples_high = dataset.set_task(ToyTask(threshold=5))

        print("threshold=2 cached at:", samples_low.path)
        print("threshold=5 cached at:", samples_high.path)
        assert samples_low.path != samples_high.path

        # Re-running with the same configuration reuses the existing cache.
        samples_again = dataset.set_task(ToyTask(threshold=2))
        print("threshold=2 again at: ", samples_again.path)
        assert samples_again.path == samples_low.path

        samples_low.close()
        samples_high.close()
        samples_again.close()
