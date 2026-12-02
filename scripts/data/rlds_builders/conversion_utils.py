"""
conversion_utils.py

Shared MultiThreadedDatasetBuilder for parallel TFDS/RLDS dataset conversion.
Adapted from kpertsch/rlds_dataset_builder.
"""

from functools import partial
import inspect
import itertools
from multiprocessing import Pool
from typing import Any, Callable, Dict, Iterable, Tuple, Union

from etils import epath
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds
from tensorflow_datasets.core import dataset_builder
from tensorflow_datasets.core import download
from tensorflow_datasets.core import example_serializer
from tensorflow_datasets.core import file_adapters
from tensorflow_datasets.core import naming
from tensorflow_datasets.core import split_builder as split_builder_lib
from tensorflow_datasets.core import splits as splits_lib
from tensorflow_datasets.core import utils
from tensorflow_datasets.core import writer as writer_lib
from tensorflow_datasets.core.utils import py_utils

try:
    tf.config.set_visible_devices([], "GPU")
except Exception:
    pass

Key = Union[str, int]
Example = Dict[str, Any]
KeyExample = Tuple[Key, Example]


class MultiThreadedDatasetBuilder(tfds.core.GeneratorBasedBuilder):
    """GeneratorBasedBuilder executing path-level parsing across multiprocessing workers."""

    N_WORKERS = 8
    MAX_PATHS_IN_MEMORY = 100
    PARSE_FCN = None

    @classmethod
    def _get_pkg_dir_path(cls):
        return epath.Path(inspect.getfile(cls)).parent

    @py_utils.classproperty
    @classmethod
    def code_path(cls):
        return epath.Path(inspect.getfile(cls))

    def _split_paths(self) -> Dict[str, list]:
        raise NotImplementedError

    def _split_generators(self, dl_manager: tfds.download.DownloadManager):
        split_paths = self._split_paths()
        return {split: type(self).PARSE_FCN(paths=split_paths[split]) for split in split_paths}

    def _generate_examples(self):
        pass

    def _download_and_prepare(  # pytype: disable=signature-mismatch
        self,
        dl_manager: download.DownloadManager,
        download_config: download.DownloadConfig,
    ) -> None:
        assert self.PARSE_FCN is not None, "Subclass must set PARSE_FCN to a picklable module-level generator."
        split_builder = ParallelSplitBuilder(
            split_dict=self.info.splits,
            features=self.info.features,
            dataset_size=self.info.dataset_size,
            max_examples_per_split=download_config.max_examples_per_split,
            beam_options=download_config.beam_options,
            beam_runner=download_config.beam_runner,
            file_format=self.info.file_format,
            shard_config=download_config.get_shard_config(),
            split_paths=self._split_paths(),
            parse_function=type(self).PARSE_FCN,
            n_workers=self.N_WORKERS,
            max_paths_in_memory=self.MAX_PATHS_IN_MEMORY,
        )
        split_generators = self._split_generators(dl_manager)
        split_generators = split_builder.normalize_legacy_split_generators(
            split_generators=split_generators,
            generator_fn=self._generate_examples,
            is_beam=False,
        )
        dataset_builder._check_split_names(split_generators.keys())

        path_suffix = file_adapters.ADAPTER_FOR_FORMAT[self.info.file_format].FILE_SUFFIX

        split_info_futures = []
        for split_name, generator in utils.tqdm(
            split_generators.items(),
            desc="Generating splits...",
            unit=" splits",
            leave=False,
        ):
            filename_template = naming.ShardedFileTemplate(
                split=split_name,
                dataset_name=self.name,
                data_dir=self.data_path,
                filetype_suffix=path_suffix,
            )
            future = split_builder.submit_split_generation(
                split_name=split_name,
                generator=generator,
                filename_template=filename_template,
                disable_shuffling=self.info.disable_shuffling,
            )
            split_info_futures.append(future)

        split_infos = [future.result() for future in split_info_futures]
        self.info.set_splits(splits_lib.SplitDict(split_infos))


class _SplitInfoFuture:
    def __init__(self, callback: Callable[[], splits_lib.SplitInfo]):
        self._callback = callback

    def result(self) -> splits_lib.SplitInfo:
        return self._callback()


def parse_examples_from_generator(paths, fcn, split_name, total_num_examples, features, serializer):
    generator = fcn(paths)
    outputs = []
    for sample in utils.tqdm(
        generator,
        desc=f"Generating {split_name} examples...",
        unit=" examples",
        total=total_num_examples,
        leave=False,
        mininterval=1.0,
    ):
        if sample is None:
            continue
        key, example = sample
        try:
            example = features.encode_example(example)
        except Exception as exc:  # pylint: disable=broad-except
            utils.reraise(exc, prefix=f"Failed to encode example for key={key}:\n")
        outputs.append((key, serializer.serialize_example(example)))
    return outputs


class ParallelSplitBuilder(split_builder_lib.SplitBuilder):
    def __init__(self, *args, split_paths, parse_function, n_workers, max_paths_in_memory, **kwargs):
        super().__init__(*args, **kwargs)
        self._split_paths = split_paths
        self._parse_function = parse_function
        self._n_workers = n_workers
        self._max_paths_in_memory = max_paths_in_memory

    def _build_from_generator(
        self,
        split_name: str,
        generator: Iterable[KeyExample],
        filename_template: naming.ShardedFileTemplate,
        disable_shuffling: bool,
    ) -> _SplitInfoFuture:
        total_num_examples = None
        serialized_info = self._features.get_serialized_info()
        writer = writer_lib.Writer(
            serializer=example_serializer.ExampleSerializer(serialized_info),
            filename_template=filename_template,
            hash_salt=split_name,
            disable_shuffling=disable_shuffling,
            file_format=self._file_format,
            shard_config=self._shard_config,
        )

        del generator
        paths = self._split_paths[split_name]
        path_lists = chunk_max(paths, self._n_workers, self._max_paths_in_memory)
        print(f"Generating split '{split_name}' with {self._n_workers} worker(s)...")

        with Pool(processes=self._n_workers) as pool:
            for i, path_chunk in enumerate(path_lists):
                print(f"Processing chunk {i + 1} of {len(path_lists)}.")
                results = pool.map(
                    partial(
                        parse_examples_from_generator,
                        fcn=self._parse_function,
                        split_name=split_name,
                        total_num_examples=total_num_examples,
                        serializer=writer._serializer,
                        features=self._features,
                    ),
                    path_chunk,
                )
                for result in itertools.chain(*results):
                    key, serialized_example = result
                    writer._shuffler.add(key, serialized_example)
                    writer._num_examples += 1

        shard_lengths, total_size = writer.finalize()
        split_info = splits_lib.SplitInfo(
            name=split_name,
            shard_lengths=shard_lengths,
            num_bytes=total_size,
            filename_template=filename_template,
        )
        return _SplitInfoFuture(lambda: split_info)


def chunks(seq, num_chunks: int):
    """Yield num_chunks sequential slices of seq (skipping empty tail chunks)."""
    num_chunks = max(1, min(num_chunks, len(seq))) if len(seq) > 0 else 1
    d, r = divmod(len(seq), num_chunks)
    for i in range(num_chunks):
        si = (d + 1) * (i if i < r else r) + d * (0 if i < r else i - r)
        chunk = seq[si : si + (d + 1 if i < r else d)]
        if chunk:
            yield chunk


def chunk_max(seq, num_workers: int, max_chunk_sum: int):
    out = []
    for _ in range(int(np.ceil(len(seq) / max_chunk_sum))):
        out.append(list(chunks(seq[:max_chunk_sum], num_workers)))
        seq = seq[max_chunk_sum:]
    return out
